use std::{
    collections::BTreeSet,
    fmt,
    fs::{File, OpenOptions},
    io::Write as _,
    path::{Path, PathBuf},
    sync::{
        Arc, LazyLock,
        atomic::{AtomicU64, Ordering},
    },
};

use fs2::FileExt;
use parking_lot::Mutex;

#[cfg(unix)]
use crate::state::v4::store::{MAX_WORKERS, run_parallel_each};
use crate::{CalcFlowError, CancellationToken, LocalStateBackend};

const STATE_CHILD: &str = "state";
const MANIFEST_CHILD: &str = "manifests";
const PREFLIGHT_PROBE_PREFIX: &str = ".tmp-checkpoint-preflight";
#[cfg(windows)]
const WINDOWS_LEASE_FILE: &str = ".calc-flow-managed-lease";

static PROCESS_LEASES: LazyLock<Mutex<BTreeSet<PathBuf>>> =
    LazyLock::new(|| Mutex::new(BTreeSet::new()));
static NEXT_PROBE_ID: AtomicU64 = AtomicU64::new(0);

/// Crate-private single-root checkpoint owner prepared for the A6 public cutover.
pub(crate) struct ManagedCheckpointRuntime {
    managed_root: PathBuf,
}

impl ManagedCheckpointRuntime {
    /// Captures one lexical managed root without performing filesystem I/O.
    pub(crate) fn new(managed_root: impl Into<PathBuf>) -> crate::Result<Self> {
        let managed_root = managed_root.into();
        if managed_root.as_os_str().is_empty() {
            return Err(CalcFlowError::InvalidArgument {
                field: "managed_checkpoint_root".into(),
                message: "must not be empty".into(),
            });
        }
        Ok(Self { managed_root })
    }

    /// Opens the fixed local namespace and retains its complete-root lease.
    pub(crate) async fn open(
        self,
        cancellation: &CancellationToken,
    ) -> crate::Result<OpenedManagedCheckpointRuntime> {
        ensure_open_active(cancellation)?;
        open_managed_storage(self.managed_root, cancellation).await
    }
}

async fn open_managed_storage(
    requested: PathBuf,
    cancellation: &CancellationToken,
) -> crate::Result<OpenedManagedCheckpointRuntime> {
    let prepared = prepare_managed_namespace(&requested).await?;
    let state_backend = LocalStateBackend::new(&prepared.state_root)
        .await
        .map_err(|_| initialization_error())?;
    ensure_open_active(cancellation)?;
    Ok(OpenedManagedCheckpointRuntime {
        state_backend: Arc::new(state_backend),
        manifest_root: prepared.manifest_root,
        _lease: prepared.lease,
    })
}

struct PreparedManagedNamespace {
    state_root: PathBuf,
    manifest_root: PathBuf,
    lease: Arc<ManagedRootLease>,
}

async fn prepare_managed_namespace(requested: &Path) -> crate::Result<PreparedManagedNamespace> {
    let canonical_root = prepare_managed_root(requested).await?;
    let lease = Arc::new(acquire_managed_root_lease(canonical_root).await?);
    let worker_lease = Arc::clone(&lease);
    let (state_root, manifest_root) =
        tokio::task::spawn_blocking(move || prepare_fixed_children(&worker_lease, File::sync_all))
            .await
            .map_err(|_| initialization_error())??;
    // Both workers must finish cleanup even if the other probe fails.
    let (state, manifests) = tokio::join!(
        preflight_directory(&state_root, Arc::clone(&lease)),
        preflight_directory(&manifest_root, Arc::clone(&lease)),
    );
    state?;
    manifests?;
    Ok(PreparedManagedNamespace {
        state_root,
        manifest_root,
        lease,
    })
}

fn ensure_open_active(cancellation: &CancellationToken) -> crate::Result<()> {
    if cancellation.is_cancelled() {
        Err(cancelled_open())
    } else {
        Ok(())
    }
}

impl fmt::Debug for ManagedCheckpointRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ManagedCheckpointRuntime")
            .field("managed_root", &"<redacted>")
            .finish()
    }
}

/// Prepared engine-owned storage retained for the lifetime of one checkpoint runtime.
pub(crate) struct OpenedManagedCheckpointRuntime {
    state_backend: Arc<LocalStateBackend>,
    manifest_root: PathBuf,
    _lease: Arc<ManagedRootLease>,
}

impl OpenedManagedCheckpointRuntime {
    pub(crate) fn state_backend(&self) -> Arc<LocalStateBackend> {
        Arc::clone(&self.state_backend)
    }

    pub(crate) fn manifest_root(&self) -> &Path {
        &self.manifest_root
    }

    #[cfg(test)]
    pub(crate) fn state_root_for_test(&self) -> PathBuf {
        self.manifest_root
            .parent()
            .expect("fixed manifest child has the managed root as parent")
            .join(STATE_CHILD)
    }

    #[cfg(test)]
    pub(crate) fn manifest_root_for_test(&self) -> PathBuf {
        self.manifest_root.clone()
    }
}

impl fmt::Debug for OpenedManagedCheckpointRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenedManagedCheckpointRuntime")
            .field("managed_root", &"<redacted>")
            .finish_non_exhaustive()
    }
}

struct ManagedRootLease {
    canonical_root: PathBuf,
    files: Vec<File>,
}

impl fmt::Debug for ManagedRootLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ManagedRootLease")
            .field("canonical_root", &"<redacted>")
            .finish_non_exhaustive()
    }
}

impl Drop for ManagedRootLease {
    fn drop(&mut self) {
        for file in &self.files {
            let _ = FileExt::unlock(file);
        }
        PROCESS_LEASES.lock().remove(&self.canonical_root);
    }
}

async fn prepare_managed_root(requested: &Path) -> crate::Result<PathBuf> {
    let requested = requested.to_owned();
    tokio::task::spawn_blocking(move || {
        std::fs::create_dir_all(&requested).map_err(|_| initialization_error())?;
        let canonical = std::fs::canonicalize(&requested).map_err(|_| initialization_error())?;
        validate_directory(&canonical)?;
        Ok(canonical)
    })
    .await
    .map_err(|_| initialization_error())?
}

fn prepare_fixed_children(
    lease: &ManagedRootLease,
    sync: impl Fn(&File) -> std::io::Result<()> + Sync,
) -> crate::Result<(PathBuf, PathBuf)> {
    let state = prepare_fixed_child_blocking(&lease.canonical_root, STATE_CHILD)?;
    let manifests = prepare_fixed_child_blocking(&lease.canonical_root, MANIFEST_CHILD)?;
    // The lease already holds the root and every ancestor. A previous open
    // can leave any of these entries present but unsynced. The entries
    // already exist, so only completion of the whole set must precede open.
    #[cfg(unix)]
    run_parallel_each(&lease.files, MAX_WORKERS, |file| {
        sync(file).map_err(|_| initialization_error())
    })?;
    #[cfg(not(unix))]
    let _ = sync;
    Ok((state, manifests))
}

fn prepare_fixed_child_blocking(root: &Path, child: &str) -> crate::Result<PathBuf> {
    let requested = root.join(child);
    ensure_fixed_child_directory(&requested)?;
    let canonical = std::fs::canonicalize(&requested).map_err(|_| initialization_error())?;
    validate_fixed_child_parent(root, canonical)
}

fn ensure_fixed_child_directory(requested: &Path) -> crate::Result<()> {
    match std::fs::symlink_metadata(requested) {
        Ok(metadata) => validate_fixed_child_metadata(&metadata),
        Err(error) => create_missing_fixed_child(requested, &error),
    }
}

fn validate_fixed_child_metadata(metadata: &std::fs::Metadata) -> crate::Result<()> {
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        Err(initialization_error())
    } else {
        Ok(())
    }
}

fn create_missing_fixed_child(requested: &Path, error: &std::io::Error) -> crate::Result<()> {
    if error.kind() != std::io::ErrorKind::NotFound {
        return Err(initialization_error());
    }
    std::fs::create_dir(requested).map_err(|_| initialization_error())
}

fn validate_fixed_child_parent(root: &Path, canonical: PathBuf) -> crate::Result<PathBuf> {
    if canonical.parent() == Some(root) {
        Ok(canonical)
    } else {
        Err(initialization_error())
    }
}

async fn preflight_directory(root: &Path, lease: Arc<ManagedRootLease>) -> crate::Result<()> {
    let root = root.to_owned();
    tokio::task::spawn_blocking(move || {
        // Dropping an open future cannot stop an outstanding filesystem call.
        let _lease = lease;
        validate_directory(&root)?;
        std::fs::read_dir(&root).map_err(|_| initialization_error())?;
        let probe_id = NEXT_PROBE_ID.fetch_add(1, Ordering::Relaxed);
        let probe = root.join(format!(
            "{PREFLIGHT_PROBE_PREFIX}-{}-{probe_id}",
            std::process::id()
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&probe)
            .map_err(|_| initialization_error())?;
        let result = file
            .write_all(b"calc-flow checkpoint preflight")
            .and_then(|()| file.sync_all())
            .map_err(|_| initialization_error());
        drop(file);
        let removed = std::fs::remove_file(&probe).map_err(|_| initialization_error());
        result.and(removed)
    })
    .await
    .map_err(|_| initialization_error())?
}

async fn acquire_managed_root_lease(root: PathBuf) -> crate::Result<ManagedRootLease> {
    tokio::task::spawn_blocking(move || acquire_managed_root_lease_blocking(root))
        .await
        .map_err(|_| initialization_error())?
}

fn acquire_managed_root_lease_blocking(root: PathBuf) -> crate::Result<ManagedRootLease> {
    register_process_lease(&root)?;
    let files = acquire_directory_locks(&root).inspect_err(|_| {
        unregister_process_lease(&root);
    })?;
    Ok(ManagedRootLease {
        canonical_root: root,
        files,
    })
}

fn register_process_lease(root: &Path) -> crate::Result<()> {
    let mut process_leases = PROCESS_LEASES.lock();
    if process_leases
        .iter()
        .any(|leased| paths_overlap(leased, root))
    {
        return Err(lease_conflict());
    }
    process_leases.insert(root.to_owned());
    Ok(())
}

fn unregister_process_lease(root: &Path) {
    PROCESS_LEASES.lock().remove(root);
}

#[cfg(not(windows))]
fn acquire_directory_locks(root: &Path) -> crate::Result<Vec<File>> {
    let ancestors = root.ancestors().collect::<Vec<_>>();
    let mut files = Vec::with_capacity(ancestors.len());
    for ancestor in ancestors.iter().rev() {
        let file = open_directory_for_lock(ancestor).map_err(|_| initialization_error())?;
        try_lock_directory(&file, *ancestor == root)?;
        files.push(file);
    }
    Ok(files)
}

// Windows cannot byte-range lock directory handles: LockFileEx fails with
// ERROR_INVALID_PARAMETER on them. The lease therefore holds every ancestor
// open with delete sharing revoked so no process can rename or remove the
// leased path, and takes an exclusive byte-range lock on one regular lease
// file inside the root so a second calc-flow process leasing the same root
// still conflicts.
#[cfg(windows)]
fn acquire_directory_locks(root: &Path) -> crate::Result<Vec<File>> {
    let ancestors = root.ancestors().collect::<Vec<_>>();
    let mut files = Vec::with_capacity(ancestors.len() + 1);
    for ancestor in ancestors.iter().rev() {
        let file = open_deny_delete_directory(ancestor).map_err(|_| initialization_error())?;
        files.push(file);
    }
    files.push(acquire_root_lease_file(root)?);
    Ok(files)
}

#[cfg(windows)]
fn open_deny_delete_directory(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt as _;

    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    // FILE_SHARE_READ | FILE_SHARE_WRITE without FILE_SHARE_DELETE.
    const SHARE_READ_WRITE: u32 = 0x0000_0003;
    OpenOptions::new()
        .read(true)
        .share_mode(SHARE_READ_WRITE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
}

#[cfg(windows)]
fn acquire_root_lease_file(root: &Path) -> crate::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(root.join(WINDOWS_LEASE_FILE))
        .map_err(|_| initialization_error())?;
    match FileExt::try_lock_exclusive(&file) {
        Ok(()) => Ok(file),
        Err(error) if is_windows_lock_contention(&error) => Err(lease_conflict()),
        Err(_) => Err(initialization_error()),
    }
}

// fs2 surfaces a contended Windows byte-range lock as the raw
// ERROR_LOCK_VIOLATION/ERROR_IO_PENDING codes, which std maps to
// ErrorKind::Uncategorized rather than WouldBlock.
#[cfg(windows)]
fn is_windows_lock_contention(error: &std::io::Error) -> bool {
    const ERROR_LOCK_VIOLATION: i32 = 33;
    const ERROR_IO_PENDING: i32 = 997;
    matches!(
        error.raw_os_error(),
        Some(ERROR_LOCK_VIOLATION | ERROR_IO_PENDING)
    )
}

#[cfg(not(windows))]
fn open_directory_for_lock(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

#[cfg(not(windows))]
fn try_lock_directory(file: &File, exclusive: bool) -> crate::Result<()> {
    let result = if exclusive {
        FileExt::try_lock_exclusive(file)
    } else {
        FileExt::try_lock_shared(file)
    };
    match result {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => Err(lease_conflict()),
        Err(_) => Err(initialization_error()),
    }
}

fn paths_overlap(left: &Path, right: &Path) -> bool {
    left == right || left.starts_with(right) || right.starts_with(left)
}

fn validate_directory(path: &Path) -> crate::Result<()> {
    let metadata = std::fs::symlink_metadata(path).map_err(|_| initialization_error())?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        Err(initialization_error())
    } else {
        Ok(())
    }
}

fn initialization_error() -> CalcFlowError {
    CalcFlowError::Internal {
        message: "managed checkpoint storage initialization failed".into(),
    }
}

fn lease_conflict() -> CalcFlowError {
    CalcFlowError::Conflict {
        resource: "managed checkpoint directory".into(),
        key: "active".into(),
    }
}

fn cancelled_open() -> CalcFlowError {
    CalcFlowError::Cancelled {
        run_id: "managed-checkpoint-open".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn managed_namespace_batches_parent_syncs() {
        let directory = tempfile::tempdir().unwrap();
        let lease =
            acquire_managed_root_lease_blocking(directory.path().canonicalize().unwrap()).unwrap();
        let caller = std::thread::current().id();
        let dispatched = std::sync::atomic::AtomicBool::new(false);
        prepare_fixed_children(&lease, |_| {
            if std::thread::current().id() != caller {
                dispatched.store(true, Ordering::Relaxed);
            }
            Ok(())
        })
        .unwrap();
        assert!(dispatched.load(Ordering::Relaxed));
    }

    #[cfg(unix)]
    #[test]
    fn managed_namespace_retries_every_parent_sync_after_failure() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap().join("nested/root");
        std::fs::create_dir_all(&root).unwrap();
        let lease = acquire_managed_root_lease_blocking(root.clone()).unwrap();
        assert_eq!(lease.files.len(), root.ancestors().count());
        for failed in &lease.files {
            let result = prepare_fixed_children(&lease, |file| {
                assert!(root.join(STATE_CHILD).is_dir());
                assert!(root.join(MANIFEST_CHILD).is_dir());
                if std::ptr::eq(file, failed) {
                    Err(std::io::Error::other("injected directory sync failure"))
                } else {
                    Ok(())
                }
            });
            assert!(result.is_err());
        }
        let synced = std::sync::atomic::AtomicUsize::new(0);
        prepare_fixed_children(&lease, |file| {
            synced.fetch_add(1, Ordering::Relaxed);
            file.sync_all()
        })
        .unwrap();
        assert_eq!(synced.into_inner(), lease.files.len());
    }

    #[test]
    fn abandoned_probe_keeps_the_root_leased_until_worker_cleanup() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let lease = Arc::new(acquire_managed_root_lease_blocking(root.clone()).unwrap());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        let (release, gate) = std::sync::mpsc::channel();
        runtime.block_on(async {
            // Hold the only filesystem worker so the queued probe cannot finish.
            let blocker = tokio::task::spawn_blocking(move || gate.recv().unwrap());
            let mut probe = Box::pin(preflight_directory(&root, lease));
            assert!(futures::poll!(&mut probe).is_pending());
            drop(probe);
            assert!(matches!(
                register_process_lease(&root),
                Err(CalcFlowError::Conflict { .. })
            ));
            release.send(()).unwrap();
            blocker.await.unwrap();
            // Let the queued probe run before runtime shutdown can discard it.
            tokio::task::spawn_blocking(|| ()).await.unwrap();
        });
        drop(runtime);
        assert!(std::fs::read_dir(&root).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(PREFLIGHT_PROBE_PREFIX)
        }));
        let _lease = acquire_managed_root_lease_blocking(root).unwrap();
    }
}
