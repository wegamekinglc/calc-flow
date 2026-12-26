#[cfg(test)]
use super::publication_tests::{Operation, PublicationHook, observe};
use super::{
    BTreeSet, CalcFlowError, ManagedSegmentPaths, Path, PathBuf, Result, StateHandle, SyncMutex,
    committed_file_matches, format_error, io_error, managed_segment_components,
    prepare_committed_directories, prepare_staging_directories, sync_directory, validate_directory,
    verify_publication_file,
};

const MAX_PUBLISH_WORKERS: usize = 8;

pub(super) fn publish_files(
    entries: Vec<(StateHandle, ManagedSegmentPaths, bool)>,
    directories: &SyncMutex<SegmentDirectories>,
    #[cfg(test)] hook: Option<&PublicationHook>,
) -> Result<()> {
    super::staging::run_scoped_each(
        &entries,
        MAX_PUBLISH_WORKERS,
        |(handle, paths, validated)| {
            publish_segment(
                handle,
                paths,
                *validated,
                directories,
                #[cfg(test)]
                hook,
            )
        },
    )?;
    let mut seen = BTreeSet::new();
    let mut publication_directories: Vec<PathBuf> = Vec::new();
    for (_, paths, _) in entries {
        if seen.insert(paths.committed_parent.clone()) {
            publication_directories.push(paths.committed_parent);
        }
    }
    let sync_workers = if publication_directories.len() >= 3 {
        MAX_PUBLISH_WORKERS
    } else {
        1
    };
    super::staging::run_scoped_each(&publication_directories, sync_workers, |directory| {
        #[cfg(test)]
        observe(hook, Operation::PublishSync, directory)?;
        sync_directory(directory)
    })
}

fn publish_segment(
    handle: &StateHandle,
    paths: &ManagedSegmentPaths,
    validated: bool,
    directories: &SyncMutex<SegmentDirectories>,
    #[cfg(test)] hook: Option<&PublicationHook>,
) -> Result<()> {
    let (root, lineage, epoch, operator) = managed_segment_components(paths)?;
    prepare_committed_directories(
        root,
        &lineage,
        &operator,
        &mut directories.lock(),
        #[cfg(test)]
        hook,
    )?;
    if !committed_file_matches(&paths.committed, handle)? {
        if !validated {
            return Err(CalcFlowError::Conflict {
                resource: "validated state segment".into(),
                key: handle.segment_id().into(),
            });
        }
        prepare_staging_directories(
            root,
            &lineage,
            &epoch,
            &operator,
            &mut directories.lock(),
            #[cfg(test)]
            hook,
        )?;
        publish_staging_file(
            paths,
            handle,
            #[cfg(test)]
            hook,
        )?;
    }
    Ok(())
}

fn publish_staging_file(
    paths: &ManagedSegmentPaths,
    handle: &StateHandle,
    #[cfg(test)] hook: Option<&PublicationHook>,
) -> Result<()> {
    verify_publication_file(&paths.staging, handle)?;
    #[cfg(test)]
    observe(hook, Operation::Rename, &paths.committed)?;
    std::fs::rename(&paths.staging, &paths.committed)
        .map_err(|source| io_error(&paths.committed, source))?;
    Ok(())
}

#[derive(Default)]
pub(super) struct SegmentDirectories {
    pending: BTreeSet<PathBuf>,
    confirmed_committed: BTreeSet<PathBuf>,
}

impl SegmentDirectories {
    fn needs_confirmation(&self, path: &Path, confirm_existing: bool) -> bool {
        self.pending.contains(path)
            || (confirm_existing && !self.confirmed_committed.contains(path))
    }
}

pub(super) fn ensure_segment_directory(
    parent: &Path,
    component: &str,
    directories: &mut SegmentDirectories,
    confirm_existing: bool,
    #[cfg(test)] hook: Option<&PublicationHook>,
) -> Result<PathBuf> {
    validate_directory(parent)?;
    let path = parent.join(component);
    create_segment_directory(&path, directories)?;
    if directories.needs_confirmation(&path, confirm_existing) {
        #[cfg(test)]
        observe(hook, Operation::CreationSync, parent)?;
        sync_directory(parent)?;
        directories.pending.remove(&path);
        if confirm_existing {
            directories.confirmed_committed.insert(path.clone());
        }
    }
    Ok(path)
}

fn create_segment_directory(path: &Path, directories: &mut SegmentDirectories) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() || !metadata.is_dir() {
                return Err(format_error(format!(
                    "managed state entry {} is not a directory",
                    path.display()
                )));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir(path).map_err(|source| io_error(path, source))?;
            directories.pending.insert(path.to_path_buf());
        }
        Err(source) => return Err(io_error(path, source)),
    }
    Ok(())
}

pub(super) fn publish_native_file(
    handle: &StateHandle,
    paths: &ManagedSegmentPaths,
    validated: bool,
    directories: &SyncMutex<SegmentDirectories>,
    check: &mut dyn FnMut() -> Result<()>,
    #[cfg(test)] hook: Option<&PublicationHook>,
) -> Result<()> {
    check()?;
    prepare_native_committed(
        paths,
        directories,
        #[cfg(test)]
        hook,
    )?;
    if !super::native_io::matches_file(&paths.committed, handle, check)? {
        publish_native_staging(
            paths,
            handle,
            validated,
            directories,
            check,
            #[cfg(test)]
            hook,
        )?;
    }
    finish_native_publication(
        paths,
        #[cfg(test)]
        hook,
    )
}
fn prepare_native_committed(
    paths: &ManagedSegmentPaths,
    directories: &SyncMutex<SegmentDirectories>,
    #[cfg(test)] hook: Option<&PublicationHook>,
) -> Result<()> {
    let (root, lineage, _, operator) = managed_segment_components(paths)?;
    prepare_committed_directories(
        root,
        &lineage,
        &operator,
        &mut directories.lock(),
        #[cfg(test)]
        hook,
    )
}
fn prepare_native_staging(
    paths: &ManagedSegmentPaths,
    directories: &SyncMutex<SegmentDirectories>,
    #[cfg(test)] hook: Option<&PublicationHook>,
) -> Result<()> {
    let (root, lineage, epoch, operator) = managed_segment_components(paths)?;
    prepare_staging_directories(
        root,
        &lineage,
        &epoch,
        &operator,
        &mut directories.lock(),
        #[cfg(test)]
        hook,
    )
}
fn publish_native_staging(
    paths: &ManagedSegmentPaths,
    handle: &StateHandle,
    validated: bool,
    directories: &SyncMutex<SegmentDirectories>,
    check: &mut dyn FnMut() -> Result<()>,
    #[cfg(test)] hook: Option<&PublicationHook>,
) -> Result<()> {
    if !validated {
        return Err(CalcFlowError::Conflict {
            resource: "validated state segment".into(),
            key: handle.segment_id().into(),
        });
    }
    prepare_native_staging(
        paths,
        directories,
        #[cfg(test)]
        hook,
    )?;
    rename_native_staging(
        paths,
        handle,
        check,
        #[cfg(test)]
        hook,
    )
}
fn rename_native_staging(
    paths: &ManagedSegmentPaths,
    handle: &StateHandle,
    check: &mut dyn FnMut() -> Result<()>,
    #[cfg(test)] hook: Option<&PublicationHook>,
) -> Result<()> {
    super::native_io::verify_file(&paths.staging, handle, check)?;
    #[cfg(test)]
    observe(hook, Operation::Rename, &paths.committed)?;
    check()?;
    std::fs::rename(&paths.staging, &paths.committed)
        .map_err(|source| io_error(&paths.committed, source))
}
fn finish_native_publication(
    paths: &ManagedSegmentPaths,
    #[cfg(test)] hook: Option<&PublicationHook>,
) -> Result<()> {
    #[cfg(test)]
    observe(hook, Operation::PublishSync, &paths.committed_parent)?;
    sync_directory(&paths.committed_parent)
}
