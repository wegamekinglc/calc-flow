use std::sync::atomic::{AtomicUsize, Ordering};

use super::{
    BTreeSet, CalcFlowError, LocalStateLineageBackend, ManagedSegmentPaths, Result, StateHandle,
    format_error, stage_file, sync_staging_directory, worker,
};

const MAX_STAGE_WORKERS: usize = 8;

struct StagingEntry<'a> {
    handle: &'a StateHandle,
    bytes: &'a [u8],
    paths: ManagedSegmentPaths,
}

struct OwnedStagingJob {
    handle: StateHandle,
    bytes: Vec<u8>,
    paths: ManagedSegmentPaths,
}

fn collect_staging_jobs(
    entries: Vec<StagingEntry<'_>>,
) -> (Vec<OwnedStagingJob>, Vec<super::PathBuf>, Vec<StateHandle>) {
    let mut seen = BTreeSet::new();
    let mut staging_directories = Vec::new();
    let mut jobs = Vec::with_capacity(entries.len());
    let mut handles = Vec::with_capacity(entries.len());
    for StagingEntry {
        handle,
        bytes,
        paths,
    } in entries
    {
        if seen.insert(paths.staging_parent.clone()) {
            staging_directories.push(paths.staging_parent.clone());
        }
        handles.push(handle.clone());
        jobs.push(OwnedStagingJob {
            handle: handle.clone(),
            bytes: bytes.to_vec(),
            paths,
        });
    }
    (jobs, staging_directories, handles)
}

pub(super) async fn stage_segments(
    lineage: &LocalStateLineageBackend,
    segments: &[(&StateHandle, &[u8])],
) -> Result<()> {
    let entries = staging_entries(lineage, segments).await?;
    if entries.is_empty() {
        return Ok(());
    }
    let _guard = lineage.publication.lock().await;
    #[cfg(test)]
    let hook = lineage.publication_hook.lock().clone();
    let (jobs, staging_directories, handles) = collect_staging_jobs(entries);
    let directories = lineage.segment_directories.clone();
    worker(move || {
        stage_jobs_parallel(
            &jobs,
            &directories,
            #[cfg(test)]
            hook.as_ref(),
        )?;
        sync_directories_parallel(
            &staging_directories,
            #[cfg(test)]
            hook.as_ref(),
        )
    })
    .await?;
    let mut validated = lineage.validated.lock();
    for handle in &handles {
        validated.remove(handle);
    }
    Ok(())
}

fn stage_jobs_parallel(
    jobs: &[OwnedStagingJob],
    directories: &super::SyncMutex<super::publication::SegmentDirectories>,
    #[cfg(test)] hook: Option<&super::publication_tests::PublicationHook>,
) -> Result<()> {
    if jobs.len() <= 1 {
        for job in jobs {
            stage_file(
                &job.paths,
                &job.handle,
                &job.bytes,
                directories,
                #[cfg(test)]
                hook,
            )?;
        }
        return Ok(());
    }
    run_scoped_each(jobs, MAX_STAGE_WORKERS, |job| {
        stage_file(
            &job.paths,
            &job.handle,
            &job.bytes,
            directories,
            #[cfg(test)]
            hook,
        )
    })
}

fn sync_directories_parallel(
    staging_directories: &[super::PathBuf],
    #[cfg(test)] hook: Option<&super::publication_tests::PublicationHook>,
) -> Result<()> {
    let workers = if staging_directories.len() >= 3 {
        MAX_STAGE_WORKERS
    } else {
        1
    };
    run_scoped_each(staging_directories, workers, |directory| {
        sync_staging_directory(
            directory,
            #[cfg(test)]
            hook,
        )
    })
}

fn run_scoped_worker<T: Sync>(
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

pub(super) fn run_scoped_each<T: Sync>(
    items: &[T],
    max_workers: usize,
    f: impl Fn(&T) -> Result<()> + Sync,
) -> Result<()> {
    if items.len() <= 1 || max_workers <= 1 {
        return items.iter().try_for_each(f);
    }
    let workers = items.len().min(max_workers);
    let cursor = AtomicUsize::new(0);
    let results: Vec<Result<()>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| scope.spawn(|| run_scoped_worker(items, &cursor, &f)))
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(format_error("local state worker panicked".into())))
            })
            .collect()
    });
    results.into_iter().try_for_each(|res| res)
}

async fn staging_entries<'a>(
    lineage: &LocalStateLineageBackend,
    segments: &[(&'a StateHandle, &'a [u8])],
) -> Result<Vec<StagingEntry<'a>>> {
    let unique = super::super::backend::staging_segments(segments).await?;
    let mut staging_paths = BTreeSet::new();
    let mut entries = Vec::with_capacity(unique.len());
    for (handle, bytes) in unique {
        let paths = lineage.managed_paths(handle)?;
        if !staging_paths.insert(paths.staging.clone()) {
            return Err(CalcFlowError::InvalidArgument {
                field: "state_segments".into(),
                message: format!("conflicting state segments at {}", paths.staging.display()),
            });
        }
        entries.push(StagingEntry {
            handle,
            bytes,
            paths,
        });
    }
    Ok(entries)
}
