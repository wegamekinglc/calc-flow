//! Safe bounded multi-threading helpers for dense `NativeArray` kernels.

use std::sync::OnceLock;

const MAX_ARRAY_LANES: usize = 8;
static AVAILABLE_PARALLELISM: OnceLock<usize> = OnceLock::new();

fn cached_available_parallelism() -> usize {
    *AVAILABLE_PARALLELISM
        .get_or_init(|| std::thread::available_parallelism().map_or(1, std::num::NonZero::get))
}

/// Returns the worker lane count for a dense array operation of `len` elements.
///
/// Honors `TOKIO_WORKER_THREADS` when set to a positive integer so benchmark
/// and runtime thread limits apply consistently; otherwise uses available CPU
/// parallelism capped at 8.
pub(crate) fn array_lanes(len: usize, min_parallel_len: usize) -> usize {
    if len < min_parallel_len {
        return 1;
    }
    let requested = std::env::var("TOKIO_WORKER_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&count| count >= 1);
    requested
        .unwrap_or_else(cached_available_parallelism)
        .clamp(1, MAX_ARRAY_LANES)
}

/// Processes disjoint mutable slices of `output` across up to `lanes` threads.
///
/// Each split boundary is rounded up to a multiple of `align` so callers that
/// pack bits into bytes or `u64` words stay cleanly aligned across lanes.
/// Chunk 0 runs inline on the caller thread to avoid one thread spawn.
pub(crate) fn for_each_chunk_mut<T: Send>(
    output: &mut [T],
    lanes: usize,
    align: usize,
    work: impl Fn(usize, &mut [T]) + Sync,
) {
    if lanes <= 1 || output.is_empty() {
        work(0, output);
        return;
    }
    let step = align.max(1);
    let chunk_len = output.len().div_ceil(lanes).div_ceil(step) * step;
    if chunk_len >= output.len() {
        work(0, output);
        return;
    }
    let (first, rest) = output.split_at_mut(chunk_len);
    let work_ref = &work;
    std::thread::scope(|scope| {
        let mut offset = chunk_len;
        for slice in rest.chunks_mut(chunk_len) {
            let start = offset;
            offset += slice.len();
            scope.spawn(move || work_ref(start, slice));
        }
        work_ref(0, first);
    });
}

/// Processes `output` in checked super-bands, invoking `check` on the caller
/// thread between bands and parallelizing each band across `lanes` workers.
pub(crate) fn for_each_chunk_mut_checked<T: Send>(
    output: &mut [T],
    lanes: usize,
    align: usize,
    band_elements: usize,
    check: &mut dyn FnMut() -> crate::Result<()>,
    work: impl Fn(usize, &mut [T]) + Sync,
) -> crate::Result<()> {
    let step = align.max(1);
    let band = band_elements.max(step).div_ceil(step) * step;
    let mut offset = 0_usize;
    for slice in output.chunks_mut(band) {
        check()?;
        for_each_chunk_mut(slice, lanes, step, |sub_start, dst| {
            work(offset + sub_start, dst);
        });
        offset += slice.len();
    }
    Ok(())
}

/// Reduces `band` across `lanes` worker threads and merges lane partials on the
/// caller thread in deterministic slice order.
pub(crate) fn reduce_band_parallel<T: Sync, A: Send>(
    band: &[T],
    lanes: usize,
    map_slice: &(impl Fn(&[T]) -> A + Sync),
    merge: &mut impl FnMut(A),
) {
    let chunk_len = band.len().div_ceil(lanes.max(1));
    let partials: Vec<A> = std::thread::scope(|scope| {
        let mut slices = band.chunks(chunk_len.max(1));
        let first = slices.next().unwrap_or(&[]);
        let handles: Vec<_> = slices
            .map(|slice| scope.spawn(move || map_slice(slice)))
            .collect();
        let mut out = Vec::with_capacity(handles.len() + 1);
        out.push(map_slice(first));
        for handle in handles {
            out.push(handle.join().expect("array reduction worker panicked"));
        }
        out
    });
    for part in partials {
        merge(part);
    }
}

/// Reduces `values` in checked super-bands, checking cancellation on the caller
/// thread before each parallel band and merging deterministically.
pub(crate) fn reduce_chunks_checked<T: Sync, A: Send>(
    values: &[T],
    lanes: usize,
    band_elements: usize,
    check: &mut dyn FnMut() -> crate::Result<()>,
    map_slice: impl Fn(&[T]) -> A + Sync,
    mut merge: impl FnMut(A),
) -> crate::Result<()> {
    let band = band_elements.max(1);
    for slice in values.chunks(band) {
        check()?;
        reduce_band_parallel(slice, lanes, &map_slice, &mut merge);
    }
    Ok(())
}
