//! Safe bounded multi-threading helpers for dense `NativeArray` kernels.

const MAX_ARRAY_LANES: usize = 8;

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
    let available = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    requested.unwrap_or(available).clamp(1, MAX_ARRAY_LANES)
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
