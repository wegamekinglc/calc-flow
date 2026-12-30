//! Safe bounded multi-threading helpers for dense `NativeArray` kernels.

use std::sync::{
    OnceLock,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use parking_lot::{Condvar, Mutex};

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
    let requested = std::env::var_os("TOKIO_WORKER_THREADS")
        .as_deref()
        .and_then(std::ffi::OsStr::to_str)
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&count| count >= 1);
    requested
        .unwrap_or_else(cached_available_parallelism)
        .clamp(1, MAX_ARRAY_LANES)
}

/// Cooperative band gate shared across one scoped worker team so multi-band
/// checked loops spawn OS threads once per operation instead of once per band.
struct BandGate {
    allowed: AtomicUsize,
    cancelled: AtomicBool,
    lock: Mutex<()>,
    ready: Condvar,
}

impl BandGate {
    const fn new() -> Self {
        Self {
            allowed: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            lock: Mutex::new(()),
            ready: Condvar::new(),
        }
    }

    #[inline]
    fn wait_band(&self, band: usize) -> bool {
        if self.cancelled.load(Ordering::Acquire) {
            return false;
        }
        if self.allowed.load(Ordering::Acquire) > band {
            return true;
        }
        let mut guard = self.lock.lock();
        loop {
            if self.cancelled.load(Ordering::Acquire) {
                return false;
            }
            if self.allowed.load(Ordering::Acquire) > band {
                return true;
            }
            self.ready.wait(&mut guard);
        }
    }

    #[inline]
    fn allow_through(&self, next_allowed: usize) {
        let _guard = self.lock.lock();
        self.allowed.store(next_allowed, Ordering::Release);
        self.ready.notify_all();
    }

    fn cancel(&self) {
        let _guard = self.lock.lock();
        self.cancelled.store(true, Ordering::Release);
        self.ready.notify_all();
    }
}

/// Ensures waiting workers always wake on early error or caller unwind.
struct GateGuard<'a> {
    gate: &'a BandGate,
    finished: bool,
}

impl<'a> GateGuard<'a> {
    const fn new(gate: &'a BandGate) -> Self {
        Self {
            gate,
            finished: false,
        }
    }

    fn finish(mut self) {
        self.finished = true;
        self.gate.allow_through(usize::MAX);
    }
}

impl Drop for GateGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.gate.cancel();
        }
    }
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

fn for_each_chunk_mut_checked_serial<T>(
    output: &mut [T],
    band: usize,
    check: &mut dyn FnMut() -> crate::Result<()>,
    work: &(impl Fn(usize, &mut [T]) + Sync),
) -> crate::Result<()> {
    let mut offset = 0_usize;
    for slice in output.chunks_mut(band) {
        check()?;
        work(offset, slice);
        offset += slice.len();
    }
    Ok(())
}

fn run_checked_lane_team<T: Send>(
    first: &mut [T],
    rest: &mut [T],
    lane_len: usize,
    lane_band: usize,
    check: &mut dyn FnMut() -> crate::Result<()>,
    work_ref: &(impl Fn(usize, &mut [T]) + Sync),
) -> crate::Result<()> {
    let gate = BandGate::new();
    std::thread::scope(|scope| {
        let mut lane_offset = lane_len;
        for slice in rest.chunks_mut(lane_len) {
            let start = lane_offset;
            lane_offset += slice.len();
            let gate_ref = &gate;
            scope.spawn(move || run_worker_bands(slice, start, lane_band, gate_ref, work_ref));
        }
        let guard = GateGuard::new(&gate);
        let mut sub_offset = 0_usize;
        for (band_idx, sub) in first.chunks_mut(lane_band).enumerate() {
            check()?;
            gate.allow_through(band_idx + 1);
            work_ref(sub_offset, sub);
            sub_offset += sub.len();
        }
        guard.finish();
        Ok(())
    })
}

fn run_worker_bands<T>(
    slice: &mut [T],
    start: usize,
    lane_band: usize,
    gate: &BandGate,
    work: &(impl Fn(usize, &mut [T]) + Sync),
) {
    let mut sub_offset = 0_usize;
    for (band_idx, sub) in slice.chunks_mut(lane_band).enumerate() {
        if !gate.wait_band(band_idx) {
            return;
        }
        work(start + sub_offset, sub);
        sub_offset += sub.len();
    }
}

/// Processes `output` in checked super-bands, invoking `check` on the caller
/// thread between bands and parallelizing across `lanes` workers using a
/// single scoped worker team for the entire operation.
pub(crate) fn for_each_chunk_mut_checked<T: Send>(
    output: &mut [T],
    lanes: usize,
    align: usize,
    band_elements: usize,
    check: &mut dyn FnMut() -> crate::Result<()>,
    work: impl Fn(usize, &mut [T]) + Sync,
) -> crate::Result<()> {
    if output.is_empty() {
        return Ok(());
    }
    let step = align.max(1);
    let band = band_elements.max(step).div_ceil(step) * step;
    if lanes <= 1 {
        return for_each_chunk_mut_checked_serial(output, band, check, &work);
    }
    if output.len() <= band {
        check()?;
        for_each_chunk_mut(output, lanes, step, work);
        return Ok(());
    }
    let lane_len = output.len().div_ceil(lanes).div_ceil(step) * step;
    if lane_len >= output.len() {
        return for_each_chunk_mut_checked_serial(output, band, check, &work);
    }
    let lane_band = band.div_ceil(lanes).max(step).div_ceil(step) * step;
    let (first, rest) = output.split_at_mut(lane_len);
    run_checked_lane_team(first, rest, lane_len, lane_band, check, &work)
}

/// Reduces `band` across `lanes` worker threads and merges lane partials on the
/// caller thread in deterministic slice order.
pub(crate) fn reduce_band_parallel<T: Sync, A: Send>(
    band: &[T],
    lanes: usize,
    map_slice: &(impl Fn(&[T]) -> A + Sync),
    merge: &mut impl FnMut(A),
) {
    if lanes <= 1 || band.is_empty() {
        merge(map_slice(band));
        return;
    }
    let chunk_len = band.len().div_ceil(lanes).max(1);
    let partials: Vec<A> = std::thread::scope(|scope| {
        let mut slices = band.chunks(chunk_len);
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

fn reduce_worker_bands<T, A>(
    values: &[T],
    band: usize,
    lanes: usize,
    worker_idx: usize,
    gate: &BandGate,
    map_ref: &(impl Fn(&[T]) -> A + Sync),
) -> Vec<Option<A>> {
    let mut out = Vec::with_capacity(values.len().div_ceil(band));
    for (band_idx, band_slice) in values.chunks(band).enumerate() {
        if !gate.wait_band(band_idx) {
            break;
        }
        let chunk_len = band_slice.len().div_ceil(lanes).max(1);
        out.push(band_slice.chunks(chunk_len).nth(worker_idx).map(map_ref));
    }
    out
}

type WorkerPartials<A> = Vec<Vec<Option<A>>>;

fn reduce_checked_team<T: Sync, A: Send>(
    values: &[T],
    lanes: usize,
    band: usize,
    check: &mut dyn FnMut() -> crate::Result<()>,
    map_ref: &(impl Fn(&[T]) -> A + Sync),
) -> crate::Result<(Vec<A>, WorkerPartials<A>)> {
    let gate = BandGate::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (1..lanes)
            .map(|worker_idx| {
                let gate_ref = &gate;
                scope.spawn(move || {
                    reduce_worker_bands(values, band, lanes, worker_idx, gate_ref, map_ref)
                })
            })
            .collect();
        let guard = GateGuard::new(&gate);
        let mut caller_partials = Vec::with_capacity(values.len().div_ceil(band));
        for (band_idx, band_slice) in values.chunks(band).enumerate() {
            check()?;
            gate.allow_through(band_idx + 1);
            let chunk_len = band_slice.len().div_ceil(lanes).max(1);
            let first = band_slice.chunks(chunk_len).next().unwrap_or(&[]);
            caller_partials.push(map_ref(first));
        }
        guard.finish();
        let workers = handles
            .into_iter()
            .map(|handle| handle.join().expect("array reduction worker panicked"))
            .collect();
        crate::Result::Ok((caller_partials, workers))
    })
}

fn merge_checked_partials<A>(
    caller_partials: Vec<A>,
    worker_partials: Vec<Vec<Option<A>>>,
    mut merge: impl FnMut(A),
) {
    let mut worker_iters: Vec<_> = worker_partials.into_iter().map(Vec::into_iter).collect();
    for part0 in caller_partials {
        merge(part0);
        for iter in &mut worker_iters {
            if let Some(Some(part)) = iter.next() {
                merge(part);
            }
        }
    }
}

/// Reduces `values` in checked super-bands, checking cancellation on the caller
/// thread before each band and merging deterministically with a single scoped
/// worker team across all bands.
pub(crate) fn reduce_chunks_checked<T: Sync, A: Send>(
    values: &[T],
    lanes: usize,
    band_elements: usize,
    check: &mut dyn FnMut() -> crate::Result<()>,
    map_slice: impl Fn(&[T]) -> A + Sync,
    mut merge: impl FnMut(A),
) -> crate::Result<()> {
    if values.is_empty() {
        return Ok(());
    }
    let band = band_elements.max(1);
    if lanes <= 1 || values.len() <= band {
        for slice in values.chunks(band) {
            check()?;
            reduce_band_parallel(slice, lanes, &map_slice, &mut merge);
        }
        return Ok(());
    }
    let (caller_partials, worker_partials) =
        reduce_checked_team(values, lanes, band, check, &map_slice)?;
    merge_checked_partials(caller_partials, worker_partials, merge);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p9_s35_checked_multi_band_parallel_matches_serial_and_cancels_cleanly() {
        let len = 4096_usize;
        let mut actual = vec![0_usize; len];
        let mut checks = 0_usize;
        for_each_chunk_mut_checked(
            &mut actual,
            4,
            16,
            512,
            &mut || {
                checks += 1;
                Ok(())
            },
            |start, dst| {
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = (start + i) * 3 + 7;
                }
            },
        )
        .unwrap();
        let expected: Vec<usize> = (0..len).map(|i| i * 3 + 7).collect();
        assert_eq!(actual, expected);
        assert!(checks >= 4);

        let mut cancelled_out = vec![0_usize; len];
        let mut cancel_checks = 0_usize;
        let err = for_each_chunk_mut_checked(
            &mut cancelled_out,
            4,
            16,
            512,
            &mut || {
                cancel_checks += 1;
                if cancel_checks == 2 {
                    return Err(crate::CalcFlowError::Cancelled {
                        run_id: "cancel-band".into(),
                    });
                }
                Ok(())
            },
            |start, dst| {
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = start + i + 1;
                }
            },
        )
        .unwrap_err();
        assert!(matches!(err, crate::CalcFlowError::Cancelled { .. }));
        assert_eq!(cancel_checks, 2);
    }

    #[test]
    fn p9_s35_reduce_chunks_checked_preserves_exact_band_and_lane_order() {
        let values: Vec<usize> = (1..=1003).collect();
        let mut parallel_order = Vec::new();
        reduce_chunks_checked(
            &values,
            4,
            250,
            &mut || Ok(()),
            |slice| (slice[0], *slice.last().unwrap(), slice.len()),
            |part| parallel_order.push(part),
        )
        .unwrap();

        let mut expected_order = Vec::new();
        for band_slice in values.chunks(250) {
            let chunk_len = band_slice.len().div_ceil(4).max(1);
            for sub in band_slice.chunks(chunk_len) {
                expected_order.push((sub[0], *sub.last().unwrap(), sub.len()));
            }
        }
        assert_eq!(parallel_order, expected_order);

        let mut checks = 0_usize;
        let err = reduce_chunks_checked(
            &values,
            4,
            250,
            &mut || {
                checks += 1;
                if checks == 2 {
                    return Err(crate::CalcFlowError::Cancelled {
                        run_id: "cancel-reduce".into(),
                    });
                }
                Ok(())
            },
            <[usize]>::len,
            |_| {},
        )
        .unwrap_err();
        assert!(matches!(err, crate::CalcFlowError::Cancelled { .. }));
        assert_eq!(checks, 2);
    }
}
