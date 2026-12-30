//! Branch-free contiguous mean kernels over verified finite periodic cycles.

use crate::accumulate::{NumericAccumulator, two_sum};

use super::{Result, Ring, RingPage, RingValue, internal};

const F64_EXP_MASK: u64 = 0x7ff0_0000_0000_0000;
const EXACT_SCALE: f64 = 1024.0;
const TWO_52: f64 = 4_503_599_627_370_496.0;

#[allow(
    clippy::cast_precision_loss,
    reason = "exact scaled limit conservatively scales by window + 2"
)]
#[inline]
fn exact_scaled_limit(window: usize) -> f64 {
    TWO_52 / (window.saturating_add(2) as f64)
}

#[inline]
fn is_exact_scaled(value: f64, scaled_limit: f64) -> bool {
    let abs_s = (value * EXACT_SCALE).abs();
    let rounded = (abs_s + TWO_52) - TWO_52;
    (abs_s <= scaled_limit) & (rounded.to_bits() == abs_s.to_bits())
}

#[inline]
fn all_exact_scaled(values: &[f64], scaled_limit: f64) -> bool {
    let (chunks, tail) = values.as_chunks::<8>();
    for chunk in chunks {
        let ok = is_exact_scaled(chunk[0], scaled_limit)
            & is_exact_scaled(chunk[1], scaled_limit)
            & is_exact_scaled(chunk[2], scaled_limit)
            & is_exact_scaled(chunk[3], scaled_limit)
            & is_exact_scaled(chunk[4], scaled_limit)
            & is_exact_scaled(chunk[5], scaled_limit)
            & is_exact_scaled(chunk[6], scaled_limit)
            & is_exact_scaled(chunk[7], scaled_limit);
        if !ok {
            return false;
        }
    }
    tail.iter()
        .all(|&value| is_exact_scaled(value, scaled_limit))
}

#[allow(
    clippy::cast_precision_loss,
    reason = "window count to Float64 exact sum bound"
)]
fn sums_exact_ready(sum_val: &[f64], sum_err: &[f64], window: usize, scaled_limit: f64) -> bool {
    let sum_scaled_limit = scaled_limit * window as f64;
    sum_err.iter().all(|&err| err == 0.0) && all_exact_scaled(sum_val, sum_scaled_limit)
}

fn history_exact_scaled(
    slice: DenseSlice<'_>,
    window: usize,
    stride: usize,
    scaled_limit: f64,
) -> bool {
    let start_tick = slice.first_tick.saturating_sub(window);
    (start_tick..slice.first_tick).all(|t| {
        let row = &slice.data[t * slice.width + slice.start..][..stride];
        all_exact_scaled(row, scaled_limit)
    })
}

#[inline]
fn all_finite_f64(values: &[f64]) -> bool {
    let (chunks, tail) = values.as_chunks::<8>();
    for chunk in chunks {
        let ok = ((chunk[0].to_bits() & F64_EXP_MASK) != F64_EXP_MASK)
            & ((chunk[1].to_bits() & F64_EXP_MASK) != F64_EXP_MASK)
            & ((chunk[2].to_bits() & F64_EXP_MASK) != F64_EXP_MASK)
            & ((chunk[3].to_bits() & F64_EXP_MASK) != F64_EXP_MASK)
            & ((chunk[4].to_bits() & F64_EXP_MASK) != F64_EXP_MASK)
            & ((chunk[5].to_bits() & F64_EXP_MASK) != F64_EXP_MASK)
            & ((chunk[6].to_bits() & F64_EXP_MASK) != F64_EXP_MASK)
            & ((chunk[7].to_bits() & F64_EXP_MASK) != F64_EXP_MASK);
        if !ok {
            return false;
        }
    }
    tail.iter()
        .all(|value| (value.to_bits() & F64_EXP_MASK) != F64_EXP_MASK)
}

/// Selects mean or sum readout for single-window contiguous periodic kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SingleFastKind {
    Mean,
    Sum,
}

impl SingleFastKind {
    #[inline]
    pub(super) const fn from_is_mean(is_mean: bool) -> Self {
        if is_mean { Self::Mean } else { Self::Sum }
    }

    #[inline]
    pub(super) fn readout(self, acc: &NumericAccumulator) -> f64 {
        match self {
            Self::Mean => acc.mean(),
            Self::Sum => acc.sum(),
        }
    }
}

/// Readout specification for a two-window rolling mean difference.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DualMeanSpec {
    pub(crate) left_group: usize,
    pub(crate) left_min: u64,
    pub(crate) right_group: usize,
    pub(crate) right_min: u64,
}

/// Abstracts over borrowed serial pages (`&mut RingPage`) and owned lane tuples.
pub(super) trait RingPageSlot {
    fn page_mut(&mut self) -> &mut RingPage;
}

impl RingPageSlot for (usize, u32, RingPage) {
    #[inline]
    fn page_mut(&mut self) -> &mut RingPage {
        &mut self.2
    }
}

impl RingPageSlot for &mut RingPage {
    #[inline]
    fn page_mut(&mut self) -> &mut RingPage {
        self
    }
}

/// Inline stack scratch for common entity counts, avoiding worker heap allocations.
#[allow(
    clippy::large_enum_variant,
    reason = "inline stack storage avoids worker heap allocations for common entity counts"
)]
enum FloatBuf {
    Inline([f64; 64], usize),
    Heap(Vec<f64>),
}

impl FloatBuf {
    fn new(len: usize) -> Self {
        if len <= 64 {
            Self::Inline([0.0; 64], len)
        } else {
            Self::Heap(vec![0.0; len])
        }
    }

    #[inline]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Inline(buf, len) => &buf[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f64] {
        match self {
            Self::Inline(buf, len) => &mut buf[..*len],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

/// Geometry of a contiguous entity slice within a periodic `width`-entity batch.
#[derive(Clone, Copy)]
pub(super) struct DenseSlice<'a> {
    pub(super) data: &'a [f64],
    pub(super) width: usize,
    pub(super) start: usize,
    pub(super) first_tick: usize,
    pub(super) end_tick: usize,
}

/// Writes the last `window` samples ending at `ticks_done` into `ring`,
/// preserving the exact physical `head` that sequential writes would leave.
pub(super) fn install_ring_window(
    ring: &mut Ring,
    values: &[f64],
    width: usize,
    entity: usize,
    ticks_done: usize,
) {
    let window = ring.capacity();
    debug_assert!(ticks_done >= window);
    let head = ring.position(ticks_done % window);
    ring.head = head;
    let start = entity + (ticks_done - window) * width;
    let (before, after) = ring.slots.split_at_mut(head);
    for (slot, &value) in after
        .iter_mut()
        .chain(before)
        .zip(values[start..].iter().step_by(width))
    {
        #[cfg(test)]
        super::SLOT_WRITES.set(super::SLOT_WRITES.get() + 1);
        *slot = RingValue::Float64(Some(value));
    }
}

fn load_sum_parts<P: RingPageSlot>(
    pages: &mut [P],
    group: usize,
    val: &mut [f64],
    err: &mut [f64],
) {
    for ((slot, v), e) in pages.iter_mut().zip(val.iter_mut()).zip(err.iter_mut()) {
        let acc = &slot.page_mut().numeric.as_ref().expect("numeric group")[group];
        let (sv, se) = acc.raw_sum_parts();
        *v = sv;
        *e = se;
    }
}

fn flush_sum_parts<P: RingPageSlot>(
    pages: &mut [P],
    group: usize,
    val: &[f64],
    err: &[f64],
    steps: u32,
) {
    if steps == 0 {
        return;
    }
    for ((slot, &v), &e) in pages.iter_mut().zip(val).zip(err) {
        let acc = &mut slot.page_mut().numeric.as_mut().expect("numeric group")[group];
        acc.apply_fast_mean_parts(v, e, steps);
    }
}

fn min_fast_steps<P: RingPageSlot>(pages: &mut [P], group: usize, window: usize) -> usize {
    pages
        .iter_mut()
        .map(|slot| {
            slot.page_mut().numeric.as_ref().expect("numeric group")[group]
                .mean_fast_steps_remaining(window)
        })
        .min()
        .unwrap_or(0)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "rolling mean reads Float64 by contract"
)]
#[inline]
fn step_single_mean_tick(
    sum_val: &mut [f64],
    sum_err: &mut [f64],
    enter: &[f64],
    leave: &[f64],
    out: &mut [f64],
    window: usize,
) -> bool {
    let denom = window as f64;
    let mut ok = true;
    for ((((s_slot, e_slot), &new), &old), dst) in sum_val
        .iter_mut()
        .zip(sum_err.iter_mut())
        .zip(enter)
        .zip(leave)
        .zip(out)
    {
        let (delta, delta_err) = two_sum(new, -old);
        let (sum, err) = two_sum(*s_slot, delta);
        let next_err = *e_slot + (delta_err + err);
        *s_slot = sum;
        *e_slot = next_err;
        *dst = (sum + next_err) / denom;
        ok &= sum.is_finite() & next_err.is_finite();
    }
    ok
}

#[inline]
fn step_single_sum_tick(
    sum_val: &mut [f64],
    sum_err: &mut [f64],
    enter: &[f64],
    leave: &[f64],
    out: &mut [f64],
) -> bool {
    let mut ok = true;
    for ((((s_slot, e_slot), &new), &old), dst) in sum_val
        .iter_mut()
        .zip(sum_err.iter_mut())
        .zip(enter)
        .zip(leave)
        .zip(out)
    {
        let (delta, delta_err) = two_sum(new, -old);
        let (sum, err) = two_sum(*s_slot, delta);
        let next_err = *e_slot + (delta_err + err);
        *s_slot = sum;
        *e_slot = next_err;
        *dst = sum + next_err;
        ok &= sum.is_finite() & next_err.is_finite();
    }
    ok
}

fn repair_single_overflow<P: RingPageSlot>(
    pages: &mut [P],
    slice: DenseSlice<'_>,
    tick: usize,
    window: usize,
    kind: SingleFastKind,
    scratch: &mut SingleBurstScratch,
) {
    let sum_val = scratch.sum_val.as_mut_slice();
    let sum_err = scratch.sum_err.as_mut_slice();
    let out = scratch.tick_out.as_mut_slice();
    for (offset, (((slot, sv), se), dst)) in pages
        .iter_mut()
        .zip(sum_val.iter_mut())
        .zip(sum_err.iter_mut())
        .zip(out.iter_mut())
        .enumerate()
    {
        if sv.is_finite() && se.is_finite() {
            continue;
        }
        let entity = slice.start + offset;
        let hist_start = (tick + 1 - window) * slice.width + entity;
        let hist_end = tick * slice.width + entity;
        let acc = &mut slot.page_mut().numeric.as_mut().expect("numeric group")[0];
        acc.rebuild_finite_sum(
            slice.data[hist_start..=hist_end]
                .iter()
                .step_by(slice.width)
                .copied(),
        );
        let (v, e) = acc.raw_sum_parts();
        *sv = v;
        *se = e;
        *dst = kind.readout(acc);
    }
}

fn advance_single_scalar_tick<P: RingPageSlot>(
    pages: &mut [P],
    slice: DenseSlice<'_>,
    tick: usize,
    window: usize,
    kind: SingleFastKind,
    out: &mut [f64],
) -> Result<()> {
    let enter_base = tick * slice.width + slice.start;
    let leave_base = (tick - window) * slice.width + slice.start;
    for (offset, (slot, dst)) in pages.iter_mut().zip(out.iter_mut()).enumerate() {
        let row = enter_base + offset;
        let evicted = leave_base + offset;
        let history = slice.data[evicted + slice.width..=row]
            .iter()
            .step_by(slice.width)
            .copied()
            .map(Some);
        let acc = &mut slot.page_mut().numeric.as_mut().expect("numeric group")[0];
        acc.advance_periodic(
            Some(slice.data[evicted]),
            Some(slice.data[row]),
            window,
            history,
        )
        .map_err(|error| internal(&format!("rolling numeric arithmetic failed: {error:?}")))?;
        *dst = kind.readout(acc);
    }
    Ok(())
}

struct SingleBurstScratch {
    sum_val: FloatBuf,
    sum_err: FloatBuf,
    tick_out: FloatBuf,
    exact_history_ok: bool,
    scaled_limit: f64,
}

impl SingleBurstScratch {
    fn new(stride: usize, slice: DenseSlice<'_>, window: usize) -> Self {
        let scaled_limit = exact_scaled_limit(window);
        let exact_history_ok = history_exact_scaled(slice, window, stride, scaled_limit);
        Self {
            sum_val: FloatBuf::new(stride),
            sum_err: FloatBuf::new(stride),
            tick_out: FloatBuf::new(stride),
            exact_history_ok,
            scaled_limit,
        }
    }
}

#[inline]
fn step_single_stat_tick<const IS_MEAN: bool>(
    scratch: &mut SingleBurstScratch,
    enter: &[f64],
    leave: &[f64],
    window: usize,
) -> bool {
    if IS_MEAN {
        step_single_mean_tick(
            scratch.sum_val.as_mut_slice(),
            scratch.sum_err.as_mut_slice(),
            enter,
            leave,
            scratch.tick_out.as_mut_slice(),
            window,
        )
    } else {
        step_single_sum_tick(
            scratch.sum_val.as_mut_slice(),
            scratch.sum_err.as_mut_slice(),
            enter,
            leave,
            scratch.tick_out.as_mut_slice(),
        )
    }
}

#[inline]
const fn kind_for<const IS_MEAN: bool>() -> SingleFastKind {
    if IS_MEAN {
        SingleFastKind::Mean
    } else {
        SingleFastKind::Sum
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "rolling mean reads Float64 by contract"
)]
#[inline]
fn step_single_mean_exact_tick(
    sum_val: &mut [f64],
    enter: &[f64],
    leave: &[f64],
    out: &mut [f64],
    window: usize,
) {
    let denom = window as f64;
    for (((s_slot, &new), &old), dst) in sum_val.iter_mut().zip(enter).zip(leave).zip(out) {
        let sum = *s_slot + (new - old);
        *s_slot = sum;
        *dst = sum / denom;
    }
}

#[inline]
fn step_single_sum_exact_tick(sum_val: &mut [f64], enter: &[f64], leave: &[f64], out: &mut [f64]) {
    for (((s_slot, &new), &old), dst) in sum_val.iter_mut().zip(enter).zip(leave).zip(out) {
        let sum = *s_slot + (new - old);
        *s_slot = sum;
        *dst = sum;
    }
}

#[inline]
fn step_single_stat_exact_tick<const IS_MEAN: bool>(
    scratch: &mut SingleBurstScratch,
    enter: &[f64],
    leave: &[f64],
    window: usize,
) {
    if IS_MEAN {
        step_single_mean_exact_tick(
            scratch.sum_val.as_mut_slice(),
            enter,
            leave,
            scratch.tick_out.as_mut_slice(),
            window,
        );
    } else {
        step_single_sum_exact_tick(
            scratch.sum_val.as_mut_slice(),
            enter,
            leave,
            scratch.tick_out.as_mut_slice(),
        );
    }
}

fn run_single_stat_exact_burst<const IS_MEAN: bool>(
    slice: DenseSlice<'_>,
    window: usize,
    tick: &mut usize,
    burst_end: usize,
    scratch: &mut SingleBurstScratch,
    out: &mut Vec<f64>,
) -> u32 {
    let stride = scratch.sum_val.as_slice().len();
    let scaled_limit = scratch.scaled_limit;
    let mut done = 0_u32;
    while *tick < burst_end {
        let enter = &slice.data[*tick * slice.width + slice.start..][..stride];
        if !all_exact_scaled(enter, scaled_limit) {
            scratch.exact_history_ok = false;
            break;
        }
        let leave = &slice.data[(*tick - window) * slice.width + slice.start..][..stride];
        step_single_stat_exact_tick::<IS_MEAN>(scratch, enter, leave, window);
        out.extend_from_slice(scratch.tick_out.as_slice());
        done += 1;
        *tick += 1;
    }
    done
}

fn run_single_stat_burst<P: RingPageSlot, const IS_MEAN: bool>(
    pages: &mut [P],
    slice: DenseSlice<'_>,
    window: usize,
    tick: &mut usize,
    burst_end: usize,
    scratch: &mut SingleBurstScratch,
    out: &mut Vec<f64>,
) -> bool {
    let kind = kind_for::<IS_MEAN>();
    let stride = pages.len();
    load_sum_parts(
        pages,
        0,
        scratch.sum_val.as_mut_slice(),
        scratch.sum_err.as_mut_slice(),
    );
    let mut done_in_burst = if scratch.exact_history_ok
        && sums_exact_ready(
            scratch.sum_val.as_slice(),
            scratch.sum_err.as_slice(),
            window,
            scratch.scaled_limit,
        ) {
        run_single_stat_exact_burst::<IS_MEAN>(slice, window, tick, burst_end, scratch, out)
    } else {
        scratch.exact_history_ok = false;
        0
    };
    while *tick < burst_end {
        let enter = &slice.data[*tick * slice.width + slice.start..][..stride];
        if !all_finite_f64(enter) {
            flush_sum_parts(
                pages,
                0,
                scratch.sum_val.as_slice(),
                scratch.sum_err.as_slice(),
                done_in_burst,
            );
            return false;
        }
        let leave = &slice.data[(*tick - window) * slice.width + slice.start..][..stride];
        let ok = step_single_stat_tick::<IS_MEAN>(scratch, enter, leave, window);
        done_in_burst += 1;
        if !ok {
            flush_sum_parts(
                pages,
                0,
                scratch.sum_val.as_slice(),
                scratch.sum_err.as_slice(),
                done_in_burst,
            );
            repair_single_overflow(pages, slice, *tick, window, kind, scratch);
            done_in_burst = 0;
        }
        out.extend_from_slice(scratch.tick_out.as_slice());
        *tick += 1;
    }
    flush_sum_parts(
        pages,
        0,
        scratch.sum_val.as_slice(),
        scratch.sum_err.as_slice(),
        done_in_burst,
    );
    true
}

fn step_zero_burst<P: RingPageSlot>(
    pages: &mut [P],
    slice: DenseSlice<'_>,
    tick: usize,
    window: usize,
    kind: SingleFastKind,
    scratch: &mut SingleBurstScratch,
    out: &mut Vec<f64>,
) -> Result<bool> {
    let stride = pages.len();
    let enter = &slice.data[tick * slice.width + slice.start..][..stride];
    if !all_finite_f64(enter) {
        return Ok(false);
    }
    let dst = scratch.tick_out.as_mut_slice();
    advance_single_scalar_tick(pages, slice, tick, window, kind, dst)?;
    out.extend_from_slice(dst);
    Ok(true)
}

fn run_single_stat_dense_impl<P: RingPageSlot, const IS_MEAN: bool>(
    pages: &mut [P],
    slice: DenseSlice<'_>,
    window: usize,
    out: &mut Vec<f64>,
    rows_done: &mut usize,
    check: &mut impl FnMut(usize, usize) -> Result<()>,
) -> Result<Option<usize>> {
    let kind = SingleFastKind::from_is_mean(IS_MEAN);
    let stride = pages.len();
    let ticks_per_check = (1024 / stride).max(1);
    let mut scratch = SingleBurstScratch::new(stride, slice, window);
    let mut tick = slice.first_tick;
    let mut since_check = 0_usize;

    while tick < slice.end_tick {
        if since_check >= 1024 {
            check(*rows_done, tick * slice.width + slice.start)?;
            since_check = 0;
        }
        let burst = min_fast_steps(pages, 0, window)
            .min(slice.end_tick - tick)
            .min(ticks_per_check);
        let start_tick = tick;
        let ok = advance_single_dense_step::<P, IS_MEAN>(
            pages,
            slice,
            (window, kind, burst),
            &mut tick,
            &mut scratch,
            out,
        )?;
        let delta = (tick - start_tick) * stride;
        *rows_done += delta;
        since_check += delta;
        if !ok {
            return Ok(Some(tick));
        }
    }
    Ok(None)
}

fn advance_single_dense_step<P: RingPageSlot, const IS_MEAN: bool>(
    pages: &mut [P],
    slice: DenseSlice<'_>,
    step: (usize, SingleFastKind, usize),
    tick: &mut usize,
    scratch: &mut SingleBurstScratch,
    out: &mut Vec<f64>,
) -> Result<bool> {
    let (window, kind, burst) = step;
    if burst == 0 {
        let ok = step_zero_burst(pages, slice, *tick, window, kind, scratch, out)?;
        if ok {
            *tick += 1;
        }
        return Ok(ok);
    }
    let burst_end = *tick + burst;
    Ok(run_single_stat_burst::<P, IS_MEAN>(
        pages, slice, window, tick, burst_end, scratch, out,
    ))
}

/// Runs single-window mean or sum over `slice.first_tick..slice.end_tick` without ring writes.
/// Appends one tick of `pages.len()` floats per step into `out` (pre-reserved capacity).
/// Returns `Ok(None)` if all ticks stayed finite, or `Ok(Some(tick))` at the first
/// tick containing a non-finite sample (leaving `pages` exact at `tick - 1`).
pub(super) fn run_single_stat_dense<P: RingPageSlot>(
    pages: &mut [P],
    slice: DenseSlice<'_>,
    window: usize,
    kind: SingleFastKind,
    out: &mut Vec<f64>,
    rows_done: &mut usize,
    check: &mut impl FnMut(usize, usize) -> Result<()>,
) -> Result<Option<usize>> {
    match kind {
        SingleFastKind::Mean => {
            run_single_stat_dense_impl::<P, true>(pages, slice, window, out, rows_done, check)
        }
        SingleFastKind::Sum => {
            run_single_stat_dense_impl::<P, false>(pages, slice, window, out, rows_done, check)
        }
    }
}

struct DualSumBufs {
    val0: FloatBuf,
    err0: FloatBuf,
    val1: FloatBuf,
    err1: FloatBuf,
}

impl DualSumBufs {
    fn new(stride: usize) -> Self {
        Self {
            val0: FloatBuf::new(stride),
            err0: FloatBuf::new(stride),
            val1: FloatBuf::new(stride),
            err1: FloatBuf::new(stride),
        }
    }

    fn load<P: RingPageSlot>(&mut self, pages: &mut [P], spec: DualMeanSpec) {
        load_sum_parts(
            pages,
            spec.left_group,
            self.val0.as_mut_slice(),
            self.err0.as_mut_slice(),
        );
        load_sum_parts(
            pages,
            spec.right_group,
            self.val1.as_mut_slice(),
            self.err1.as_mut_slice(),
        );
    }

    fn flush<P: RingPageSlot>(&self, pages: &mut [P], spec: DualMeanSpec, steps: u32) {
        flush_sum_parts(
            pages,
            spec.left_group,
            self.val0.as_slice(),
            self.err0.as_slice(),
            steps,
        );
        flush_sum_parts(
            pages,
            spec.right_group,
            self.val1.as_slice(),
            self.err1.as_slice(),
            steps,
        );
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "rolling mean reads Float64 by contract"
)]
#[inline]
fn step_dual_mean_diff_tick(
    bufs: &mut DualSumBufs,
    enter: &[f64],
    leave_left: &[f64],
    leave_right: &[f64],
    out: &mut [f64],
    windows: [usize; 2],
) -> bool {
    let denom_left = windows[0] as f64;
    let denom_right = windows[1] as f64;
    let mut ok = true;
    for ((((((s0, e0), (s1, e1)), &new), &old0), &old1), dst) in bufs
        .val0
        .as_mut_slice()
        .iter_mut()
        .zip(bufs.err0.as_mut_slice().iter_mut())
        .zip(
            bufs.val1
                .as_mut_slice()
                .iter_mut()
                .zip(bufs.err1.as_mut_slice().iter_mut()),
        )
        .zip(enter)
        .zip(leave_left)
        .zip(leave_right)
        .zip(out)
    {
        let (d0, de0) = two_sum(new, -old0);
        let (sum0, err0) = two_sum(*s0, d0);
        let next_err0 = *e0 + (de0 + err0);
        *s0 = sum0;
        *e0 = next_err0;

        let (d1, de1) = two_sum(new, -old1);
        let (sum1, err1) = two_sum(*s1, d1);
        let next_err1 = *e1 + (de1 + err1);
        *s1 = sum1;
        *e1 = next_err1;

        *dst = (sum0 + next_err0) / denom_left - (sum1 + next_err1) / denom_right;
        ok &= sum0.is_finite() & next_err0.is_finite() & sum1.is_finite() & next_err1.is_finite();
    }
    ok
}

fn rebuild_group_sum(
    acc: &mut NumericAccumulator,
    slice: DenseSlice<'_>,
    tick: usize,
    entity: usize,
    window: usize,
    val: &mut f64,
    err: &mut f64,
) {
    let hist_start = (tick + 1 - window) * slice.width + entity;
    let hist_end = tick * slice.width + entity;
    acc.rebuild_finite_sum(
        slice.data[hist_start..=hist_end]
            .iter()
            .step_by(slice.width)
            .copied(),
    );
    let (v, e) = acc.raw_sum_parts();
    *val = v;
    *err = e;
}

#[inline]
fn pair_finite(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite()
}

fn repair_dual_overflow<P: RingPageSlot>(
    pages: &mut [P],
    slice: DenseSlice<'_>,
    tick: usize,
    spec: DualMeanSpec,
    windows: [usize; 2],
    bufs: &mut DualSumBufs,
    out: &mut [f64],
) {
    let val0 = bufs.val0.as_mut_slice();
    let err0 = bufs.err0.as_mut_slice();
    let val1 = bufs.val1.as_mut_slice();
    let err1 = bufs.err1.as_mut_slice();
    for (offset, (slot, dst)) in pages.iter_mut().zip(out.iter_mut()).enumerate() {
        let bad0 = !pair_finite(val0[offset], err0[offset]);
        let bad1 = !pair_finite(val1[offset], err1[offset]);
        if !(bad0 || bad1) {
            continue;
        }
        let entity = slice.start + offset;
        let numeric = slot.page_mut().numeric.as_mut().expect("numeric group");
        if bad0 {
            rebuild_group_sum(
                &mut numeric[spec.left_group],
                slice,
                tick,
                entity,
                windows[0],
                &mut val0[offset],
                &mut err0[offset],
            );
        }
        if bad1 {
            rebuild_group_sum(
                &mut numeric[spec.right_group],
                slice,
                tick,
                entity,
                windows[1],
                &mut val1[offset],
                &mut err1[offset],
            );
        }
        *dst = numeric[spec.left_group].mean() - numeric[spec.right_group].mean();
    }
}

pub(super) fn advance_pair_scalar_row(
    numeric: &mut [NumericAccumulator],
    data: &[f64],
    width: usize,
    row: usize,
    windows: [usize; 2],
) -> Result<()> {
    let entering = Some(data[row]);
    for (acc, window) in numeric.iter_mut().zip(windows) {
        let evicted = row - window * width;
        let history = data[evicted + width..=row]
            .iter()
            .step_by(width)
            .copied()
            .map(Some);
        acc.advance_periodic(Some(data[evicted]), entering, window, history)
            .map_err(|error| internal(&format!("rolling numeric arithmetic failed: {error:?}")))?;
    }
    Ok(())
}

fn advance_dual_scalar_tick<P: RingPageSlot>(
    pages: &mut [P],
    slice: DenseSlice<'_>,
    tick: usize,
    spec: DualMeanSpec,
    group_windows: [usize; 2],
    out: &mut [f64],
) -> Result<()> {
    let enter_base = tick * slice.width + slice.start;
    for (offset, (slot, dst)) in pages.iter_mut().zip(out.iter_mut()).enumerate() {
        let row = enter_base + offset;
        let numeric = slot.page_mut().numeric.as_mut().expect("numeric group");
        advance_pair_scalar_row(numeric, slice.data, slice.width, row, group_windows)?;
        *dst = numeric[spec.left_group].mean() - numeric[spec.right_group].mean();
    }
    Ok(())
}

struct DualBurstState {
    bufs: DualSumBufs,
    tick_out: FloatBuf,
    spec: DualMeanSpec,
    lr_windows: [usize; 2],
    exact_history_ok: bool,
    scaled_limit: f64,
}

#[allow(
    clippy::cast_precision_loss,
    reason = "rolling mean reads Float64 by contract"
)]
#[inline]
fn step_dual_mean_diff_exact_tick(
    bufs: &mut DualSumBufs,
    enter: &[f64],
    leave_left: &[f64],
    leave_right: &[f64],
    out: &mut [f64],
    windows: [usize; 2],
) {
    let denom_left = windows[0] as f64;
    let denom_right = windows[1] as f64;
    for (((((s0, s1), &new), &old0), &old1), dst) in bufs
        .val0
        .as_mut_slice()
        .iter_mut()
        .zip(bufs.val1.as_mut_slice().iter_mut())
        .zip(enter)
        .zip(leave_left)
        .zip(leave_right)
        .zip(out)
    {
        let sum0 = *s0 + (new - old0);
        let sum1 = *s1 + (new - old1);
        *s0 = sum0;
        *s1 = sum1;
        *dst = sum0 / denom_left - sum1 / denom_right;
    }
}

fn dual_sums_exact_ready(state: &DualBurstState, limit: f64) -> bool {
    sums_exact_ready(
        state.bufs.val0.as_slice(),
        state.bufs.err0.as_slice(),
        state.lr_windows[0],
        limit,
    ) && sums_exact_ready(
        state.bufs.val1.as_slice(),
        state.bufs.err1.as_slice(),
        state.lr_windows[1],
        limit,
    )
}

fn run_dual_mean_diff_exact_burst(
    slice: DenseSlice<'_>,
    tick: &mut usize,
    burst_end: usize,
    state: &mut DualBurstState,
    out: &mut Vec<f64>,
) -> u32 {
    let stride = state.bufs.val0.as_slice().len();
    let scaled_limit = state.scaled_limit;
    let mut done = 0_u32;
    while *tick < burst_end {
        let enter = &slice.data[*tick * slice.width + slice.start..][..stride];
        if !all_exact_scaled(enter, scaled_limit) {
            state.exact_history_ok = false;
            break;
        }
        let leave_left =
            &slice.data[(*tick - state.lr_windows[0]) * slice.width + slice.start..][..stride];
        let leave_right =
            &slice.data[(*tick - state.lr_windows[1]) * slice.width + slice.start..][..stride];
        let dst = state.tick_out.as_mut_slice();
        step_dual_mean_diff_exact_tick(
            &mut state.bufs,
            enter,
            leave_left,
            leave_right,
            dst,
            state.lr_windows,
        );
        out.extend_from_slice(dst);
        done += 1;
        *tick += 1;
    }
    done
}

fn run_dual_mean_diff_burst<P: RingPageSlot>(
    pages: &mut [P],
    slice: DenseSlice<'_>,
    tick: &mut usize,
    burst_end: usize,
    state: &mut DualBurstState,
    out: &mut Vec<f64>,
) -> bool {
    let stride = pages.len();
    state.bufs.load(pages, state.spec);
    let mut done_in_burst =
        if state.exact_history_ok && dual_sums_exact_ready(state, state.scaled_limit) {
            run_dual_mean_diff_exact_burst(slice, tick, burst_end, state, out)
        } else {
            state.exact_history_ok = false;
            0
        };
    while *tick < burst_end {
        let enter = &slice.data[*tick * slice.width + slice.start..][..stride];
        if !all_finite_f64(enter) {
            state.bufs.flush(pages, state.spec, done_in_burst);
            return false;
        }
        let leave_left =
            &slice.data[(*tick - state.lr_windows[0]) * slice.width + slice.start..][..stride];
        let leave_right =
            &slice.data[(*tick - state.lr_windows[1]) * slice.width + slice.start..][..stride];
        let dst = state.tick_out.as_mut_slice();
        let ok = step_dual_mean_diff_tick(
            &mut state.bufs,
            enter,
            leave_left,
            leave_right,
            dst,
            state.lr_windows,
        );
        done_in_burst += 1;
        if !ok {
            state.bufs.flush(pages, state.spec, done_in_burst);
            repair_dual_overflow(
                pages,
                slice,
                *tick,
                state.spec,
                state.lr_windows,
                &mut state.bufs,
                dst,
            );
            done_in_burst = 0;
        }
        out.extend_from_slice(dst);
        *tick += 1;
    }
    state.bufs.flush(pages, state.spec, done_in_burst);
    true
}

/// Runs two-window rolling mean difference over `slice.first_tick..slice.end_tick`
/// without ring writes, appending each tick into `out`.
/// Returns `Ok(Some(tick))` if a non-finite sample is seen.
pub(super) fn run_dual_mean_diff_dense<P: RingPageSlot>(
    pages: &mut [P],
    slice: DenseSlice<'_>,
    spec: DualMeanSpec,
    group_windows: [usize; 2],
    out: &mut Vec<f64>,
    rows_done: &mut usize,
    check: &mut impl FnMut(usize, usize) -> Result<()>,
) -> Result<Option<usize>> {
    let stride = pages.len();
    let ticks_per_check = (1024 / stride).max(1);
    let lr_windows = [
        group_windows[spec.left_group],
        group_windows[spec.right_group],
    ];
    let max_w = lr_windows[0].max(lr_windows[1]);
    let scaled_limit = exact_scaled_limit(max_w);
    let exact_history_ok = history_exact_scaled(slice, max_w, stride, scaled_limit);
    let mut state = DualBurstState {
        bufs: DualSumBufs::new(stride),
        tick_out: FloatBuf::new(stride),
        spec,
        lr_windows,
        exact_history_ok,
        scaled_limit,
    };
    let mut tick = slice.first_tick;
    let mut since_check = 0_usize;

    while tick < slice.end_tick {
        if since_check >= 1024 {
            check(*rows_done, tick * slice.width + slice.start)?;
            since_check = 0;
        }
        let burst = min_fast_steps(pages, spec.left_group, lr_windows[0])
            .min(min_fast_steps(pages, spec.right_group, lr_windows[1]))
            .min(slice.end_tick - tick)
            .min(ticks_per_check);
        if burst == 0 {
            let enter = &slice.data[tick * slice.width + slice.start..][..stride];
            if !all_finite_f64(enter) {
                return Ok(Some(tick));
            }
            let dst = state.tick_out.as_mut_slice();
            advance_dual_scalar_tick(pages, slice, tick, spec, group_windows, dst)?;
            out.extend_from_slice(dst);
            tick += 1;
            *rows_done += stride;
            since_check += stride;
            continue;
        }
        let start_tick = tick;
        let finished =
            run_dual_mean_diff_burst(pages, slice, &mut tick, start_tick + burst, &mut state, out);
        let delta = (tick - start_tick) * stride;
        *rows_done += delta;
        since_check += delta;
        if !finished {
            return Ok(Some(tick));
        }
    }
    Ok(None)
}
