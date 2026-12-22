//! Parallel exact-mean + scaled-moment dispersion (`var`/`std`) reductions
//! for dense non-null `Float64` and `Float32` arrays.

use super::{
    Reduction,
    axis::Lanes,
    exact_fast::{FastExactAcc, add_row_f32, add_row_f64},
};
use crate::{
    Result,
    accumulate::DispersionFamily,
    array::{FloatValues, NativeArray, control, invalid, parallel},
};

const MIN_PARALLEL_LEN: usize = 65_536;
const AXIS0_STRIP: usize = 16;
const CARRY_BLOCK: usize = 1024;
const CANONICAL_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

#[derive(Clone, Copy)]
struct DispSpec {
    ddof: usize,
    is_stddev: bool,
}

impl DispSpec {
    fn from_op(op: Reduction) -> Self {
        Self {
            ddof: usize::from(op.ddof().expect("dispersion reduction has ddof")),
            is_stddev: matches!(op, Reduction::Stddev { .. }),
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "dispersion returns Float64 matching dispersion::collect"
    )]
    fn finalize(self, scale: f64, centered: &DispersionFamily, count: usize) -> Result<f64> {
        let valid_count = u64::try_from(count)
            .map_err(|_| invalid("input.elements", "valid element count overflowed u64"))?;
        let divisor = (count - self.ddof) as f64;
        let moment = centered.moment(valid_count) / divisor;
        Ok(if self.is_stddev {
            scale * moment.sqrt()
        } else {
            (scale * moment) * scale
        })
    }
}

#[inline]
fn slice_minmax_f64(values: &[f64]) -> (f64, f64) {
    let mut lo = [f64::INFINITY; 4];
    let mut hi = [f64::NEG_INFINITY; 4];
    let mut chunks = values.chunks_exact(4);
    for q in &mut chunks {
        for i in 0..4 {
            lo[i] = lo[i].min(q[i]);
            hi[i] = hi[i].max(q[i]);
        }
    }
    let mut min_v = lo[0].min(lo[1]).min(lo[2].min(lo[3]));
    let mut max_v = hi[0].max(hi[1]).max(hi[2].max(hi[3]));
    for &v in chunks.remainder() {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    (min_v, max_v)
}

#[inline]
fn slice_minmax_f32(values: &[f32]) -> (f64, f64) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &raw in values {
        let v = f64::from(raw);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    (min_v, max_v)
}

fn summarize_all_f64(values: &[f64], lanes: usize) -> (f64, f64, f64) {
    if lanes <= 1 {
        let mut acc = FastExactAcc::new();
        acc.push_slice_f64(values);
        let (lo, hi) = slice_minmax_f64(values);
        let mean = acc.flush_exact_sum().mean().expect("non-empty lane");
        return (mean, lo, hi);
    }
    let chunk_len = values.len().div_ceil(lanes);
    let (mut acc, lo, hi) = std::thread::scope(|scope| {
        let mut slices = values.chunks(chunk_len);
        let first = slices.next().unwrap_or(&[]);
        let handles: Vec<_> = slices
            .map(|slice| {
                scope.spawn(move || {
                    let mut a = FastExactAcc::new();
                    a.push_slice_f64(slice);
                    (a, slice_minmax_f64(slice))
                })
            })
            .collect();
        let mut total = FastExactAcc::new();
        total.push_slice_f64(first);
        let (mut min_v, mut max_v) = slice_minmax_f64(first);
        for handle in handles {
            let (part, (plo, phi)) = handle.join().expect("dispersion summary worker panicked");
            total.merge(&part);
            min_v = min_v.min(plo);
            max_v = max_v.max(phi);
        }
        (total, min_v, max_v)
    });
    let mean = acc.flush_exact_sum().mean().expect("non-empty lane");
    (mean, lo, hi)
}

fn summarize_all_f32(values: &[f32], lanes: usize) -> (f64, f64, f64) {
    if lanes <= 1 {
        let mut acc = FastExactAcc::new();
        acc.push_slice_f32(values);
        let (lo, hi) = slice_minmax_f32(values);
        let mean = acc.flush_exact_sum().mean().expect("non-empty lane");
        return (mean, lo, hi);
    }
    let chunk_len = values.len().div_ceil(lanes);
    let (mut acc, lo, hi) = std::thread::scope(|scope| {
        let mut slices = values.chunks(chunk_len);
        let first = slices.next().unwrap_or(&[]);
        let handles: Vec<_> = slices
            .map(|slice| {
                scope.spawn(move || {
                    let mut a = FastExactAcc::new();
                    a.push_slice_f32(slice);
                    (a, slice_minmax_f32(slice))
                })
            })
            .collect();
        let mut total = FastExactAcc::new();
        total.push_slice_f32(first);
        let (mut min_v, mut max_v) = slice_minmax_f32(first);
        for handle in handles {
            let (part, (plo, phi)) = handle.join().expect("dispersion summary worker panicked");
            total.merge(&part);
            min_v = min_v.min(plo);
            max_v = max_v.max(phi);
        }
        (total, min_v, max_v)
    });
    let mean = acc.flush_exact_sum().mean().expect("non-empty lane");
    (mean, lo, hi)
}

fn fold_centered_f64(
    values: &[f64],
    mean: f64,
    scale: f64,
    offsets_finite: bool,
) -> DispersionFamily {
    let mut centered = DispersionFamily::centered();
    if offsets_finite {
        for &v in values {
            centered.add((v - mean) / scale);
        }
    } else {
        for &v in values {
            let offset = v - mean;
            centered.add(if offset.is_finite() {
                offset / scale
            } else {
                v / scale - mean / scale
            });
        }
    }
    centered
}

fn fold_centered_f32(
    values: &[f32],
    mean: f64,
    scale: f64,
    offsets_finite: bool,
) -> DispersionFamily {
    let mut centered = DispersionFamily::centered();
    if offsets_finite {
        for &raw in values {
            centered.add((f64::from(raw) - mean) / scale);
        }
    } else {
        for &raw in values {
            let v = f64::from(raw);
            let offset = v - mean;
            centered.add(if offset.is_finite() {
                offset / scale
            } else {
                v / scale - mean / scale
            });
        }
    }
    centered
}

fn finish_lane_summary(mean: f64, lo: f64, hi: f64) -> Option<(f64, bool)> {
    if !mean.is_finite() {
        return None;
    }
    let radius = (mean - lo).max(hi - mean);
    if radius == 0.0 {
        return Some((0.0, true));
    }
    let scale = if radius.is_finite() {
        radius
    } else {
        lo.abs().max(hi.abs())
    };
    let finite_offsets = (lo - mean).is_finite() && (hi - mean).is_finite();
    Some((scale, finite_offsets))
}

fn dispersion_slice_f64(
    values: &[f64],
    mean: f64,
    lo: f64,
    hi: f64,
    spec: DispSpec,
) -> Result<f64> {
    let Some((scale, finite_offsets)) = finish_lane_summary(mean, lo, hi) else {
        return Ok(f64::from_bits(CANONICAL_NAN_BITS));
    };
    if scale == 0.0 {
        return Ok(0.0);
    }
    let centered = fold_centered_f64(values, mean, scale, finite_offsets);
    spec.finalize(scale, &centered, values.len())
}

fn dispersion_slice_f32(
    values: &[f32],
    mean: f64,
    lo: f64,
    hi: f64,
    spec: DispSpec,
) -> Result<f64> {
    let Some((scale, finite_offsets)) = finish_lane_summary(mean, lo, hi) else {
        return Ok(f64::from_bits(CANONICAL_NAN_BITS));
    };
    if scale == 0.0 {
        return Ok(0.0);
    }
    let centered = fold_centered_f32(values, mean, scale, finite_offsets);
    spec.finalize(scale, &centered, values.len())
}

fn reduce_all_unchecked(packed: FloatValues<'_>, spec: DispSpec, lanes: usize) -> Result<f64> {
    match packed {
        FloatValues::Float64(values) => {
            let (mean, lo, hi) = summarize_all_f64(values, lanes);
            dispersion_slice_f64(values, mean, lo, hi, spec)
        }
        FloatValues::Float32(values) => {
            let (mean, lo, hi) = summarize_all_f32(values, lanes);
            dispersion_slice_f32(values, mean, lo, hi, spec)
        }
    }
}

fn reduce_axis1_band(
    packed: FloatValues<'_>,
    row_len: usize,
    row_start: usize,
    dst: &mut [f64],
    spec: DispSpec,
) -> Result<()> {
    let mut acc = FastExactAcc::new();
    for (offset, slot) in dst.iter_mut().enumerate() {
        acc.reset();
        let base = (row_start + offset) * row_len;
        *slot = match packed {
            FloatValues::Float64(values) => {
                let slice = &values[base..base + row_len];
                acc.push_slice_f64(slice);
                let (lo, hi) = slice_minmax_f64(slice);
                let mean = acc.flush_exact_sum().mean().expect("non-empty row");
                dispersion_slice_f64(slice, mean, lo, hi, spec)?
            }
            FloatValues::Float32(values) => {
                let slice = &values[base..base + row_len];
                acc.push_slice_f32(slice);
                let (lo, hi) = slice_minmax_f32(slice);
                let mean = acc.flush_exact_sum().mean().expect("non-empty row");
                dispersion_slice_f32(slice, mean, lo, hi, spec)?
            }
        };
    }
    Ok(())
}

fn strip_summary_f64(
    values: &[f64],
    rows: usize,
    cols: usize,
    c0: usize,
    cw: usize,
) -> ([f64; AXIS0_STRIP], [f64; AXIS0_STRIP], [f64; AXIS0_STRIP]) {
    let mut accs = [FastExactAcc::new(); AXIS0_STRIP];
    let mut lo = [f64::INFINITY; AXIS0_STRIP];
    let mut hi = [f64::NEG_INFINITY; AXIS0_STRIP];
    for row_block in (0..rows).step_by(CARRY_BLOCK) {
        let row_end = (row_block + CARRY_BLOCK).min(rows);
        for row in row_block..row_end {
            let slice = &values[row * cols + c0..row * cols + c0 + cw];
            add_row_f64(&mut accs[..cw], slice);
            for j in 0..cw {
                lo[j] = lo[j].min(slice[j]);
                hi[j] = hi[j].max(slice[j]);
            }
        }
        for acc in &mut accs[..cw] {
            acc.add_count(row_end - row_block);
            acc.carry_propagate();
        }
    }
    let mut means = [0.0_f64; AXIS0_STRIP];
    for j in 0..cw {
        means[j] = accs[j].flush_exact_sum().mean().expect("non-empty col");
    }
    (means, lo, hi)
}

fn strip_summary_f32(
    values: &[f32],
    rows: usize,
    cols: usize,
    c0: usize,
    cw: usize,
) -> ([f64; AXIS0_STRIP], [f64; AXIS0_STRIP], [f64; AXIS0_STRIP]) {
    let mut accs = [FastExactAcc::new(); AXIS0_STRIP];
    let mut lo = [f64::INFINITY; AXIS0_STRIP];
    let mut hi = [f64::NEG_INFINITY; AXIS0_STRIP];
    for row_block in (0..rows).step_by(CARRY_BLOCK) {
        let row_end = (row_block + CARRY_BLOCK).min(rows);
        for row in row_block..row_end {
            let slice = &values[row * cols + c0..row * cols + c0 + cw];
            add_row_f32(&mut accs[..cw], slice);
            for j in 0..cw {
                let v = f64::from(slice[j]);
                lo[j] = lo[j].min(v);
                hi[j] = hi[j].max(v);
            }
        }
        for acc in &mut accs[..cw] {
            acc.add_count(row_end - row_block);
            acc.carry_propagate();
        }
    }
    let mut means = [0.0_f64; AXIS0_STRIP];
    for j in 0..cw {
        means[j] = accs[j].flush_exact_sum().mean().expect("non-empty col");
    }
    (means, lo, hi)
}

#[derive(Clone, Copy)]
struct StripScales {
    scales: [f64; AXIS0_STRIP],
    active: [bool; AXIS0_STRIP],
    all_finite_offsets: bool,
}

fn prepare_strip_scales(
    means: &[f64; AXIS0_STRIP],
    lo: &[f64; AXIS0_STRIP],
    hi: &[f64; AXIS0_STRIP],
    cw: usize,
    dst: &mut [f64],
) -> StripScales {
    let mut scales = [1.0_f64; AXIS0_STRIP];
    let mut active = [false; AXIS0_STRIP];
    let mut all_finite_offsets = true;
    for j in 0..cw {
        match finish_lane_summary(means[j], lo[j], hi[j]) {
            None => dst[j] = f64::from_bits(CANONICAL_NAN_BITS),
            Some((0.0, _)) => dst[j] = 0.0,
            Some((scale, finite_off)) => {
                scales[j] = scale;
                active[j] = true;
                all_finite_offsets &= finite_off;
            }
        }
    }
    StripScales {
        scales,
        active,
        all_finite_offsets,
    }
}

fn fold_axis0_strip_f64(
    values: &[f64],
    rows: usize,
    cols: usize,
    c0: usize,
    means: &[f64; AXIS0_STRIP],
    scales: StripScales,
    centered: &mut [DispersionFamily],
) {
    let cw = centered.len();
    for row in 0..rows {
        let slice = &values[row * cols + c0..row * cols + c0 + cw];
        for j in 0..cw {
            if !scales.active[j] {
                continue;
            }
            let v = slice[j];
            let m = means[j];
            let s = scales.scales[j];
            let offset = v - m;
            let norm = if scales.all_finite_offsets || offset.is_finite() {
                offset / s
            } else {
                v / s - m / s
            };
            centered[j].add(norm);
        }
    }
}

fn fold_axis0_strip_f32(
    values: &[f32],
    rows: usize,
    cols: usize,
    c0: usize,
    means: &[f64; AXIS0_STRIP],
    scales: StripScales,
    centered: &mut [DispersionFamily],
) {
    let cw = centered.len();
    for row in 0..rows {
        let slice = &values[row * cols + c0..row * cols + c0 + cw];
        for j in 0..cw {
            if !scales.active[j] {
                continue;
            }
            let v = f64::from(slice[j]);
            let m = means[j];
            let s = scales.scales[j];
            let offset = v - m;
            let norm = if scales.all_finite_offsets || offset.is_finite() {
                offset / s
            } else {
                v / s - m / s
            };
            centered[j].add(norm);
        }
    }
}

fn finalize_axis0_strip(
    scales: StripScales,
    centered: &[DispersionFamily],
    rows: usize,
    dst: &mut [f64],
    spec: DispSpec,
) -> Result<()> {
    for (j, slot) in dst.iter_mut().enumerate() {
        if scales.active[j] {
            *slot = spec.finalize(scales.scales[j], &centered[j], rows)?;
        }
    }
    Ok(())
}

fn reduce_axis0_strip(
    packed: FloatValues<'_>,
    rows: usize,
    cols: usize,
    c0: usize,
    dst: &mut [f64],
    spec: DispSpec,
) -> Result<()> {
    let cw = dst.len();
    let (means, lo, hi) = match packed {
        FloatValues::Float64(v) => strip_summary_f64(v, rows, cols, c0, cw),
        FloatValues::Float32(v) => strip_summary_f32(v, rows, cols, c0, cw),
    };
    let scales = prepare_strip_scales(&means, &lo, &hi, cw, dst);
    if !scales.active[..cw].iter().any(|&a| a) {
        return Ok(());
    }
    let mut centered = [DispersionFamily::centered(); AXIS0_STRIP];
    match packed {
        FloatValues::Float64(v) => {
            fold_axis0_strip_f64(v, rows, cols, c0, &means, scales, &mut centered[..cw]);
        }
        FloatValues::Float32(v) => {
            fold_axis0_strip_f32(v, rows, cols, c0, &means, scales, &mut centered[..cw]);
        }
    }
    finalize_axis0_strip(scales, &centered[..cw], rows, dst, spec)
}

fn reduce_axis0_band(
    packed: FloatValues<'_>,
    rows: usize,
    cols: usize,
    col_start: usize,
    dst: &mut [f64],
    spec: DispSpec,
) -> Result<()> {
    for c_off in (0..dst.len()).step_by(AXIS0_STRIP) {
        let cw = AXIS0_STRIP.min(dst.len() - c_off);
        reduce_axis0_strip(
            packed,
            rows,
            cols,
            col_start + c_off,
            &mut dst[c_off..c_off + cw],
            spec,
        )?;
    }
    Ok(())
}

fn run_checked_axis1(
    packed: FloatValues<'_>,
    plan: Lanes,
    spec: DispSpec,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    let mut out = vec![0.0_f64; plan.count];
    let mut work = 0_usize;
    for (row, slot) in out.iter_mut().enumerate() {
        if work == 0 || work + plan.len >= control::CHECK_INTERVAL {
            check()?;
            work = 0;
        }
        work += plan.len;
        reduce_axis1_band(packed, plan.len, row, std::slice::from_mut(slot), spec)?;
    }
    Ok(out)
}

fn run_checked_axis0(
    packed: FloatValues<'_>,
    plan: Lanes,
    spec: DispSpec,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    let mut out = vec![0.0_f64; plan.count];
    let mut work = 0_usize;
    for c0 in (0..plan.count).step_by(AXIS0_STRIP) {
        let cw = AXIS0_STRIP.min(plan.count - c0);
        if work == 0 || work + cw * plan.len >= control::CHECK_INTERVAL {
            check()?;
            work = 0;
        }
        work += cw * plan.len;
        reduce_axis0_strip(
            packed,
            plan.len,
            plan.stride,
            c0,
            &mut out[c0..c0 + cw],
            spec,
        )?;
    }
    Ok(out)
}

fn run_checked(
    packed: FloatValues<'_>,
    plan: Lanes,
    spec: DispSpec,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    check()?;
    if plan.count == 1 && plan.stride == 1 {
        return Ok(vec![reduce_all_unchecked(packed, spec, 1)?]);
    }
    if plan.stride == 1 {
        return run_checked_axis1(packed, plan, spec, check);
    }
    run_checked_axis0(packed, plan, spec, check)
}

fn record_first_err(
    slot: &std::sync::Mutex<Option<crate::CalcFlowError>>,
    e: crate::CalcFlowError,
) {
    let mut guard = slot.lock().expect("err mutex poisoned");
    if guard.is_none() {
        *guard = Some(e);
    }
}

fn run_unchecked(packed: FloatValues<'_>, plan: Lanes, spec: DispSpec) -> Result<Vec<f64>> {
    let total = plan.count.saturating_mul(plan.len);
    let lanes = parallel::array_lanes(total, MIN_PARALLEL_LEN);
    if plan.count == 1 && plan.stride == 1 {
        return Ok(vec![reduce_all_unchecked(packed, spec, lanes)?]);
    }
    let mut out = vec![0.0_f64; plan.count];
    let err_slot = std::sync::Mutex::new(None);
    if plan.stride == 1 {
        parallel::for_each_chunk_mut(&mut out, lanes, 1, |row_start, dst| {
            if let Err(e) = reduce_axis1_band(packed, plan.len, row_start, dst, spec) {
                record_first_err(&err_slot, e);
            }
        });
    } else {
        parallel::for_each_chunk_mut(&mut out, lanes, AXIS0_STRIP, |col_start, dst| {
            if let Err(e) = reduce_axis0_band(packed, plan.len, plan.stride, col_start, dst, spec) {
                record_first_err(&err_slot, e);
            }
        });
    }
    if let Some(error) = err_slot.into_inner().expect("err mutex poisoned") {
        return Err(error);
    }
    Ok(out)
}

pub(super) fn reduce_dense_dispersion(
    packed: FloatValues<'_>,
    plan: Lanes,
    operation: Reduction,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    #[cfg(test)]
    super::axis::FAST_DISPERSION_HITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let spec = DispSpec::from_op(operation);
    let shape = plan.shape[..plan.rank].to_vec();
    if let Some(cb) = check {
        let vals = run_checked(packed, plan, spec, cb)?;
        control::finish(NativeArray::from_f64(vals, shape, None), cb)
    } else {
        let vals = run_unchecked(packed, plan, spec)?;
        NativeArray::from_f64(vals, shape, None)
    }
}
