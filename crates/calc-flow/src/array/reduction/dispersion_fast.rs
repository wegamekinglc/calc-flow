//! Parallel exact-mean + scaled-moment dispersion (`var`/`std`) reductions
//! for dense non-null `Float64` and `Float32` arrays.

use super::{
    Reduction,
    axis::Lanes,
    exact_fast::{FastExactAcc, add_row_f32, add_row_f64},
};
use crate::{
    Result,
    accumulate::{DispersionFamily, two_sum},
    array::{FloatValues, NativeArray, control, invalid, parallel},
};

const MIN_PARALLEL_LEN: usize = 65_536;
const PARALLEL_BAND_PER_LANE: usize = 262_144;
const MIN_CERTIFIED_LEN: usize = 256;
const MAX_CERTIFIED_LEN: usize = 100_000_000;
const AXIS0_STRIP: usize = 16;
const CARRY_BLOCK: usize = 1024;
const CANONICAL_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

#[derive(Clone, Copy, Default)]
struct CompSum {
    value: f64,
    error: f64,
}

impl CompSum {
    #[inline]
    fn add(&mut self, operand: f64) {
        let (sum, err) = two_sum(self.value, operand);
        self.value = sum;
        self.error += err;
    }

    #[inline]
    fn merge(&mut self, other: Self) {
        let (sum, err) = two_sum(self.value, other.value);
        self.value = sum;
        self.error += err + other.error;
    }

    #[inline]
    fn is_finite(self) -> bool {
        self.value.is_finite() && self.error.is_finite()
    }
}

#[derive(Clone, Copy, Default)]
struct DispAccum {
    offsets: CompSum,
    squares: CompSum,
}

impl DispAccum {
    #[inline]
    fn merge(&mut self, other: Self) {
        self.offsets.merge(other.offsets);
        self.squares.merge(other.squares);
    }

    fn from_quads(off: [CompSum; 4], sq: [CompSum; 4]) -> Self {
        let mut total = Self {
            offsets: off[0],
            squares: sq[0],
        };
        for i in 1..4 {
            total.offsets.merge(off[i]);
            total.squares.merge(sq[i]);
        }
        total
    }
}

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
    fn finalize_moment(self, scale: f64, moment_sum: f64, count: usize) -> Result<f64> {
        let _ = u64::try_from(count)
            .map_err(|_| invalid("input.elements", "valid element count overflowed u64"))?;
        let divisor = (count - self.ddof) as f64;
        let moment = moment_sum / divisor;
        Ok(if self.is_stddev {
            scale * moment.sqrt()
        } else {
            (scale * moment) * scale
        })
    }

    fn finalize(self, scale: f64, centered: &DispersionFamily, count: usize) -> Result<f64> {
        let valid_count = u64::try_from(count)
            .map_err(|_| invalid("input.elements", "valid element count overflowed u64"))?;
        self.finalize_moment(scale, centered.moment(valid_count), count)
    }
}

#[inline]
fn slice_minmax_f64(values: &[f64]) -> (f64, f64) {
    let mut lo = [f64::INFINITY; 4];
    let mut hi = [f64::NEG_INFINITY; 4];
    let (chunks, tail) = values.as_chunks::<4>();
    for q in chunks {
        for i in 0..4 {
            lo[i] = lo[i].min(q[i]);
            hi[i] = hi[i].max(q[i]);
        }
    }
    let mut min_v = lo[0].min(lo[1]).min(lo[2].min(lo[3]));
    let mut max_v = hi[0].max(hi[1]).max(hi[2].max(hi[3]));
    for &v in tail {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    (min_v, max_v)
}

#[inline]
fn slice_minmax_f32(values: &[f32]) -> (f64, f64) {
    let mut lo = [f32::INFINITY; 8];
    let mut hi = [f32::NEG_INFINITY; 8];
    let (chunks, tail) = values.as_chunks::<8>();
    for chunk in chunks {
        for i in 0..8 {
            lo[i] = lo[i].min(chunk[i]);
            hi[i] = hi[i].max(chunk[i]);
        }
    }
    let mut min_v = lo[0]
        .min(lo[1])
        .min(lo[2].min(lo[3]))
        .min(lo[4].min(lo[5]).min(lo[6].min(lo[7])));
    let mut max_v = hi[0]
        .max(hi[1])
        .max(hi[2].max(hi[3]))
        .max(hi[4].max(hi[5]).max(hi[6].max(hi[7])));
    for &v in tail {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    (f64::from(min_v), f64::from(max_v))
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

#[inline]
fn scaled_offset(v: f64, mean: f64, scale: f64, offsets_finite: bool) -> f64 {
    let offset = v - mean;
    if offsets_finite || offset.is_finite() {
        offset / scale
    } else {
        v / scale - mean / scale
    }
}

fn fold_chunk_f64(values: &[f64], mean: f64, scale: f64, offsets_finite: bool) -> DispAccum {
    let mut off = [CompSum::default(); 4];
    let mut sq = [CompSum::default(); 4];
    let (chunks, tail) = values.as_chunks::<4>();
    if offsets_finite {
        for quad in chunks {
            for i in 0..4 {
                let norm = (quad[i] - mean) / scale;
                off[i].add(norm);
                sq[i].add(norm * norm);
            }
        }
    } else {
        for quad in chunks {
            for i in 0..4 {
                let norm = scaled_offset(quad[i], mean, scale, false);
                off[i].add(norm);
                sq[i].add(norm * norm);
            }
        }
    }
    for &v in tail {
        let norm = scaled_offset(v, mean, scale, offsets_finite);
        off[0].add(norm);
        sq[0].add(norm * norm);
    }
    DispAccum::from_quads(off, sq)
}

fn fold_chunk_f32(values: &[f32], mean: f64, scale: f64, offsets_finite: bool) -> DispAccum {
    let mut off = [CompSum::default(); 4];
    let mut sq = [CompSum::default(); 4];
    let (chunks, tail) = values.as_chunks::<4>();
    if offsets_finite {
        for quad in chunks {
            for i in 0..4 {
                let norm = (f64::from(quad[i]) - mean) / scale;
                off[i].add(norm);
                sq[i].add(norm * norm);
            }
        }
    } else {
        for quad in chunks {
            for i in 0..4 {
                let norm = scaled_offset(f64::from(quad[i]), mean, scale, false);
                off[i].add(norm);
                sq[i].add(norm * norm);
            }
        }
    }
    for &raw in tail {
        let norm = scaled_offset(f64::from(raw), mean, scale, offsets_finite);
        off[0].add(norm);
        sq[0].add(norm * norm);
    }
    DispAccum::from_quads(off, sq)
}

fn try_certify_squares(squares: CompSum, err_factor: f64) -> Option<(f64, f64)> {
    let (sq_round, sq_rem) = two_sum(squares.value, squares.error);
    if !sq_round.is_finite() || !(1e-200..=1e200).contains(&sq_round) {
        return None;
    }
    let delta_sq = err_factor * (sq_round * 1.01);
    let u_down = sq_round - sq_round.next_down();
    let u_up = sq_round.next_up() - sq_round;
    let half_min = 0.5 * u_down.min(u_up);
    if sq_rem.abs() + delta_sq < 0.99 * half_min {
        Some((sq_round, u_down))
    } else {
        None
    }
}

fn try_certify_offsets(offsets: CompSum, delta_off: f64) -> Option<f64> {
    let (off_round, off_rem) = two_sum(offsets.value, offsets.error);
    let abs_off = off_round.abs();
    if !off_round.is_finite() || !(1e-200..=1e200).contains(&abs_off) {
        return None;
    }
    let half_min = 0.5 * (off_round - off_round.next_down()).min(off_round.next_up() - off_round);
    if off_rem.abs() + delta_off < 0.99 * half_min {
        Some(off_round)
    } else {
        None
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "count is bounded by MAX_CERTIFIED_LEN (1e8), exact in f64"
)]
fn certify_offset_correction(
    offsets: CompSum,
    sq_round: f64,
    u_down: f64,
    count: usize,
    delta_off: f64,
) -> Option<f64> {
    let (off_round, off_rem) = two_sum(offsets.value, offsets.error);
    let max_offset_abs = (off_round.abs() + off_rem.abs() + delta_off) * 1.0001;
    let corr_max = (max_offset_abs * max_offset_abs) / (count as f64);
    if corr_max.is_finite() && corr_max < 0.49 * u_down {
        return Some(sq_round);
    }
    let exact_off = try_certify_offsets(offsets, delta_off)?;
    let centered = sq_round - (exact_off * exact_off) / (count as f64);
    Some(if centered < 0.0 { 0.0 } else { centered })
}

/// Proves via Ogita-Rump-Oishi `Sum2` error bounds that parallel/unrolled
/// compensated sums round to the exact same `f64` moment as serial
/// `DispersionFamily::centered()`. Returns `None` near rounding midpoints so
/// the caller falls back to the exact serial fold.
#[allow(
    clippy::cast_precision_loss,
    reason = "count is bounded by MAX_CERTIFIED_LEN (1e8), exact in f64"
)]
fn try_certify_moment(acc: DispAccum, count: usize, offsets_finite: bool) -> Option<f64> {
    if count > MAX_CERTIFIED_LEN || !acc.squares.is_finite() || !acc.offsets.is_finite() {
        return None;
    }
    let g = ((count + 64) as f64) * (0.5 * f64::EPSILON);
    let err_factor = 8.0 * (g * g);
    let (sq_round, u_down) = try_certify_squares(acc.squares, err_factor)?;
    let abs_off_upper = (count as f64) * if offsets_finite { 1.01 } else { 2.02 };
    certify_offset_correction(
        acc.offsets,
        sq_round,
        u_down,
        count,
        err_factor * abs_off_upper,
    )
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

fn collect_disp_f64(
    values: &[f64],
    mean: f64,
    scale: f64,
    finite_offsets: bool,
    lanes: usize,
) -> DispAccum {
    if lanes <= 1 {
        return fold_chunk_f64(values, mean, scale, finite_offsets);
    }
    let mut total = DispAccum::default();
    parallel::reduce_band_parallel(
        values,
        lanes,
        &|slice| fold_chunk_f64(slice, mean, scale, finite_offsets),
        &mut |part| total.merge(part),
    );
    total
}

fn collect_disp_f32(
    values: &[f32],
    mean: f64,
    scale: f64,
    finite_offsets: bool,
    lanes: usize,
) -> DispAccum {
    if lanes <= 1 {
        return fold_chunk_f32(values, mean, scale, finite_offsets);
    }
    let mut total = DispAccum::default();
    parallel::reduce_band_parallel(
        values,
        lanes,
        &|slice| fold_chunk_f32(slice, mean, scale, finite_offsets),
        &mut |part| total.merge(part),
    );
    total
}

fn dispersion_slice_f64_lanes(
    values: &[f64],
    mean: f64,
    lo: f64,
    hi: f64,
    spec: DispSpec,
    lanes: usize,
) -> Result<f64> {
    let Some((scale, finite_offsets)) = finish_lane_summary(mean, lo, hi) else {
        return Ok(f64::from_bits(CANONICAL_NAN_BITS));
    };
    if scale == 0.0 {
        return Ok(0.0);
    }
    if values.len() >= MIN_CERTIFIED_LEN {
        let acc = collect_disp_f64(values, mean, scale, finite_offsets, lanes);
        if let Some(moment) = try_certify_moment(acc, values.len(), finite_offsets) {
            return spec.finalize_moment(scale, moment, values.len());
        }
    }
    let centered = fold_centered_f64(values, mean, scale, finite_offsets);
    spec.finalize(scale, &centered, values.len())
}

fn dispersion_slice_f32_lanes(
    values: &[f32],
    mean: f64,
    lo: f64,
    hi: f64,
    spec: DispSpec,
    lanes: usize,
) -> Result<f64> {
    let Some((scale, finite_offsets)) = finish_lane_summary(mean, lo, hi) else {
        return Ok(f64::from_bits(CANONICAL_NAN_BITS));
    };
    if scale == 0.0 {
        return Ok(0.0);
    }
    if values.len() >= MIN_CERTIFIED_LEN {
        let acc = collect_disp_f32(values, mean, scale, finite_offsets, lanes);
        if let Some(moment) = try_certify_moment(acc, values.len(), finite_offsets) {
            return spec.finalize_moment(scale, moment, values.len());
        }
    }
    let centered = fold_centered_f32(values, mean, scale, finite_offsets);
    spec.finalize(scale, &centered, values.len())
}

fn dispersion_slice_f64(
    values: &[f64],
    mean: f64,
    lo: f64,
    hi: f64,
    spec: DispSpec,
) -> Result<f64> {
    dispersion_slice_f64_lanes(values, mean, lo, hi, spec, 1)
}

fn dispersion_slice_f32(
    values: &[f32],
    mean: f64,
    lo: f64,
    hi: f64,
    spec: DispSpec,
) -> Result<f64> {
    dispersion_slice_f32_lanes(values, mean, lo, hi, spec, 1)
}

fn reduce_all_unchecked(packed: FloatValues<'_>, spec: DispSpec, lanes: usize) -> Result<f64> {
    match packed {
        FloatValues::Float64(values) => {
            let (mean, lo, hi) = summarize_all_f64(values, lanes);
            dispersion_slice_f64_lanes(values, mean, lo, hi, spec, lanes)
        }
        FloatValues::Float32(values) => {
            let (mean, lo, hi) = summarize_all_f32(values, lanes);
            dispersion_slice_f32_lanes(values, mean, lo, hi, spec, lanes)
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

fn summarize_checked_f64(
    values: &[f64],
    lanes: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<(f64, f64, f64)> {
    let mut total = FastExactAcc::new();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    if lanes <= 1 {
        for block in values.chunks(control::CHECK_INTERVAL) {
            check()?;
            total.push_slice_f64(block);
            let (plo, phi) = slice_minmax_f64(block);
            lo = lo.min(plo);
            hi = hi.max(phi);
        }
    } else {
        parallel::reduce_chunks_checked(
            values,
            lanes,
            lanes * PARALLEL_BAND_PER_LANE,
            check,
            |slice| {
                let mut a = FastExactAcc::new();
                a.push_slice_f64(slice);
                (a, slice_minmax_f64(slice))
            },
            |(part, (plo, phi))| {
                total.merge(&part);
                lo = lo.min(plo);
                hi = hi.max(phi);
            },
        )?;
    }
    let mean = total.flush_exact_sum().mean().expect("non-empty lane");
    Ok((mean, lo, hi))
}

fn summarize_checked_f32(
    values: &[f32],
    lanes: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<(f64, f64, f64)> {
    let mut total = FastExactAcc::new();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    if lanes <= 1 {
        for block in values.chunks(control::CHECK_INTERVAL) {
            check()?;
            total.push_slice_f32(block);
            let (plo, phi) = slice_minmax_f32(block);
            lo = lo.min(plo);
            hi = hi.max(phi);
        }
    } else {
        parallel::reduce_chunks_checked(
            values,
            lanes,
            lanes * PARALLEL_BAND_PER_LANE,
            check,
            |slice| {
                let mut a = FastExactAcc::new();
                a.push_slice_f32(slice);
                (a, slice_minmax_f32(slice))
            },
            |(part, (plo, phi))| {
                total.merge(&part);
                lo = lo.min(plo);
                hi = hi.max(phi);
            },
        )?;
    }
    let mean = total.flush_exact_sum().mean().expect("non-empty lane");
    Ok((mean, lo, hi))
}

fn collect_disp_checked_f64(
    values: &[f64],
    (mean, scale, finite_offsets): (f64, f64, bool),
    lanes: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<DispAccum> {
    let mut total = DispAccum::default();
    if lanes <= 1 {
        for block in values.chunks(control::CHECK_INTERVAL) {
            check()?;
            total.merge(fold_chunk_f64(block, mean, scale, finite_offsets));
        }
    } else {
        parallel::reduce_chunks_checked(
            values,
            lanes,
            lanes * PARALLEL_BAND_PER_LANE,
            check,
            |slice| fold_chunk_f64(slice, mean, scale, finite_offsets),
            |part| total.merge(part),
        )?;
    }
    Ok(total)
}

fn collect_disp_checked_f32(
    values: &[f32],
    (mean, scale, finite_offsets): (f64, f64, bool),
    lanes: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<DispAccum> {
    let mut total = DispAccum::default();
    if lanes <= 1 {
        for block in values.chunks(control::CHECK_INTERVAL) {
            check()?;
            total.merge(fold_chunk_f32(block, mean, scale, finite_offsets));
        }
    } else {
        parallel::reduce_chunks_checked(
            values,
            lanes,
            lanes * PARALLEL_BAND_PER_LANE,
            check,
            |slice| fold_chunk_f32(slice, mean, scale, finite_offsets),
            |part| total.merge(part),
        )?;
    }
    Ok(total)
}

fn reduce_all_checked_f64(
    values: &[f64],
    spec: DispSpec,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<f64> {
    let lanes = parallel::array_lanes(values.len(), MIN_PARALLEL_LEN);
    let (mean, lo, hi) = summarize_checked_f64(values, lanes, check)?;
    let Some((scale, finite_offsets)) = finish_lane_summary(mean, lo, hi) else {
        return Ok(f64::from_bits(CANONICAL_NAN_BITS));
    };
    if scale == 0.0 {
        return Ok(0.0);
    }
    if values.len() >= MIN_CERTIFIED_LEN {
        let acc = collect_disp_checked_f64(values, (mean, scale, finite_offsets), lanes, check)?;
        if let Some(moment) = try_certify_moment(acc, values.len(), finite_offsets) {
            return spec.finalize_moment(scale, moment, values.len());
        }
    }
    let centered = fold_centered_f64(values, mean, scale, finite_offsets);
    spec.finalize(scale, &centered, values.len())
}

fn reduce_all_checked_f32(
    values: &[f32],
    spec: DispSpec,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<f64> {
    let lanes = parallel::array_lanes(values.len(), MIN_PARALLEL_LEN);
    let (mean, lo, hi) = summarize_checked_f32(values, lanes, check)?;
    let Some((scale, finite_offsets)) = finish_lane_summary(mean, lo, hi) else {
        return Ok(f64::from_bits(CANONICAL_NAN_BITS));
    };
    if scale == 0.0 {
        return Ok(0.0);
    }
    if values.len() >= MIN_CERTIFIED_LEN {
        let acc = collect_disp_checked_f32(values, (mean, scale, finite_offsets), lanes, check)?;
        if let Some(moment) = try_certify_moment(acc, values.len(), finite_offsets) {
            return spec.finalize_moment(scale, moment, values.len());
        }
    }
    let centered = fold_centered_f32(values, mean, scale, finite_offsets);
    spec.finalize(scale, &centered, values.len())
}

fn run_checked_axis1_parallel(
    packed: FloatValues<'_>,
    plan: Lanes,
    spec: DispSpec,
    lanes: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    let mut out = vec![0.0_f64; plan.count];
    let err_slot = std::sync::Mutex::new(None);
    let band_rows = (lanes * PARALLEL_BAND_PER_LANE)
        .div_ceil(plan.len.max(1))
        .max(lanes);
    parallel::for_each_chunk_mut_checked(&mut out, lanes, 1, band_rows, check, |row0, dst| {
        if let Err(e) = reduce_axis1_band(packed, plan.len, row0, dst, spec) {
            record_first_err(&err_slot, e);
        }
    })?;
    if let Some(error) = err_slot.into_inner().expect("err mutex poisoned") {
        return Err(error);
    }
    Ok(out)
}

fn run_checked_axis1(
    packed: FloatValues<'_>,
    plan: Lanes,
    spec: DispSpec,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    let total = plan.count.saturating_mul(plan.len);
    let lanes = parallel::array_lanes(total, MIN_PARALLEL_LEN);
    if lanes > 1 {
        return run_checked_axis1_parallel(packed, plan, spec, lanes, check);
    }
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

fn run_checked_axis0_parallel(
    packed: FloatValues<'_>,
    plan: Lanes,
    spec: DispSpec,
    lanes: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    let mut out = vec![0.0_f64; plan.count];
    let err_slot = std::sync::Mutex::new(None);
    let band_cols = (lanes * PARALLEL_BAND_PER_LANE)
        .div_ceil(plan.len.max(1))
        .max(AXIS0_STRIP * lanes);
    parallel::for_each_chunk_mut_checked(
        &mut out,
        lanes,
        AXIS0_STRIP,
        band_cols,
        check,
        |col0, dst| {
            if let Err(e) = reduce_axis0_band(packed, plan.len, plan.stride, col0, dst, spec) {
                record_first_err(&err_slot, e);
            }
        },
    )?;
    if let Some(error) = err_slot.into_inner().expect("err mutex poisoned") {
        return Err(error);
    }
    Ok(out)
}

fn run_checked_axis0(
    packed: FloatValues<'_>,
    plan: Lanes,
    spec: DispSpec,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    let total = plan.count.saturating_mul(plan.len);
    let lanes = parallel::array_lanes(total, MIN_PARALLEL_LEN);
    if lanes > 1 {
        return run_checked_axis0_parallel(packed, plan, spec, lanes, check);
    }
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

fn run_checked_all(
    packed: FloatValues<'_>,
    spec: DispSpec,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    let val = match packed {
        FloatValues::Float64(v) => reduce_all_checked_f64(v, spec, check)?,
        FloatValues::Float32(v) => reduce_all_checked_f32(v, spec, check)?,
    };
    Ok(vec![val])
}

fn run_checked(
    packed: FloatValues<'_>,
    plan: Lanes,
    spec: DispSpec,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    check()?;
    if plan.count == 1 && plan.stride == 1 {
        return run_checked_all(packed, spec, check);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_certificate_rejects_exact_half_ulp_midpoint_for_serial_fallback() {
        let base = 1024.0_f64;
        let half_ulp = 0.5 * (base.next_up() - base);
        let acc = DispAccum {
            offsets: CompSum {
                value: 0.0,
                error: 0.0,
            },
            squares: CompSum {
                value: base,
                error: half_ulp,
            },
        };
        assert!(
            try_certify_moment(acc, 1024, true).is_none(),
            "exact 0.5-ULP tie must trigger serial fallback"
        );
        let safe_acc = DispAccum {
            offsets: CompSum {
                value: 0.0,
                error: 0.0,
            },
            squares: CompSum {
                value: base,
                error: 0.0,
            },
        };
        assert_eq!(
            try_certify_moment(safe_acc, 1024, true).map(f64::to_bits),
            Some(base.to_bits())
        );
    }
}
