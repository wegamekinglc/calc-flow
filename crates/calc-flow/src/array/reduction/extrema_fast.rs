//! Branchless IEEE-754 total-order SIMD and parallel `min`/`max` reductions
//! for dense non-null `Float64` and `Float32` arrays.

use super::{Reduction, axis::Lanes};
use crate::{
    Result,
    array::{FloatValues, NativeArray, control, parallel},
};

const MIN_PARALLEL_LEN: usize = 65_536;
const PARALLEL_BAND_PER_LANE: usize = 262_144;
const AXIS0_STRIP: usize = 16;

#[inline]
const fn f64_to_key(v: f64) -> i64 {
    let bits = v.to_bits().cast_signed();
    bits ^ ((bits >> 63).cast_unsigned() >> 1).cast_signed()
}

#[inline]
const fn key_to_f64(key: i64) -> f64 {
    let bits = key ^ ((key >> 63).cast_unsigned() >> 1).cast_signed();
    f64::from_bits(bits.cast_unsigned())
}

#[inline]
const fn f32_to_key(v: f32) -> i32 {
    let bits = v.to_bits().cast_signed();
    bits ^ ((bits >> 31).cast_unsigned() >> 1).cast_signed()
}

#[inline]
const fn key_to_f32(key: i32) -> f32 {
    let bits = key ^ ((key >> 31).cast_unsigned() >> 1).cast_signed();
    f32::from_bits(bits.cast_unsigned())
}

#[inline]
fn combine_i64<const MAX: bool>(a: i64, b: i64) -> i64 {
    if MAX { a.max(b) } else { a.min(b) }
}

#[inline]
fn combine_i32<const MAX: bool>(a: i32, b: i32) -> i32 {
    if MAX { a.max(b) } else { a.min(b) }
}

fn reduce_slice_f64<const MAX: bool>(values: &[f64]) -> i64 {
    let identity = if MAX { i64::MIN } else { i64::MAX };
    let mut acc = [identity; 4];
    let mut chunks = values.chunks_exact(4);
    for quad in &mut chunks {
        acc[0] = combine_i64::<MAX>(acc[0], f64_to_key(quad[0]));
        acc[1] = combine_i64::<MAX>(acc[1], f64_to_key(quad[1]));
        acc[2] = combine_i64::<MAX>(acc[2], f64_to_key(quad[2]));
        acc[3] = combine_i64::<MAX>(acc[3], f64_to_key(quad[3]));
    }
    let mut best = combine_i64::<MAX>(
        combine_i64::<MAX>(acc[0], acc[1]),
        combine_i64::<MAX>(acc[2], acc[3]),
    );
    for &v in chunks.remainder() {
        best = combine_i64::<MAX>(best, f64_to_key(v));
    }
    best
}

fn reduce_slice_f32<const MAX: bool>(values: &[f32]) -> i32 {
    let identity = if MAX { i32::MIN } else { i32::MAX };
    let mut acc = [identity; 4];
    let mut chunks = values.chunks_exact(4);
    for quad in &mut chunks {
        acc[0] = combine_i32::<MAX>(acc[0], f32_to_key(quad[0]));
        acc[1] = combine_i32::<MAX>(acc[1], f32_to_key(quad[1]));
        acc[2] = combine_i32::<MAX>(acc[2], f32_to_key(quad[2]));
        acc[3] = combine_i32::<MAX>(acc[3], f32_to_key(quad[3]));
    }
    let mut best = combine_i32::<MAX>(
        combine_i32::<MAX>(acc[0], acc[1]),
        combine_i32::<MAX>(acc[2], acc[3]),
    );
    for &v in chunks.remainder() {
        best = combine_i32::<MAX>(best, f32_to_key(v));
    }
    best
}

fn reduce_all_f64_parallel<const MAX: bool>(values: &[f64], lanes: usize) -> f64 {
    let chunk_len = values.len().div_ceil(lanes);
    let best = std::thread::scope(|scope| {
        let mut slices = values.chunks(chunk_len);
        let first = slices.next().unwrap_or(&[]);
        let handles: Vec<_> = slices
            .map(|slice| scope.spawn(move || reduce_slice_f64::<MAX>(slice)))
            .collect();
        let mut acc = reduce_slice_f64::<MAX>(first);
        for handle in handles {
            let part = handle.join().expect("extrema worker panicked");
            acc = combine_i64::<MAX>(acc, part);
        }
        acc
    });
    key_to_f64(best)
}

fn reduce_all_f32_parallel<const MAX: bool>(values: &[f32], lanes: usize) -> f32 {
    let chunk_len = values.len().div_ceil(lanes);
    let best = std::thread::scope(|scope| {
        let mut slices = values.chunks(chunk_len);
        let first = slices.next().unwrap_or(&[]);
        let handles: Vec<_> = slices
            .map(|slice| scope.spawn(move || reduce_slice_f32::<MAX>(slice)))
            .collect();
        let mut acc = reduce_slice_f32::<MAX>(first);
        for handle in handles {
            let part = handle.join().expect("extrema worker panicked");
            acc = combine_i32::<MAX>(acc, part);
        }
        acc
    });
    key_to_f32(best)
}

fn reduce_all_f64_checked<const MAX: bool>(
    values: &[f64],
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<f64> {
    let mut best = if MAX { i64::MIN } else { i64::MAX };
    let lanes = parallel::array_lanes(values.len(), MIN_PARALLEL_LEN);
    if lanes <= 1 {
        for block in values.chunks(control::CHECK_INTERVAL) {
            check()?;
            best = combine_i64::<MAX>(best, reduce_slice_f64::<MAX>(block));
        }
        return Ok(key_to_f64(best));
    }
    parallel::reduce_chunks_checked(
        values,
        lanes,
        lanes * PARALLEL_BAND_PER_LANE,
        check,
        reduce_slice_f64::<MAX>,
        |part| best = combine_i64::<MAX>(best, part),
    )?;
    Ok(key_to_f64(best))
}

fn reduce_all_f32_checked<const MAX: bool>(
    values: &[f32],
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<f32> {
    let mut best = if MAX { i32::MIN } else { i32::MAX };
    let lanes = parallel::array_lanes(values.len(), MIN_PARALLEL_LEN);
    if lanes <= 1 {
        for block in values.chunks(control::CHECK_INTERVAL) {
            check()?;
            best = combine_i32::<MAX>(best, reduce_slice_f32::<MAX>(block));
        }
        return Ok(key_to_f32(best));
    }
    parallel::reduce_chunks_checked(
        values,
        lanes,
        lanes * PARALLEL_BAND_PER_LANE,
        check,
        reduce_slice_f32::<MAX>,
        |part| best = combine_i32::<MAX>(best, part),
    )?;
    Ok(key_to_f32(best))
}

fn reduce_axis1_band_f64<const MAX: bool>(
    values: &[f64],
    row_len: usize,
    row_start: usize,
    dst: &mut [f64],
) {
    for (offset, slot) in dst.iter_mut().enumerate() {
        let base = (row_start + offset) * row_len;
        *slot = key_to_f64(reduce_slice_f64::<MAX>(&values[base..base + row_len]));
    }
}

fn reduce_axis1_band_f32<const MAX: bool>(
    values: &[f32],
    row_len: usize,
    row_start: usize,
    dst: &mut [f32],
) {
    for (offset, slot) in dst.iter_mut().enumerate() {
        let base = (row_start + offset) * row_len;
        *slot = key_to_f32(reduce_slice_f32::<MAX>(&values[base..base + row_len]));
    }
}

fn reduce_axis0_strip_f64<const MAX: bool>(
    values: &[f64],
    rows: usize,
    cols: usize,
    c0: usize,
    dst: &mut [f64],
) {
    let cw = dst.len();
    let identity = if MAX { i64::MIN } else { i64::MAX };
    let mut acc = [identity; AXIS0_STRIP];
    for row in 0..rows {
        let slice = &values[row * cols + c0..row * cols + c0 + cw];
        for (a, &v) in acc[..cw].iter_mut().zip(slice) {
            *a = combine_i64::<MAX>(*a, f64_to_key(v));
        }
    }
    for (slot, &key) in dst.iter_mut().zip(&acc[..cw]) {
        *slot = key_to_f64(key);
    }
}

fn reduce_axis0_strip_f32<const MAX: bool>(
    values: &[f32],
    rows: usize,
    cols: usize,
    c0: usize,
    dst: &mut [f32],
) {
    let cw = dst.len();
    let identity = if MAX { i32::MIN } else { i32::MAX };
    let mut acc = [identity; AXIS0_STRIP];
    for row in 0..rows {
        let slice = &values[row * cols + c0..row * cols + c0 + cw];
        for (a, &v) in acc[..cw].iter_mut().zip(slice) {
            *a = combine_i32::<MAX>(*a, f32_to_key(v));
        }
    }
    for (slot, &key) in dst.iter_mut().zip(&acc[..cw]) {
        *slot = key_to_f32(key);
    }
}

fn reduce_axis0_band_f64<const MAX: bool>(
    values: &[f64],
    rows: usize,
    cols: usize,
    col_start: usize,
    dst: &mut [f64],
) {
    for c_off in (0..dst.len()).step_by(AXIS0_STRIP) {
        let cw = AXIS0_STRIP.min(dst.len() - c_off);
        reduce_axis0_strip_f64::<MAX>(
            values,
            rows,
            cols,
            col_start + c_off,
            &mut dst[c_off..c_off + cw],
        );
    }
}

fn reduce_axis0_band_f32<const MAX: bool>(
    values: &[f32],
    rows: usize,
    cols: usize,
    col_start: usize,
    dst: &mut [f32],
) {
    for c_off in (0..dst.len()).step_by(AXIS0_STRIP) {
        let cw = AXIS0_STRIP.min(dst.len() - c_off);
        reduce_axis0_strip_f32::<MAX>(
            values,
            rows,
            cols,
            col_start + c_off,
            &mut dst[c_off..c_off + cw],
        );
    }
}

fn run_unchecked_f64<const MAX: bool>(values: &[f64], plan: Lanes) -> Vec<f64> {
    let total = plan.count.saturating_mul(plan.len);
    let lanes = parallel::array_lanes(total, MIN_PARALLEL_LEN);
    if plan.count == 1 && plan.stride == 1 {
        let val = if lanes <= 1 {
            key_to_f64(reduce_slice_f64::<MAX>(values))
        } else {
            reduce_all_f64_parallel::<MAX>(values, lanes)
        };
        return vec![val];
    }
    let mut out = vec![0.0_f64; plan.count];
    if plan.stride == 1 {
        parallel::for_each_chunk_mut(&mut out, lanes, 1, |row_start, dst| {
            reduce_axis1_band_f64::<MAX>(values, plan.len, row_start, dst);
        });
    } else {
        parallel::for_each_chunk_mut(&mut out, lanes, AXIS0_STRIP, |col_start, dst| {
            reduce_axis0_band_f64::<MAX>(values, plan.len, plan.stride, col_start, dst);
        });
    }
    out
}

fn run_unchecked_f32<const MAX: bool>(values: &[f32], plan: Lanes) -> Vec<f32> {
    let total = plan.count.saturating_mul(plan.len);
    let lanes = parallel::array_lanes(total, MIN_PARALLEL_LEN);
    if plan.count == 1 && plan.stride == 1 {
        let val = if lanes <= 1 {
            key_to_f32(reduce_slice_f32::<MAX>(values))
        } else {
            reduce_all_f32_parallel::<MAX>(values, lanes)
        };
        return vec![val];
    }
    let mut out = vec![0.0_f32; plan.count];
    if plan.stride == 1 {
        parallel::for_each_chunk_mut(&mut out, lanes, 1, |row_start, dst| {
            reduce_axis1_band_f32::<MAX>(values, plan.len, row_start, dst);
        });
    } else {
        parallel::for_each_chunk_mut(&mut out, lanes, AXIS0_STRIP, |col_start, dst| {
            reduce_axis0_band_f32::<MAX>(values, plan.len, plan.stride, col_start, dst);
        });
    }
    out
}

fn run_checked_axis1_f64<const MAX: bool>(
    values: &[f64],
    plan: Lanes,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    let total = plan.count.saturating_mul(plan.len);
    let lanes = parallel::array_lanes(total, MIN_PARALLEL_LEN);
    let mut out = vec![0.0_f64; plan.count];
    if lanes > 1 {
        let band_rows = (lanes * PARALLEL_BAND_PER_LANE)
            .div_ceil(plan.len.max(1))
            .max(lanes);
        parallel::for_each_chunk_mut_checked(&mut out, lanes, 1, band_rows, check, |row0, dst| {
            reduce_axis1_band_f64::<MAX>(values, plan.len, row0, dst);
        })?;
        return Ok(out);
    }
    let mut work = 0_usize;
    for (row, slot) in out.iter_mut().enumerate() {
        if work == 0 || work + plan.len >= control::CHECK_INTERVAL {
            check()?;
            work = 0;
        }
        work += plan.len;
        *slot = key_to_f64(reduce_slice_f64::<MAX>(
            &values[row * plan.len..(row + 1) * plan.len],
        ));
    }
    Ok(out)
}

fn run_checked_axis0_f64<const MAX: bool>(
    values: &[f64],
    plan: Lanes,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    let total = plan.count.saturating_mul(plan.len);
    let lanes = parallel::array_lanes(total, MIN_PARALLEL_LEN);
    let mut out = vec![0.0_f64; plan.count];
    if lanes > 1 {
        let band_cols = (lanes * PARALLEL_BAND_PER_LANE)
            .div_ceil(plan.len.max(1))
            .max(AXIS0_STRIP * lanes);
        parallel::for_each_chunk_mut_checked(
            &mut out,
            lanes,
            AXIS0_STRIP,
            band_cols,
            check,
            |col0, dst| reduce_axis0_band_f64::<MAX>(values, plan.len, plan.stride, col0, dst),
        )?;
        return Ok(out);
    }
    let mut work = 0_usize;
    for c0 in (0..plan.count).step_by(AXIS0_STRIP) {
        let cw = AXIS0_STRIP.min(plan.count - c0);
        if work == 0 || work + cw * plan.len >= control::CHECK_INTERVAL {
            check()?;
            work = 0;
        }
        work += cw * plan.len;
        reduce_axis0_strip_f64::<MAX>(values, plan.len, plan.stride, c0, &mut out[c0..c0 + cw]);
    }
    Ok(out)
}

fn run_checked_f64<const MAX: bool>(
    values: &[f64],
    plan: Lanes,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    check()?;
    if plan.count == 1 && plan.stride == 1 {
        return Ok(vec![reduce_all_f64_checked::<MAX>(values, check)?]);
    }
    if plan.stride == 1 {
        return run_checked_axis1_f64::<MAX>(values, plan, check);
    }
    run_checked_axis0_f64::<MAX>(values, plan, check)
}

fn run_checked_axis1_f32<const MAX: bool>(
    values: &[f32],
    plan: Lanes,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f32>> {
    let total = plan.count.saturating_mul(plan.len);
    let lanes = parallel::array_lanes(total, MIN_PARALLEL_LEN);
    let mut out = vec![0.0_f32; plan.count];
    if lanes > 1 {
        let band_rows = (lanes * PARALLEL_BAND_PER_LANE)
            .div_ceil(plan.len.max(1))
            .max(lanes);
        parallel::for_each_chunk_mut_checked(&mut out, lanes, 1, band_rows, check, |row0, dst| {
            reduce_axis1_band_f32::<MAX>(values, plan.len, row0, dst);
        })?;
        return Ok(out);
    }
    let mut work = 0_usize;
    for (row, slot) in out.iter_mut().enumerate() {
        if work == 0 || work + plan.len >= control::CHECK_INTERVAL {
            check()?;
            work = 0;
        }
        work += plan.len;
        *slot = key_to_f32(reduce_slice_f32::<MAX>(
            &values[row * plan.len..(row + 1) * plan.len],
        ));
    }
    Ok(out)
}

fn run_checked_axis0_f32<const MAX: bool>(
    values: &[f32],
    plan: Lanes,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f32>> {
    let total = plan.count.saturating_mul(plan.len);
    let lanes = parallel::array_lanes(total, MIN_PARALLEL_LEN);
    let mut out = vec![0.0_f32; plan.count];
    if lanes > 1 {
        let band_cols = (lanes * PARALLEL_BAND_PER_LANE)
            .div_ceil(plan.len.max(1))
            .max(AXIS0_STRIP * lanes);
        parallel::for_each_chunk_mut_checked(
            &mut out,
            lanes,
            AXIS0_STRIP,
            band_cols,
            check,
            |col0, dst| reduce_axis0_band_f32::<MAX>(values, plan.len, plan.stride, col0, dst),
        )?;
        return Ok(out);
    }
    let mut work = 0_usize;
    for c0 in (0..plan.count).step_by(AXIS0_STRIP) {
        let cw = AXIS0_STRIP.min(plan.count - c0);
        if work == 0 || work + cw * plan.len >= control::CHECK_INTERVAL {
            check()?;
            work = 0;
        }
        work += cw * plan.len;
        reduce_axis0_strip_f32::<MAX>(values, plan.len, plan.stride, c0, &mut out[c0..c0 + cw]);
    }
    Ok(out)
}

fn run_checked_f32<const MAX: bool>(
    values: &[f32],
    plan: Lanes,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f32>> {
    check()?;
    if plan.count == 1 && plan.stride == 1 {
        return Ok(vec![reduce_all_f32_checked::<MAX>(values, check)?]);
    }
    if plan.stride == 1 {
        return run_checked_axis1_f32::<MAX>(values, plan, check);
    }
    run_checked_axis0_f32::<MAX>(values, plan, check)
}

fn exec_f64<const MAX: bool>(
    values: &[f64],
    plan: Lanes,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    let shape = plan.shape[..plan.rank].to_vec();
    if let Some(cb) = check {
        let out = run_checked_f64::<MAX>(values, plan, cb)?;
        control::finish(NativeArray::from_f64(out, shape, None), cb)
    } else {
        NativeArray::from_f64(run_unchecked_f64::<MAX>(values, plan), shape, None)
    }
}

fn exec_f32<const MAX: bool>(
    values: &[f32],
    plan: Lanes,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    let shape = plan.shape[..plan.rank].to_vec();
    if let Some(cb) = check {
        let out = run_checked_f32::<MAX>(values, plan, cb)?;
        control::finish(NativeArray::from_f32(out, shape, None), cb)
    } else {
        NativeArray::from_f32(run_unchecked_f32::<MAX>(values, plan), shape, None)
    }
}

pub(super) fn reduce_dense_extrema(
    packed: FloatValues<'_>,
    plan: Lanes,
    operation: Reduction,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    #[cfg(test)]
    super::axis::FAST_EXTREMA_HITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let is_max = matches!(operation, Reduction::Max);
    match (packed, is_max) {
        (FloatValues::Float64(v), false) => exec_f64::<false>(v, plan, check),
        (FloatValues::Float64(v), true) => exec_f64::<true>(v, plan, check),
        (FloatValues::Float32(v), false) => exec_f32::<false>(v, plan, check),
        (FloatValues::Float32(v), true) => exec_f32::<true>(v, plan, check),
    }
}
