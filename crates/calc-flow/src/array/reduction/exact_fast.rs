//! Radix-2^32 signed superaccumulator (`xsum_small` style) and parallel
//! exact reductions for dense non-null floating arrays.
//!
//! Accumulates finite `f64` values branchlessly into 67 `i64` radix-2^32
//! chunks (536 bytes, L1-resident) with carry propagation every 1024 elements,
//! then flushes into [`ExactSum`] for the single ties-to-even rounding step.

use super::{
    Reduction,
    axis::Lanes,
    exact::{ExactSum, LIMBS, NAN, NEGATIVE_INFINITY, POSITIVE_INFINITY},
};
use crate::{
    Result,
    array::{FloatValues, NativeArray, control, parallel},
};

const CHUNKS: usize = 67;
const CARRY_BLOCK: usize = 1024;
const QUAD_BLOCK: usize = 4000;
const AXIS0_STRIP: usize = 16;
const MIN_PARALLEL_LEN: usize = 65_536;
const PARALLEL_BAND_PER_LANE: usize = 262_144;
const FRACTION_MASK: u64 = (1_u64 << 52) - 1;
const EXP_MASK: u64 = 0x7ff0_0000_0000_0000;

const _: () = assert!(LIMBS >= 34);

#[derive(Clone, Copy)]
pub(super) struct FastExactAcc {
    chunks: [i64; CHUNKS],
    count: usize,
    nonfinite: u8,
}

impl FastExactAcc {
    pub(super) const fn new() -> Self {
        Self {
            chunks: [0; CHUNKS],
            count: 0,
            nonfinite: 0,
        }
    }

    pub(super) fn reset(&mut self) {
        self.chunks.fill(0);
        self.count = 0;
        self.nonfinite = 0;
    }

    pub(super) fn add_count(&mut self, delta: usize) {
        self.count += delta;
    }

    #[inline]
    fn add_finite(&mut self, value: f64) {
        add_finite_chunks(&mut self.chunks, value);
    }

    #[inline]
    fn record_nonfinite(&mut self, value: f64) {
        self.nonfinite |= if value.is_nan() {
            NAN
        } else if value.is_sign_negative() {
            NEGATIVE_INFINITY
        } else {
            POSITIVE_INFINITY
        };
    }

    #[inline]
    pub(super) fn carry_propagate(&mut self) {
        carry_propagate_chunks(&mut self.chunks);
    }

    fn push_block_f64(&mut self, block: &[f64]) {
        if all_finite_f64(block) {
            for &value in block {
                self.add_finite(value);
            }
        } else {
            for &value in block {
                if value.is_finite() {
                    self.add_finite(value);
                } else {
                    self.record_nonfinite(value);
                }
            }
        }
        self.count += block.len();
        self.carry_propagate();
    }

    fn push_block_f32(&mut self, block: &[f32]) {
        for &raw in block {
            let value = f64::from(raw);
            if value.is_finite() {
                self.add_finite(value);
            } else {
                self.record_nonfinite(value);
            }
        }
        self.count += block.len();
        self.carry_propagate();
    }

    fn merge_lanes(&mut self, lanes: &[[i64; CHUNKS]; 4]) {
        for lane in lanes {
            for (dst, &src) in self.chunks.iter_mut().zip(lane) {
                *dst += src;
            }
        }
        self.carry_propagate();
    }

    pub(super) fn push_slice_f64(&mut self, values: &[f64]) {
        if values.len() < 128 {
            self.push_block_f64(values);
            return;
        }
        let mut lanes = [[0_i64; CHUNKS]; 4];
        for block in values.chunks(QUAD_BLOCK) {
            if all_finite_f64(block) {
                accumulate_quad_block(&mut lanes, block);
                self.count += block.len();
            } else {
                for sub in block.chunks(CARRY_BLOCK) {
                    self.push_block_f64(sub);
                }
            }
        }
        self.merge_lanes(&lanes);
    }

    pub(super) fn push_slice_f32(&mut self, values: &[f32]) {
        for block in values.chunks(CARRY_BLOCK) {
            self.push_block_f32(block);
        }
    }

    pub(super) fn merge(&mut self, other: &Self) {
        for (dst, &src) in self.chunks.iter_mut().zip(&other.chunks) {
            *dst += src;
        }
        self.count += other.count;
        self.nonfinite |= other.nonfinite;
    }

    pub(super) fn flush_exact_sum(&mut self) -> ExactSum {
        self.carry_propagate();
        let mut positive = [0_u64; LIMBS];
        let mut negative = [0_u64; LIMBS];
        for (limb, slot) in positive.iter_mut().take(33).enumerate() {
            let lo = self.chunks[limb * 2].cast_unsigned();
            let hi = self.chunks[limb * 2 + 1].cast_unsigned();
            *slot = lo | (hi << 32);
        }
        let top = self.chunks[66];
        if top >= 0 {
            positive[33] = top.cast_unsigned();
        } else {
            negative[33] = top.unsigned_abs();
        }
        ExactSum::from_fast_parts(&positive, &negative, self.count, self.nonfinite)
    }

    fn finish_value(&mut self, average: bool) -> f64 {
        let exact = self.flush_exact_sum();
        if average {
            exact.mean().unwrap_or(0.0)
        } else {
            exact.sum().unwrap_or(0.0)
        }
    }
}

#[inline]
fn add_finite_chunks(chunks: &mut [i64; CHUNKS], value: f64) {
    let bits = value.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as u16;
    let mant = (bits & FRACTION_MASK) | (u64::from(exp != 0) << 52);
    let shift = exp.saturating_sub(1);
    let idx = usize::from(shift >> 5) & 63;
    let sh = u32::from(shift & 31);
    let low = ((mant << sh) & 0xffff_ffff_u64).cast_signed();
    let high = (mant >> (32 - sh)).cast_signed();
    let sign = bits.cast_signed() >> 63;
    chunks[idx] += (low ^ sign).wrapping_sub(sign);
    chunks[idx + 1] += (high ^ sign).wrapping_sub(sign);
}

#[inline]
fn carry_propagate_chunks(chunks: &mut [i64; CHUNKS]) {
    for i in 0..(CHUNKS - 1) {
        let val = chunks[i];
        chunks[i] = val & 0xffff_ffff;
        chunks[i + 1] += val >> 32;
    }
}

fn accumulate_quad_block(lanes: &mut [[i64; CHUNKS]; 4], block: &[f64]) {
    let mut iter = block.chunks_exact(4);
    for quad in &mut iter {
        add_finite_chunks(&mut lanes[0], quad[0]);
        add_finite_chunks(&mut lanes[1], quad[1]);
        add_finite_chunks(&mut lanes[2], quad[2]);
        add_finite_chunks(&mut lanes[3], quad[3]);
    }
    for &value in iter.remainder() {
        add_finite_chunks(&mut lanes[0], value);
    }
    for lane in lanes.iter_mut() {
        carry_propagate_chunks(lane);
    }
}

#[inline]
fn all_finite_f64(values: &[f64]) -> bool {
    for chunk in values.chunks(64) {
        let mut bad = false;
        for &value in chunk {
            bad |= (value.to_bits() & EXP_MASK) == EXP_MASK;
        }
        if bad {
            return false;
        }
    }
    true
}

fn reduce_all_f64_parallel(values: &[f64], lanes: usize) -> FastExactAcc {
    let chunk_len = values.len().div_ceil(lanes);
    let partials: Vec<FastExactAcc> = std::thread::scope(|scope| {
        let mut slices = values.chunks(chunk_len);
        let first = slices.next().unwrap_or(&[]);
        let handles: Vec<_> = slices
            .map(|slice| {
                scope.spawn(move || {
                    let mut acc = FastExactAcc::new();
                    acc.push_slice_f64(slice);
                    acc
                })
            })
            .collect();
        let mut out = Vec::with_capacity(handles.len() + 1);
        let mut first_acc = FastExactAcc::new();
        first_acc.push_slice_f64(first);
        out.push(first_acc);
        for handle in handles {
            out.push(handle.join().expect("exact sum worker panicked"));
        }
        out
    });
    let mut total = FastExactAcc::new();
    for part in &partials {
        total.merge(part);
    }
    total
}

fn reduce_all_f32_parallel(values: &[f32], lanes: usize) -> FastExactAcc {
    let chunk_len = values.len().div_ceil(lanes);
    let partials: Vec<FastExactAcc> = std::thread::scope(|scope| {
        let mut slices = values.chunks(chunk_len);
        let first = slices.next().unwrap_or(&[]);
        let handles: Vec<_> = slices
            .map(|slice| {
                scope.spawn(move || {
                    let mut acc = FastExactAcc::new();
                    acc.push_slice_f32(slice);
                    acc
                })
            })
            .collect();
        let mut out = Vec::with_capacity(handles.len() + 1);
        let mut first_acc = FastExactAcc::new();
        first_acc.push_slice_f32(first);
        out.push(first_acc);
        for handle in handles {
            out.push(handle.join().expect("exact sum worker panicked"));
        }
        out
    });
    let mut total = FastExactAcc::new();
    for part in &partials {
        total.merge(part);
    }
    total
}

fn push_checked_f64(
    acc: &mut FastExactAcc,
    values: &[f64],
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let lanes = parallel::array_lanes(values.len(), MIN_PARALLEL_LEN);
    if lanes <= 1 {
        for block in values.chunks(control::CHECK_INTERVAL) {
            check()?;
            acc.push_slice_f64(block);
        }
        return Ok(());
    }
    parallel::reduce_chunks_checked(
        values,
        lanes,
        lanes * PARALLEL_BAND_PER_LANE,
        check,
        |slice| {
            let mut part = FastExactAcc::new();
            part.push_slice_f64(slice);
            part
        },
        |part| acc.merge(&part),
    )
}

fn push_checked_f32(
    acc: &mut FastExactAcc,
    values: &[f32],
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let lanes = parallel::array_lanes(values.len(), MIN_PARALLEL_LEN);
    if lanes <= 1 {
        for block in values.chunks(control::CHECK_INTERVAL) {
            check()?;
            acc.push_slice_f32(block);
        }
        return Ok(());
    }
    parallel::reduce_chunks_checked(
        values,
        lanes,
        lanes * PARALLEL_BAND_PER_LANE,
        check,
        |slice| {
            let mut part = FastExactAcc::new();
            part.push_slice_f32(slice);
            part
        },
        |part| acc.merge(&part),
    )
}

fn reduce_all_checked(
    packed: FloatValues<'_>,
    average: bool,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<f64> {
    check()?;
    let mut acc = FastExactAcc::new();
    match packed {
        FloatValues::Float64(values) => push_checked_f64(&mut acc, values, check)?,
        FloatValues::Float32(values) => push_checked_f32(&mut acc, values, check)?,
    }
    Ok(acc.finish_value(average))
}

fn reduce_all_f64(values: &[f64]) -> FastExactAcc {
    let lanes = parallel::array_lanes(values.len(), MIN_PARALLEL_LEN);
    if lanes <= 1 {
        let mut acc = FastExactAcc::new();
        acc.push_slice_f64(values);
        acc
    } else {
        reduce_all_f64_parallel(values, lanes)
    }
}

fn reduce_all_f32(values: &[f32]) -> FastExactAcc {
    let lanes = parallel::array_lanes(values.len(), MIN_PARALLEL_LEN);
    if lanes <= 1 {
        let mut acc = FastExactAcc::new();
        acc.push_slice_f32(values);
        acc
    } else {
        reduce_all_f32_parallel(values, lanes)
    }
}

fn reduce_all_unchecked(packed: FloatValues<'_>, average: bool) -> f64 {
    let mut acc = match packed {
        FloatValues::Float64(values) => reduce_all_f64(values),
        FloatValues::Float32(values) => reduce_all_f32(values),
    };
    acc.finish_value(average)
}

fn push_row(acc: &mut FastExactAcc, packed: FloatValues<'_>, start: usize, len: usize) {
    match packed {
        FloatValues::Float64(values) => acc.push_slice_f64(&values[start..start + len]),
        FloatValues::Float32(values) => acc.push_slice_f32(&values[start..start + len]),
    }
}

fn reduce_axis1_band(
    packed: FloatValues<'_>,
    row_len: usize,
    row_start: usize,
    dst: &mut [f64],
    average: bool,
) {
    let mut acc = FastExactAcc::new();
    for (offset, slot) in dst.iter_mut().enumerate() {
        acc.reset();
        push_row(&mut acc, packed, (row_start + offset) * row_len, row_len);
        *slot = acc.finish_value(average);
    }
}

fn reduce_axis1_serial_checked(
    packed: FloatValues<'_>,
    plan: Lanes,
    average: bool,
    out: &mut [f64],
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let mut acc = FastExactAcc::new();
    let mut work = 0_usize;
    for (row, slot) in out.iter_mut().enumerate() {
        if work == 0 || work + plan.len >= control::CHECK_INTERVAL {
            check()?;
            work = 0;
        }
        work += plan.len;
        acc.reset();
        push_row(&mut acc, packed, row * plan.len, plan.len);
        *slot = acc.finish_value(average);
    }
    Ok(())
}

fn reduce_axis1_checked(
    packed: FloatValues<'_>,
    plan: Lanes,
    average: bool,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    check()?;
    let total = plan.count.saturating_mul(plan.len);
    let lanes = parallel::array_lanes(total, MIN_PARALLEL_LEN);
    let mut out = vec![0.0_f64; plan.count];
    if lanes <= 1 {
        reduce_axis1_serial_checked(packed, plan, average, &mut out, check)?;
    } else {
        let band_rows = (lanes * PARALLEL_BAND_PER_LANE)
            .div_ceil(plan.len.max(1))
            .max(lanes);
        parallel::for_each_chunk_mut_checked(&mut out, lanes, 1, band_rows, check, |row0, dst| {
            reduce_axis1_band(packed, plan.len, row0, dst, average);
        })?;
    }
    Ok(out)
}

#[inline]
pub(super) fn add_row_f64(accs: &mut [FastExactAcc], row: &[f64]) {
    if all_finite_f64(row) {
        for (acc, &value) in accs.iter_mut().zip(row) {
            acc.add_finite(value);
        }
    } else {
        for (acc, &value) in accs.iter_mut().zip(row) {
            if value.is_finite() {
                acc.add_finite(value);
            } else {
                acc.record_nonfinite(value);
            }
        }
    }
}

#[inline]
pub(super) fn add_row_f32(accs: &mut [FastExactAcc], row: &[f32]) {
    for (acc, &raw) in accs.iter_mut().zip(row) {
        let value = f64::from(raw);
        if value.is_finite() {
            acc.add_finite(value);
        } else {
            acc.record_nonfinite(value);
        }
    }
}

fn reduce_axis0_strip_f64(
    values: &[f64],
    rows: usize,
    cols: usize,
    c0: usize,
    dst: &mut [f64],
    average: bool,
) {
    let cw = dst.len();
    let mut accs = [FastExactAcc::new(); AXIS0_STRIP];
    for row_block in (0..rows).step_by(CARRY_BLOCK) {
        let row_end = (row_block + CARRY_BLOCK).min(rows);
        for row in row_block..row_end {
            let slice = &values[row * cols + c0..row * cols + c0 + cw];
            add_row_f64(&mut accs[..cw], slice);
        }
        for acc in &mut accs[..cw] {
            acc.count += row_end - row_block;
            acc.carry_propagate();
        }
    }
    for (slot, acc) in dst.iter_mut().zip(&mut accs[..cw]) {
        *slot = acc.finish_value(average);
    }
}

fn reduce_axis0_strip_f32(
    values: &[f32],
    rows: usize,
    cols: usize,
    c0: usize,
    dst: &mut [f64],
    average: bool,
) {
    let cw = dst.len();
    let mut accs = [FastExactAcc::new(); AXIS0_STRIP];
    for row_block in (0..rows).step_by(CARRY_BLOCK) {
        let row_end = (row_block + CARRY_BLOCK).min(rows);
        for row in row_block..row_end {
            let slice = &values[row * cols + c0..row * cols + c0 + cw];
            add_row_f32(&mut accs[..cw], slice);
        }
        for acc in &mut accs[..cw] {
            acc.count += row_end - row_block;
            acc.carry_propagate();
        }
    }
    for (slot, acc) in dst.iter_mut().zip(&mut accs[..cw]) {
        *slot = acc.finish_value(average);
    }
}

fn reduce_axis0_band(
    packed: FloatValues<'_>,
    rows: usize,
    cols: usize,
    col_start: usize,
    dst: &mut [f64],
    average: bool,
) {
    for c_off in (0..dst.len()).step_by(AXIS0_STRIP) {
        let cw = AXIS0_STRIP.min(dst.len() - c_off);
        let sub_dst = &mut dst[c_off..c_off + cw];
        match packed {
            FloatValues::Float64(values) => {
                reduce_axis0_strip_f64(values, rows, cols, col_start + c_off, sub_dst, average);
            }
            FloatValues::Float32(values) => {
                reduce_axis0_strip_f32(values, rows, cols, col_start + c_off, sub_dst, average);
            }
        }
    }
}

fn reduce_axis0_serial_checked(
    packed: FloatValues<'_>,
    plan: Lanes,
    average: bool,
    out: &mut [f64],
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let mut work = 0_usize;
    for c0 in (0..plan.count).step_by(AXIS0_STRIP) {
        let cw = AXIS0_STRIP.min(plan.count - c0);
        let ops = cw * plan.len;
        if work == 0 || work + ops >= control::CHECK_INTERVAL {
            check()?;
            work = 0;
        }
        work += ops;
        reduce_axis0_band(
            packed,
            plan.len,
            plan.stride,
            c0,
            &mut out[c0..c0 + cw],
            average,
        );
    }
    Ok(())
}

fn reduce_axis0_checked(
    packed: FloatValues<'_>,
    plan: Lanes,
    average: bool,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    check()?;
    let total = plan.count.saturating_mul(plan.len);
    let lanes = parallel::array_lanes(total, MIN_PARALLEL_LEN);
    let mut out = vec![0.0_f64; plan.count];
    if lanes <= 1 {
        reduce_axis0_serial_checked(packed, plan, average, &mut out, check)?;
    } else {
        let band_cols = (lanes * PARALLEL_BAND_PER_LANE)
            .div_ceil(plan.len.max(1))
            .max(AXIS0_STRIP * lanes);
        parallel::for_each_chunk_mut_checked(
            &mut out,
            lanes,
            AXIS0_STRIP,
            band_cols,
            check,
            |col0, dst| reduce_axis0_band(packed, plan.len, plan.stride, col0, dst, average),
        )?;
    }
    Ok(out)
}

pub(super) fn reduce_dense_exact(
    packed: FloatValues<'_>,
    plan: Lanes,
    operation: Reduction,
    check: Option<&mut dyn FnMut() -> Result<()>>,
) -> Result<NativeArray> {
    #[cfg(test)]
    super::axis::FAST_EXACT_HITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let average = matches!(operation, Reduction::Mean);
    let shape = plan.shape[..plan.rank].to_vec();
    let values = if let Some(cb) = check {
        let vals = run_checked_geometry(packed, plan, average, cb)?;
        return control::finish(NativeArray::from_f64(vals, shape, None), cb);
    } else {
        run_unchecked_geometry(packed, plan, average)
    };
    NativeArray::from_f64(values, shape, None)
}

fn run_checked_geometry(
    packed: FloatValues<'_>,
    plan: Lanes,
    average: bool,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    if plan.count == 1 && plan.stride == 1 {
        return Ok(vec![reduce_all_checked(packed, average, check)?]);
    }
    if plan.stride == 1 {
        return reduce_axis1_checked(packed, plan, average, check);
    }
    reduce_axis0_checked(packed, plan, average, check)
}

fn run_unchecked_geometry(packed: FloatValues<'_>, plan: Lanes, average: bool) -> Vec<f64> {
    if plan.count == 1 && plan.stride == 1 {
        return vec![reduce_all_unchecked(packed, average)];
    }
    let total_elems = plan.count.saturating_mul(plan.len);
    let lanes = parallel::array_lanes(total_elems, MIN_PARALLEL_LEN);
    let mut out = vec![0.0_f64; plan.count];
    if plan.stride == 1 {
        parallel::for_each_chunk_mut(&mut out, lanes, 1, |row_start, dst| {
            reduce_axis1_band(packed, plan.len, row_start, dst, average);
        });
    } else {
        parallel::for_each_chunk_mut(&mut out, lanes, AXIS0_STRIP, |col_start, dst| {
            reduce_axis0_band(packed, plan.len, plan.stride, col_start, dst, average);
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::reduction::exact::fixtures::CASES;

    #[test]
    fn fast_exact_acc_matches_all_independent_rounding_fixtures() {
        for (case, &(inputs, sum_bits, mean_bits)) in CASES.iter().enumerate() {
            let values: Vec<f64> = inputs.iter().map(|&b| f64::from_bits(b)).collect();
            let mut acc = FastExactAcc::new();
            acc.push_slice_f64(&values);
            let exact = acc.flush_exact_sum();
            assert_eq!(exact.sum().unwrap().to_bits(), sum_bits, "sum case {case}");
            assert_eq!(
                exact.mean().unwrap().to_bits(),
                mean_bits,
                "mean case {case}"
            );
        }
    }

    #[test]
    fn fast_exact_acc_preserves_high_limb_carries_subnormals_and_nonfinite() {
        let mut large = vec![f64::MAX; 65_536];
        large.extend(std::iter::repeat_n(-f64::MAX, 65_535));
        let mut acc = reduce_all_f64_parallel(&large, 4);
        assert_eq!(
            acc.flush_exact_sum().sum().unwrap().to_bits(),
            f64::MAX.to_bits()
        );

        let tiny = f64::from_bits(1);
        let mut neg_tiny = FastExactAcc::new();
        neg_tiny.push_slice_f64(&[-tiny]);
        assert_eq!(
            neg_tiny.flush_exact_sum().sum().unwrap().to_bits(),
            (-tiny).to_bits()
        );

        let mut inf_cancel = FastExactAcc::new();
        inf_cancel.push_slice_f64(&[1.0, f64::INFINITY, f64::NEG_INFINITY]);
        assert_eq!(
            inf_cancel.flush_exact_sum().sum().unwrap().to_bits(),
            0x7ff8_0000_0000_0000
        );
    }
}
