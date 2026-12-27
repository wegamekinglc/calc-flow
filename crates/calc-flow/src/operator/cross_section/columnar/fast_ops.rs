//! Zero-allocation, SIMD-friendly slice evaluators for every columnar
//! cross-section primitive, shared across batch threads and stream morsels.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use datafusion::arrow::{
    array::{Array, ArrayRef, BooleanArray, Float64Array, NullBufferBuilder, UInt64Array},
    buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer},
    record_batch::RecordBatch,
};

#[path = "fast_ops_fused.rs"]
mod fused;

use super::{
    CompiledCrossSectionSpec, CompiledEvaluation, groups,
    parallel::{
        GROUP_BATCH, MeanSink, fill_group_means_slice, scalar_group_mean_nullable, west_mean_batch,
    },
};
use crate::{
    Result,
    operator::cross_section::{
        CompiledCrossSectionOutput, NullPlacement, RankTieMethod, SortDirection,
        StatisticAccumulator, apply_statistic, operator_error, regression_residual_pairs,
        statistic_transform, winsorized_value,
    },
};

#[derive(Clone, Copy)]
struct FloatSlice<'a> {
    values: &'a [f64],
    nulls: Option<&'a NullBuffer>,
}

impl<'a> FloatSlice<'a> {
    fn from_array(col: &'a Float64Array) -> Self {
        Self {
            values: col.values(),
            nulls: col.nulls().filter(|n| n.null_count() > 0),
        }
    }

    #[inline]
    fn is_null(self, row: usize) -> bool {
        self.nulls.is_some_and(|n| !n.is_valid(row))
    }
}

#[inline]
fn pack_flags_eq2(chunk: [u8; 8]) -> u8 {
    u8::from(chunk[0] == 2)
        | (u8::from(chunk[1] == 2) << 1)
        | (u8::from(chunk[2] == 2) << 2)
        | (u8::from(chunk[3] == 2) << 3)
        | (u8::from(chunk[4] == 2) << 4)
        | (u8::from(chunk[5] == 2) << 5)
        | (u8::from(chunk[6] == 2) << 6)
        | (u8::from(chunk[7] == 2) << 7)
}

struct BoolSink {
    vals: Vec<u8>,
    nulls: Option<NullBufferBuilder>,
    len: usize,
    cap: usize,
}

impl BoolSink {
    fn with_capacity(cap: usize) -> Self {
        Self {
            vals: Vec::with_capacity(cap.div_ceil(8)),
            nulls: None,
            len: 0,
            cap,
        }
    }

    #[inline]
    fn push_bit(&mut self, value: bool) {
        let bit = self.len & 7;
        if bit == 0 {
            self.vals.push(u8::from(value));
        } else if value {
            *self.vals.last_mut().expect("active byte") |= 1_u8 << bit;
        }
        self.len += 1;
    }

    fn push_all_null(&mut self, count: usize) {
        let filled = self.len;
        let builder = self.nulls.get_or_insert_with(|| {
            let mut b = NullBufferBuilder::new(self.cap);
            b.append_n_non_nulls(filled);
            b
        });
        builder.append_n_nulls(count);
        let new_len = self.len + count;
        self.vals.resize(new_len.div_ceil(8), 0);
        self.len = new_len;
    }

    fn push_dense_flags(&mut self, flags: &[u8]) {
        if let Some(builder) = &mut self.nulls {
            builder.append_n_non_nulls(flags.len());
        }
        let mut rest = flags;
        if (self.len & 7) != 0 {
            let align = (8 - (self.len & 7)).min(rest.len());
            for &flag in &rest[..align] {
                self.push_bit(flag == 2);
            }
            rest = &rest[align..];
        }
        let (chunks, tail) = rest.as_chunks::<8>();
        self.vals.extend(chunks.iter().copied().map(pack_flags_eq2));
        self.len += chunks.len() * 8;
        for &flag in tail {
            self.push_bit(flag == 2);
        }
    }

    fn push_nullable_flags(&mut self, flags: &[u8]) {
        let filled = self.len;
        let builder = self.nulls.get_or_insert_with(|| {
            let mut b = NullBufferBuilder::new(self.cap);
            b.append_n_non_nulls(filled);
            b
        });
        for &flag in flags {
            builder.append(flag != 0);
            let bit = self.len & 7;
            if bit == 0 {
                self.vals.push(u8::from(flag == 2));
            } else if flag == 2 {
                *self.vals.last_mut().expect("active byte") |= 1_u8 << bit;
            }
            self.len += 1;
        }
    }

    fn finish(mut self) -> ArrayRef {
        let nulls = self.nulls.as_mut().and_then(NullBufferBuilder::finish);
        let values = BooleanBuffer::new(Buffer::from_vec(self.vals), 0, self.len);
        Arc::new(BooleanArray::new(values, nulls))
    }
}

fn finish_float_sink(sink: MeanSink) -> ArrayRef {
    let (values, nulls) = sink.finish();
    Arc::new(Float64Array::new(ScalarBuffer::from(values), nulls))
}

#[inline]
fn float_col(input: &RecordBatch, index: usize) -> &Float64Array {
    input
        .column(index)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("columnar cross-section operands are Float64")
}

#[allow(
    clippy::cast_precision_loss,
    reason = "matches StatisticAccumulator::add exact Float64 count conversion"
)]
fn west_mean_m2_batch<const N: usize>(
    slices: [&[f64]; N],
    len: usize,
) -> Option<([f64; N], [f64; N])> {
    let slices = slices.map(|slice| &slice[..len]);
    let mut means = [0.0_f64; N];
    let mut m2s = [0.0_f64; N];
    for k in 0..len {
        let count = (k + 1) as f64;
        for ((mean, m2), slice) in means.iter_mut().zip(&mut m2s).zip(slices) {
            let v = slice[k];
            let delta = v - *mean;
            *mean += delta / count;
            *m2 += delta * (v - *mean);
        }
    }
    let finite = means.iter().all(|v| v.is_finite()) && m2s.iter().all(|v| v.is_finite());
    finite.then_some((means, m2s))
}

#[derive(Clone, Copy)]
struct MomentSpec {
    min_samples: u64,
    ddof: u8,
    zscore: bool,
}

fn accumulate_slice<const VARIANCE: bool>(
    src: FloatSlice<'_>,
    range: &Range<usize>,
) -> StatisticAccumulator {
    let mut acc = StatisticAccumulator::default();
    if let Some(validity) = src.nulls {
        for (off, &v) in src.values[range.clone()].iter().enumerate() {
            if validity.is_valid(range.start + off) && !v.is_nan() {
                acc.add::<VARIANCE>(v);
            }
        }
    } else {
        for &v in &src.values[range.clone()] {
            if !v.is_nan() {
                acc.add::<VARIANCE>(v);
            }
        }
    }
    acc
}

fn emit_scalar_moment_group(
    src: FloatSlice<'_>,
    range: &Range<usize>,
    spec: MomentSpec,
    sink: &mut MeanSink,
) {
    let acc = if spec.zscore {
        accumulate_slice::<true>(src, range)
    } else {
        accumulate_slice::<false>(src, range)
    };
    let transform = statistic_transform(acc, spec.min_samples, spec.ddof, spec.zscore);
    for (off, &v) in src.values[range.clone()].iter().enumerate() {
        if src.is_null(range.start + off) {
            sink.push_nulls(1);
        } else if v.is_nan() {
            sink.push_value(f64::NAN, 1);
        } else {
            sink.push_option(transform(v), 1);
        }
    }
}

fn emit_demean_batch<const N: usize>(
    values: &[f64],
    ranges: &[Range<usize>],
    len: usize,
    spec: MomentSpec,
    sink: &mut MeanSink,
) {
    let slices: [&[f64]; N] = std::array::from_fn(|i| &values[ranges[i].clone()]);
    if let Some(means) = west_mean_batch::<N>(slices, len) {
        if (len as u64) >= spec.min_samples {
            for (slice, mean) in slices.into_iter().zip(means) {
                sink.push_slice_mapped(slice, |v| v - mean);
            }
        } else {
            sink.push_nulls(len * N);
        }
        return;
    }
    let src = FloatSlice {
        values,
        nulls: None,
    };
    for range in &ranges[..N] {
        emit_scalar_moment_group(src, range, spec, sink);
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "matches statistic_transform exact Float64 divisor conversion"
)]
fn emit_zscore_one(
    slice: &[f64],
    mean: f64,
    m2: f64,
    divisor: u64,
    min_samples: u64,
    sink: &mut MeanSink,
) {
    let len = slice.len();
    let stddev = if divisor > 0 {
        (m2 / divisor as f64).sqrt()
    } else {
        0.0
    };
    if (len as u64) < min_samples || stddev == 0.0 {
        sink.push_nulls(len);
    } else if stddev.is_nan() {
        sink.push_value(f64::NAN, len);
    } else {
        sink.push_slice_mapped(slice, |v| (v - mean) / stddev);
    }
}

fn emit_zscore_batch<const N: usize>(
    values: &[f64],
    ranges: &[Range<usize>],
    len: usize,
    spec: MomentSpec,
    sink: &mut MeanSink,
) {
    let slices: [&[f64]; N] = std::array::from_fn(|i| &values[ranges[i].clone()]);
    let Some((means, m2s)) = west_mean_m2_batch::<N>(slices, len) else {
        let src = FloatSlice {
            values,
            nulls: None,
        };
        for range in &ranges[..N] {
            emit_scalar_moment_group(src, range, spec, sink);
        }
        return;
    };
    let divisor = (len as u64).saturating_sub(u64::from(spec.ddof));
    for i in 0..N {
        emit_zscore_one(slices[i], means[i], m2s[i], divisor, spec.min_samples, sink);
    }
}

fn flush_moment_batch(
    values: &[f64],
    ranges: &[Range<usize>],
    spec: MomentSpec,
    sink: &mut MeanSink,
) {
    let src = FloatSlice {
        values,
        nulls: None,
    };
    let mut pos = 0;
    while pos < ranges.len() {
        let len = ranges[pos].len();
        let can_batch = len >= 2
            && pos + GROUP_BATCH <= ranges.len()
            && ranges[pos..pos + GROUP_BATCH]
                .iter()
                .all(|r| r.len() == len);
        if can_batch {
            if spec.zscore {
                emit_zscore_batch::<GROUP_BATCH>(values, &ranges[pos..], len, spec, sink);
            } else {
                emit_demean_batch::<GROUP_BATCH>(values, &ranges[pos..], len, spec, sink);
            }
            pos += GROUP_BATCH;
        } else {
            emit_scalar_moment_group(src, &ranges[pos], spec, sink);
            pos += 1;
        }
    }
}

fn eval_moment_nullable(
    src: FloatSlice<'_>,
    times: &[i64],
    range: &Range<usize>,
    spec: MomentSpec,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let mut sink = MeanSink::with_capacity(range.len());
    for (idx, rel) in groups(&times[range.clone()]).enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let abs = (range.start + rel.start)..(range.start + rel.end);
        emit_scalar_moment_group(src, &abs, spec, &mut sink);
    }
    Ok(finish_float_sink(sink))
}

fn eval_moment_slice(
    column: &Float64Array,
    times: &[i64],
    range: Range<usize>,
    spec: MomentSpec,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let src = FloatSlice::from_array(column);
    if src.nulls.is_some() {
        return eval_moment_nullable(src, times, &range, spec, check);
    }
    let mut sink = MeanSink::with_capacity(range.len());
    let mut pending: [Range<usize>; GROUP_BATCH] = std::array::from_fn(|_| 0..0);
    let mut count = 0;
    let mut flushed = 0_usize;
    for rel in groups(&times[range.clone()]) {
        pending[count] = (range.start + rel.start)..(range.start + rel.end);
        count += 1;
        if count == GROUP_BATCH {
            if flushed.is_multiple_of(64) {
                check()?;
            }
            flush_moment_batch(src.values, &pending, spec, &mut sink);
            count = 0;
            flushed += 1;
        }
    }
    if count > 0 {
        flush_moment_batch(src.values, &pending[..count], spec, &mut sink);
    }
    Ok(finish_float_sink(sink))
}

fn emit_mean_fill_group(
    values: &[f64],
    validity: &NullBuffer,
    range: &Range<usize>,
    min_samples: u64,
    sink: &mut MeanSink,
) {
    let fill = scalar_group_mean_nullable(values, validity, range, min_samples);
    for (off, &v) in values[range.clone()].iter().enumerate() {
        if validity.is_valid(range.start + off) {
            sink.push_value(v, 1);
        } else {
            sink.push_option(fill, 1);
        }
    }
}

fn eval_mean_fill_slice(
    col_ref: &ArrayRef,
    column: &Float64Array,
    times: &[i64],
    range: Range<usize>,
    min_samples: u64,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    if column.null_count() == 0 {
        return Ok(if range.start == 0 && range.end == column.len() {
            Arc::clone(col_ref)
        } else {
            col_ref.slice(range.start, range.len())
        });
    }
    let validity = column.nulls().expect("nullable column has null buffer");
    let values = column.values();
    let mut sink = MeanSink::with_capacity(range.len());
    for (idx, rel) in groups(&times[range.clone()]).enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let abs = (range.start + rel.start)..(range.start + rel.end);
        emit_mean_fill_group(values, validity, &abs, min_samples, &mut sink);
    }
    Ok(finish_float_sink(sink))
}

#[allow(
    clippy::cast_precision_loss,
    reason = "matches regression_running_mean exact Float64 count conversion"
)]
fn west_pair_means_batch<const N: usize>(
    xs: [&[f64]; N],
    ys: [&[f64]; N],
    len: usize,
) -> Option<([f64; N], [f64; N])> {
    let mut mx = std::array::from_fn(|i| xs[i][0]);
    let mut my = std::array::from_fn(|i| ys[i][0]);
    for k in 1..len {
        let count = (k + 1) as f64;
        for i in 0..N {
            mx[i] += (xs[i][k] - mx[i]) / count;
            my[i] += (ys[i][k] - my[i]) / count;
        }
    }
    let ok = mx.iter().all(|v| v.is_finite()) && my.iter().all(|v| v.is_finite());
    ok.then_some((mx, my))
}

struct ResidualBatchStats<const N: usize> {
    sq: [f64; N],
    cross: [f64; N],
    x_spread: [f64; N],
    y_spread: [f64; N],
}

fn west_pair_moments_batch<const N: usize>(
    xs: [&[f64]; N],
    ys: [&[f64]; N],
    mx: [f64; N],
    my: [f64; N],
    len: usize,
) -> ResidualBatchStats<N> {
    let mut sq = [0.0_f64; N];
    let mut cross = [0.0_f64; N];
    let mut x_spread = [0.0_f64; N];
    let mut y_spread = [0.0_f64; N];
    for k in 0..len {
        for i in 0..N {
            let cx = xs[i][k] - mx[i];
            let cy = ys[i][k] - my[i];
            sq[i] += cx * cx;
            cross[i] += cx * cy;
            x_spread[i] = x_spread[i].max(cx.abs());
            y_spread[i] = y_spread[i].max(cy.abs());
        }
    }
    ResidualBatchStats {
        sq,
        cross,
        x_spread,
        y_spread,
    }
}

fn emit_residual_scalar_f64(
    x: FloatSlice<'_>,
    y: FloatSlice<'_>,
    range: &Range<usize>,
    min_samples: u64,
    sink: &mut MeanSink,
) {
    let mut pairs = Vec::with_capacity(range.len());
    for off in 0..range.len() {
        let row = range.start + off;
        let ok = !x.is_null(row)
            && !x.values[row].is_nan()
            && !y.is_null(row)
            && !y.values[row].is_nan();
        pairs.push(ok.then_some((x.values[row], y.values[row])));
    }
    for v in regression_residual_pairs(pairs, min_samples) {
        sink.push_option(v, 1);
    }
}

fn residual_slope_valid(sq: f64, cross: f64, x_spread: f64, y_spread: f64) -> Option<f64> {
    let cross_scale = x_spread * y_spread;
    if sq < f64::MIN_POSITIVE
        || !sq.is_finite()
        || !cross.is_finite()
        || (x_spread > 0.0 && y_spread > 0.0 && cross_scale < f64::MIN_POSITIVE)
    {
        return None;
    }
    let slope = cross / sq;
    slope.is_finite().then_some(slope)
}

fn emit_residual_batch<const N: usize>(
    x_vals: &[f64],
    y_vals: &[f64],
    ranges: &[Range<usize>],
    len: usize,
    min_samples: u64,
    sink: &mut MeanSink,
) {
    let xs: [&[f64]; N] = std::array::from_fn(|i| &x_vals[ranges[i].clone()]);
    let ys: [&[f64]; N] = std::array::from_fn(|i| &y_vals[ranges[i].clone()]);
    let x_src = FloatSlice {
        values: x_vals,
        nulls: None,
    };
    let y_src = FloatSlice {
        values: y_vals,
        nulls: None,
    };
    let Some((mx, my)) = west_pair_means_batch::<N>(xs, ys, len) else {
        for r in &ranges[..N] {
            emit_residual_scalar_f64(x_src, y_src, r, min_samples, sink);
        }
        return;
    };
    if (len as u64) < min_samples {
        sink.push_nulls(len * N);
        return;
    }
    let st = west_pair_moments_batch::<N>(xs, ys, mx, my, len);
    for i in 0..N {
        if let Some(slope) =
            residual_slope_valid(st.sq[i], st.cross[i], st.x_spread[i], st.y_spread[i])
        {
            let mxi = mx[i];
            let myi = my[i];
            sink.push_zip_mapped(xs[i], ys[i], |x, y| y - myi - slope * (x - mxi));
        } else {
            emit_residual_scalar_f64(x_src, y_src, &ranges[i], min_samples, sink);
        }
    }
}

fn flush_residual_batch(
    x_vals: &[f64],
    y_vals: &[f64],
    ranges: &[Range<usize>],
    min_samples: u64,
    sink: &mut MeanSink,
) {
    let x_src = FloatSlice {
        values: x_vals,
        nulls: None,
    };
    let y_src = FloatSlice {
        values: y_vals,
        nulls: None,
    };
    let mut pos = 0;
    while pos < ranges.len() {
        let len = ranges[pos].len();
        let can_batch = len >= 2
            && pos + GROUP_BATCH <= ranges.len()
            && ranges[pos..pos + GROUP_BATCH]
                .iter()
                .all(|r| r.len() == len);
        if can_batch {
            emit_residual_batch::<GROUP_BATCH>(
                x_vals,
                y_vals,
                &ranges[pos..],
                len,
                min_samples,
                sink,
            );
            pos += GROUP_BATCH;
        } else {
            emit_residual_scalar_f64(x_src, y_src, &ranges[pos], min_samples, sink);
            pos += 1;
        }
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "matches residual_column UInt64 predictor Float64 conversion"
)]
fn eval_residual_u64_slice(
    x_col: &UInt64Array,
    y_col: &Float64Array,
    times: &[i64],
    range: Range<usize>,
    min_samples: u64,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let x_vals = x_col.values();
    let x_nulls = x_col.nulls().filter(|n| n.null_count() > 0);
    let y = FloatSlice::from_array(y_col);
    let mut sink = MeanSink::with_capacity(range.len());
    for (idx, rel) in groups(&times[range.clone()]).enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let mut pairs = Vec::with_capacity(rel.len());
        for off in 0..rel.len() {
            let row = range.start + rel.start + off;
            let ok = x_nulls.is_none_or(|n| n.is_valid(row))
                && !y.is_null(row)
                && !y.values[row].is_nan();
            pairs.push(ok.then_some((x_vals[row] as f64, y.values[row])));
        }
        for v in regression_residual_pairs(pairs, min_samples) {
            sink.push_option(v, 1);
        }
    }
    Ok(finish_float_sink(sink))
}

fn eval_residual_nullable(
    x: FloatSlice<'_>,
    y: FloatSlice<'_>,
    times: &[i64],
    range: &Range<usize>,
    min_samples: u64,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let mut sink = MeanSink::with_capacity(range.len());
    for (idx, rel) in groups(&times[range.clone()]).enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let abs = (range.start + rel.start)..(range.start + rel.end);
        emit_residual_scalar_f64(x, y, &abs, min_samples, &mut sink);
    }
    Ok(finish_float_sink(sink))
}

fn eval_residual_dense(
    x_vals: &[f64],
    y_vals: &[f64],
    times: &[i64],
    range: Range<usize>,
    min_samples: u64,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let mut sink = MeanSink::with_capacity(range.len());
    let mut pending: [Range<usize>; GROUP_BATCH] = std::array::from_fn(|_| 0..0);
    let mut count = 0;
    let mut flushed = 0_usize;
    for rel in groups(&times[range.clone()]) {
        pending[count] = (range.start + rel.start)..(range.start + rel.end);
        count += 1;
        if count == GROUP_BATCH {
            if flushed.is_multiple_of(64) {
                check()?;
            }
            flush_residual_batch(x_vals, y_vals, &pending, min_samples, &mut sink);
            count = 0;
            flushed += 1;
        }
    }
    if count > 0 {
        flush_residual_batch(x_vals, y_vals, &pending[..count], min_samples, &mut sink);
    }
    Ok(finish_float_sink(sink))
}

fn eval_residual_slice(
    input: &RecordBatch,
    times: &[i64],
    range: Range<usize>,
    cols: (usize, usize),
    min_samples: u64,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let y_col = float_col(input, cols.0);
    if let Some(x_u64) = input.column(cols.1).as_any().downcast_ref::<UInt64Array>() {
        return eval_residual_u64_slice(x_u64, y_col, times, range, min_samples, check);
    }
    let x = FloatSlice::from_array(float_col(input, cols.1));
    let y = FloatSlice::from_array(y_col);
    if x.nulls.is_some() || y.nulls.is_some() {
        return eval_residual_nullable(x, y, times, &range, min_samples, check);
    }
    eval_residual_dense(x.values, y.values, times, range, min_samples, check)
}

fn interpolate_infinite(lower: f64, upper: f64) -> Option<f64> {
    if lower == f64::NEG_INFINITY {
        return Some(if upper == f64::INFINITY {
            f64::NAN
        } else {
            f64::NEG_INFINITY
        });
    }
    (upper == f64::INFINITY).then_some(f64::INFINITY)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "matches indexed_quantile exact Type-7 quantile index conversion"
)]
fn interpolate_quantile(lower: f64, upper: f64, scaled: f64, lo_idx: usize, hi_idx: usize) -> f64 {
    if lo_idx == hi_idx || lower.to_bits() == upper.to_bits() {
        return lower;
    }
    if let Some(value) = interpolate_infinite(lower, upper) {
        return value;
    }
    let fraction = scaled - lo_idx as f64;
    lower + fraction * (upper - lower)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "validated probability bounds quantile indices to slice length"
)]
fn select_one_quantile(scratch: &mut [f64], n: usize, offset: usize, p: f64) -> (f64, usize) {
    let scaled = p * (n - 1) as f64;
    let lo = scaled.floor() as usize;
    let hi = scaled.ceil() as usize;
    let rel_lo = lo - offset;
    scratch.select_nth_unstable_by(rel_lo, f64::total_cmp);
    let lower = scratch[rel_lo];
    let upper = if hi > lo {
        *scratch[hi - offset..]
            .iter()
            .min_by(|a, b| a.total_cmp(b))
            .expect("upper index within slice")
    } else {
        lower
    };
    (interpolate_quantile(lower, upper, scaled, lo, hi), lo)
}

fn quickselect_quantile_pair(scratch: &mut [f64], lower_p: f64, upper_p: f64) -> (f64, f64) {
    let n = scratch.len();
    let (lo_bound, lo_idx) = select_one_quantile(scratch, n, 0, lower_p);
    let (hi_bound, _) = select_one_quantile(&mut scratch[lo_idx..], n, lo_idx, upper_p);
    (lo_bound, hi_bound)
}

#[derive(Clone, Copy)]
struct WinsorSpec {
    min_samples: u64,
    lower: f64,
    upper: f64,
}

fn collect_non_nan(src: FloatSlice<'_>, range: &Range<usize>, scratch: &mut Vec<f64>) -> bool {
    scratch.clear();
    let slice = &src.values[range.clone()];
    let mut has_missing = false;
    if let Some(validity) = src.nulls {
        for (off, &v) in slice.iter().enumerate() {
            if validity.is_valid(range.start + off) && !v.is_nan() {
                scratch.push(v);
            } else {
                has_missing = true;
            }
        }
    } else {
        for &v in slice {
            if v.is_nan() {
                has_missing = true;
            } else {
                scratch.push(v);
            }
        }
    }
    has_missing
}

fn emit_winsorize_group(
    src: FloatSlice<'_>,
    range: &Range<usize>,
    spec: WinsorSpec,
    scratch: &mut Vec<f64>,
    sink: &mut MeanSink,
) {
    let has_missing = collect_non_nan(src, range, scratch);
    let bounds = ((scratch.len() as u64) >= spec.min_samples)
        .then(|| quickselect_quantile_pair(scratch, spec.lower, spec.upper));
    let slice = &src.values[range.clone()];
    if !has_missing && let Some((lo, hi)) = bounds {
        sink.push_slice_mapped(slice, |v| winsorized_value(v, lo, hi));
        return;
    }
    for (off, &v) in slice.iter().enumerate() {
        if src.is_null(range.start + off) {
            sink.push_nulls(1);
        } else if v.is_nan() {
            sink.push_value(v, 1);
        } else {
            sink.push_option(bounds.map(|(lo, hi)| winsorized_value(v, lo, hi)), 1);
        }
    }
}

fn eval_winsorize_slice(
    column: &Float64Array,
    times: &[i64],
    range: Range<usize>,
    spec: WinsorSpec,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let src = FloatSlice::from_array(column);
    let mut sink = MeanSink::with_capacity(range.len());
    let mut scratch = Vec::with_capacity(first_group_len(&times[range.clone()]));
    for (idx, rel) in groups(&times[range.clone()]).enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let abs = (range.start + rel.start)..(range.start + rel.end);
        emit_winsorize_group(src, &abs, spec, &mut scratch, &mut sink);
    }
    Ok(finish_float_sink(sink))
}

const RADIX_MIN_LEN: usize = 1024;

#[inline]
fn f64_total_key(v: f64) -> u64 {
    let bits = v.to_bits();
    let mask = (bits.cast_signed() >> 63).cast_unsigned() | (1_u64 << 63);
    bits ^ mask
}

#[inline]
fn f64_from_total_key(key: u64) -> f64 {
    let mask = ((!key).cast_signed() >> 63).cast_unsigned() | (1_u64 << 63);
    f64::from_bits(key ^ mask)
}

fn first_group_len(times: &[i64]) -> usize {
    let Some(&first) = times.first() else {
        return 0;
    };
    times.partition_point(|&t| t == first)
}

fn collect_valid_key_pairs(
    src: FloatSlice<'_>,
    range: &Range<usize>,
    pairs: &mut Vec<(u64, u32)>,
) -> (usize, bool) {
    pairs.clear();
    let slice = &src.values[range.clone()];
    let mut null_count = 0_usize;
    let mut has_nan = false;
    if let Some(validity) = src.nulls {
        for (off, &v) in slice.iter().enumerate() {
            if !validity.is_valid(range.start + off) {
                null_count += 1;
            } else if v.is_nan() {
                has_nan = true;
            } else {
                pairs.push((
                    f64_total_key(v),
                    u32::try_from(off).expect("group fits u32"),
                ));
            }
        }
    } else {
        for (off, &v) in slice.iter().enumerate() {
            if v.is_nan() {
                has_nan = true;
            } else {
                pairs.push((
                    f64_total_key(v),
                    u32::try_from(off).expect("group fits u32"),
                ));
            }
        }
    }
    (null_count, has_nan)
}

fn compute_byte_histograms(pairs: &[(u64, u32)]) -> [[u32; 256]; 8] {
    let mut counts = [[0_u32; 256]; 8];
    for &(key, _) in pairs {
        for (pass, hist) in counts.iter_mut().enumerate() {
            hist[((key >> (pass * 8)) & 0xff) as usize] += 1;
        }
    }
    counts
}

fn radix_scatter_pass(src: &[(u64, u32)], dst: &mut [(u64, u32)], hist: &[u32; 256], shift: usize) {
    let mut offsets = [0_usize; 256];
    let mut sum = 0_usize;
    for (slot, &count) in offsets.iter_mut().zip(hist) {
        *slot = sum;
        sum += count as usize;
    }
    for &item in src {
        let bucket = ((item.0 >> shift) & 0xff) as usize;
        let pos = offsets[bucket];
        dst[pos] = item;
        offsets[bucket] = pos + 1;
    }
}

fn radix_sort_key_pairs(pairs: &mut [(u64, u32)], scratch: &mut Vec<(u64, u32)>) {
    let len = pairs.len();
    let counts = compute_byte_histograms(pairs);
    let first_key = pairs[0].0;
    scratch.resize(len, (0, 0));
    let mut in_scratch = false;
    for (pass, hist) in counts.iter().enumerate() {
        let shift = pass * 8;
        let first_byte = ((first_key >> shift) & 0xff) as usize;
        if hist[first_byte] as usize == len {
            continue;
        }
        if in_scratch {
            radix_scatter_pass(&scratch[..len], pairs, hist, shift);
        } else {
            radix_scatter_pass(pairs, &mut scratch[..len], hist, shift);
        }
        in_scratch = !in_scratch;
    }
    if in_scratch {
        pairs.copy_from_slice(&scratch[..len]);
    }
}

fn sort_key_pairs(pairs: &mut [(u64, u32)], scratch: &mut Vec<(u64, u32)>, stable_rows: bool) {
    if pairs.windows(2).all(|w| w[0].0 <= w[1].0) {
        return;
    }
    if pairs.len() < RADIX_MIN_LEN {
        if stable_rows {
            pairs.sort_unstable_by_key(|&(k, r)| (k, r));
        } else {
            pairs.sort_unstable_by_key(|&(k, _)| k);
        }
        return;
    }
    radix_sort_key_pairs(pairs, scratch);
}

#[inline]
fn rank_value(positions: Range<usize>, method: RankTieMethod) -> f64 {
    let first = f64::from(u32::try_from(positions.start + 1).unwrap_or(u32::MAX));
    let last = f64::from(u32::try_from(positions.end).unwrap_or(u32::MAX));
    match method {
        RankTieMethod::Average => first.midpoint(last),
        RankTieMethod::Min => first,
        RankTieMethod::Max => last,
    }
}

#[derive(Clone, Copy)]
struct RankSpec {
    direction: SortDirection,
    method: RankTieMethod,
    placement: NullPlacement,
    min_samples: u64,
    percentile: bool,
}

fn write_sorted_ranks(pairs: &[(u64, u32)], spec: RankSpec, null_count: usize, out: &mut [f64]) {
    let valid = pairs.len();
    let leading = usize::from(spec.placement == NullPlacement::First) * null_count;
    let ordered = valid + usize::from(spec.placement != NullPlacement::Exclude) * null_count;
    let desc = spec.direction == SortDirection::Descending;
    let mut start = 0;
    while start < valid {
        let key = pairs[start].0;
        let mut end = start + 1;
        while end < valid && pairs[end].0 == key {
            end += 1;
        }
        let pos = if desc {
            (valid - end + leading)..(valid - start + leading)
        } else {
            (start + leading)..(end + leading)
        };
        let value = apply_statistic(
            rank_value(pos, spec.method),
            valid,
            spec.min_samples,
            ordered,
            spec.percentile,
        )
        .expect("caller checked valid >= min_samples");
        for &(_, row) in &pairs[start..end] {
            out[row as usize] = value;
        }
        start = end;
    }
}

fn compute_null_rank(spec: RankSpec, valid: usize, null_count: usize) -> Option<f64> {
    let ordered = valid + usize::from(spec.placement != NullPlacement::Exclude) * null_count;
    let range = match spec.placement {
        NullPlacement::Exclude => return None,
        NullPlacement::First => 0..null_count,
        NullPlacement::Last => valid..ordered,
    };
    apply_statistic(
        rank_value(range, spec.method),
        valid,
        spec.min_samples,
        ordered,
        spec.percentile,
    )
}

fn emit_rank_nullable(
    src: FloatSlice<'_>,
    range: &Range<usize>,
    pairs: &[(u64, u32)],
    null_count: usize,
    spec: RankSpec,
    sink: &mut MeanSink,
) {
    let meets_min = (pairs.len() as u64) >= spec.min_samples;
    let null_rank = compute_null_rank(spec, pairs.len(), null_count);
    let mut vals = vec![0.0_f64; range.len()];
    if meets_min {
        write_sorted_ranks(pairs, spec, null_count, &mut vals);
    }
    for (off, &v) in src.values[range.clone()].iter().enumerate() {
        if src.is_null(range.start + off) {
            sink.push_option(null_rank, 1);
        } else if v.is_nan() {
            sink.push_value(f64::NAN, 1);
        } else if meets_min {
            sink.push_value(vals[off], 1);
        } else {
            sink.push_nulls(1);
        }
    }
}

fn emit_rank_group(
    src: FloatSlice<'_>,
    range: &Range<usize>,
    pairs: &[(u64, u32)],
    missing: (usize, bool),
    spec: RankSpec,
    sink: &mut MeanSink,
) {
    let (null_count, has_nan) = missing;
    let meets_min = (pairs.len() as u64) >= spec.min_samples;
    if meets_min && null_count == 0 && !has_nan {
        let out = sink.alloc_dense_slice(range.len());
        write_sorted_ranks(pairs, spec, 0, out);
        return;
    }
    emit_rank_nullable(src, range, pairs, null_count, spec, sink);
}

fn eval_rank_slice(
    column: &Float64Array,
    times: &[i64],
    range: Range<usize>,
    spec: RankSpec,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let src = FloatSlice::from_array(column);
    let mut sink = MeanSink::with_capacity(range.len());
    let mut pairs = Vec::with_capacity(first_group_len(&times[range.clone()]));
    let mut scratch = Vec::new();
    for (idx, rel) in groups(&times[range.clone()]).enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let abs = (range.start + rel.start)..(range.start + rel.end);
        let missing = collect_valid_key_pairs(src, &abs, &mut pairs);
        if (pairs.len() as u64) >= spec.min_samples {
            sort_key_pairs(&mut pairs, &mut scratch, false);
        }
        emit_rank_group(src, &abs, &pairs, missing, spec, &mut sink);
    }
    Ok(finish_float_sink(sink))
}

#[derive(Clone, Copy)]
struct TopBottomSpec {
    count: u64,
    include_ties: bool,
    min_samples: u64,
    top: bool,
}

fn mark_selection_ties(pairs: &[(u64, u32)], pivot: u64, top: bool, flags: &mut [u8]) {
    for &(key, row) in pairs {
        let keep = if top { key >= pivot } else { key <= pivot };
        if keep {
            flags[row as usize] = 2;
        }
    }
}

fn mark_selected_pairs(pairs: &mut [(u64, u32)], k: usize, spec: TopBottomSpec, flags: &mut [u8]) {
    if spec.include_ties {
        pairs.select_nth_unstable_by_key(k - 1, |&(key, _)| if spec.top { !key } else { key });
        mark_selection_ties(pairs, pairs[k - 1].0, spec.top, flags);
    } else {
        pairs.select_nth_unstable_by_key(k - 1, |&(key, row)| {
            (if spec.top { !key } else { key }, row)
        });
        for &(_, row) in &pairs[..k] {
            flags[row as usize] = 2;
        }
    }
}

fn fill_selection_flags(
    pairs: &mut [(u64, u32)],
    spec: TopBottomSpec,
    len: usize,
    flags: &mut Vec<u8>,
) {
    flags.clear();
    flags.resize(len, 0);
    let k = usize::try_from(spec.count).unwrap_or(usize::MAX);
    let base_flag = if k >= pairs.len() { 2 } else { 1 };
    for &(_, row) in pairs.iter() {
        flags[row as usize] = base_flag;
    }
    if k > 0 && k < pairs.len() {
        mark_selected_pairs(pairs, k, spec, flags);
    }
}

fn eval_selection_slice(
    column: &Float64Array,
    times: &[i64],
    range: Range<usize>,
    spec: TopBottomSpec,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let src = FloatSlice::from_array(column);
    let mut sink = BoolSink::with_capacity(range.len());
    let cap = first_group_len(&times[range.clone()]);
    let mut pairs = Vec::with_capacity(cap);
    let mut flags = Vec::with_capacity(cap);
    for (idx, rel) in groups(&times[range.clone()]).enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let abs = (range.start + rel.start)..(range.start + rel.end);
        let (null_count, has_nan) = collect_valid_key_pairs(src, &abs, &mut pairs);
        if (pairs.len() as u64) < spec.min_samples {
            sink.push_all_null(abs.len());
            continue;
        }
        fill_selection_flags(&mut pairs, spec, abs.len(), &mut flags);
        if null_count == 0 && !has_nan {
            sink.push_dense_flags(&flags);
        } else {
            sink.push_nullable_flags(&flags);
        }
    }
    Ok(sink.finish())
}

#[allow(
    clippy::cast_precision_loss,
    reason = "fraction selection uses the Float64 rank domain"
)]
fn fill_fraction_flags(
    pairs: &[(u64, u32)],
    fraction: f64,
    top: bool,
    len: usize,
    flags: &mut Vec<u8>,
) {
    flags.clear();
    flags.resize(len, 0);
    let valid = pairs.len();
    let valid_f = valid as f64;
    let mut start = 0;
    while start < valid {
        let key = pairs[start].0;
        let mut end = start + 1;
        while end < valid && pairs[end].0 == key {
            end += 1;
        }
        let pos = if top {
            (valid - end)..(valid - start)
        } else {
            start..end
        };
        let avg = rank_value(pos, RankTieMethod::Average);
        let flag = if avg / valid_f <= fraction { 2 } else { 1 };
        for &(_, row) in &pairs[start..end] {
            flags[row as usize] = flag;
        }
        start = end;
    }
}

#[derive(Clone, Copy)]
struct FractionSpec {
    fraction: f64,
    top: bool,
    min_samples: u64,
}

fn eval_fraction_slice(
    column: &Float64Array,
    times: &[i64],
    range: Range<usize>,
    spec: FractionSpec,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let src = FloatSlice::from_array(column);
    let mut sink = BoolSink::with_capacity(range.len());
    let cap = first_group_len(&times[range.clone()]);
    let mut pairs = Vec::with_capacity(cap);
    let mut scratch = Vec::new();
    let mut flags = Vec::with_capacity(cap);
    for (idx, rel) in groups(&times[range.clone()]).enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let abs = (range.start + rel.start)..(range.start + rel.end);
        let (null_count, has_nan) = collect_valid_key_pairs(src, &abs, &mut pairs);
        if (pairs.len() as u64) < spec.min_samples {
            sink.push_all_null(abs.len());
            continue;
        }
        sort_key_pairs(&mut pairs, &mut scratch, false);
        fill_fraction_flags(&pairs, spec.fraction, spec.top, abs.len(), &mut flags);
        if null_count == 0 && !has_nan {
            sink.push_dense_flags(&flags);
        } else {
            sink.push_nullable_flags(&flags);
        }
    }
    Ok(sink.finish())
}

fn eval_single_order_output(
    column: &Float64Array,
    times: &[i64],
    range: Range<usize>,
    evaluation: &CompiledEvaluation,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    match *evaluation {
        CompiledEvaluation::Rank {
            direction,
            tie_method,
            null_placement,
            min_samples,
        }
        | CompiledEvaluation::Percentile {
            direction,
            tie_method,
            null_placement,
            min_samples,
        } => {
            let spec = RankSpec {
                direction,
                method: tie_method,
                placement: null_placement,
                min_samples,
                percentile: matches!(evaluation, CompiledEvaluation::Percentile { .. }),
            };
            eval_rank_slice(column, times, range, spec, check)
        }
        CompiledEvaluation::Winsorize {
            min_samples,
            lower,
            upper,
        } => eval_winsorize_slice(
            column,
            times,
            range,
            WinsorSpec {
                min_samples,
                lower,
                upper,
            },
            check,
        ),
        CompiledEvaluation::TopSelection {
            count,
            include_ties,
            min_samples,
        }
        | CompiledEvaluation::BottomSelection {
            count,
            include_ties,
            min_samples,
        } => {
            let spec = TopBottomSpec {
                count,
                include_ties,
                min_samples,
                top: matches!(evaluation, CompiledEvaluation::TopSelection { .. }),
            };
            eval_selection_slice(column, times, range, spec, check)
        }
        CompiledEvaluation::FractionSelection {
            fraction,
            top,
            min_samples,
        } => eval_fraction_slice(
            column,
            times,
            range,
            FractionSpec {
                fraction,
                top,
                min_samples,
            },
            check,
        ),
        _ => unreachable!("non-order evaluation routed to order evaluator"),
    }
}

fn eval_single_output(
    input: &RecordBatch,
    times: &[i64],
    range: Range<usize>,
    output: &CompiledCrossSectionOutput,
    check: &impl Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let col = float_col(input, output.input_index);
    match output.evaluation {
        CompiledEvaluation::Mean { min_samples } => {
            let (vals, nulls) = fill_group_means_slice(
                col.values(),
                col.nulls(),
                times,
                range,
                min_samples,
                check,
            )?;
            Ok(Arc::new(Float64Array::new(ScalarBuffer::from(vals), nulls)))
        }
        CompiledEvaluation::Moment { min_samples, ddof } => eval_moment_slice(
            col,
            times,
            range,
            MomentSpec {
                min_samples,
                ddof,
                zscore: false,
            },
            check,
        ),
        CompiledEvaluation::ZScore { min_samples, ddof } => eval_moment_slice(
            col,
            times,
            range,
            MomentSpec {
                min_samples,
                ddof,
                zscore: true,
            },
            check,
        ),
        CompiledEvaluation::MeanFill { min_samples } => eval_mean_fill_slice(
            input.column(output.input_index),
            col,
            times,
            range,
            min_samples,
            check,
        ),
        CompiledEvaluation::Residual { min_samples } => eval_residual_slice(
            input,
            times,
            range,
            (
                output.input_index,
                output.independent_index.expect("regression predictor"),
            ),
            min_samples,
            check,
        ),
        _ => eval_single_order_output(col, times, range, &output.evaluation, check),
    }
}

pub(super) enum ColumnGroup {
    Moment {
        input_index: usize,
        outputs: Vec<usize>,
    },
    Order {
        input_index: usize,
        outputs: Vec<usize>,
    },
    Residual {
        output_idx: usize,
    },
}

pub(super) fn group_outputs(compiled: &CompiledCrossSectionSpec) -> Vec<ColumnGroup> {
    let mut moments: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut orders: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut groups_out = Vec::new();
    for (idx, output) in compiled.outputs.iter().enumerate() {
        match output.evaluation {
            CompiledEvaluation::Mean { .. }
            | CompiledEvaluation::Moment { .. }
            | CompiledEvaluation::ZScore { .. }
            | CompiledEvaluation::MeanFill { .. } => {
                moments.entry(output.input_index).or_default().push(idx);
            }
            CompiledEvaluation::Residual { .. } => {
                groups_out.push(ColumnGroup::Residual { output_idx: idx });
            }
            _ => {
                orders.entry(output.input_index).or_default().push(idx);
            }
        }
    }
    for (input_index, outputs) in moments {
        groups_out.push(ColumnGroup::Moment {
            input_index,
            outputs,
        });
    }
    for (input_index, outputs) in orders {
        groups_out.push(ColumnGroup::Order {
            input_index,
            outputs,
        });
    }
    groups_out
}

#[allow(clippy::too_many_arguments, reason = "internal column-group dispatch")]
fn eval_fused_or_single(
    input: &RecordBatch,
    times: &[i64],
    range: Range<usize>,
    compiled: &CompiledCrossSectionSpec,
    input_index: usize,
    outputs: &[usize],
    is_moment: bool,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<(usize, ArrayRef)>> {
    if let &[only] = outputs {
        let arr = eval_single_output(input, times, range, &compiled.outputs[only], check)?;
        return Ok(vec![(only, arr)]);
    }
    let specs: Vec<(usize, &CompiledCrossSectionOutput)> = outputs
        .iter()
        .map(|&idx| (idx, &compiled.outputs[idx]))
        .collect();
    if is_moment {
        fused::eval_fused_moment_group(input, times, range, input_index, &specs, check)
    } else {
        fused::eval_fused_order_group(input, times, range, input_index, &specs, check)
    }
}

fn eval_column_group(
    input: &RecordBatch,
    times: &[i64],
    range: Range<usize>,
    compiled: &CompiledCrossSectionSpec,
    group: &ColumnGroup,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<(usize, ArrayRef)>> {
    match group {
        ColumnGroup::Residual { output_idx } => {
            let arr =
                eval_single_output(input, times, range, &compiled.outputs[*output_idx], check)?;
            Ok(vec![(*output_idx, arr)])
        }
        ColumnGroup::Moment {
            input_index,
            outputs,
        } => eval_fused_or_single(
            input,
            times,
            range,
            compiled,
            *input_index,
            outputs,
            true,
            check,
        ),
        ColumnGroup::Order {
            input_index,
            outputs,
        } => eval_fused_or_single(
            input,
            times,
            range,
            compiled,
            *input_index,
            outputs,
            false,
            check,
        ),
    }
}

fn eval_groups_parallel(
    input: &RecordBatch,
    times: &[i64],
    range: &Range<usize>,
    compiled: &CompiledCrossSectionSpec,
    col_groups: &[ColumnGroup],
    workers: usize,
) -> Result<Vec<Vec<(usize, ArrayRef)>>> {
    let lanes = workers.min(col_groups.len()).max(1);
    let chunk = col_groups.len().div_ceil(lanes);
    std::thread::scope(|scope| {
        let handles: Vec<_> = col_groups
            .chunks(chunk)
            .map(|slice| {
                let r = range.clone();
                scope.spawn(move || {
                    let mut out = Vec::new();
                    for group in slice {
                        out.extend(eval_column_group(
                            input,
                            times,
                            r.clone(),
                            compiled,
                            group,
                            &|| Ok(()),
                        )?);
                    }
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(operator_error(
                        "cross_section",
                        "cross-section column-group worker panicked",
                    ))
                })
            })
            .collect()
    })
}

fn eval_groups_serial(
    input: &RecordBatch,
    times: &[i64],
    range: &Range<usize>,
    compiled: &CompiledCrossSectionSpec,
    col_groups: &[ColumnGroup],
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<Vec<(usize, ArrayRef)>>> {
    col_groups
        .iter()
        .map(|group| eval_column_group(input, times, range.clone(), compiled, group, check))
        .collect()
}

/// Evaluates all compiled cross-section outputs for one timestamp-aligned
/// slice, optionally parallelizing independent column groups across `workers`.
pub(super) fn eval_slice_columns_with_workers(
    input: &RecordBatch,
    times: &[i64],
    range: Range<usize>,
    compiled: &CompiledCrossSectionSpec,
    workers: usize,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<ArrayRef>> {
    let col_groups = group_outputs(compiled);
    let batches = if workers >= 2 && col_groups.len() >= 2 {
        eval_groups_parallel(input, times, &range, compiled, &col_groups, workers)?
    } else {
        eval_groups_serial(input, times, &range, compiled, &col_groups, check)?
    };
    let mut slots: Vec<Option<ArrayRef>> = vec![None; compiled.outputs.len()];
    for batch in batches {
        for (idx, arr) in batch {
            slots[idx] = Some(arr);
        }
    }
    Ok(slots
        .into_iter()
        .map(|slot| slot.expect("every cross-section output slot filled"))
        .collect())
}

/// Evaluates all compiled cross-section outputs for one timestamp-aligned slice.
pub(super) fn eval_slice_columns(
    input: &RecordBatch,
    times: &[i64],
    range: Range<usize>,
    compiled: &CompiledCrossSectionSpec,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<ArrayRef>> {
    eval_slice_columns_with_workers(input, times, range, compiled, 1, check)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::{
        array::{Array, ArrayRef, BooleanArray, Float64Array},
        datatypes::Schema,
        record_batch::RecordBatch,
    };

    use super::BoolSink;

    #[test]
    fn bool_sink_packs_aligned_unaligned_and_nullable_flags_identically() {
        let mut sink = BoolSink::with_capacity(40);
        let first = [2_u8, 1, 2];
        let dense: Vec<u8> = (0..25).map(|i| if i % 3 == 0 { 2 } else { 1 }).collect();
        let nullable = [0_u8, 1, 2, 0, 2];
        sink.push_dense_flags(&first);
        sink.push_dense_flags(&dense);
        sink.push_all_null(3);
        sink.push_nullable_flags(&nullable);

        let arr = sink.finish();
        let bools = arr.as_any().downcast_ref::<BooleanArray>().unwrap();
        let expected: Vec<Option<bool>> = first
            .iter()
            .chain(&dense)
            .map(|&f| Some(f == 2))
            .chain(std::iter::repeat_n(None, 3))
            .chain(nullable.iter().map(|&f| (f != 0).then_some(f == 2)))
            .collect();
        assert_eq!(bools.len(), expected.len());
        for (idx, exp) in expected.iter().enumerate() {
            let actual = (!bools.is_null(idx)).then(|| bools.value(idx));
            assert_eq!(actual, *exp, "idx={idx}");
        }
    }

    #[test]
    fn f64_total_key_roundtrips_and_radix_sort_matches_total_cmp_stably() {
        use super::{f64_from_total_key, f64_total_key, sort_key_pairs};

        let special = [
            f64::NEG_INFINITY,
            -f64::MAX,
            -10.5,
            -1.0,
            -f64::MIN_POSITIVE,
            -0.0,
            0.0,
            f64::MIN_POSITIVE,
            1.0,
            10.5,
            f64::MAX,
            f64::INFINITY,
        ];
        for (i, &v) in special.iter().enumerate() {
            let key = f64_total_key(v);
            assert_eq!(f64_from_total_key(key).to_bits(), v.to_bits());
            if i > 0 {
                assert!(f64_total_key(special[i - 1]) < key);
            }
        }

        // Wide universe (2048 >= 1024) exercises LSD radix sort with ties & constant bytes.
        let values: Vec<f64> = (0..2048_u32)
            .map(|i| match i % 17 {
                0 => -0.0,
                1 => 0.0,
                2 => f64::NEG_INFINITY,
                3 => f64::INFINITY,
                _ => 100.0 + f64::from((i.wrapping_mul(37)) % 53) * 0.25,
            })
            .collect();
        let mut expected: Vec<(f64, u32)> = values
            .iter()
            .enumerate()
            .map(|(r, &v)| (v, u32::try_from(r).unwrap()))
            .collect();
        expected.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

        let mut pairs: Vec<(u64, u32)> = values
            .iter()
            .enumerate()
            .map(|(r, &v)| (f64_total_key(v), u32::try_from(r).unwrap()))
            .collect();
        let mut scratch = Vec::new();
        sort_key_pairs(&mut pairs, &mut scratch, true);
        let actual: Vec<(f64, u32)> = pairs
            .iter()
            .map(|&(k, r)| (f64_from_total_key(k), r))
            .collect();
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(&expected) {
            assert_eq!(a.0.to_bits(), e.0.to_bits());
            assert_eq!(a.1, e.1);
        }
    }

    fn build_wide_fused_batch(rows: usize) -> (Arc<Schema>, crate::Batch) {
        use datafusion::arrow::array::{StringArray, TimestampMicrosecondArray, UInt64Array};
        use datafusion::arrow::datatypes::{DataType, Field, TimeUnit};

        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("entity", DataType::Utf8, false),
            Field::new("seq", DataType::UInt64, false),
            Field::new("x", DataType::Float64, true),
            Field::new("y", DataType::Float64, false),
        ]));
        let ts = vec![1_000_i64; rows];
        let entities: Vec<String> = (0..rows).map(|i| format!("E{i:06}")).collect();
        let seq: Vec<u64> = (0..rows).map(|i| u64::try_from(i).unwrap()).collect();
        let x_vals: Vec<Option<f64>> = (0..rows)
            .map(|i| match i % 41 {
                0 => None,
                1 => Some(f64::NAN),
                2 => Some(-0.0),
                3 => Some(0.0),
                _ => Some(f64::from(u32::try_from((i * 19) % 127).unwrap()) * 0.5 - 30.0),
            })
            .collect();
        let y_vals: Vec<f64> = (0..rows)
            .map(|i| f64::from(u32::try_from((i * 29) % 97).unwrap()) * 0.25 + 1.0)
            .collect();
        let record = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(ts).with_timezone("UTC")) as ArrayRef,
                Arc::new(StringArray::from_iter_values(
                    entities.iter().map(String::as_str),
                )),
                Arc::new(UInt64Array::from(seq)),
                Arc::new(Float64Array::from(x_vals)),
                Arc::new(Float64Array::from(y_vals)),
            ],
        )
        .unwrap();
        (
            schema,
            crate::Batch::table(vec![record], crate::BatchMetadata::default()).unwrap(),
        )
    }

    fn assert_col_bit_exact(col_a: &ArrayRef, col_b: &ArrayRef, idx: usize) {
        if let (Some(fa), Some(fb)) = (
            col_a.as_any().downcast_ref::<Float64Array>(),
            col_b.as_any().downcast_ref::<Float64Array>(),
        ) {
            for r in 0..fa.len() {
                assert_eq!(fa.is_null(r), fb.is_null(r), "out={idx} row={r}");
                if !fa.is_null(r) {
                    assert_eq!(
                        fa.value(r).to_bits(),
                        fb.value(r).to_bits(),
                        "out={idx} row={r} a={} b={}",
                        fa.value(r),
                        fb.value(r)
                    );
                }
            }
        } else {
            let ba = col_a.as_any().downcast_ref::<BooleanArray>().unwrap();
            let bb = col_b.as_any().downcast_ref::<BooleanArray>().unwrap();
            assert_eq!(ba, bb, "out={idx}");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn fused_order_and_moment_groups_and_wide_parallel_match_unfused_bits() {
        use std::collections::BTreeMap;

        use datafusion::arrow::compute::concat_batches;
        use serde_json::json;

        use crate::{
            BatchOperator, BatchOperatorContext, CancellationToken, CrossSectionOperator,
            CrossSectionSpec, JsonMap, RunContext,
        };

        let (schema, input) = build_wide_fused_batch(36_000);
        let outputs = vec![
            json!({"kind":"mean","primitive_version":1,"input":"x","output":"x_mean","min_samples":2}),
            json!({"kind":"demean","primitive_version":1,"input":"x","output":"x_demean","min_samples":2}),
            json!({"kind":"zscore","primitive_version":1,"input":"x","output":"x_z","min_samples":2,"ddof":1}),
            json!({"kind":"mean_fill","primitive_version":1,"input":"x","output":"x_fill","min_samples":2}),
            json!({"kind":"mean","primitive_version":1,"input":"y","output":"y_mean","min_samples":2}),
            json!({"kind":"demean","primitive_version":1,"input":"y","output":"y_demean","min_samples":2}),
            json!({"kind":"zscore","primitive_version":1,"input":"y","output":"y_z","min_samples":2,"ddof":1}),
            json!({"kind":"mean_fill","primitive_version":1,"input":"y","output":"y_fill","min_samples":2}),
            json!({"kind":"rank","primitive_version":1,"input":"x","output":"x_rk","direction":"descending","tie_method":"average","null_placement":"last","min_samples":2}),
            json!({"kind":"percentile","primitive_version":1,"input":"x","output":"x_pct","direction":"ascending","tie_method":"min","null_placement":"exclude","min_samples":2}),
            json!({"kind":"winsorize","primitive_version":1,"input":"x","output":"x_win","lower":0.05,"upper":0.95,"min_samples":2}),
            json!({"kind":"top","primitive_version":1,"input":"x","output":"x_top_ties","count":500,"include_ties":true,"min_samples":2}),
            json!({"kind":"top","primitive_version":1,"input":"x","output":"x_top_noties","count":500,"include_ties":false,"min_samples":2}),
            json!({"kind":"bottom","primitive_version":1,"input":"x","output":"x_bot_ties","count":500,"include_ties":true,"min_samples":2}),
            json!({"kind":"bottom","primitive_version":1,"input":"x","output":"x_bot_noties","count":500,"include_ties":false,"min_samples":2}),
            json!({"kind":"top_quantile","primitive_version":1,"input":"x","output":"x_frac","fraction":0.2,"min_samples":2}),
        ];
        let make_spec = |outs: Vec<serde_json::Value>| -> CrossSectionSpec {
            serde_json::from_value(json!({
                "configuration_version": 1,
                "state_layout_version": 1,
                "partition_by": [],
                "grouping": {"kind": "exact_time"},
                "entity_by": ["entity"],
                "event_time": "ts",
                "sequence_by": ["seq"],
                "outputs": outs,
                "allowed_lateness_micros": 0,
                "late_policy": {"kind": "error", "scope": "envelope"},
                "value_policy": "nan_exclude_preserve_v1"
            }))
            .unwrap()
        };
        let mut fused_op =
            CrossSectionOperator::new("cs", Arc::clone(&schema), make_spec(outputs.clone()))
                .unwrap();
        let run = RunContext::new(JsonMap::new(), None, CancellationToken::new()).unwrap();
        let fused_out = fused_op
            .process(
                &BTreeMap::from([("input".into(), input.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap();
        let ft = fused_out["output"].table_payload().unwrap();
        let fused_rec = concat_batches(ft.schema(), ft.batches()).unwrap();

        for (idx, out_json) in outputs.into_iter().enumerate() {
            let mut single_op =
                CrossSectionOperator::new("cs", Arc::clone(&schema), make_spec(vec![out_json]))
                    .unwrap();
            let single_out = single_op
                .process(
                    &BTreeMap::from([("input".into(), input.clone())]),
                    &BatchOperatorContext { run: &run },
                )
                .await
                .unwrap();
            let st = single_out["output"].table_payload().unwrap();
            let single_rec = concat_batches(st.schema(), st.batches()).unwrap();
            assert_col_bit_exact(fused_rec.column(5 + idx), single_rec.column(5), idx);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn wide_period_and_non_periodic_parallel_canonical_verify() {
        use datafusion::arrow::{
            array::{StringArray, TimestampMicrosecondArray, UInt64Array},
            datatypes::{DataType, Field, TimeUnit},
        };
        use serde_json::json;

        use crate::{CrossSectionOperator, CrossSectionSpec};

        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("entity", DataType::Utf8, false),
            Field::new("seq", DataType::UInt64, false),
            Field::new("x", DataType::Float64, false),
        ]));
        let spec: CrossSectionSpec = serde_json::from_value(json!({
            "configuration_version": 1,
            "state_layout_version": 1,
            "partition_by": [],
            "grouping": {"kind": "exact_time"},
            "entity_by": ["entity"],
            "event_time": "ts",
            "sequence_by": ["seq"],
            "outputs": [{"kind":"mean","primitive_version":1,"input":"x","output":"m","min_samples":1}],
            "allowed_lateness_micros": 0,
            "late_policy": {"kind": "error", "scope": "envelope"},
            "value_policy": "nan_exclude_preserve_v1"
        }))
        .unwrap();
        let op = CrossSectionOperator::new("cs", Arc::clone(&schema), spec).unwrap();

        // Period = 512 (> old 128 cap!), total = 131_584 >= MIN_PERIODIC_VERIFY_ROWS.
        let period = 512_usize;
        let ticks = 257_usize;
        let rows = period * ticks;
        let mut ts = Vec::with_capacity(rows);
        let mut ent = Vec::with_capacity(rows);
        let mut seq = Vec::with_capacity(rows);
        let names: Vec<String> = (0..period).map(|e| format!("S{e:04}")).collect();
        for t in 0..ticks {
            for (e, name) in names.iter().enumerate() {
                ts.push(i64::try_from(t).unwrap() * 10);
                ent.push(name.as_str());
                seq.push(u64::try_from(t * period + e).unwrap());
            }
        }
        let wide_rec = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(ts).with_timezone("UTC")) as ArrayRef,
                Arc::new(StringArray::from(ent)),
                Arc::new(UInt64Array::from(seq)),
                Arc::new(Float64Array::from(vec![1.0; rows])),
            ],
        )
        .unwrap();
        assert!(
            super::super::parallel::try_canonical_batch_parallel(&[wide_rec], &op.compiled)
                .is_some()
        );

        // Non-periodic canonical (variable entities per tick) >= 131_072 rows.
        let np_rows = 132_000_usize;
        let mut np_ts = Vec::with_capacity(np_rows);
        let mut np_ent = Vec::with_capacity(np_rows);
        let mut np_seq = Vec::with_capacity(np_rows);
        let mut cur_t = 0_i64;
        let mut rem = 3_usize;
        let mut pos_in_t = 0_usize;
        for i in 0..np_rows {
            if pos_in_t == rem {
                cur_t += 1;
                rem = 2 + (usize::try_from(cur_t).unwrap() % 5);
                pos_in_t = 0;
            }
            np_ts.push(cur_t);
            np_ent.push(names[pos_in_t].as_str());
            np_seq.push(u64::try_from(i).unwrap());
            pos_in_t += 1;
        }
        let np_rec = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(np_ts).with_timezone("UTC")) as ArrayRef,
                Arc::new(StringArray::from(np_ent)),
                Arc::new(UInt64Array::from(np_seq)),
                Arc::new(Float64Array::from(vec![1.0; np_rows])),
            ],
        )
        .unwrap();
        assert!(
            super::super::parallel::try_canonical_batch_parallel(&[np_rec], &op.compiled).is_some()
        );
    }
}
