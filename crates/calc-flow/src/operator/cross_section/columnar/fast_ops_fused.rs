//! Fused same-column order and moment cross-section evaluators.
//!
//! Outputs sharing one `input_index` reuse a single `(key, row)` collect+sort
//! pass (for order operations) or a single West running-moment pass (for
//! `Mean`, `Moment`, `ZScore`, and `MeanFill`), keeping bit-exact parity.

use std::{ops::Range, sync::Arc};

use datafusion::arrow::{array::ArrayRef, record_batch::RecordBatch};

use super::super::{
    CompiledEvaluation, groups,
    parallel::{GROUP_BATCH, MeanSink, west_mean_batch},
};
use super::{
    BoolSink, FloatSlice, FractionSpec, RankSpec, TopBottomSpec, WinsorSpec, accumulate_slice,
    collect_valid_key_pairs, emit_rank_group, emit_zscore_one, f64_from_total_key,
    fill_fraction_flags, finish_float_sink, first_group_len, float_col, interpolate_quantile,
    sort_key_pairs, west_mean_m2_batch,
};
use crate::{
    Result,
    operator::cross_section::{
        CompiledCrossSectionOutput, StatisticAccumulator, statistic_transform, winsorized_value,
    },
};

enum OrderSink {
    Rank(RankSpec, MeanSink),
    Winsor(WinsorSpec, MeanSink),
    Selection(TopBottomSpec, BoolSink),
    Fraction(FractionSpec, BoolSink),
}

impl OrderSink {
    fn from_evaluation(evaluation: &CompiledEvaluation, cap: usize) -> Self {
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
            } => Self::Rank(
                RankSpec {
                    direction,
                    method: tie_method,
                    placement: null_placement,
                    min_samples,
                    percentile: matches!(evaluation, CompiledEvaluation::Percentile { .. }),
                },
                MeanSink::with_capacity(cap),
            ),
            CompiledEvaluation::Winsorize {
                min_samples,
                lower,
                upper,
            } => Self::Winsor(
                WinsorSpec {
                    min_samples,
                    lower,
                    upper,
                },
                MeanSink::with_capacity(cap),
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
            } => Self::Selection(
                TopBottomSpec {
                    count,
                    include_ties,
                    min_samples,
                    top: matches!(evaluation, CompiledEvaluation::TopSelection { .. }),
                },
                BoolSink::with_capacity(cap),
            ),
            CompiledEvaluation::FractionSelection {
                fraction,
                top,
                min_samples,
            } => Self::Fraction(
                FractionSpec {
                    fraction,
                    top,
                    min_samples,
                },
                BoolSink::with_capacity(cap),
            ),
            _ => unreachable!("non-order evaluation routed to fused order sink"),
        }
    }

    const fn min_samples(&self) -> u64 {
        match self {
            Self::Rank(spec, _) => spec.min_samples,
            Self::Winsor(spec, _) => spec.min_samples,
            Self::Selection(spec, _) => spec.min_samples,
            Self::Fraction(spec, _) => spec.min_samples,
        }
    }

    const fn needs_tie_break(&self) -> bool {
        matches!(self, Self::Selection(spec, _) if !spec.include_ties)
    }

    fn finish(self) -> ArrayRef {
        match self {
            Self::Rank(_, sink) | Self::Winsor(_, sink) => finish_float_sink(sink),
            Self::Selection(_, sink) | Self::Fraction(_, sink) => sink.finish(),
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "validated probability bounds quantile indices to sorted pair length"
)]
fn sorted_quantile(pairs: &[(u64, u32)], p: f64) -> f64 {
    let n = pairs.len();
    let scaled = p * (n - 1) as f64;
    let lo = scaled.floor() as usize;
    let hi = scaled.ceil() as usize;
    let lower = f64_from_total_key(pairs[lo].0);
    let upper = f64_from_total_key(pairs[hi].0);
    interpolate_quantile(lower, upper, scaled, lo, hi)
}

fn emit_winsor_from_sorted(
    src: FloatSlice<'_>,
    range: &Range<usize>,
    pairs: &[(u64, u32)],
    missing: (usize, bool),
    spec: WinsorSpec,
    sink: &mut MeanSink,
) {
    let bounds = ((pairs.len() as u64) >= spec.min_samples).then(|| {
        (
            sorted_quantile(pairs, spec.lower),
            sorted_quantile(pairs, spec.upper),
        )
    });
    let slice = &src.values[range.clone()];
    if missing.0 == 0
        && !missing.1
        && let Some((lo, hi)) = bounds
    {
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

fn mark_sorted_top_flags(pairs: &[(u64, u32)], k: usize, include_ties: bool, flags: &mut [u8]) {
    let n = pairs.len();
    let cut = n - k;
    let pivot = pairs[cut].0;
    if include_ties {
        let start = pairs[..cut].partition_point(|&(key, _)| key < pivot);
        for &(_, row) in &pairs[start..] {
            flags[row as usize] = 2;
        }
        return;
    }
    let tie_start = pairs[..cut].partition_point(|&(key, _)| key < pivot);
    let tie_end = cut + pairs[cut..].partition_point(|&(key, _)| key == pivot);
    let rem = k - (n - tie_end);
    for &(_, row) in &pairs[tie_end..] {
        flags[row as usize] = 2;
    }
    for &(_, row) in &pairs[tie_start..tie_start + rem] {
        flags[row as usize] = 2;
    }
}

fn mark_sorted_bottom_flags(pairs: &[(u64, u32)], k: usize, include_ties: bool, flags: &mut [u8]) {
    let end = if include_ties {
        let pivot = pairs[k - 1].0;
        k + pairs[k..].partition_point(|&(key, _)| key == pivot)
    } else {
        k
    };
    for &(_, row) in &pairs[..end] {
        flags[row as usize] = 2;
    }
}

fn fill_sorted_selection_flags(
    pairs: &[(u64, u32)],
    spec: TopBottomSpec,
    len: usize,
    flags: &mut Vec<u8>,
) {
    flags.clear();
    flags.resize(len, 0);
    let k = usize::try_from(spec.count).unwrap_or(usize::MAX);
    if k >= pairs.len() {
        for &(_, row) in pairs {
            flags[row as usize] = 2;
        }
        return;
    }
    for &(_, row) in pairs {
        flags[row as usize] = 1;
    }
    if k == 0 {
        return;
    }
    if spec.top {
        mark_sorted_top_flags(pairs, k, spec.include_ties, flags);
    } else {
        mark_sorted_bottom_flags(pairs, k, spec.include_ties, flags);
    }
}

fn emit_bool_sink_flags(
    out: &mut BoolSink,
    pairs_len: usize,
    min_samples: u64,
    group_len: usize,
    dense: bool,
    flags: &mut Vec<u8>,
    fill: impl FnOnce(&mut Vec<u8>),
) {
    if (pairs_len as u64) < min_samples {
        out.push_all_null(group_len);
        return;
    }
    fill(flags);
    push_bool_flags(out, flags, dense);
}

fn emit_order_sink_group(
    sink: &mut OrderSink,
    src: FloatSlice<'_>,
    range: &Range<usize>,
    pairs: &[(u64, u32)],
    missing: (usize, bool),
    flags: &mut Vec<u8>,
) {
    let dense = missing.0 == 0 && !missing.1;
    match sink {
        OrderSink::Rank(spec, out) => emit_rank_group(src, range, pairs, missing, *spec, out),
        OrderSink::Winsor(spec, out) => {
            emit_winsor_from_sorted(src, range, pairs, missing, *spec, out);
        }
        OrderSink::Selection(spec, out) => emit_bool_sink_flags(
            out,
            pairs.len(),
            spec.min_samples,
            range.len(),
            dense,
            flags,
            |f| fill_sorted_selection_flags(pairs, *spec, range.len(), f),
        ),
        OrderSink::Fraction(spec, out) => emit_bool_sink_flags(
            out,
            pairs.len(),
            spec.min_samples,
            range.len(),
            dense,
            flags,
            |f| fill_fraction_flags(pairs, spec.fraction, spec.top, range.len(), f),
        ),
    }
}

fn push_bool_flags(sink: &mut BoolSink, flags: &[u8], dense: bool) {
    if dense {
        sink.push_dense_flags(flags);
    } else {
        sink.push_nullable_flags(flags);
    }
}

pub(super) fn eval_fused_order_group(
    input: &RecordBatch,
    times: &[i64],
    range: Range<usize>,
    input_index: usize,
    outputs: &[(usize, &CompiledCrossSectionOutput)],
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<(usize, ArrayRef)>> {
    let column = float_col(input, input_index);
    let src = FloatSlice::from_array(column);
    let mut sinks: Vec<OrderSink> = outputs
        .iter()
        .map(|(_, out)| OrderSink::from_evaluation(&out.evaluation, range.len()))
        .collect();
    let min_needed = sinks.iter().map(OrderSink::min_samples).min().unwrap_or(0);
    let needs_tie = sinks.iter().any(OrderSink::needs_tie_break);
    let cap = first_group_len(&times[range.clone()]);
    let mut pairs = Vec::with_capacity(cap);
    let mut scratch = Vec::new();
    let mut flags = Vec::with_capacity(cap);
    for (idx, rel) in groups(&times[range.clone()]).enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let abs = (range.start + rel.start)..(range.start + rel.end);
        let missing = collect_valid_key_pairs(src, &abs, &mut pairs);
        if (pairs.len() as u64) >= min_needed {
            sort_key_pairs(&mut pairs, &mut scratch, needs_tie);
        }
        for sink in &mut sinks {
            emit_order_sink_group(sink, src, &abs, &pairs, missing, &mut flags);
        }
    }
    Ok(outputs
        .iter()
        .map(|&(idx, _)| idx)
        .zip(sinks.into_iter().map(OrderSink::finish))
        .collect())
}

#[derive(Clone, Copy)]
enum MomentKind {
    Mean { min_samples: u64 },
    Demean { min_samples: u64 },
    ZScore { min_samples: u64, ddof: u8 },
    MeanFill { min_samples: u64 },
}

impl MomentKind {
    fn from_evaluation(eval: &CompiledEvaluation) -> Self {
        match *eval {
            CompiledEvaluation::Mean { min_samples } => Self::Mean { min_samples },
            CompiledEvaluation::Moment { min_samples, .. } => Self::Demean { min_samples },
            CompiledEvaluation::ZScore { min_samples, ddof } => Self::ZScore { min_samples, ddof },
            CompiledEvaluation::MeanFill { min_samples } => Self::MeanFill { min_samples },
            _ => unreachable!("non-moment evaluation routed to fused moment evaluator"),
        }
    }
}

struct MomentTarget {
    out_idx: usize,
    kind: MomentKind,
    sink: MeanSink,
}

fn emit_mean_fill_group(
    src: FloatSlice<'_>,
    range: &Range<usize>,
    fill: Option<f64>,
    sink: &mut MeanSink,
) {
    for (off, &v) in src.values[range.clone()].iter().enumerate() {
        if src.is_null(range.start + off) {
            sink.push_option(fill, 1);
        } else {
            sink.push_value(v, 1);
        }
    }
}

fn emit_target_from_acc(
    target: &mut MomentTarget,
    src: FloatSlice<'_>,
    range: &Range<usize>,
    acc: StatisticAccumulator,
) {
    match target.kind {
        MomentKind::Mean { min_samples } => {
            let val = (acc.count >= min_samples).then(|| acc.classified_mean());
            target.sink.push_option(val, range.len());
        }
        MomentKind::MeanFill { min_samples } => {
            let fill = (acc.count >= min_samples).then(|| acc.classified_mean());
            emit_mean_fill_group(src, range, fill, &mut target.sink);
        }
        MomentKind::Demean { min_samples } => {
            emit_transform_group(src, range, acc, min_samples, 0, false, &mut target.sink);
        }
        MomentKind::ZScore { min_samples, ddof } => {
            emit_transform_group(src, range, acc, min_samples, ddof, true, &mut target.sink);
        }
    }
}

fn emit_transform_group(
    src: FloatSlice<'_>,
    range: &Range<usize>,
    acc: StatisticAccumulator,
    min_samples: u64,
    ddof: u8,
    zscore: bool,
    sink: &mut MeanSink,
) {
    let transform = statistic_transform(acc, min_samples, ddof, zscore);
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

fn emit_fused_scalar_group(
    src: FloatSlice<'_>,
    range: &Range<usize>,
    needs_variance: bool,
    targets: &mut [MomentTarget],
) {
    let acc = if needs_variance {
        accumulate_slice::<true>(src, range)
    } else {
        accumulate_slice::<false>(src, range)
    };
    for target in targets {
        emit_target_from_acc(target, src, range, acc);
    }
}

fn emit_target_from_west(target: &mut MomentTarget, slice: &[f64], mean: f64, m2: f64) {
    let len = slice.len();
    match target.kind {
        MomentKind::Mean { min_samples } => {
            if (len as u64) >= min_samples {
                target.sink.push_value(mean, len);
            } else {
                target.sink.push_nulls(len);
            }
        }
        MomentKind::Demean { min_samples } => {
            if (len as u64) >= min_samples {
                target.sink.push_slice_mapped(slice, |v| v - mean);
            } else {
                target.sink.push_nulls(len);
            }
        }
        MomentKind::ZScore { min_samples, ddof } => {
            let divisor = (len as u64).saturating_sub(u64::from(ddof));
            emit_zscore_one(slice, mean, m2, divisor, min_samples, &mut target.sink);
        }
        MomentKind::MeanFill { .. } => {
            target.sink.push_slice_mapped(slice, |v| v);
        }
    }
}

fn emit_fused_west_batch<const N: usize>(
    values: &[f64],
    ranges: &[Range<usize>],
    len: usize,
    needs_variance: bool,
    targets: &mut [MomentTarget],
) {
    let slices: [&[f64]; N] = std::array::from_fn(|i| &values[ranges[i].clone()]);
    let stats = if needs_variance {
        west_mean_m2_batch::<N>(slices, len)
    } else {
        west_mean_batch::<N>(slices, len).map(|means| (means, [0.0; N]))
    };
    let Some((means, m2s)) = stats else {
        let src = FloatSlice {
            values,
            nulls: None,
        };
        for range in &ranges[..N] {
            emit_fused_scalar_group(src, range, needs_variance, targets);
        }
        return;
    };
    for target in targets {
        for i in 0..N {
            emit_target_from_west(target, slices[i], means[i], m2s[i]);
        }
    }
}

fn flush_fused_moment_batch(
    values: &[f64],
    ranges: &[Range<usize>],
    needs_variance: bool,
    targets: &mut [MomentTarget],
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
            emit_fused_west_batch::<GROUP_BATCH>(
                values,
                &ranges[pos..],
                len,
                needs_variance,
                targets,
            );
            pos += GROUP_BATCH;
        } else {
            emit_fused_scalar_group(src, &ranges[pos], needs_variance, targets);
            pos += 1;
        }
    }
}

fn run_fused_moment_nullable(
    src: FloatSlice<'_>,
    times: &[i64],
    range: &Range<usize>,
    needs_variance: bool,
    targets: &mut [MomentTarget],
    check: &impl Fn() -> Result<()>,
) -> Result<()> {
    for (idx, rel) in groups(&times[range.clone()]).enumerate() {
        if idx.is_multiple_of(256) {
            check()?;
        }
        let abs = (range.start + rel.start)..(range.start + rel.end);
        emit_fused_scalar_group(src, &abs, needs_variance, targets);
    }
    Ok(())
}

fn run_fused_moment_dense(
    values: &[f64],
    times: &[i64],
    range: &Range<usize>,
    needs_variance: bool,
    targets: &mut [MomentTarget],
    check: &impl Fn() -> Result<()>,
) -> Result<()> {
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
            flush_fused_moment_batch(values, &pending, needs_variance, targets);
            count = 0;
            flushed += 1;
        }
    }
    if count > 0 {
        flush_fused_moment_batch(values, &pending[..count], needs_variance, targets);
    }
    Ok(())
}

fn partition_moment_targets(
    col_ref: &ArrayRef,
    src: FloatSlice<'_>,
    range: &Range<usize>,
    outputs: &[(usize, &CompiledCrossSectionOutput)],
) -> (Vec<(usize, ArrayRef)>, Vec<MomentTarget>) {
    let mut ready = Vec::new();
    let mut targets = Vec::with_capacity(outputs.len());
    for &(out_idx, output) in outputs {
        let kind = MomentKind::from_evaluation(&output.evaluation);
        if src.nulls.is_none() && matches!(kind, MomentKind::MeanFill { .. }) {
            let arr = if range.start == 0 && range.end == col_ref.len() {
                Arc::clone(col_ref)
            } else {
                col_ref.slice(range.start, range.len())
            };
            ready.push((out_idx, arr));
        } else {
            targets.push(MomentTarget {
                out_idx,
                kind,
                sink: MeanSink::with_capacity(range.len()),
            });
        }
    }
    (ready, targets)
}

pub(super) fn eval_fused_moment_group(
    input: &RecordBatch,
    times: &[i64],
    range: Range<usize>,
    input_index: usize,
    outputs: &[(usize, &CompiledCrossSectionOutput)],
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<(usize, ArrayRef)>> {
    let col_ref = input.column(input_index);
    let src = FloatSlice::from_array(float_col(input, input_index));
    let (mut ready, mut targets) = partition_moment_targets(col_ref, src, &range, outputs);
    if targets.is_empty() {
        return Ok(ready);
    }
    let needs_variance = targets
        .iter()
        .any(|t| matches!(t.kind, MomentKind::ZScore { .. }));
    if src.nulls.is_some() {
        run_fused_moment_nullable(src, times, &range, needs_variance, &mut targets, check)?;
    } else {
        run_fused_moment_dense(
            src.values,
            times,
            &range,
            needs_variance,
            &mut targets,
            check,
        )?;
    }
    for target in targets {
        ready.push((target.out_idx, finish_float_sink(target.sink)));
    }
    Ok(ready)
}
