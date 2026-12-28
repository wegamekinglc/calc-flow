//! Zero-concatenation periodic batch rolling fast path for `RollingOperator`.
//!
//! - Exact binary64 bounded means (`sma`, `dual_sma`) execute across independent
//!   zero-barrier batch chunks via tail priming.
//! - Recurrences (`ewma`, `cumulative_mean`, `ewma_diff`) execute in coarse
//!   super-batch entity lanes with exact `next_ewma` bit-parity.

use std::{cmp::Ordering, ops::Range, sync::Arc};

use ahash::RandomState;
use datafusion::arrow::{
    array::{
        Array, ArrayRef, BooleanBufferBuilder, Float64Array, Int64Array, StringArray, UInt64Array,
    },
    buffer::NullBuffer,
    datatypes::{ArrowNativeType, SchemaRef},
    record_batch::RecordBatch,
};
use hashbrown::HashSet;

mod certified_decay;
mod compensated_mean;
mod extra_chunk;
mod indicator_ops;
mod macd_ops;
mod stateful_ops;
pub(in crate::operator::rolling) mod window_ops;

use super::{
    DirectEntities, DirectOrderColumns, KernelSelection, OutputStorage, RollingKernelPlan,
    ScanKind, Statistic, TypedFloatReadout, TypedFloatReadoutKind, TypedFrame, TypedGroupPlan,
    TypedOutputKind,
};
use crate::{
    Result, TableBatch,
    array::{MacdOptions, rolling::next_ewma},
    operator::StateBudget,
};

const MAX_ENTITIES: usize = 4096;
const MAX_WINDOW: usize = 4096;
const CHUNK_ROWS: usize = 64_000;
const HEAVY_MIN_CHUNK_ROWS: usize = 16_000;
const MIN_PARALLEL_ROWS: usize = 16_384;
const VAL_PARALLEL_ROWS: usize = 131_072;
const SUPER_BATCH_COUNT: usize = 8;
const MAX_LANES: usize = 8;
const EXACT_SCALE: f64 = 1024.0;
const MAX_EXACT_SCALED_SUM: f64 = 4_503_599_627_370_496.0;
const GENERAL_FLOAT_MAX_ABS: f64 = 1e150;

#[derive(Clone, Copy, Debug)]
enum BatchOp {
    SingleMean {
        window: usize,
        min_periods: usize,
    },
    SingleSum {
        window: usize,
        min_periods: usize,
    },
    DualMeanDiff {
        left_w: usize,
        right_w: usize,
        min_periods: usize,
    },
    Ewma {
        alpha: f64,
        cumulative: bool,
        min_periods: usize,
    },
    EwmaDiff {
        left_alpha: f64,
        left_cum: bool,
        right_alpha: f64,
        right_cum: bool,
        min_periods: usize,
    },
    Window(window_ops::WindowOp),
    Stateful(stateful_ops::StatefulOp),
    ExtraChunk(extra_chunk::ExtraChunkOp),
    Indicator(indicator_ops::IndicatorOp),
    Macd {
        group: usize,
        options: MacdOptions,
        component: usize,
    },
}

impl BatchOp {
    const fn min_periods(self) -> usize {
        match self {
            Self::SingleMean { min_periods, .. }
            | Self::SingleSum { min_periods, .. }
            | Self::DualMeanDiff { min_periods, .. }
            | Self::Ewma { min_periods, .. }
            | Self::EwmaDiff { min_periods, .. } => min_periods,
            _ => 1,
        }
    }

    const fn max_window(self) -> usize {
        match self {
            Self::SingleMean { window, .. } | Self::SingleSum { window, .. } => window,
            Self::DualMeanDiff {
                left_w, right_w, ..
            } => {
                if left_w > right_w {
                    left_w
                } else {
                    right_w
                }
            }
            _ => 0,
        }
    }

    const fn needs_exact_sum(self) -> bool {
        matches!(
            self,
            Self::SingleMean { .. } | Self::SingleSum { .. } | Self::DualMeanDiff { .. }
        )
    }
}

#[derive(Clone, Copy, Debug)]
enum InputValidation {
    Float {
        max_abs: Option<f64>,
    },
    FloatExactOrFinite {
        exact_limit: f64,
        finite_limit: f64,
    },
    FloatOrInt,
    Int64 {
        max_abs: u64,
    },
    PairFloat {
        right_index: usize,
    },
    AtrTriple {
        low_index: usize,
        close_index: usize,
    },
}

#[derive(Clone, Copy, Debug)]
struct PeriodicOpPlan {
    input_index: usize,
    validation: InputValidation,
    op: BatchOp,
}

impl PeriodicOpPlan {
    const fn single(input_index: usize, op: BatchOp) -> Self {
        Self {
            input_index,
            validation: InputValidation::Float { max_abs: None },
            op,
        }
    }
}

fn match_mean_readout(
    plan: &RollingKernelPlan,
    r: TypedFloatReadout,
) -> Option<(usize, usize, usize)> {
    if r.kind != TypedFloatReadoutKind::Mean {
        return None;
    }
    let TypedGroupPlan::Numeric {
        input_index,
        frame: TypedFrame::Rows(window),
        ..
    } = plan.groups[r.group]
    else {
        return None;
    };
    let min_periods = usize::try_from(r.min_periods).ok()?;
    let valid = (1..=MAX_WINDOW).contains(&window) && (1..=window).contains(&min_periods);
    valid.then_some((input_index, window, min_periods))
}

fn match_ewma_readout(
    plan: &RollingKernelPlan,
    r: TypedFloatReadout,
) -> Option<(usize, f64, bool, usize)> {
    if r.kind != TypedFloatReadoutKind::Ewma {
        return None;
    }
    let TypedGroupPlan::Ewma {
        input_index,
        alpha,
        cumulative,
    } = plan.groups[r.group]
    else {
        return None;
    };
    let min_periods = usize::try_from(r.min_periods).ok()?;
    (min_periods >= 1).then_some((input_index, alpha, cumulative, min_periods))
}

fn match_difference_op(
    plan: &RollingKernelPlan,
    left: TypedFloatReadout,
    right: TypedFloatReadout,
) -> Option<PeriodicOpPlan> {
    if let (Some((li, lw, lm)), Some((ri, rw, rm))) = (
        match_mean_readout(plan, left),
        match_mean_readout(plan, right),
    ) {
        return (li == ri).then_some(PeriodicOpPlan::single(
            li,
            BatchOp::DualMeanDiff {
                left_w: lw,
                right_w: rw,
                min_periods: lm.max(rm),
            },
        ));
    }
    let (li, la, lc, lm) = match_ewma_readout(plan, left)?;
    let (ri, ra, rc, rm) = match_ewma_readout(plan, right)?;
    (li == ri).then_some(PeriodicOpPlan::single(
        li,
        BatchOp::EwmaDiff {
            left_alpha: la,
            left_cum: lc,
            right_alpha: ra,
            right_cum: rc,
            min_periods: lm.max(rm),
        },
    ))
}

fn numeric_stat_op(
    stat: Statistic,
    window: usize,
    min_periods: usize,
    ddof: u8,
) -> Option<BatchOp> {
    match stat {
        Statistic::Mean => Some(BatchOp::SingleMean {
            window,
            min_periods,
        }),
        Statistic::Sum => Some(BatchOp::SingleSum {
            window,
            min_periods,
        }),
        Statistic::Variance | Statistic::Stddev => {
            Some(BatchOp::Stateful(stateful_ops::StatefulOp::Dispersion {
                window,
                min_periods,
                ddof,
                is_stddev: stat == Statistic::Stddev,
            }))
        }
        _ => None,
    }
}

fn match_numeric_stat(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
    stat: Statistic,
) -> Option<PeriodicOpPlan> {
    if output.storage != OutputStorage::Float64 {
        return None;
    }
    let TypedGroupPlan::Numeric {
        input_index,
        frame: TypedFrame::Rows(window),
        ..
    } = plan.groups[output.group]
    else {
        return None;
    };
    let min_periods = usize::try_from(output.min_periods).ok()?;
    if !(1..=MAX_WINDOW).contains(&window) || !(1..=window).contains(&min_periods) {
        return None;
    }
    let op = numeric_stat_op(stat, window, min_periods, output.ddof)?;
    Some(PeriodicOpPlan::single(input_index, op))
}

fn match_extrema_stat(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
) -> Option<PeriodicOpPlan> {
    if output.storage != OutputStorage::Float64 {
        return None;
    }
    let TypedGroupPlan::Extrema {
        input_index,
        frame: TypedFrame::Rows(window),
        descending,
        storage: OutputStorage::Float64,
    } = plan.groups[output.group]
    else {
        return None;
    };
    let min_periods = usize::try_from(output.min_periods).ok()?;
    let valid = (1..=MAX_WINDOW).contains(&window) && (1..=window).contains(&min_periods);
    valid.then_some(PeriodicOpPlan::single(
        input_index,
        BatchOp::Window(window_ops::WindowOp::Extrema {
            window,
            min_periods,
            descending,
        }),
    ))
}

fn match_arg_scan(
    kind: ScanKind,
    storage: OutputStorage,
    window: usize,
    min_periods: usize,
) -> Option<window_ops::WindowOp> {
    let valid = storage == OutputStorage::Count && (1..=MAX_WINDOW).contains(&window);
    valid.then_some(window_ops::WindowOp::ArgExtrema {
        window,
        min_periods,
        descending: kind == ScanKind::Argmax,
    })
}

fn match_rank_scan(
    kind: ScanKind,
    storage: OutputStorage,
    window: usize,
    min_periods: usize,
) -> Option<window_ops::WindowOp> {
    if !(2..=window_ops::MAX_RANK_WINDOW).contains(&window) {
        return None;
    }
    let quantile = kind == ScanKind::Quantile;
    let expected = if quantile {
        OutputStorage::Float64
    } else {
        OutputStorage::Count
    };
    (storage == expected).then_some(window_ops::WindowOp::Rank {
        window,
        min_periods,
        quantile,
    })
}

fn match_signed_sum(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
) -> Option<PeriodicOpPlan> {
    if output.storage != OutputStorage::Int64 {
        return None;
    }
    let TypedGroupPlan::Signed {
        input_index,
        frame: TypedFrame::Rows(window),
        dispersion: false,
    } = plan.groups[output.group]
    else {
        return None;
    };
    let min_periods = usize::try_from(output.min_periods).ok()?;
    if !(1..=MAX_WINDOW).contains(&window) || !(1..=window).contains(&min_periods) {
        return None;
    }
    let max_abs = u64::try_from(i64::MAX).expect("i64::MAX fits u64")
        / u64::try_from(window.saturating_add(2)).unwrap_or(u64::MAX);
    Some(PeriodicOpPlan {
        input_index,
        validation: InputValidation::Int64 { max_abs },
        op: BatchOp::ExtraChunk(extra_chunk::ExtraChunkOp::SignedSum {
            window,
            min_periods,
        }),
    })
}

fn count_group_input(group: &TypedGroupPlan) -> Option<(usize, usize)> {
    match *group {
        TypedGroupPlan::Count {
            input_index,
            frame: TypedFrame::Rows(window),
        }
        | TypedGroupPlan::Numeric {
            input_index,
            frame: TypedFrame::Rows(window),
            ..
        }
        | TypedGroupPlan::Signed {
            input_index,
            frame: TypedFrame::Rows(window),
            ..
        }
        | TypedGroupPlan::Unsigned {
            input_index,
            frame: TypedFrame::Rows(window),
            ..
        } => Some((input_index, window)),
        _ => None,
    }
}

fn match_count_stat(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
) -> Option<PeriodicOpPlan> {
    if output.storage != OutputStorage::Count {
        return None;
    }
    let (input_index, window) = count_group_input(&plan.groups[output.group])?;
    let min_periods = usize::try_from(output.min_periods).ok()?;
    let valid = (1..=MAX_WINDOW).contains(&window) && (1..=window).contains(&min_periods);
    valid.then_some(PeriodicOpPlan {
        input_index,
        validation: InputValidation::FloatOrInt,
        op: BatchOp::ExtraChunk(extra_chunk::ExtraChunkOp::Count {
            window,
            min_periods,
        }),
    })
}

fn match_decay_scan(
    storage: OutputStorage,
    window: usize,
    min_periods: usize,
    input_index: usize,
) -> Option<PeriodicOpPlan> {
    if storage != OutputStorage::Float64 || !(1..=MAX_WINDOW).contains(&window) {
        return None;
    }
    let max_terms = window.saturating_mul(window.saturating_add(3)) / 2;
    #[allow(
        clippy::cast_precision_loss,
        reason = "conservative upper bound for exact binary64 decay summation"
    )]
    let limit = (MAX_EXACT_SCALED_SUM / EXACT_SCALE) / max_terms as f64;
    Some(PeriodicOpPlan {
        input_index,
        validation: InputValidation::FloatExactOrFinite {
            exact_limit: limit,
            finite_limit: GENERAL_FLOAT_MAX_ABS,
        },
        op: BatchOp::ExtraChunk(extra_chunk::ExtraChunkOp::Decay {
            window,
            min_periods,
        }),
    })
}

fn match_unique_scan(
    storage: OutputStorage,
    window: usize,
    min_periods: usize,
    input_index: usize,
) -> Option<PeriodicOpPlan> {
    let valid =
        storage == OutputStorage::Count && (1..=window_ops::MAX_RANK_WINDOW).contains(&window);
    valid.then_some(PeriodicOpPlan::single(
        input_index,
        BatchOp::ExtraChunk(extra_chunk::ExtraChunkOp::UniqueCount {
            window,
            min_periods,
        }),
    ))
}

fn scan_window_op(
    kind: ScanKind,
    storage: OutputStorage,
    window: usize,
    min_periods: usize,
) -> Option<window_ops::WindowOp> {
    match kind {
        ScanKind::Argmax | ScanKind::Argmin => match_arg_scan(kind, storage, window, min_periods),
        ScanKind::Rank | ScanKind::Quantile => match_rank_scan(kind, storage, window, min_periods),
        _ => None,
    }
}

fn match_scan_output(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
    kind: ScanKind,
) -> Option<PeriodicOpPlan> {
    let TypedGroupPlan::Scan {
        input_index,
        kind: group_kind,
        window,
        storage: OutputStorage::Float64,
    } = plan.groups[output.group]
    else {
        return None;
    };
    let min_periods = usize::try_from(output.min_periods).ok()?;
    if group_kind != kind || !(1..=window).contains(&min_periods) {
        return None;
    }
    if kind == ScanKind::Decay {
        return match_decay_scan(output.storage, window, min_periods, input_index);
    }
    if kind == ScanKind::UniqueCount {
        return match_unique_scan(output.storage, window, min_periods, input_index);
    }
    let op = scan_window_op(kind, output.storage, window, min_periods)?;
    Some(PeriodicOpPlan::single(input_index, BatchOp::Window(op)))
}

fn match_lag_or_delta(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
    is_delta: bool,
) -> Option<PeriodicOpPlan> {
    if output.storage != OutputStorage::Float64 {
        return None;
    }
    let TypedGroupPlan::Lag {
        input_index,
        periods,
        storage: OutputStorage::Float64,
    } = plan.groups[output.group]
    else {
        return None;
    };
    if !(1..=MAX_WINDOW).contains(&periods) {
        return None;
    }
    let op = if is_delta {
        extra_chunk::ExtraChunkOp::Delta { periods }
    } else {
        extra_chunk::ExtraChunkOp::Lag { periods }
    };
    Some(PeriodicOpPlan::single(input_index, BatchOp::ExtraChunk(op)))
}

fn match_rsi_output(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
) -> Option<PeriodicOpPlan> {
    if output.storage != OutputStorage::Float64 {
        return None;
    }
    let TypedGroupPlan::Rsi {
        input_index,
        period,
    } = plan.groups[output.group]
    else {
        return None;
    };
    let period = usize::try_from(period).ok()?;
    (1..=MAX_WINDOW)
        .contains(&period)
        .then_some(PeriodicOpPlan {
            input_index,
            validation: InputValidation::Float {
                max_abs: Some(indicator_ops::INDICATOR_MAX_ABS),
            },
            op: BatchOp::Indicator(indicator_ops::IndicatorOp::Rsi { period }),
        })
}

fn match_macd_output(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
    component: usize,
) -> Option<PeriodicOpPlan> {
    if output.storage != OutputStorage::Float64 || component >= 3 {
        return None;
    }
    let TypedGroupPlan::Macd {
        input_index,
        options,
    } = plan.groups[output.group]
    else {
        return None;
    };
    let min_p = usize::try_from(options.min_periods()).ok()?;
    let sig_min = usize::try_from(options.signal_min_periods()).ok()?;
    min_p.checked_add(sig_min)?.checked_sub(1)?;
    Some(PeriodicOpPlan {
        input_index,
        validation: InputValidation::Float {
            max_abs: Some(indicator_ops::INDICATOR_MAX_ABS),
        },
        op: BatchOp::Macd {
            group: output.group,
            options,
            component,
        },
    })
}

fn match_atr_output(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
) -> Option<PeriodicOpPlan> {
    if output.storage != OutputStorage::Float64 {
        return None;
    }
    let TypedGroupPlan::Atr {
        inputs: [high_index, low_index, close_index],
        period,
    } = plan.groups[output.group]
    else {
        return None;
    };
    let period = usize::try_from(period).ok()?;
    (1..=MAX_WINDOW)
        .contains(&period)
        .then_some(PeriodicOpPlan {
            input_index: high_index,
            validation: InputValidation::AtrTriple {
                low_index,
                close_index,
            },
            op: BatchOp::Indicator(indicator_ops::IndicatorOp::Atr {
                low_index,
                close_index,
                period,
            }),
        })
}

fn match_pair_output(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
    is_corr: bool,
) -> Option<PeriodicOpPlan> {
    if output.storage != OutputStorage::Float64 {
        return None;
    }
    let TypedGroupPlan::Pair {
        left_index,
        right_index,
        frame: TypedFrame::Rows(window),
    } = plan.groups[output.group]
    else {
        return None;
    };
    let min_periods = usize::try_from(output.min_periods).ok()?;
    let valid = (2..=MAX_WINDOW).contains(&window) && (1..=window).contains(&min_periods);
    valid.then_some(PeriodicOpPlan {
        input_index: left_index,
        validation: InputValidation::PairFloat { right_index },
        op: BatchOp::Stateful(stateful_ops::StatefulOp::Pair {
            right_index,
            window,
            min_periods,
            ddof: output.ddof,
            is_corr,
        }),
    })
}

fn match_ewma_or_diff(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
) -> Option<PeriodicOpPlan> {
    if output.storage != OutputStorage::Float64 {
        return None;
    }
    match output.kind {
        TypedOutputKind::Ewma => {
            let readout = TypedFloatReadout {
                group: output.group,
                kind: TypedFloatReadoutKind::Ewma,
                min_periods: output.min_periods,
                ddof: output.ddof,
            };
            let (input_index, alpha, cumulative, min_periods) = match_ewma_readout(plan, readout)?;
            Some(PeriodicOpPlan::single(
                input_index,
                BatchOp::Ewma {
                    alpha,
                    cumulative,
                    min_periods,
                },
            ))
        }
        TypedOutputKind::Difference { left, right } => match_difference_op(plan, left, right),
        _ => None,
    }
}

fn match_sum_output(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
) -> Option<PeriodicOpPlan> {
    if output.storage == OutputStorage::Int64 {
        match_signed_sum(plan, output)
    } else {
        match_numeric_stat(plan, output, Statistic::Sum)
    }
}

fn match_stat_output(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
    stat: Statistic,
) -> Option<PeriodicOpPlan> {
    match stat {
        Statistic::Sum => match_sum_output(plan, output),
        Statistic::Mean | Statistic::Variance | Statistic::Stddev => {
            match_numeric_stat(plan, output, stat)
        }
        Statistic::Min | Statistic::Max => match_extrema_stat(plan, output),
        Statistic::Count => match_count_stat(plan, output),
    }
}

fn match_indicator_output(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
) -> Option<PeriodicOpPlan> {
    match output.kind {
        TypedOutputKind::Rsi => match_rsi_output(plan, output),
        TypedOutputKind::Atr => match_atr_output(plan, output),
        TypedOutputKind::Macd(component) => match_macd_output(plan, output, component),
        _ => None,
    }
}

fn match_aux_output(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
) -> Option<PeriodicOpPlan> {
    match output.kind {
        TypedOutputKind::Lag => match_lag_or_delta(plan, output, false),
        TypedOutputKind::Delta => match_lag_or_delta(plan, output, true),
        TypedOutputKind::Ewma | TypedOutputKind::Difference { .. } => {
            match_ewma_or_diff(plan, output)
        }
        _ => match_indicator_output(plan, output),
    }
}

fn match_output_kind(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
) -> Option<PeriodicOpPlan> {
    match output.kind {
        TypedOutputKind::Statistic(stat) => match_stat_output(plan, output, stat),
        TypedOutputKind::Scan(kind) => match_scan_output(plan, output, kind),
        TypedOutputKind::Correlation => match_pair_output(plan, output, true),
        TypedOutputKind::Covariance => match_pair_output(plan, output, false),
        _ => match_aux_output(plan, output),
    }
}

fn match_one_periodic_output(
    plan: &RollingKernelPlan,
    output: &super::TypedOutputPlan,
) -> Option<PeriodicOpPlan> {
    if !matches!(
        output.storage,
        OutputStorage::Float64 | OutputStorage::Count | OutputStorage::Int64
    ) {
        return None;
    }
    match_output_kind(plan, output)
}

fn match_periodic_ops(plan: &RollingKernelPlan) -> Option<Vec<PeriodicOpPlan>> {
    if plan.selection != KernelSelection::OrderedPrimitive
        || plan.partition_columns.len() != 1
        || plan.outputs.is_empty()
    {
        return None;
    }
    plan.outputs
        .iter()
        .map(|output| match_one_periodic_output(plan, output))
        .collect()
}

enum KeyPattern<'a> {
    Utf8 {
        bytes: &'a [u8],
        offsets: Vec<i32>,
        strictly_sorted: bool,
    },
    Signed {
        prefix: &'a [i64],
        strictly_sorted: bool,
    },
    Unsigned {
        prefix: &'a [u64],
        strictly_sorted: bool,
    },
}

impl<'a> KeyPattern<'a> {
    fn from_utf8_prefix(keys: &'a StringArray, width: usize) -> Self {
        let raw = &keys.value_offsets()[0..=width];
        let base = raw[0];
        let bytes = &keys.value_data()[base.as_usize()..raw[width].as_usize()];
        let offsets = raw.iter().map(|&o| o - base).collect();
        let strictly_sorted = (1..width).all(|i| keys.value(i - 1) < keys.value(i));
        Self::Utf8 {
            bytes,
            offsets,
            strictly_sorted,
        }
    }

    fn from_prefix(col: &'a dyn Array, width: usize) -> Option<Self> {
        match DirectEntities::from_array(col)? {
            DirectEntities::Utf8(keys) => Some(Self::from_utf8_prefix(keys, width)),
            DirectEntities::Signed(vals) => {
                let prefix = &vals[..width];
                Some(Self::Signed {
                    prefix,
                    strictly_sorted: prefix.windows(2).all(|w| w[0] < w[1]),
                })
            }
            DirectEntities::Unsigned(vals) => {
                let prefix = &vals[..width];
                Some(Self::Unsigned {
                    prefix,
                    strictly_sorted: prefix.windows(2).all(|w| w[0] < w[1]),
                })
            }
        }
    }

    const fn strictly_sorted(&self) -> bool {
        match self {
            Self::Utf8 {
                strictly_sorted, ..
            }
            | Self::Signed {
                strictly_sorted, ..
            }
            | Self::Unsigned {
                strictly_sorted, ..
            } => *strictly_sorted,
        }
    }

    fn matches(&self, keys: DirectEntities<'_>, row: usize, count: usize) -> bool {
        match (self, keys) {
            (Self::Utf8 { bytes, offsets, .. }, DirectEntities::Utf8(arr)) => {
                let raw = &arr.value_offsets()[row..=row + count];
                let base = raw[0];
                let data = &arr.value_data()[base.as_usize()..raw[count].as_usize()];
                let expected_bytes = &bytes[..offsets[count].as_usize()];
                data == expected_bytes
                    && raw
                        .iter()
                        .zip(&offsets[..=count])
                        .all(|(&actual, &expected)| actual - base == expected)
            }
            (Self::Signed { prefix, .. }, DirectEntities::Signed(vals)) => {
                vals[row..row + count] == prefix[..count]
            }
            (Self::Unsigned { prefix, .. }, DirectEntities::Unsigned(vals)) => {
                vals[row..row + count] == prefix[..count]
            }
            _ => false,
        }
    }
}

fn detect_period_iter<K: Copy + Eq + std::hash::Hash>(
    len: usize,
    mut key_at: impl FnMut(usize) -> K,
) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let limit = len.min(MAX_ENTITIES);
    let first = key_at(0);
    let mut seen: HashSet<K, RandomState> = HashSet::with_hasher(RandomState::new());
    seen.insert(first);
    for index in 1..limit {
        let key = key_at(index);
        if !seen.insert(key) {
            return (key == first).then_some(index);
        }
    }
    (len <= MAX_ENTITIES).then_some(len)
}

fn detect_period(first: &RecordBatch, key_col: usize) -> Option<usize> {
    match DirectEntities::from_array(first.column(key_col).as_ref())? {
        DirectEntities::Utf8(keys) => detect_period_iter(keys.len(), |i| keys.value(i)),
        DirectEntities::Signed(vals) => detect_period_iter(vals.len(), |i| vals[i]),
        DirectEntities::Unsigned(vals) => detect_period_iter(vals.len(), |i| vals[i]),
    }
}

fn slice_batches(input_batches: &[RecordBatch], chunk_rows: usize) -> Vec<RecordBatch> {
    let mut out = Vec::new();
    for batch in input_batches {
        let rows = batch.num_rows();
        if rows == 0 {
            continue;
        }
        if rows <= chunk_rows {
            out.push(batch.clone());
        } else {
            for start in (0..rows).step_by(chunk_rows) {
                out.push(batch.slice(start, chunk_rows.min(rows - start)));
            }
        }
    }
    out
}

fn split_ranges(total: usize, parts: usize) -> Vec<Range<usize>> {
    let parts = parts.clamp(1, total.max(1));
    let base = total / parts;
    let extra = total % parts;
    let mut ranges = Vec::with_capacity(parts);
    let mut start = 0;
    for index in 0..parts {
        let len = base + usize::from(index < extra);
        ranges.push(start..start + len);
        start += len;
    }
    ranges
}

pub(in crate::operator::rolling) fn runtime_workers() -> usize {
    tokio::runtime::Handle::try_current()
        .ok()
        .map_or(1, |handle| handle.metrics().num_workers())
        .clamp(1, MAX_LANES)
}

/// Returns parallel entity-lane count for large multi-entity streaming batches.
pub(super) fn stream_rolling_lanes(rows: usize, width: usize) -> usize {
    const STREAM_MIN_ROWS: usize = 32_768;
    const STREAM_MIN_ENTITIES: usize = 8;
    if rows < STREAM_MIN_ROWS || width < STREAM_MIN_ENTITIES {
        return 1;
    }
    let workers = runtime_workers();
    if workers < 2 { 1 } else { workers.min(width) }
}

#[inline]
fn is_exact_value(value: f64, max_abs: f64) -> bool {
    if value.abs() > max_abs || value.to_bits() == (-0.0_f64).to_bits() {
        return false;
    }
    let scaled = value * EXACT_SCALE;
    scaled.trunc().to_bits() == scaled.to_bits()
}

fn batch_times_follow_sorted_pattern(times: &[i64], width: usize) -> bool {
    let mut prev_last: Option<i64> = None;
    for tick in times.chunks(width) {
        if prev_last.is_some_and(|last| last >= tick[0]) || !tick.is_sorted() {
            return false;
        }
        prev_last = tick.last().copied();
    }
    true
}

fn batch_order_strict(
    direct: &DirectOrderColumns<'_>,
    pattern: &KeyPattern<'_>,
    width: usize,
) -> bool {
    if pattern.strictly_sorted() && batch_times_follow_sorted_pattern(direct.times, width) {
        return true;
    }
    (1..direct.times.len()).all(|row| direct.compare(row - 1, row) == Ordering::Less)
}

fn pattern_matches_all(keys: DirectEntities<'_>, pattern: &KeyPattern<'_>, width: usize) -> bool {
    let rows = keys.len();
    let full = rows / width;
    for tick in 0..full {
        if !pattern.matches(keys, tick * width, width) {
            return false;
        }
    }
    let rem = rows % width;
    rem == 0 || pattern.matches(keys, full * width, rem)
}

fn validate_values(values: &Float64Array, max_abs: Option<f64>) -> bool {
    if values.null_count() != 0 {
        return false;
    }
    let slice = values.values();
    if !slice.iter().all(|v| v.is_finite()) {
        return false;
    }
    match max_abs {
        Some(limit) => slice.iter().all(|&v| v.abs() <= limit),
        None => true,
    }
}

fn validate_values_dual(
    values: &Float64Array,
    exact_limit: f64,
    finite_limit: f64,
) -> Option<bool> {
    if values.null_count() != 0 {
        return None;
    }
    let mut exact = true;
    for &v in values.values() {
        if !v.is_finite() || v.abs() > finite_limit {
            return None;
        }
        if exact && !is_exact_value(v, exact_limit) {
            exact = false;
        }
    }
    Some(exact)
}

struct ValidationSpec<'a> {
    plan: &'a RollingKernelPlan,
    ops: &'a [(PeriodicOpPlan, Option<f64>)],
    pattern: &'a KeyPattern<'a>,
    width: usize,
    total_batches: usize,
}

fn validate_float_col(batch: &RecordBatch, col_index: usize, max_abs: Option<f64>) -> bool {
    batch
        .column(col_index)
        .as_any()
        .downcast_ref::<Float64Array>()
        .is_some_and(|values| validate_values(values, max_abs))
}

fn validate_float_col_dual(
    batch: &RecordBatch,
    col_index: usize,
    exact_limit: f64,
    finite_limit: f64,
) -> Option<bool> {
    batch
        .column(col_index)
        .as_any()
        .downcast_ref::<Float64Array>()
        .and_then(|values| validate_values_dual(values, exact_limit, finite_limit))
}

fn validate_i64_col(batch: &RecordBatch, col_index: usize, max_abs: u64) -> bool {
    batch
        .column(col_index)
        .as_any()
        .downcast_ref::<Int64Array>()
        .is_some_and(|values| {
            values.null_count() == 0 && values.values().iter().all(|&v| v.unsigned_abs() <= max_abs)
        })
}

fn validate_atr_cols(batch: &RecordBatch, high: usize, low: usize, close: usize) -> bool {
    let limit = Some(indicator_ops::INDICATOR_MAX_ABS);
    if !validate_float_col(batch, high, limit)
        || !validate_float_col(batch, low, limit)
        || !validate_float_col(batch, close, limit)
    {
        return false;
    }
    let h = batch_values(batch, high);
    let l = batch_values(batch, low);
    h.iter().zip(l).all(|(&hv, &lv)| hv >= lv)
}

fn validate_pair_float(batch: &RecordBatch, left: usize, right: usize) -> bool {
    validate_float_col(batch, left, None) && validate_float_col(batch, right, None)
}

fn validate_float_or_int(batch: &RecordBatch, col_index: usize) -> bool {
    validate_float_col(batch, col_index, None) || validate_i64_col(batch, col_index, u64::MAX)
}

fn validate_float_op(
    batch: &RecordBatch,
    idx: usize,
    max_abs: Option<f64>,
    exact_max_abs: Option<f64>,
) -> Option<bool> {
    match exact_max_abs {
        Some(exact_limit) => {
            validate_float_col_dual(batch, idx, exact_limit, GENERAL_FLOAT_MAX_ABS)
        }
        None => validate_float_col(batch, idx, max_abs).then_some(true),
    }
}

fn validate_one_op_inputs(
    batch: &RecordBatch,
    op_plan: PeriodicOpPlan,
    exact_max_abs: Option<f64>,
) -> Option<bool> {
    let idx = op_plan.input_index;
    match op_plan.validation {
        InputValidation::Float { max_abs } => validate_float_op(batch, idx, max_abs, exact_max_abs),
        InputValidation::FloatExactOrFinite {
            exact_limit,
            finite_limit,
        } => validate_float_col_dual(batch, idx, exact_limit, finite_limit),
        InputValidation::FloatOrInt => validate_float_or_int(batch, idx).then_some(true),
        InputValidation::Int64 { max_abs } => validate_i64_col(batch, idx, max_abs).then_some(true),
        InputValidation::PairFloat { right_index } => {
            validate_pair_float(batch, idx, right_index).then_some(true)
        }
        InputValidation::AtrTriple {
            low_index,
            close_index,
        } => validate_atr_cols(batch, idx, low_index, close_index).then_some(true),
    }
}

fn validate_inputs(batch: &RecordBatch, spec: &ValidationSpec<'_>) -> Option<Vec<bool>> {
    spec.ops
        .iter()
        .map(|&(op_plan, exact_max)| validate_one_op_inputs(batch, op_plan, exact_max))
        .collect()
}

fn validate_one_batch(
    batch: &RecordBatch,
    spec: &ValidationSpec<'_>,
    is_last: bool,
) -> Option<Vec<bool>> {
    let rows = batch.num_rows();
    if !is_last && !rows.is_multiple_of(spec.width) {
        return None;
    }
    let direct = DirectOrderColumns::new(spec.plan, batch)?;
    let exact_flags = validate_inputs(batch, spec)?;
    (pattern_matches_all(direct.entities, spec.pattern, spec.width)
        && batch_order_strict(&direct, spec.pattern, spec.width))
    .then_some(exact_flags)
}

fn boundary_strictly_ascending(
    plan: &RollingKernelPlan,
    left: &RecordBatch,
    right: &RecordBatch,
) -> bool {
    let Some(a) = DirectOrderColumns::new(plan, left) else {
        return false;
    };
    let Some(b) = DirectOrderColumns::new(plan, right) else {
        return false;
    };
    let li = left.num_rows() - 1;
    let ord = a.times[li]
        .cmp(&b.times[0])
        .then_with(|| a.entities.compare_with(li, b.entities, 0));
    if ord != Ordering::Equal {
        return ord == Ordering::Less;
    }
    compare_boundary_seq(&a, li, &b, 0) == Ordering::Less
}

fn compare_boundary_seq(
    a: &DirectOrderColumns<'_>,
    li: usize,
    b: &DirectOrderColumns<'_>,
    ri: usize,
) -> Ordering {
    match (&a.sequences, &b.sequences) {
        (super::DirectSequences::Signed(x), super::DirectSequences::Signed(y)) => x[li].cmp(&y[ri]),
        (super::DirectSequences::Unsigned(x), super::DirectSequences::Unsigned(y)) => {
            x[li].cmp(&y[ri])
        }
        _ => Ordering::Equal,
    }
}

fn validate_batch_slice(
    slice: &[RecordBatch],
    offset: usize,
    spec: &ValidationSpec<'_>,
) -> Option<Vec<bool>> {
    let mut exact_flags = vec![true; spec.ops.len()];
    for (local, batch) in slice.iter().enumerate() {
        let flags = validate_one_batch(batch, spec, offset + local + 1 == spec.total_batches)?;
        for (dst, flag) in exact_flags.iter_mut().zip(flags) {
            *dst &= flag;
        }
    }
    Some(exact_flags)
}

fn merge_exact_flags(parts: Vec<Option<Vec<bool>>>, op_count: usize) -> Option<Vec<bool>> {
    let mut merged = vec![true; op_count];
    for part in parts {
        let flags = part?;
        for (dst, flag) in merged.iter_mut().zip(flags) {
            *dst &= flag;
        }
    }
    Some(merged)
}

fn validate_all_batches(
    batches: &[RecordBatch],
    spec: &ValidationSpec<'_>,
    lanes: usize,
) -> Option<Vec<bool>> {
    let flags = if lanes <= 1 {
        validate_batch_slice(batches, 0, spec)?
    } else {
        let ranges = split_ranges(batches.len(), lanes);
        let parts = std::thread::scope(|scope| {
            let handles = ranges
                .into_iter()
                .map(|range| {
                    let slice = &batches[range.clone()];
                    let offset = range.start;
                    scope.spawn(move || validate_batch_slice(slice, offset, spec))
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap_or(None))
                .collect::<Vec<_>>()
        });
        merge_exact_flags(parts, spec.ops.len())?
    };
    batches
        .windows(2)
        .all(|pair| boundary_strictly_ascending(spec.plan, &pair[0], &pair[1]))
        .then_some(flags)
}

fn batch_values(batch: &RecordBatch, col: usize) -> &[f64] {
    batch
        .column(col)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("validated Float64Array")
        .values()
}

fn tick_offsets(batches: &[RecordBatch], width: usize) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(batches.len());
    let mut ticks = 0_usize;
    for batch in batches {
        offsets.push(ticks);
        ticks += batch.num_rows() / width;
    }
    offsets
}

fn build_nulls(
    base_tick: usize,
    width: usize,
    min_periods: usize,
    rows: usize,
) -> Option<NullBuffer> {
    let null_ticks = min_periods.saturating_sub(1).saturating_sub(base_tick);
    let null_rows = null_ticks.saturating_mul(width).min(rows);
    if null_rows == 0 {
        return None;
    }
    let mut builder = BooleanBufferBuilder::new(rows);
    builder.append_n(null_rows, false);
    builder.append_n(rows - null_rows, true);
    Some(NullBuffer::new(builder.finish()))
}

fn make_f64_array(values: Vec<f64>, nulls: Option<NullBuffer>) -> ArrayRef {
    Arc::new(Float64Array::new(values.into(), nulls)) as ArrayRef
}

fn make_u64_array(values: Vec<u64>, nulls: Option<NullBuffer>) -> ArrayRef {
    Arc::new(UInt64Array::new(values.into(), nulls)) as ArrayRef
}

fn make_i64_array(values: Vec<i64>, nulls: Option<NullBuffer>) -> ArrayRef {
    Arc::new(Int64Array::new(values.into(), nulls)) as ArrayRef
}

fn attach_single_column(
    batches: &[RecordBatch],
    arrays: Vec<ArrayRef>,
    output_schema: &SchemaRef,
    node_id: &str,
) -> Result<Vec<RecordBatch>> {
    batches
        .iter()
        .zip(arrays)
        .map(|(batch, arr)| {
            let mut columns = batch.columns().to_vec();
            columns.push(arr);
            RecordBatch::try_new(Arc::clone(output_schema), columns).map_err(|error| {
                super::operator_error(
                    node_id,
                    &format!("periodic batch rolling output record is invalid: {error}"),
                )
            })
        })
        .collect()
}

struct MeanWindowState {
    width: usize,
    op: BatchOp,
    sums_a: Vec<f64>,
    sums_b: Vec<f64>,
    tail: Vec<f64>,
    tail_ticks: usize,
    ticks_seen: usize,
}

impl MeanWindowState {
    fn new(width: usize, op: BatchOp) -> Self {
        let max_w = op.max_window();
        let sums_b = if matches!(op, BatchOp::DualMeanDiff { .. }) {
            vec![0.0; width]
        } else {
            Vec::new()
        };
        Self {
            width,
            op,
            sums_a: vec![0.0; width],
            sums_b,
            tail: vec![0.0; max_w.saturating_mul(width)],
            tail_ticks: 0,
            ticks_seen: 0,
        }
    }

    fn prime(
        &mut self,
        batches: &[RecordBatch],
        input_index: usize,
        start_batch: usize,
        base_tick: usize,
    ) {
        self.ticks_seen = base_tick;
        if base_tick == 0 {
            return;
        }
        let need = self.op.max_window().min(base_tick);
        let mut slices = Vec::new();
        let mut remaining = need;
        for b_idx in (0..start_batch).rev() {
            if remaining == 0 {
                break;
            }
            let full = batches[b_idx].num_rows() / self.width;
            let take = full.min(remaining);
            slices.push((b_idx, (full - take)..full));
            remaining -= take;
        }
        slices.reverse();
        let mut dst_tick = 0;
        for (b_idx, range) in slices {
            let vals = batch_values(&batches[b_idx], input_index);
            let len = range.len() * self.width;
            let src = range.start * self.width;
            let dst = dst_tick * self.width;
            self.tail[dst..dst + len].copy_from_slice(&vals[src..src + len]);
            dst_tick += range.len();
        }
        self.tail_ticks = dst_tick;
        self.seed_sums();
    }

    fn seed_sums(&mut self) {
        match self.op {
            BatchOp::SingleMean { window, .. } | BatchOp::SingleSum { window, .. } => {
                sum_tail_suffix(
                    &self.tail,
                    self.tail_ticks,
                    self.width,
                    window,
                    &mut self.sums_a,
                );
            }
            BatchOp::DualMeanDiff {
                left_w, right_w, ..
            } => {
                sum_tail_suffix(
                    &self.tail,
                    self.tail_ticks,
                    self.width,
                    left_w,
                    &mut self.sums_a,
                );
                sum_tail_suffix(
                    &self.tail,
                    self.tail_ticks,
                    self.width,
                    right_w,
                    &mut self.sums_b,
                );
            }
            _ => {}
        }
    }

    fn eval_batch(&mut self, values: &[f64]) -> Vec<f64> {
        let width = self.width;
        let full_ticks = values.len() / width;
        let rem = values.len() % width;
        let mut out = Vec::with_capacity(values.len());
        match self.op {
            BatchOp::SingleMean { window, .. } => {
                self.eval_single(values, full_ticks, window, &mut out);
            }
            BatchOp::SingleSum { window, .. } => {
                self.eval_single_sum(values, full_ticks, window, &mut out);
            }
            BatchOp::DualMeanDiff {
                left_w, right_w, ..
            } => {
                self.eval_diff(values, full_ticks, left_w, right_w, &mut out);
            }
            BatchOp::Ewma { .. }
            | BatchOp::EwmaDiff { .. }
            | BatchOp::Window(_)
            | BatchOp::Stateful(_)
            | BatchOp::ExtraChunk(_)
            | BatchOp::Indicator(_)
            | BatchOp::Macd { .. } => {}
        }
        if rem > 0 {
            self.eval_partial(values, full_ticks, rem, &mut out);
        }
        self.update_tail(values, full_ticks);
        self.ticks_seen += full_ticks;
        out
    }

    fn eval_single_sum(&mut self, values: &[f64], ticks: usize, window: usize, out: &mut Vec<f64>) {
        let width = self.width;
        let prefix = ticks.min(window);
        for local in 0..prefix {
            self.step_sum_prefix(values, local, window, out);
        }
        for local in prefix..ticks {
            let enter = &values[local * width..(local + 1) * width];
            let leave = &values[(local - window) * width..(local - window + 1) * width];
            for j in 0..width {
                let sum = (self.sums_a[j] + enter[j]) - leave[j];
                self.sums_a[j] = sum;
                out.push(sum);
            }
        }
    }

    fn step_sum_prefix(&mut self, values: &[f64], local: usize, window: usize, out: &mut Vec<f64>) {
        let width = self.width;
        let global = self.ticks_seen + local;
        let enter = &values[local * width..(local + 1) * width];
        let leave = leave_row(
            values,
            &self.tail,
            self.tail_ticks,
            width,
            local,
            global,
            window,
        );
        for j in 0..width {
            let sum = advance_sum(self.sums_a[j], enter[j], leave.map(|s| s[j]));
            self.sums_a[j] = sum;
            out.push(sum);
        }
    }

    #[allow(clippy::cast_precision_loss, reason = "window count to Float64 mean")]
    fn eval_single(&mut self, values: &[f64], ticks: usize, window: usize, out: &mut Vec<f64>) {
        let width = self.width;
        let prefix = ticks.min(window);
        for local in 0..prefix {
            self.step_single_prefix(values, local, window, out);
        }
        let denom = window as f64;
        for local in prefix..ticks {
            let enter = &values[local * width..(local + 1) * width];
            let leave = &values[(local - window) * width..(local - window + 1) * width];
            for j in 0..width {
                let sum = (self.sums_a[j] + enter[j]) - leave[j];
                self.sums_a[j] = sum;
                out.push(sum / denom);
            }
        }
    }

    #[allow(clippy::cast_precision_loss, reason = "window count to Float64 mean")]
    fn step_single_prefix(
        &mut self,
        values: &[f64],
        local: usize,
        window: usize,
        out: &mut Vec<f64>,
    ) {
        let width = self.width;
        let global = self.ticks_seen + local;
        let enter = &values[local * width..(local + 1) * width];
        let leave = leave_row(
            values,
            &self.tail,
            self.tail_ticks,
            width,
            local,
            global,
            window,
        );
        let denom = (global + 1).min(window) as f64;
        for j in 0..width {
            let sum = advance_sum(self.sums_a[j], enter[j], leave.map(|s| s[j]));
            self.sums_a[j] = sum;
            out.push(sum / denom);
        }
    }

    #[allow(clippy::cast_precision_loss, reason = "window count to Float64 mean")]
    fn eval_diff(
        &mut self,
        values: &[f64],
        ticks: usize,
        left_w: usize,
        right_w: usize,
        out: &mut Vec<f64>,
    ) {
        let width = self.width;
        let max_w = left_w.max(right_w);
        let prefix = ticks.min(max_w);
        for local in 0..prefix {
            self.step_diff_prefix(values, local, left_w, right_w, out);
        }
        let left_div = left_w as f64;
        let right_div = right_w as f64;
        for local in prefix..ticks {
            let enter = &values[local * width..(local + 1) * width];
            let left_leave = &values[(local - left_w) * width..(local - left_w + 1) * width];
            let right_leave = &values[(local - right_w) * width..(local - right_w + 1) * width];
            for j in 0..width {
                let val = enter[j];
                let sl = (self.sums_a[j] + val) - left_leave[j];
                self.sums_a[j] = sl;
                let sr = (self.sums_b[j] + val) - right_leave[j];
                self.sums_b[j] = sr;
                out.push(sl / left_div - sr / right_div);
            }
        }
    }

    #[allow(clippy::cast_precision_loss, reason = "window count to Float64 mean")]
    fn step_diff_prefix(
        &mut self,
        values: &[f64],
        local: usize,
        left_w: usize,
        right_w: usize,
        out: &mut Vec<f64>,
    ) {
        let width = self.width;
        let global = self.ticks_seen + local;
        let enter = &values[local * width..(local + 1) * width];
        let ll = leave_row(
            values,
            &self.tail,
            self.tail_ticks,
            width,
            local,
            global,
            left_w,
        );
        let rl = leave_row(
            values,
            &self.tail,
            self.tail_ticks,
            width,
            local,
            global,
            right_w,
        );
        let ld = (global + 1).min(left_w) as f64;
        let rd = (global + 1).min(right_w) as f64;
        for j in 0..width {
            let val = enter[j];
            let sl = advance_sum(self.sums_a[j], val, ll.map(|s| s[j]));
            let sr = advance_sum(self.sums_b[j], val, rl.map(|s| s[j]));
            self.sums_a[j] = sl;
            self.sums_b[j] = sr;
            out.push(sl / ld - sr / rd);
        }
    }

    #[allow(clippy::cast_precision_loss, reason = "window count to Float64 mean")]
    fn eval_partial(&mut self, values: &[f64], full_ticks: usize, rem: usize, out: &mut Vec<f64>) {
        let width = self.width;
        let global = self.ticks_seen + full_ticks;
        let enter = &values[full_ticks * width..full_ticks * width + rem];
        match self.op {
            BatchOp::SingleMean { window, .. } => {
                let leave = leave_row(
                    values,
                    &self.tail,
                    self.tail_ticks,
                    width,
                    full_ticks,
                    global,
                    window,
                );
                let denom = (global + 1).min(window) as f64;
                for (j, &val) in enter.iter().enumerate() {
                    let sum = advance_sum(self.sums_a[j], val, leave.map(|s| s[j]));
                    self.sums_a[j] = sum;
                    out.push(sum / denom);
                }
            }
            BatchOp::DualMeanDiff {
                left_w, right_w, ..
            } => {
                let ll = leave_row(
                    values,
                    &self.tail,
                    self.tail_ticks,
                    width,
                    full_ticks,
                    global,
                    left_w,
                );
                let rl = leave_row(
                    values,
                    &self.tail,
                    self.tail_ticks,
                    width,
                    full_ticks,
                    global,
                    right_w,
                );
                let ld = (global + 1).min(left_w) as f64;
                let rd = (global + 1).min(right_w) as f64;
                for (j, &val) in enter.iter().enumerate() {
                    let sl = advance_sum(self.sums_a[j], val, ll.map(|s| s[j]));
                    let sr = advance_sum(self.sums_b[j], val, rl.map(|s| s[j]));
                    self.sums_a[j] = sl;
                    self.sums_b[j] = sr;
                    out.push(sl / ld - sr / rd);
                }
            }
            BatchOp::SingleSum { window, .. } => {
                let leave = leave_row(
                    values,
                    &self.tail,
                    self.tail_ticks,
                    width,
                    full_ticks,
                    global,
                    window,
                );
                for (j, &val) in enter.iter().enumerate() {
                    let sum = advance_sum(self.sums_a[j], val, leave.map(|s| s[j]));
                    self.sums_a[j] = sum;
                    out.push(sum);
                }
            }
            BatchOp::Ewma { .. }
            | BatchOp::EwmaDiff { .. }
            | BatchOp::Window(_)
            | BatchOp::Stateful(_)
            | BatchOp::ExtraChunk(_)
            | BatchOp::Indicator(_)
            | BatchOp::Macd { .. } => {}
        }
    }

    fn update_tail(&mut self, values: &[f64], full_ticks: usize) {
        let max_w = self.op.max_window();
        if max_w == 0 || full_ticks == 0 {
            return;
        }
        let width = self.width;
        if full_ticks >= max_w {
            let src = (full_ticks - max_w) * width;
            self.tail[..max_w * width].copy_from_slice(&values[src..src + max_w * width]);
            self.tail_ticks = max_w;
            return;
        }
        let keep = self.tail_ticks.min(max_w - full_ticks);
        if keep > 0 && self.tail_ticks > keep {
            let shift = (self.tail_ticks - keep) * width;
            self.tail.copy_within(shift..self.tail_ticks * width, 0);
        }
        let dst = keep * width;
        self.tail[dst..dst + full_ticks * width].copy_from_slice(&values[..full_ticks * width]);
        self.tail_ticks = keep + full_ticks;
    }
}

fn sum_tail_suffix(tail: &[f64], tail_ticks: usize, width: usize, window: usize, sums: &mut [f64]) {
    let take = tail_ticks.min(window);
    for tick in (tail_ticks - take)..tail_ticks {
        let row = &tail[tick * width..(tick + 1) * width];
        for (dst, &val) in sums.iter_mut().zip(row) {
            *dst += val;
        }
    }
}

fn leave_row<'a>(
    values: &'a [f64],
    tail: &'a [f64],
    tail_ticks: usize,
    width: usize,
    local: usize,
    global: usize,
    window: usize,
) -> Option<&'a [f64]> {
    if global < window {
        return None;
    }
    if local >= window {
        let base = (local - window) * width;
        return Some(&values[base..base + width]);
    }
    let row = tail_ticks - (window - local);
    Some(&tail[row * width..(row + 1) * width])
}

#[inline]
fn advance_sum(sum: f64, entering: f64, leaving: Option<f64>) -> f64 {
    let added = sum + entering;
    match leaving {
        Some(leave) => added - leave,
        None => added,
    }
}

fn run_mean_chunk(
    batches: &[RecordBatch],
    range: Range<usize>,
    base_tick: usize,
    width: usize,
    op_plan: PeriodicOpPlan,
) -> Vec<ArrayRef> {
    let mut state = MeanWindowState::new(width, op_plan.op);
    state.prime(batches, op_plan.input_index, range.start, base_tick);
    let mut out = Vec::with_capacity(range.len());
    let mut cur_tick = base_tick;
    let min_periods = op_plan.op.min_periods();
    for b_idx in range {
        let batch = &batches[b_idx];
        let vals = state.eval_batch(batch_values(batch, op_plan.input_index));
        let nulls = build_nulls(cur_tick, width, min_periods, batch.num_rows());
        out.push(make_f64_array(vals, nulls));
        cur_tick += batch.num_rows() / width;
    }
    out
}

fn mean_parallel_lanes(batches: &[RecordBatch], workers: usize) -> usize {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows < MIN_PARALLEL_ROWS || batches.len() < 2 || workers <= 1 {
        1
    } else {
        workers.min(batches.len())
    }
}

fn execute_mean_parallel(
    batches: &[RecordBatch],
    width: usize,
    op_plan: PeriodicOpPlan,
    workers: usize,
) -> Result<Vec<ArrayRef>> {
    let lanes = mean_parallel_lanes(batches, workers);
    if lanes <= 1 {
        return Ok(run_mean_chunk(batches, 0..batches.len(), 0, width, op_plan));
    }
    let offsets = tick_offsets(batches, width);
    let ranges = split_ranges(batches.len(), lanes);
    let parts = std::thread::scope(|scope| {
        let handles = ranges
            .into_iter()
            .map(|range| {
                let base_tick = offsets[range.start];
                scope.spawn(move || run_mean_chunk(batches, range, base_tick, width, op_plan))
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| super::internal_error("batch periodic mean lane panicked"))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    Ok(parts.into_iter().flatten().collect())
}

struct EwmaLaneState {
    range: Range<usize>,
    op: BatchOp,
    vals_a: Vec<f64>,
    vals_b: Vec<f64>,
    ticks_seen: u64,
}

impl EwmaLaneState {
    fn new(range: Range<usize>, op: BatchOp) -> Self {
        let len = range.len();
        let vals_b = if matches!(op, BatchOp::EwmaDiff { .. }) {
            vec![0.0; len]
        } else {
            Vec::new()
        };
        Self {
            range,
            op,
            vals_a: vec![0.0; len],
            vals_b,
            ticks_seen: 0,
        }
    }

    fn eval_batch(&mut self, values: &[f64], width: usize) -> Vec<f64> {
        let full_ticks = values.len() / width;
        let rem = values.len() % width;
        let partial = rem.saturating_sub(self.range.start).min(self.range.len());
        let mut out = Vec::with_capacity(full_ticks * self.range.len() + partial);
        match self.op {
            BatchOp::Ewma {
                alpha, cumulative, ..
            } => self.eval_single_ewma(values, width, full_ticks, alpha, cumulative, &mut out),
            BatchOp::EwmaDiff {
                left_alpha,
                left_cum,
                right_alpha,
                right_cum,
                ..
            } => self.eval_diff_ewma(
                values,
                width,
                full_ticks,
                (left_alpha, left_cum),
                (right_alpha, right_cum),
                &mut out,
            ),
            BatchOp::SingleMean { .. }
            | BatchOp::SingleSum { .. }
            | BatchOp::DualMeanDiff { .. }
            | BatchOp::Window(_)
            | BatchOp::Stateful(_)
            | BatchOp::ExtraChunk(_)
            | BatchOp::Indicator(_)
            | BatchOp::Macd { .. } => {}
        }
        if partial > 0 {
            self.eval_partial_ewma(values, width, full_ticks, partial, &mut out);
        }
        self.ticks_seen += u64::try_from(full_ticks).unwrap_or(0);
        out
    }

    fn eval_single_ewma_fast(
        &mut self,
        values: &[f64],
        width: usize,
        tick_range: Range<usize>,
        alpha: f64,
        out: &mut Vec<f64>,
    ) {
        let start = self.range.start;
        let lane_w = self.range.len();
        for local in tick_range {
            let enter = &values[local * width + start..local * width + start + lane_w];
            for (prev, &val) in self.vals_a.iter_mut().zip(enter) {
                let next = *prev + alpha * (val - *prev);
                *prev = next;
                out.push(next);
            }
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "cumulative mean uses the released Float64 sample count conversion"
    )]
    fn eval_single_cum(
        &mut self,
        values: &[f64],
        width: usize,
        tick_range: Range<usize>,
        out: &mut Vec<f64>,
    ) {
        let start = self.range.start;
        let lane_w = self.range.len();
        for local in tick_range {
            let denom = (self.ticks_seen + u64::try_from(local).unwrap_or(0) + 1) as f64;
            let enter = &values[local * width + start..local * width + start + lane_w];
            for (prev, &val) in self.vals_a.iter_mut().zip(enter) {
                let diff = val - *prev;
                let next = if diff.is_finite() {
                    *prev + diff / denom
                } else {
                    let w = 1.0 / denom;
                    *prev * (1.0 - w) + val * w
                };
                *prev = next;
                out.push(next);
            }
        }
    }

    fn eval_single_ewma(
        &mut self,
        values: &[f64],
        width: usize,
        ticks: usize,
        alpha: f64,
        cumulative: bool,
        out: &mut Vec<f64>,
    ) {
        let start = self.range.start;
        let lane_w = self.range.len();
        let mut tick = 0_usize;
        if self.ticks_seen == 0 && ticks > 0 {
            let enter = &values[start..start + lane_w];
            self.vals_a.copy_from_slice(enter);
            out.extend_from_slice(enter);
            tick = 1;
        }
        if alpha.to_bits() != 1.0_f64.to_bits() {
            if cumulative {
                self.eval_single_cum(values, width, tick..ticks, out);
            } else {
                self.eval_single_ewma_fast(values, width, tick..ticks, alpha, out);
            }
            return;
        }
        self.eval_single_ewma_general(values, width, tick..ticks, alpha, cumulative, out);
    }

    fn eval_single_ewma_general(
        &mut self,
        values: &[f64],
        width: usize,
        tick_range: Range<usize>,
        alpha: f64,
        cumulative: bool,
        out: &mut Vec<f64>,
    ) {
        let start = self.range.start;
        let lane_w = self.range.len();
        for local in tick_range {
            let count = self.ticks_seen + u64::try_from(local).unwrap_or(0);
            let enter = &values[local * width + start..local * width + start + lane_w];
            for (prev, &val) in self.vals_a.iter_mut().zip(enter) {
                let (_, next) =
                    next_ewma(count, *prev, Some(val), alpha, cumulative).unwrap_or((count, val));
                *prev = next;
                out.push(next);
            }
        }
    }

    fn eval_diff_ewma_fast(
        &mut self,
        values: &[f64],
        width: usize,
        tick_range: Range<usize>,
        alphas: (f64, f64),
        out: &mut Vec<f64>,
    ) {
        let start = self.range.start;
        let lane_w = self.range.len();
        for local in tick_range {
            let enter = &values[local * width + start..local * width + start + lane_w];
            for ((la, ra), &val) in self.vals_a.iter_mut().zip(&mut self.vals_b).zip(enter) {
                let ln = *la + alphas.0 * (val - *la);
                let rn = *ra + alphas.1 * (val - *ra);
                *la = ln;
                *ra = rn;
                out.push(ln - rn);
            }
        }
    }

    fn eval_diff_ewma_general(
        &mut self,
        values: &[f64],
        width: usize,
        ticks: usize,
        left: (f64, bool),
        right: (f64, bool),
        out: &mut Vec<f64>,
    ) {
        let start = self.range.start;
        let lane_w = self.range.len();
        for local in 0..ticks {
            let count = self.ticks_seen + u64::try_from(local).unwrap_or(0);
            let enter = &values[local * width + start..local * width + start + lane_w];
            for (j, &val) in enter.iter().enumerate() {
                let (_, lnext) = next_ewma(count, self.vals_a[j], Some(val), left.0, left.1)
                    .unwrap_or((count, val));
                let (_, rnext) = next_ewma(count, self.vals_b[j], Some(val), right.0, right.1)
                    .unwrap_or((count, val));
                self.vals_a[j] = lnext;
                self.vals_b[j] = rnext;
                out.push(lnext - rnext);
            }
        }
    }

    fn eval_diff_ewma(
        &mut self,
        values: &[f64],
        width: usize,
        ticks: usize,
        left: (f64, bool),
        right: (f64, bool),
        out: &mut Vec<f64>,
    ) {
        if is_fast_diff_ewma(left, right) {
            let mut tick = 0_usize;
            if self.ticks_seen == 0 && ticks > 0 {
                let start = self.range.start;
                let lane_w = self.range.len();
                let enter = &values[start..start + lane_w];
                self.vals_a.copy_from_slice(enter);
                self.vals_b.copy_from_slice(enter);
                out.extend(std::iter::repeat_n(0.0, lane_w));
                tick = 1;
            }
            self.eval_diff_ewma_fast(values, width, tick..ticks, (left.0, right.0), out);
        } else {
            self.eval_diff_ewma_general(values, width, ticks, left, right, out);
        }
    }

    fn eval_partial_ewma(
        &mut self,
        values: &[f64],
        width: usize,
        full_ticks: usize,
        partial: usize,
        out: &mut Vec<f64>,
    ) {
        let start = self.range.start;
        let count = self.ticks_seen + u64::try_from(full_ticks).unwrap_or(0);
        let enter = &values[full_ticks * width + start..][..partial];
        match self.op {
            BatchOp::Ewma {
                alpha, cumulative, ..
            } => {
                for (j, &val) in enter.iter().enumerate() {
                    let (_, next) = next_ewma(count, self.vals_a[j], Some(val), alpha, cumulative)
                        .unwrap_or((count, val));
                    self.vals_a[j] = next;
                    out.push(next);
                }
            }
            BatchOp::EwmaDiff {
                left_alpha,
                left_cum,
                right_alpha,
                right_cum,
                ..
            } => {
                for (j, &val) in enter.iter().enumerate() {
                    let (_, ln) = next_ewma(count, self.vals_a[j], Some(val), left_alpha, left_cum)
                        .unwrap_or((count, val));
                    let (_, rn) =
                        next_ewma(count, self.vals_b[j], Some(val), right_alpha, right_cum)
                            .unwrap_or((count, val));
                    self.vals_a[j] = ln;
                    self.vals_b[j] = rn;
                    out.push(ln - rn);
                }
            }
            _ => {}
        }
    }
}

fn is_fast_diff_ewma(left: (f64, bool), right: (f64, bool)) -> bool {
    !left.1
        && !right.1
        && left.0.to_bits() != 1.0_f64.to_bits()
        && right.0.to_bits() != 1.0_f64.to_bits()
}

fn interleave_ewma_batch(
    lane_batches: &[Vec<Vec<f64>>],
    lane_ranges: &[Range<usize>],
    local_idx: usize,
    rows: usize,
    width: usize,
) -> Vec<f64> {
    let full_ticks = rows / width;
    let rem = rows % width;
    let mut out = Vec::with_capacity(rows);
    for tick in 0..full_ticks {
        for (lane_data, range) in lane_batches.iter().zip(lane_ranges) {
            let w = range.len();
            let slice = &lane_data[local_idx];
            out.extend_from_slice(&slice[tick * w..(tick + 1) * w]);
        }
    }
    if rem > 0 {
        for (lane_data, range) in lane_batches.iter().zip(lane_ranges) {
            let take = rem.saturating_sub(range.start).min(range.len());
            if take > 0 {
                let slice = &lane_data[local_idx];
                out.extend_from_slice(&slice[slice.len() - take..]);
            }
        }
    }
    out
}

fn execute_ewma_serial(
    batches: &[RecordBatch],
    width: usize,
    op_plan: PeriodicOpPlan,
) -> Vec<ArrayRef> {
    let mut state = EwmaLaneState::new(0..width, op_plan.op);
    let mut out = Vec::with_capacity(batches.len());
    let mut cur_tick = 0_usize;
    let min_periods = op_plan.op.min_periods();
    for batch in batches {
        let vals = state.eval_batch(batch_values(batch, op_plan.input_index), width);
        let nulls = build_nulls(cur_tick, width, min_periods, batch.num_rows());
        out.push(make_f64_array(vals, nulls));
        cur_tick += batch.num_rows() / width;
    }
    out
}

fn ewma_parallel_lanes(batches: &[RecordBatch], width: usize, workers: usize) -> usize {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows < MIN_PARALLEL_ROWS || width < 2 || workers <= 1 {
        1
    } else {
        workers.min(width)
    }
}

fn execute_ewma_parallel(
    batches: &[RecordBatch],
    width: usize,
    op_plan: PeriodicOpPlan,
    workers: usize,
) -> Result<Vec<ArrayRef>> {
    let lanes = ewma_parallel_lanes(batches, width, workers);
    if lanes <= 1 {
        return Ok(execute_ewma_serial(batches, width, op_plan));
    }
    let lane_ranges = split_ranges(width, lanes);
    let mut states: Vec<EwmaLaneState> = lane_ranges
        .iter()
        .map(|range| EwmaLaneState::new(range.clone(), op_plan.op))
        .collect();
    let mut out = Vec::with_capacity(batches.len());
    let mut base_tick = 0_usize;
    for group in batches.chunks(SUPER_BATCH_COUNT) {
        let lane_outs = eval_ewma_group(&mut states, group, op_plan.input_index, width);
        let offsets = tick_offsets(group, width);
        let meta = EwmaGroupMeta {
            group,
            lane_outs: &lane_outs,
            lane_ranges: &lane_ranges,
            offsets: &offsets,
            base_tick,
            width,
            min_periods: op_plan.op.min_periods(),
        };
        out.extend(interleave_ewma_group(&meta, lanes)?);
        base_tick += group.iter().map(|b| b.num_rows() / width).sum::<usize>();
    }
    Ok(out)
}

fn eval_ewma_group(
    states: &mut [EwmaLaneState],
    group: &[RecordBatch],
    input_index: usize,
    width: usize,
) -> Vec<Vec<Vec<f64>>> {
    std::thread::scope(|scope| {
        let handles = states
            .iter_mut()
            .map(|state| {
                scope.spawn(move || {
                    group
                        .iter()
                        .map(|batch| state.eval_batch(batch_values(batch, input_index), width))
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("ewma lane worker panicked"))
            .collect()
    })
}

struct EwmaGroupMeta<'a> {
    group: &'a [RecordBatch],
    lane_outs: &'a [Vec<Vec<f64>>],
    lane_ranges: &'a [Range<usize>],
    offsets: &'a [usize],
    base_tick: usize,
    width: usize,
    min_periods: usize,
}

fn interleave_ewma_slice(meta: &EwmaGroupMeta<'_>, range: Range<usize>) -> Vec<ArrayRef> {
    let mut out = Vec::with_capacity(range.len());
    for local_idx in range {
        let batch = &meta.group[local_idx];
        let vals = interleave_ewma_batch(
            meta.lane_outs,
            meta.lane_ranges,
            local_idx,
            batch.num_rows(),
            meta.width,
        );
        let cur_tick = meta.base_tick + meta.offsets[local_idx];
        let nulls = build_nulls(cur_tick, meta.width, meta.min_periods, batch.num_rows());
        out.push(make_f64_array(vals, nulls));
    }
    out
}

fn interleave_ewma_group(meta: &EwmaGroupMeta<'_>, lanes: usize) -> Result<Vec<ArrayRef>> {
    let ranges = split_ranges(meta.group.len(), lanes.min(meta.group.len().max(1)));
    let parts = std::thread::scope(|scope| {
        let handles = ranges
            .into_iter()
            .map(|range| scope.spawn(move || interleave_ewma_slice(meta, range)))
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| super::internal_error("ewma interleave lane panicked"))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    Ok(parts.into_iter().flatten().collect())
}

#[allow(
    clippy::cast_precision_loss,
    reason = "conservative upper bound for exact binary64 summation"
)]
fn exact_sum_limit(op: BatchOp) -> Option<f64> {
    if !op.needs_exact_sum() {
        return None;
    }
    let max_terms = op.max_window().saturating_add(1);
    Some((MAX_EXACT_SCALED_SUM / EXACT_SCALE) / max_terms as f64)
}

fn is_heavy_chunk_op(op: BatchOp) -> bool {
    matches!(
        op,
        BatchOp::Window(window_ops::WindowOp::Rank { .. })
            | BatchOp::ExtraChunk(
                extra_chunk::ExtraChunkOp::UniqueCount { .. }
                    | extra_chunk::ExtraChunkOp::Decay { .. }
            )
    )
}

fn adaptive_chunk_rows(
    total_rows: usize,
    width: usize,
    workers: usize,
    ops: &[PeriodicOpPlan],
) -> usize {
    let has_heavy = ops.iter().any(|p| is_heavy_chunk_op(p.op));
    let target = if workers > 1 && has_heavy && total_rows >= HEAVY_MIN_CHUNK_ROWS * 2 {
        total_rows
            .div_ceil(workers)
            .clamp(HEAVY_MIN_CHUNK_ROWS, CHUNK_ROWS)
    } else if workers > 1 && total_rows > CHUNK_ROWS {
        total_rows
            .div_ceil(workers)
            .clamp(CHUNK_ROWS / 2, CHUNK_ROWS)
    } else {
        CHUNK_ROWS
    };
    (target / width).max(1) * width
}

fn is_single_chunk_lone_decay(
    ops: &[PeriodicOpPlan],
    first_rows: usize,
    total_rows: usize,
    chunk_rows: usize,
    width: usize,
) -> bool {
    let [single] = ops else {
        return false;
    };
    matches!(
        single.op,
        BatchOp::ExtraChunk(extra_chunk::ExtraChunkOp::Decay { .. })
    ) && first_rows == total_rows
        && total_rows > chunk_rows
        && total_rows <= (CHUNK_ROWS / width) * width
}

fn prepare_periodic_batches(
    input_batches: &[RecordBatch],
    plan: &RollingKernelPlan,
    workers: usize,
    ops: &[PeriodicOpPlan],
) -> Option<(Vec<RecordBatch>, usize, Vec<bool>)> {
    let first = input_batches.iter().find(|b| b.num_rows() != 0)?;
    let width = detect_period(first, plan.partition_columns[0])?;
    let total_rows: usize = input_batches.iter().map(RecordBatch::num_rows).sum();
    let chunk_rows = adaptive_chunk_rows(total_rows, width, workers, ops);

    // When a lone Decay fits one chunk, only the certified kernel needs a split.
    // Validate before slicing so exact decay avoids per-lane thread and tail setup.
    if is_single_chunk_lone_decay(ops, first.num_rows(), total_rows, chunk_rows, width) {
        let flags =
            validated_periodic_plan(std::slice::from_ref(first), plan, ops, width, workers)?;
        let rows = if flags[0] { total_rows } else { chunk_rows };
        return Some((slice_batches(input_batches, rows), width, flags));
    }
    let batches = slice_batches(input_batches, chunk_rows);
    let flags = validated_periodic_plan(&batches, plan, ops, width, workers)?;
    Some((batches, width, flags))
}

fn validated_periodic_plan(
    batches: &[RecordBatch],
    plan: &RollingKernelPlan,
    ops: &[PeriodicOpPlan],
    width: usize,
    workers: usize,
) -> Option<Vec<bool>> {
    let pattern =
        KeyPattern::from_prefix(batches[0].column(plan.partition_columns[0]).as_ref(), width)?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let val_lanes = if total_rows < VAL_PARALLEL_ROWS || batches.len() < 2 {
        1
    } else {
        workers.min(batches.len())
    };
    let op_specs: Vec<(PeriodicOpPlan, Option<f64>)> = ops
        .iter()
        .map(|&op_plan| (op_plan, exact_sum_limit(op_plan.op)))
        .collect();
    let spec = ValidationSpec {
        plan,
        ops: &op_specs,
        pattern: &pattern,
        width,
        total_batches: batches.len(),
    };
    validate_all_batches(batches, &spec, val_lanes)
}

fn execute_core_periodic_op(
    batches: &[RecordBatch],
    width: usize,
    op_plan: PeriodicOpPlan,
    is_exact: bool,
    workers: usize,
) -> Result<Vec<ArrayRef>> {
    match op_plan.op {
        BatchOp::Ewma { .. } | BatchOp::EwmaDiff { .. } => {
            execute_ewma_parallel(batches, width, op_plan, workers)
        }
        _ if is_exact => execute_mean_parallel(batches, width, op_plan, workers),
        _ => compensated_mean::execute_compensated_mean_parallel(batches, width, op_plan, workers),
    }
}

fn execute_extra_or_decay(
    ctx: &ExecCtx<'_>,
    op_plan: PeriodicOpPlan,
    op: extra_chunk::ExtraChunkOp,
    is_exact: bool,
) -> Result<Vec<ArrayRef>> {
    if !is_exact
        && let extra_chunk::ExtraChunkOp::Decay {
            window,
            min_periods,
        } = op
    {
        return certified_decay::execute_certified_decay_parallel(
            certified_decay::CertifiedDecayCtx {
                batches: ctx.batches,
                input_index: op_plan.input_index,
                width: ctx.width,
                window,
                min_periods,
            },
            ctx.workers,
        );
    }
    extra_chunk::execute_extra_chunk_parallel(
        extra_chunk::ExtraChunkCtx {
            batches: ctx.batches,
            input_index: op_plan.input_index,
            width: ctx.width,
            op,
        },
        ctx.workers,
    )
}

#[derive(Clone, Copy)]
struct ExecCtx<'a> {
    batches: &'a [RecordBatch],
    width: usize,
    node_id: &'a str,
    workers: usize,
}

fn execute_periodic_op_arrays(
    ctx: &ExecCtx<'_>,
    op_plan: PeriodicOpPlan,
    is_exact: bool,
) -> Result<Vec<ArrayRef>> {
    match op_plan.op {
        BatchOp::Window(op) => window_ops::execute_window_parallel(
            window_ops::WindowRunCtx {
                batches: ctx.batches,
                input_index: op_plan.input_index,
                width: ctx.width,
                op,
            },
            ctx.workers,
        ),
        BatchOp::Stateful(op) => stateful_ops::execute_stateful_parallel(
            stateful_ops::StatefulRunCtx {
                batches: ctx.batches,
                input_index: op_plan.input_index,
                width: ctx.width,
                op,
                node_id: ctx.node_id,
            },
            ctx.workers,
        ),
        BatchOp::ExtraChunk(op) => execute_extra_or_decay(ctx, op_plan, op, is_exact),
        BatchOp::Indicator(op) => indicator_ops::execute_indicator_parallel(
            indicator_ops::IndicatorRunCtx {
                batches: ctx.batches,
                input_index: op_plan.input_index,
                width: ctx.width,
                op,
            },
            ctx.workers,
        ),
        BatchOp::Macd {
            options, component, ..
        } => {
            let macd_ctx = macd_ops::MacdRunCtx {
                batches: ctx.batches,
                input_index: op_plan.input_index,
                width: ctx.width,
                options,
            };
            Ok(
                macd_ops::execute_macd_arrays(macd_ctx, &[component], ctx.workers)
                    .into_iter()
                    .map(|mut cols| cols.pop().expect("single MACD component"))
                    .collect(),
            )
        }
        _ => execute_core_periodic_op(ctx.batches, ctx.width, op_plan, is_exact, ctx.workers),
    }
}

fn collect_macd_siblings(
    ops: &[PeriodicOpPlan],
    start: usize,
    target_group: usize,
) -> Vec<(usize, usize)> {
    ops.iter()
        .enumerate()
        .skip(start)
        .filter_map(|(idx, op_plan)| match op_plan.op {
            BatchOp::Macd {
                group, component, ..
            } if group == target_group => Some((idx, component)),
            _ => None,
        })
        .collect()
}

enum MultiOpUnit {
    Single {
        out_idx: usize,
        op_plan: PeriodicOpPlan,
        is_exact: bool,
    },
    Macd {
        input_index: usize,
        options: MacdOptions,
        siblings: Vec<(usize, usize)>,
    },
}

fn build_multi_op_units(ops: &[PeriodicOpPlan], exact_flags: &[bool]) -> Vec<MultiOpUnit> {
    let mut covered = vec![false; ops.len()];
    let mut units = Vec::with_capacity(ops.len());
    for (out_idx, &op_plan) in ops.iter().enumerate() {
        if covered[out_idx] {
            continue;
        }
        if let BatchOp::Macd { group, options, .. } = op_plan.op {
            let siblings = collect_macd_siblings(ops, out_idx, group);
            for &(slot_idx, _) in &siblings {
                covered[slot_idx] = true;
            }
            units.push(MultiOpUnit::Macd {
                input_index: op_plan.input_index,
                options,
                siblings,
            });
        } else {
            covered[out_idx] = true;
            units.push(MultiOpUnit::Single {
                out_idx,
                op_plan,
                is_exact: exact_flags[out_idx],
            });
        }
    }
    units
}

fn execute_multi_unit(
    ctx: &ExecCtx<'_>,
    unit: &MultiOpUnit,
) -> Result<Vec<(usize, Vec<ArrayRef>)>> {
    match unit {
        MultiOpUnit::Single {
            out_idx,
            op_plan,
            is_exact,
        } => {
            let arrays = execute_periodic_op_arrays(ctx, *op_plan, *is_exact)?;
            Ok(vec![(*out_idx, arrays)])
        }
        MultiOpUnit::Macd {
            input_index,
            options,
            siblings,
        } => {
            let comps: Vec<usize> = siblings.iter().map(|&(_, c)| c).collect();
            let macd_ctx = macd_ops::MacdRunCtx {
                batches: ctx.batches,
                input_index: *input_index,
                width: ctx.width,
                options: *options,
            };
            let produced = macd_ops::execute_macd_arrays(macd_ctx, &comps, ctx.workers);
            let mut per_slot: Vec<Vec<ArrayRef>> = (0..siblings.len())
                .map(|_| Vec::with_capacity(ctx.batches.len()))
                .collect();
            for cols in produced {
                for (dst, arr) in per_slot.iter_mut().zip(cols) {
                    dst.push(arr);
                }
            }
            Ok(siblings
                .iter()
                .map(|&(slot_idx, _)| slot_idx)
                .zip(per_slot)
                .collect())
        }
    }
}

fn assemble_multi_records(
    batches: &[RecordBatch],
    output_schema: &SchemaRef,
    node_id: &str,
    slots: Vec<Vec<Option<ArrayRef>>>,
) -> Result<Vec<RecordBatch>> {
    let in_cols = batches[0].num_columns();
    batches
        .iter()
        .zip(slots)
        .map(|(batch, derived)| {
            let mut cols = Vec::with_capacity(in_cols + derived.len());
            cols.extend(batch.columns().iter().cloned());
            for item in derived {
                cols.push(item.expect("all multi-output periodic slots filled"));
            }
            RecordBatch::try_new(Arc::clone(output_schema), cols).map_err(|error| {
                super::operator_error(
                    node_id,
                    &format!("periodic multi-output rolling record is invalid: {error}"),
                )
            })
        })
        .collect()
}

type OpGroupResults = Vec<(usize, Vec<ArrayRef>)>;

fn run_multi_units_concurrent(
    ctx: &ExecCtx<'_>,
    units: &[MultiOpUnit],
) -> Result<Vec<OpGroupResults>> {
    let outer_lanes = ctx.workers.min(units.len());
    let inner_workers = (ctx.workers / outer_lanes).max(1);
    let sub_ctx = ExecCtx {
        workers: inner_workers,
        ..*ctx
    };
    let ranges = split_ranges(units.len(), outer_lanes);
    let parts = std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .into_iter()
            .map(|range| {
                scope.spawn(move || {
                    units[range]
                        .iter()
                        .map(|unit| execute_multi_unit(&sub_ctx, unit))
                        .collect::<Result<Vec<_>>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(super::internal_error(
                        "periodic multi-output worker panicked",
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()
    })?;
    Ok(parts.into_iter().flatten().collect())
}

fn execute_multi_periodic_ops(
    ctx: &ExecCtx<'_>,
    output_schema: &SchemaRef,
    ops: &[PeriodicOpPlan],
    exact_flags: &[bool],
) -> Result<Vec<RecordBatch>> {
    let units = build_multi_op_units(ops, exact_flags);
    let results = if units.len() >= 2 && ctx.workers >= 2 {
        run_multi_units_concurrent(ctx, &units)?
    } else {
        units
            .iter()
            .map(|unit| execute_multi_unit(ctx, unit))
            .collect::<Result<Vec<_>>>()?
    };
    let mut slots: Vec<Vec<Option<ArrayRef>>> = (0..ctx.batches.len())
        .map(|_| vec![None; ops.len()])
        .collect();
    for unit_slots in results {
        for (slot_idx, arrays) in unit_slots {
            for (dst, arr) in slots.iter_mut().zip(arrays) {
                dst[slot_idx] = Some(arr);
            }
        }
    }
    assemble_multi_records(ctx.batches, output_schema, ctx.node_id, slots)
}

/// Evaluates periodic canonical-order batch rolling queries directly over input
/// `RecordBatch` slices without `concat_batches` or Arrow row encoding.
pub(in crate::operator::rolling) fn build_periodic_batch_output(
    table: &TableBatch,
    plan: &RollingKernelPlan,
    output_schema: &SchemaRef,
    node_id: &str,
    budget: StateBudget,
) -> Result<Option<Vec<RecordBatch>>> {
    build_periodic_batch_output_slices(table.batches(), plan, output_schema, node_id, budget)
}

/// Evaluates periodic canonical-order batch rolling queries over raw
/// `RecordBatch` slices (including freshly canonicalized batches).
pub(in crate::operator::rolling) fn build_periodic_batch_output_slices(
    input_batches: &[RecordBatch],
    plan: &RollingKernelPlan,
    output_schema: &SchemaRef,
    node_id: &str,
    budget: StateBudget,
) -> Result<Option<Vec<RecordBatch>>> {
    if budget != StateBudget::default() {
        return Ok(None);
    }
    let Some(ops) = match_periodic_ops(plan) else {
        return Ok(None);
    };
    let workers = runtime_workers();
    let Some((batches, width, exact_flags)) =
        prepare_periodic_batches(input_batches, plan, workers, &ops)
    else {
        return Ok(None);
    };
    let ctx = ExecCtx {
        batches: &batches,
        width,
        node_id,
        workers,
    };
    if let [single] = ops.as_slice() {
        let arrays = execute_periodic_op_arrays(&ctx, *single, exact_flags[0])?;
        return attach_single_column(&batches, arrays, output_schema, node_id).map(Some);
    }
    execute_multi_periodic_ops(&ctx, output_schema, &ops, &exact_flags).map(Some)
}
