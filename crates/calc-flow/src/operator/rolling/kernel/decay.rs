//! Certified rolling decay; numerical argument lives in the P2 specification.

use std::{collections::VecDeque, mem::size_of, sync::Arc};

use datafusion::execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};

use crate::operator::rolling_metrics::DecayWork;

const ETA: f64 = f64::from_bits(1);
const UNIT_ROUNDOFF: f64 = 1.0 / 9_007_199_254_740_992.0;
const INTERNAL_TOLERANCE: f64 = 1.0 / 1_099_511_627_776.0;
const EXACT_INTEGER: u128 = 9_007_199_254_740_992;
const REGISTRATION_BYTES: usize = 256;

#[derive(Clone, Copy, Debug)]
pub(super) struct DecayFullConsts {
    pub(super) window: usize,
    pub(super) w_f64: f64,
    pub(super) denom: f64,
    pub(super) gamma: f64,
    pub(super) eta_term: f64,
}

impl DecayFullConsts {
    pub(super) fn new(window: usize) -> Option<Self> {
        let denom = exact_denominator(window, window)?;
        let mu = upper_mul(weight(window.checked_add(1)?), UNIT_ROUNDOFF);
        let lower = (1.0 - mu).next_down();
        if lower <= 0.0 {
            return None;
        }
        let gamma = upper_div(mu, lower);
        let eta_term = upper_div(upper_mul(weight(window.checked_mul(2)?), ETA), lower);
        Some(Self {
            window,
            w_f64: weight(window),
            denom,
            gamma,
            eta_term,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Summary {
    pub(super) sum: f64,
    pub(super) weighted: f64,
    pub(super) sum_error: f64,
    pub(super) weighted_error: f64,
    pub(super) absolute_sum: f64,
}

impl Summary {
    #[inline]
    pub(super) fn remove(&mut self, value: f64) {
        self.weighted -= self.sum;
        self.weighted_error = upper_add(
            upper_add(self.weighted_error, self.sum_error),
            rounding_radius(self.weighted),
        );
        self.sum -= value;
        self.sum_error = upper_add(self.sum_error, rounding_radius(self.sum));
        let diff = self.absolute_sum - value.abs();
        self.absolute_sum = if diff > 0.0 {
            fast_next_up_nonneg(diff)
        } else {
            diff.next_up().max(0.0)
        };
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "the certificate separately proves ordinal conversion exactness"
    )]
    #[inline]
    pub(super) fn add(&mut self, value: f64, ordinal: usize) {
        let product = ordinal as f64 * value;
        self.weighted += product;
        self.weighted_error = upper_add(
            upper_add(self.weighted_error, rounding_radius(product)),
            rounding_radius(self.weighted),
        );
        self.sum += value;
        self.sum_error = upper_add(self.sum_error, rounding_radius(self.sum));
        self.absolute_sum = upper_add(self.absolute_sum, value.abs());
    }

    pub(super) fn bits(self) -> [u64; 5] {
        [
            self.sum.to_bits(),
            self.weighted.to_bits(),
            self.sum_error.to_bits(),
            self.weighted_error.to_bits(),
            self.absolute_sum.to_bits(),
        ]
    }

    #[inline]
    pub(super) fn certified_full(self, c: &DecayFullConsts, one_sign: bool) -> Option<f64> {
        let (value, error) = self.checked_ratio(self.weighted, self.weighted_error, c.denom)?;
        let absolute = if one_sign {
            upper_add(self.weighted.abs(), error)
        } else {
            upper_mul(c.w_f64, self.absolute_sum)
        };
        let sum_error = upper_add(upper_mul(c.gamma, absolute), c.eta_term);
        let sum_bound = upper_add(absolute, sum_error);
        if !sum_bound.is_finite() {
            return None;
        }
        let quotient_bound = upper_div(sum_bound, c.denom);
        let division = upper_add(upper_mul(2.0 * UNIT_ROUNDOFF, quotient_bound), ETA);
        let reference = upper_add(upper_div(sum_error, c.denom), division);
        certify_bound(value, error, c.denom, reference)
    }

    pub(super) fn certified(self, window: usize, valid: usize, one_sign: bool) -> Option<f64> {
        let denominator = exact_denominator(window, valid)?;
        let (numerator, error) = self.numerator(window, valid);
        let (value, error) = self.checked_ratio(numerator, error, denominator)?;
        let absolute = if one_sign {
            upper_add(numerator.abs(), error)
        } else {
            upper_mul(weight(window), self.absolute_sum)
        };
        let reference = reference_error(valid, absolute, denominator)?;
        certify_bound(value, error, denominator, reference)
    }

    #[inline]
    fn checked_ratio(self, numerator: f64, error: f64, denominator: f64) -> Option<(f64, f64)> {
        if !self.finite() || !error.is_finite() {
            return None;
        }
        let value = numerator / denominator;
        value.is_finite().then_some((value, error))
    }

    fn numerator(self, window: usize, valid: usize) -> (f64, f64) {
        let shift = window - valid;
        if shift == 0 {
            return (self.weighted, self.weighted_error);
        }
        let factor = weight(shift);
        let product = factor * self.sum;
        let numerator = self.weighted + product;
        let product_error = upper_add(upper_mul(factor, self.sum_error), rounding_radius(product));
        (
            numerator,
            upper_add(
                upper_add(self.weighted_error, product_error),
                rounding_radius(numerator),
            ),
        )
    }

    #[inline]
    fn finite(self) -> bool {
        let vals_ok = self.sum.is_finite()
            && self.weighted.is_finite()
            && self.sum_error.is_finite()
            && self.weighted_error.is_finite();
        vals_ok
            && self.absolute_sum.is_finite()
            && self
                .sum_error
                .min(self.weighted_error)
                .min(self.absolute_sum)
                >= 0.0
    }
}

#[inline]
fn fast_next_down_nonneg(value: f64) -> f64 {
    let bits = value.to_bits();
    if bits > 0 && bits < 0x7ff0_0000_0000_0000 {
        f64::from_bits(bits - 1)
    } else {
        value.next_down()
    }
}

#[inline]
fn certify_bound(value: f64, error: f64, denominator: f64, reference: f64) -> Option<f64> {
    let candidate = upper_add(upper_div(error, denominator), rounding_radius(value));
    let bound = upper_add(candidate, reference);
    let abs_val = value.abs();
    let diff = abs_val - bound;
    let scale = if diff > 0.0 {
        fast_next_down_nonneg(diff)
    } else {
        0.0
    };
    let tolerance = fast_next_down_nonneg(
        INTERNAL_TOLERANCE + fast_next_down_nonneg(INTERNAL_TOLERANCE * scale),
    );
    (bound < abs_val && bound <= fast_next_down_nonneg(tolerance * 0.25)).then_some(value)
}

#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    valid: usize,
    positive: usize,
    negative: usize,
    infinite: usize,
}

impl Counts {
    fn add(&mut self, value: f64) {
        self.valid += 1;
        self.positive += usize::from(value > 0.0);
        self.negative += usize::from(value < 0.0);
        self.infinite += usize::from(value.is_infinite());
    }

    fn remove(&mut self, value: f64) {
        self.valid -= 1;
        self.positive -= usize::from(value > 0.0);
        self.negative -= usize::from(value < 0.0);
        self.infinite -= usize::from(value.is_infinite());
    }

    const fn one_sign(self) -> bool {
        self.positive == 0 || self.negative == 0
    }
}

#[derive(Debug)]
pub(super) struct OwnedDecay {
    window: usize,
    full_consts: Option<DecayFullConsts>,
    rows: VecDeque<Option<f64>>,
    counts: Counts,
    summary: Summary,
    since_seed: usize,
    pub(super) latest: Option<f64>,
    pool: Arc<dyn MemoryPool>,
    credit: MemoryReservation,
    work: DecayWork,
    #[cfg(test)]
    scanned: usize,
}

impl OwnedDecay {
    pub(super) fn try_new(window: usize, rows: usize, pool: Arc<dyn MemoryPool>) -> Option<Self> {
        let capacity = rows.min(window);
        let credit = MemoryConsumer::new("rolling decay cache").register(&pool);
        let peak = allocation_bytes(capacity.checked_mul(2)?)?;
        credit.try_grow(peak).ok()?;
        let rows = VecDeque::with_capacity(capacity);
        let actual = allocation_bytes(rows.capacity())?;
        if actual > peak {
            return None;
        }
        credit.shrink(peak - actual);
        Some(Self {
            window,
            full_consts: DecayFullConsts::new(window),
            rows,
            counts: Counts::default(),
            summary: Summary::default(),
            since_seed: 0,
            latest: None,
            pool,
            credit,
            work: DecayWork::default(),
            #[cfg(test)]
            scanned: 0,
        })
    }

    pub(super) fn try_clone_for_batch(&self, additional: usize) -> Option<Self> {
        let needed = self.rows.len().saturating_add(additional).min(self.window);
        let mut cloned = Self::try_new(self.window, needed, Arc::clone(&self.pool))?;
        cloned.full_consts = self.full_consts;
        cloned.rows.extend(self.rows.iter().copied());
        cloned
            .work
            .add(RollingWork::DecayCacheCopiedSamples, self.rows.len());
        cloned.counts = self.counts;
        cloned.summary = self.summary;
        cloned.since_seed = self.since_seed;
        cloned.latest = self.latest;
        #[cfg(test)]
        {
            cloned.scanned = 0;
        }
        Some(cloned)
    }

    pub(super) const fn window(&self) -> usize {
        self.window
    }

    pub(super) fn has_full_dense_window(&self) -> bool {
        self.rows.len() == self.window
            && self.counts.valid == self.window
            && self.counts.infinite == 0
            && self.full_consts.is_some()
    }

    /// Steps one steady-state tick directly from the dense periodic input slice
    /// without mutating `self.rows` until [`Self::sync_dense_tail`] runs at batch end.
    #[inline]
    pub(super) fn step_dense_steady(
        &mut self,
        values: &[f64],
        width: usize,
        tick: usize,
        col: usize,
    ) -> f64 {
        let consts = self
            .full_consts
            .expect("steady dense decay requires full_consts");
        let leaving = values[(tick - consts.window) * width + col];
        let entering = values[tick * width + col];
        self.counts.remove(leaving);
        self.summary.remove(leaving);
        self.counts.add(entering);
        self.summary.add(entering, consts.window);
        self.since_seed += 1;
        if self.counts.positive == 0 && self.counts.negative == 0 {
            self.work.add(RollingWork::DecayShortcutRows, 1);
            self.summary = Summary::default();
            self.since_seed = 0;
            return 0.0;
        }
        if self.since_seed >= consts.window {
            self.work.add(RollingWork::DecayScheduledReseedRows, 1);
            return self.reseed_dense_window(
                values,
                width,
                tick,
                col,
                RollingWork::DecayScheduledReseedSamples,
            );
        }
        if let Some(value) = self.summary.certified_full(&consts, self.counts.one_sign()) {
            self.work.add(RollingWork::DecayCertifiedRows, 1);
            return value;
        }
        self.work.add(RollingWork::DecayGuardFallbackRows, 1);
        self.reseed_dense_window(
            values,
            width,
            tick,
            col,
            RollingWork::DecayGuardReseedSamples,
        )
    }

    fn reseed_dense_window(
        &mut self,
        values: &[f64],
        width: usize,
        tick: usize,
        col: usize,
        samples: RollingWork,
    ) -> f64 {
        let window = self.window;
        self.work.add(samples, window);
        let mut summary = Summary::default();
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        let start_tick = tick + 1 - window;
        for ordinal in 1..=window {
            let val = values[(start_tick + ordinal - 1) * width + col];
            summary.add(val, ordinal);
            let w = weight(ordinal);
            numerator += w * val;
            denominator += w;
        }
        self.summary = summary;
        self.since_seed = 0;
        #[cfg(test)]
        {
            self.scanned += window;
        }
        numerator / denominator
    }

    pub(super) fn sync_dense_tail(
        &mut self,
        values: &[f64],
        width: usize,
        ticks: usize,
        col: usize,
        last: f64,
    ) {
        let window = self.window;
        self.work.add(RollingWork::DecayTransitions, ticks - window);
        self.rows.clear();
        let start = ticks - window;
        for tick in start..ticks {
            self.rows.push_back(Some(values[tick * width + col]));
        }
        self.latest = Some(last);
    }

    pub(super) fn valid_count(&self) -> u64 {
        u64::try_from(self.counts.valid).unwrap_or(u64::MAX)
    }

    pub(super) fn bytes(&self) -> usize {
        self.credit.size()
    }

    pub(super) fn seed(&mut self, values: impl IntoIterator<Item = Option<f64>>) {
        for value in values {
            if self.rows.len() == self.window {
                self.rows.pop_front();
            }
            self.rows.push_back(value);
        }
        self.work
            .add(RollingWork::DecayInitialSeedSamples, self.rows.len());
        self.counts = Counts::default();
        self.work
            .add(RollingWork::DecayInitialSeedSamples, self.rows.len());
        for value in self.rows.iter().flatten() {
            self.counts.add(*value);
        }
        self.reseed(RollingWork::DecayInitialSeedSamples);
    }

    #[inline]
    pub(super) fn advance(&mut self, value: Option<f64>) {
        self.work.add(RollingWork::DecayTransitions, 1);
        if self.rows.len() == self.window
            && let Some(leaving) = self.rows.pop_front().flatten()
        {
            self.counts.remove(leaving);
            self.summary.remove(leaving);
        }
        debug_assert!(self.rows.len() < self.rows.capacity());
        self.rows.push_back(value);
        if let Some(value) = value {
            self.counts.add(value);
            self.summary.add(value, self.counts.valid);
        }
        self.since_seed += 1;
        self.refresh_latest();
    }

    #[inline]
    fn refresh_latest(&mut self) {
        if self.counts.valid == 0 {
            self.work.add(RollingWork::DecayShortcutRows, 1);
            self.summary = Summary::default();
            self.latest = None;
            self.since_seed = 0;
        } else if self.counts.positive == 0 && self.counts.negative == 0 {
            self.work.add(RollingWork::DecayShortcutRows, 1);
            self.summary = Summary::default();
            self.latest = Some(0.0);
            self.since_seed = 0;
        } else if self.counts.infinite > 0 {
            self.work.add(RollingWork::DecayGuardFallbackRows, 1);
            self.reseed(RollingWork::DecayGuardReseedSamples);
        } else if self.since_seed >= self.window {
            self.work.add(RollingWork::DecayScheduledReseedRows, 1);
            self.reseed(RollingWork::DecayScheduledReseedSamples);
        } else if let Some(value) = self.certified() {
            self.work.add(RollingWork::DecayCertifiedRows, 1);
            self.latest = Some(value);
        } else {
            self.work.add(RollingWork::DecayGuardFallbackRows, 1);
            self.reseed(RollingWork::DecayGuardReseedSamples);
        }
    }

    fn reseed(&mut self, samples: RollingWork) {
        self.work.add(samples, self.rows.len());
        let mut summary = Summary::default();
        let mut ordinal = 0;
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        let base_weight = self.window - self.counts.valid;
        let (front, back) = self.rows.as_slices();
        for slice in [front, back] {
            for value in slice.iter().flatten() {
                ordinal += 1;
                summary.add(*value, ordinal);
                let w = weight(base_weight + ordinal);
                numerator += w * *value;
                denominator += w;
            }
        }
        self.summary = summary;
        self.latest = (self.counts.valid > 0).then_some(numerator / denominator);
        self.since_seed = 0;
        #[cfg(test)]
        {
            self.scanned += self.rows.len();
        }
    }

    #[inline]
    fn certified(&self) -> Option<f64> {
        if self.counts.valid == self.window
            && let Some(consts) = &self.full_consts
        {
            return self.summary.certified_full(consts, self.counts.one_sign());
        }
        self.summary
            .certified(self.window, self.counts.valid, self.counts.one_sign())
    }
}

fn allocation_bytes(capacity: usize) -> Option<usize> {
    size_of::<OwnedDecay>()
        .checked_add(2 * size_of::<usize>())?
        .checked_add(REGISTRATION_BYTES)?
        .checked_add(capacity.checked_mul(size_of::<Option<f64>>())?)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "the old Float64 scan defines weight conversion for all supported frames"
)]
pub(super) fn weight(value: usize) -> f64 {
    value as f64
}

#[allow(
    clippy::cast_precision_loss,
    reason = "the integer total and weights are checked at most 2^53"
)]
fn exact_denominator(window: usize, count: usize) -> Option<f64> {
    if window as u128 > EXACT_INTEGER || count == 0 || count > window {
        return None;
    }
    let total = exact_weight_total(window, count)?;
    (total <= EXACT_INTEGER).then_some(total as f64)
}

fn exact_weight_total(window: usize, count: usize) -> Option<u128> {
    let mut left = count as u128;
    let mut right = (window as u128)
        .checked_mul(2)?
        .checked_sub(left)?
        .checked_add(1)?;
    if left.is_multiple_of(2) {
        left /= 2;
    } else {
        right /= 2;
    }
    left.checked_mul(right)
}

fn reference_error(count: usize, absolute: f64, denominator: f64) -> Option<f64> {
    let mu = upper_mul(weight(count.checked_add(1)?), UNIT_ROUNDOFF);
    let lower = (1.0 - mu).next_down();
    if lower <= 0.0 {
        return None;
    }
    let gamma = upper_div(mu, lower);
    let sum_error = upper_add(
        upper_mul(gamma, absolute),
        upper_div(upper_mul(weight(count.checked_mul(2)?), ETA), lower),
    );
    let sum_bound = upper_add(absolute, sum_error);
    if !sum_bound.is_finite() {
        return None;
    }
    let quotient_bound = upper_div(sum_bound, denominator);
    let division = upper_add(upper_mul(2.0 * UNIT_ROUNDOFF, quotient_bound), ETA);
    Some(upper_add(upper_div(sum_error, denominator), division))
}

#[inline]
fn fast_next_up_nonneg(value: f64) -> f64 {
    let bits = value.to_bits();
    if bits < 0x7ff0_0000_0000_0000 {
        f64::from_bits(bits + 1)
    } else {
        value.next_up()
    }
}

#[inline]
fn upper_add(left: f64, right: f64) -> f64 {
    fast_next_up_nonneg(left + right)
}

#[inline]
fn upper_mul(left: f64, right: f64) -> f64 {
    fast_next_up_nonneg(left * right)
}

#[inline]
fn upper_div(left: f64, right: f64) -> f64 {
    fast_next_up_nonneg(left / right)
}

#[inline]
fn rounding_radius(value: f64) -> f64 {
    let exp = (value.to_bits() >> 52) & 0x7ff;
    if (54..0x7ff).contains(&exp) {
        return f64::from_bits((exp - 53) << 52);
    }
    rounding_radius_edge(value, exp)
}

#[cold]
fn rounding_radius_edge(value: f64, exp: u64) -> f64 {
    if !value.is_finite() {
        return f64::INFINITY;
    }
    let exponent = i32::try_from(exp).expect("binary64 exponent is eleven bits") - 1023;
    let power = (exponent - 53).max(-1074);
    if power < -1022 {
        f64::from_bits(1_u64 << u32::try_from(power + 1074).expect("subnormal exponent is bounded"))
    } else {
        f64::from_bits(u64::try_from(power + 1023).expect("normal exponent is bounded") << 52)
    }
}

use std::collections::BTreeMap;

use super::super::{
    CompiledEvaluation, CompiledFrame, CompiledRollingOutput, CompiledWindowGroup, KeyValue,
    RollingHistories, ScalarValue,
};
use super::{
    DerivedBuilder, PreparedTypedFill, RollingKernelPlan, ScanKind, TypedGroupInput,
    TypedGroupPlan, TypedOutputKind, TypedOutputPlan, TypedWindowState, internal_error,
};
use crate::{
    Result,
    operator::rolling_metrics::{RollingMetricsRecorder, RollingStage, RollingWork},
};
use datafusion::arrow::{
    array::{Array, Float64Array, UInt64Array},
    datatypes::DataType,
};

const CACHE_BYTES: usize = 64 << 20;

pub(super) fn cache_pool() -> Arc<dyn MemoryPool> {
    Arc::new(datafusion::execution::memory_pool::GreedyMemoryPool::new(
        CACHE_BYTES,
    ))
}

pub(super) fn legacy_fallback_reason(
    schema: &datafusion::arrow::datatypes::Schema,
    outputs: &[CompiledRollingOutput],
    groups: &[CompiledWindowGroup],
) -> Option<String> {
    if !outputs.iter().any(|output| matches!(output.evaluation, CompiledEvaluation::Scan(scan) if scan.kind == ScanKind::Decay)) {
        return None;
    }
    if let Err(reason) = super::compile_typed_groups(schema, groups) {
        return Some(reason);
    }
    outputs.iter().find_map(legacy_scan_fallback_reason)
}

fn legacy_scan_fallback_reason(output: &CompiledRollingOutput) -> Option<String> {
    let CompiledEvaluation::Scan(scan) = output.evaluation else {
        return None;
    };
    if output.input_type != DataType::Float64 {
        return Some("typed scan requires Float64 input".into());
    }
    let CompiledFrame::Rows(rows) = scan.frame else {
        return Some("typed scan requires a row frame".into());
    };
    if usize::try_from(rows).is_err() {
        return Some("scan row window does not fit the platform usize".into());
    }
    if !matches!(
        scan.kind,
        ScanKind::Argmax | ScanKind::Argmin | ScanKind::UniqueCount
    ) {
        return Some("typed scan requires argmax, argmin, or unique_count".into());
    }
    None
}

#[derive(Clone)]
pub(super) struct ReferenceInput {
    pub(super) source: Float64Array,
    values: Float64Array,
    counts: UInt64Array,
}

struct ReferenceBuffers {
    values: Vec<Option<f64>>,
    counts: Vec<u64>,
}

impl ReferenceBuffers {
    fn new(rows: usize) -> Self {
        Self {
            values: vec![None; rows],
            counts: vec![0; rows],
        }
    }
}

pub(super) fn prepare_inputs(
    plan: &RollingKernelPlan,
    fill: &mut PreparedTypedFill,
    input: &datafusion::arrow::record_batch::RecordBatch,
    histories: Option<&RollingHistories>,
    node: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<()> {
    let Some(pool) = &plan.decay_pool else {
        return Ok(());
    };
    let mut preparation = DecayInputPreparation {
        plan,
        input,
        histories,
        node,
        observer,
        pool,
        references: BTreeMap::new(),
        work: DecayWork::default(),
    };
    let result = preparation.prepare(fill);
    if let Some(recorder) = observer {
        recorder.add_decay(&preparation.work);
    }
    result
}

struct DecayInputPreparation<'a> {
    plan: &'a RollingKernelPlan,
    input: &'a datafusion::arrow::record_batch::RecordBatch,
    histories: Option<&'a RollingHistories>,
    node: &'a str,
    observer: Option<&'a RollingMetricsRecorder>,
    pool: &'a Arc<dyn MemoryPool>,
    references: BTreeMap<usize, ReferenceBuffers>,
    work: DecayWork,
}

fn resolve_entity_rows<'a>(
    entity_ids: &[usize],
    entity_rows: &'a super::EntityRows,
    entity_count: usize,
) -> std::borrow::Cow<'a, [super::EntityRow]> {
    if entity_rows.len() == entity_count {
        return std::borrow::Cow::Borrowed(entity_rows.as_slice());
    }
    let mut rows = vec![super::EntityRow { count: 0, first: 0 }; entity_count];
    for (row, &eid) in entity_ids.iter().enumerate() {
        let info = &mut rows[eid];
        if info.count == 0 {
            info.first = row;
        }
        info.count += 1;
    }
    std::borrow::Cow::Owned(rows)
}

#[derive(Clone, Copy)]
struct DecayCacheTarget<'a> {
    ordinal: usize,
    transitions: u64,
    entity_id: usize,
    row_info: super::EntityRow,
    entity_ids: &'a [usize],
    entity_rows: &'a [super::EntityRow],
    columns: &'a [TypedGroupInput],
}

fn build_entity_row_indices(
    entity_ids: &[usize],
    entity_rows: &[super::EntityRow],
) -> Vec<Vec<usize>> {
    let mut grouped: Vec<Vec<usize>> = entity_rows
        .iter()
        .map(|info| Vec::with_capacity(info.count))
        .collect();
    for (row, &eid) in entity_ids.iter().enumerate() {
        grouped[eid].push(row);
    }
    grouped
}

impl DecayInputPreparation<'_> {
    fn prepare(&mut self, fill: &mut PreparedTypedFill) -> Result<()> {
        let entity_rows = resolve_entity_rows(
            &fill.stream.entity_ids,
            &fill.stream.entity_rows,
            fill.stream.state.states.len(),
        );
        let mut lazy_indices: Option<Vec<Vec<usize>>> = None;
        for (entity_id, row_info) in entity_rows.iter().enumerate() {
            if row_info.count == 0 {
                continue;
            }
            let entity = Arc::make_mut(&mut fill.stream.state.states[entity_id]);
            for (ordinal, group) in entity.groups.iter_mut().enumerate() {
                if let TypedWindowState::Decay(cache) = group {
                    let target = DecayCacheTarget {
                        ordinal,
                        transitions: entity.transition_count,
                        entity_id,
                        row_info: *row_info,
                        entity_ids: &fill.stream.entity_ids,
                        entity_rows: entity_rows.as_ref(),
                        columns: &fill.columns,
                    };
                    self.prepare_cache(cache, target, &mut lazy_indices)?;
                }
            }
        }
        let _stage = self
            .observer
            .map(|recorder| recorder.stage(RollingStage::ArrowOutput));
        finish_references(fill, std::mem::take(&mut self.references))
    }

    fn prepare_cache(
        &mut self,
        cache: &mut Option<Arc<OwnedDecay>>,
        target: DecayCacheTarget<'_>,
        lazy_indices: &mut Option<Vec<Vec<usize>>>,
    ) -> Result<()> {
        let TypedGroupPlan::Scan {
            input_index,
            window,
            kind: ScanKind::Decay,
            ..
        } = self.plan.groups[target.ordinal]
        else {
            return Err(internal_error("typed decay cache has no matching plan"));
        };
        let previous = cache.clone();
        let state_stage = self
            .observer
            .map(|recorder| recorder.stage(RollingStage::StatePreparation));
        let history = match previous {
            None => Some(self.history_values(
                target.row_info.first,
                input_index,
                window,
                target.transitions,
            )?),
            Some(_) => None,
        };
        let owned = prepare_owned_cache(
            previous.as_deref(),
            history.as_ref(),
            window,
            target.row_info.count,
            self.pool,
        );
        *cache = owned.map(|mut owned| {
            self.work.merge(std::mem::take(&mut owned.work));
            Arc::new(owned)
        });
        drop(state_stage);
        if cache.is_none() && self.needs_decay_output(target.ordinal) {
            self.prepare_fallback_reference(
                &target,
                previous.as_deref(),
                history,
                window,
                lazy_indices,
            )?;
        }
        Ok(())
    }

    fn prepare_fallback_reference(
        &mut self,
        target: &DecayCacheTarget<'_>,
        previous: Option<&OwnedDecay>,
        history: Option<VecDeque<Option<f64>>>,
        window: usize,
        lazy_indices: &mut Option<Vec<Vec<usize>>>,
    ) -> Result<()> {
        let all_indices = lazy_indices
            .get_or_insert_with(|| build_entity_row_indices(target.entity_ids, target.entity_rows));
        self.prepare_reference(
            target.columns,
            target.ordinal,
            previous,
            history,
            &all_indices[target.entity_id],
            window,
        )
    }

    fn needs_decay_output(&self, ordinal: usize) -> bool {
        self.plan.outputs.iter().any(|output| {
            output.group == ordinal && output.kind == TypedOutputKind::Scan(ScanKind::Decay)
        })
    }

    fn history_values(
        &mut self,
        first: usize,
        input_index: usize,
        window: usize,
        transitions: u64,
    ) -> Result<VecDeque<Option<f64>>> {
        let mut values = VecDeque::new();
        let Some(histories) = self.histories else {
            if transitions > 0 {
                return Err(internal_error(
                    "reference decay requires authoritative retained history",
                ));
            }
            return Ok(values);
        };
        let key = history_entity_key(self.plan, self.input, first, self.node, self.observer)?;
        let Some(history) = histories.by_entity.get(&key) else {
            return Ok(values);
        };
        append_history(&mut values, history, input_index, window, &mut self.work)?;
        Ok(values)
    }

    fn prepare_reference(
        &mut self,
        columns: &[TypedGroupInput],
        ordinal: usize,
        previous: Option<&OwnedDecay>,
        history: Option<VecDeque<Option<f64>>>,
        indices: &[usize],
        window: usize,
    ) -> Result<()> {
        let _stage = self
            .observer
            .map(|recorder| recorder.stage(RollingStage::NumericUpdate));
        let history = match previous {
            Some(previous) => {
                self.work.add(
                    RollingWork::DecayReferenceHistorySamples,
                    previous.rows.len(),
                );
                previous.rows.clone()
            }
            None => history.expect("reference history was read"),
        };
        let TypedGroupInput::Single(values) = &columns[ordinal] else {
            return Err(internal_error("typed decay source is not Float64"));
        };
        let target = self
            .references
            .entry(ordinal)
            .or_insert_with(|| ReferenceBuffers::new(self.input.num_rows()));
        fill_reference(target, history, values, indices, window, &mut self.work);
        Ok(())
    }
}

fn prepare_owned_cache(
    previous: Option<&OwnedDecay>,
    history: Option<&VecDeque<Option<f64>>>,
    window: usize,
    rows: usize,
    pool: &Arc<dyn MemoryPool>,
) -> Option<OwnedDecay> {
    if let Some(previous) = previous {
        return previous.try_clone_for_batch(rows);
    }
    let values = history.expect("reference history was read");
    let mut owned =
        OwnedDecay::try_new(window, values.len().saturating_add(rows), Arc::clone(pool));
    if let Some(owned) = &mut owned {
        owned.seed(values.iter().copied());
    }
    owned
}

fn finish_references(
    fill: &mut PreparedTypedFill,
    references: BTreeMap<usize, ReferenceBuffers>,
) -> Result<()> {
    for (ordinal, buffers) in references {
        let source = match &fill.columns[ordinal] {
            TypedGroupInput::Single(values) => values.clone(),
            _ => return Err(internal_error("typed decay source is not Float64")),
        };
        fill.columns[ordinal] = TypedGroupInput::DecayReference(Box::new(ReferenceInput {
            source,
            values: Float64Array::from(buffers.values),
            counts: UInt64Array::from(buffers.counts),
        }));
    }
    Ok(())
}

pub(super) fn record_work(
    states: &mut [Arc<super::TypedEntityState>],
    entity_ids: &[usize],
    rows: &super::EntityRows,
    observer: Option<&RollingMetricsRecorder>,
) {
    let mut work = DecayWork::default();
    for row in rows {
        let entity = Arc::get_mut(&mut states[entity_ids[row.first]])
            .expect("prepared decay entity is privately owned");
        for group in &mut entity.groups {
            if let TypedWindowState::Decay(Some(cache)) = group {
                let cache = Arc::get_mut(cache).expect("prepared decay cache is privately owned");
                work.merge(std::mem::take(&mut cache.work));
            }
        }
    }
    if let Some(recorder) = observer {
        recorder.add_decay(&work);
    }
}

fn history_entity_key(
    plan: &RollingKernelPlan,
    input: &datafusion::arrow::record_batch::RecordBatch,
    first: usize,
    node: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<Vec<Option<KeyValue>>> {
    plan.partition_columns
        .iter()
        .map(|&index| {
            let value =
                ScalarValue::try_from_array(input.column(index), first).map_err(|error| {
                    internal_error(format!("decay entity key read failed: {error}"))
                })?;
            if let Some(recorder) = observer {
                recorder.add(RollingWork::ScalarValueConversions, 1);
            }
            KeyValue::from_nullable_scalar(&value, node, "rolling")
        })
        .collect()
}

fn append_shared_history(
    values: &mut VecDeque<Option<f64>>,
    shared: &super::super::history::SharedBatchRows,
    input_index: usize,
    window: usize,
    work: &mut DecayWork,
) -> Result<()> {
    let source = shared
        .batch
        .column(input_index)
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| internal_error("columnar decay history is not Float64"))?;
    for row in shared.rows.iter() {
        work.add(RollingWork::DecayReferenceHistorySamples, 1);
        let value = source
            .is_valid(row)
            .then(|| source.value(row))
            .filter(|v| !v.is_nan());
        push_history(values, value, window);
    }
    Ok(())
}

fn append_chunk_history(
    values: &mut VecDeque<Option<f64>>,
    chunk: super::super::history::HistoryChunkRef<'_>,
    input_index: usize,
    window: usize,
    work: &mut DecayWork,
) -> Result<()> {
    match chunk {
        super::super::history::HistoryChunkRef::Scalar(rows) => {
            for row in rows {
                let ScalarValue::Float64(value) = &row[input_index] else {
                    return Err(internal_error("decay history is not Float64"));
                };
                work.add(RollingWork::DecayReferenceHistorySamples, 1);
                push_history(values, value.filter(|value| !value.is_nan()), window);
            }
        }
        super::super::history::HistoryChunkRef::Columnar(record) => {
            let source = record
                .column(input_index)
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| internal_error("columnar decay history is not Float64"))?;
            for value in source {
                work.add(RollingWork::DecayReferenceHistorySamples, 1);
                push_history(values, value.filter(|value| !value.is_nan()), window);
            }
        }
        super::super::history::HistoryChunkRef::Shared(shared) => {
            append_shared_history(values, shared, input_index, window, work)?;
        }
    }
    Ok(())
}

fn append_history(
    values: &mut VecDeque<Option<f64>>,
    history: &super::super::EntityRollingState,
    input_index: usize,
    window: usize,
    work: &mut DecayWork,
) -> Result<()> {
    for chunk in history.retained_chunks() {
        append_chunk_history(values, chunk, input_index, window, work)?;
    }
    Ok(())
}

fn push_history(values: &mut VecDeque<Option<f64>>, value: Option<f64>, window: usize) {
    if values.len() == window {
        values.pop_front();
    }
    values.push_back(value);
}

fn fill_reference(
    target: &mut ReferenceBuffers,
    mut history: VecDeque<Option<f64>>,
    source: &Float64Array,
    indices: &[usize],
    window: usize,
    work: &mut DecayWork,
) {
    for &row in indices {
        work.add(RollingWork::DecayTransitions, 1);
        work.add(RollingWork::DecayQuotaReferenceRows, 1);
        push_history(
            &mut history,
            super::valid_float64(source, row, false),
            window,
        );
        work.add(RollingWork::DecayReferenceScanSamples, history.len());
        let valid = history.iter().flatten().count();
        work.add(RollingWork::DecayReferenceScanSamples, history.len());
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for (ordinal, value) in history.iter().flatten().enumerate() {
            let weight = weight(window - valid + ordinal + 1);
            numerator += weight * *value;
            denominator += weight;
        }
        target.counts[row] = u64::try_from(valid).unwrap_or(u64::MAX);
        target.values[row] = (valid > 0).then_some(numerator / denominator);
    }
}

pub(super) fn append_reference(
    builder: &mut DerivedBuilder,
    output: &TypedOutputPlan,
    input: &TypedGroupInput,
    row: usize,
) -> Result<()> {
    let (DerivedBuilder::Float(builder, _), TypedGroupInput::DecayReference(reference)) =
        (builder, input)
    else {
        return Err(internal_error(
            "reference decay output has no prepared Float64 input",
        ));
    };
    if reference.counts.value(row) < output.min_periods || reference.values.is_null(row) {
        builder.append_null();
    } else {
        builder.append_value(reference.values.value(row));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    use super::*;

    fn pool(bytes: usize) -> Arc<dyn MemoryPool> {
        Arc::new(GreedyMemoryPool::new(bytes))
    }

    fn close(left: f64, right: f64) {
        if right.is_nan() {
            assert!(left.is_nan());
        } else if right.is_infinite() || right == 0.0 {
            assert_eq!(left.to_bits(), right.to_bits());
        } else {
            assert!((left - right).abs() <= 1e-12 + 1e-12 * left.abs().max(right.abs()));
        }
    }

    #[test]
    fn p2_decay_certificate_repairs_magnitude_eviction_and_overflow() {
        for (window, values, expected) in [
            (
                2,
                vec![Some(1e20), Some(1.0), Some(1.0)],
                vec![1e20, 1e20 / 3.0, 1.0],
            ),
            (2, vec![Some(1e308)], vec![f64::INFINITY]),
            (
                3,
                vec![Some(1.0), None, Some(4.0)],
                vec![1.0, 1.0, 14.0 / 5.0],
            ),
            (
                2,
                vec![
                    Some(f64::INFINITY),
                    Some(f64::NEG_INFINITY),
                    Some(2.0),
                    Some(3.0),
                ],
                vec![f64::INFINITY, f64::NAN, f64::NEG_INFINITY, 8.0 / 3.0],
            ),
        ] {
            let mut state = OwnedDecay::try_new(window, window, pool(1 << 20)).unwrap();
            for (value, expected) in values.into_iter().zip(expected) {
                state.advance(value);
                close(state.latest.unwrap(), expected);
            }
        }
    }

    #[test]
    fn p2_decay_cache_credit_tracks_allocation_owners_and_deep_copies() {
        let limit = pool(1 << 20);
        let state = Arc::new(OwnedDecay::try_new(64, 64, Arc::clone(&limit)).unwrap());
        let once = limit.reserved();
        assert!(once >= 64 * size_of::<Option<f64>>());
        let shallow = Arc::clone(&state);
        assert_eq!(limit.reserved(), once);
        let deep = state.try_clone_for_batch(0).unwrap();
        assert!(limit.reserved() > once);
        drop(deep);
        assert_eq!(limit.reserved(), once);
        drop(shallow);
        drop(state);
        assert_eq!(limit.reserved(), 0);
        assert!(OwnedDecay::try_new(64, 64, pool(1)).is_none());
    }

    #[test]
    fn p2_decay_rounding_radius_handles_ieee_boundaries() {
        assert_eq!(rounding_radius(0.0).to_bits(), f64::from_bits(1).to_bits());
        assert_eq!(
            rounding_radius(f64::from_bits(1)).to_bits(),
            f64::from_bits(1).to_bits()
        );
        assert_eq!(
            rounding_radius(f64::MIN_POSITIVE).to_bits(),
            f64::from_bits(1).to_bits()
        );
        assert_eq!(rounding_radius(1.0).to_bits(), 2.0_f64.powi(-53).to_bits());
        assert_eq!(
            rounding_radius(f64::MAX).to_bits(),
            2.0_f64.powi(970).to_bits()
        );
    }

    #[test]
    fn p2_extra_decay_normal_work_and_recovered_candidates_remain_certified() {
        for window in [20, 256, 1000] {
            let mut state = OwnedDecay::try_new(window, window, pool(1 << 20)).unwrap();
            let mut recovered = None;
            for index in 0..(4 * window + 17) {
                let value = (index % 23 != 0)
                    .then(|| 100.0 + (f64::from(u32::try_from(index).unwrap()) * 0.17).sin());
                state.advance(value);
                if let Some(recovered) = &mut recovered {
                    OwnedDecay::advance(recovered, value);
                    match (state.latest, recovered.latest) {
                        (Some(left), Some(right)) => close(left, right),
                        values => assert_eq!(values, (None, None)),
                    }
                }
                if index == 2 * window + 3 {
                    let mut rebuilt = OwnedDecay::try_new(window, window, pool(1 << 20)).unwrap();
                    rebuilt.seed(state.rows.iter().copied());
                    recovered = Some(rebuilt);
                }
                assert_reference_readout(&state, window);
            }
            assert!(
                state.scanned < 8 * (4 * window + 17),
                "window={window}, samples={}",
                state.scanned
            );
        }
    }

    fn assert_reference_readout(state: &OwnedDecay, window: usize) {
        let valid = state.rows.iter().flatten().count();
        if valid > 0 {
            let mut sum = 0.0;
            let mut denominator = 0.0;
            for (ordinal, value) in state.rows.iter().flatten().enumerate() {
                let weight = weight(window - valid + ordinal + 1);
                sum += weight * *value;
                denominator += weight;
            }
            close(state.latest.unwrap(), sum / denominator);
        } else {
            assert!(state.latest.is_none());
        }
    }

    #[test]
    fn p2_extra_decay_preserves_subnormal_and_signed_zero_readouts() {
        let values = [
            Some(-0.0),
            Some(0.0),
            None,
            Some(f64::from_bits(1)),
            Some(-f64::from_bits(1)),
            Some(f64::MIN_POSITIVE),
            Some(-f64::MIN_POSITIVE),
            Some(1e308),
            Some(-1e308),
            None,
        ];
        for window in [1, 2, 3] {
            let mut state = OwnedDecay::try_new(window, window, pool(1 << 20)).unwrap();
            for value in values {
                state.advance(value);
                let valid = state.rows.iter().flatten().count();
                if valid == 0 {
                    assert!(state.latest.is_none());
                    continue;
                }
                let mut numerator = 0.0;
                let mut denominator = 0.0;
                for (ordinal, value) in state.rows.iter().flatten().enumerate() {
                    let factor = weight(window - valid + ordinal + 1);
                    numerator += factor * *value;
                    denominator += factor;
                }
                close(state.latest.unwrap(), numerator / denominator);
            }
        }
    }

    fn dense_decay_sample(tick: usize, col: usize) -> f64 {
        let t = f64::from(u32::try_from(tick).unwrap());
        match col {
            0 => 100.0 + t * 0.13,
            1 if (25..50).contains(&tick) => 0.0,
            1 => -50.0 + t * 1.7,
            2 if tick == 30 => 1e18,
            2 => 1.0 + f64::from(u32::try_from(tick % 7).unwrap()),
            _ => (t * 0.37).sin() * 25.0,
        }
    }

    fn verify_dense_steady_column(
        values: &[f64],
        width: usize,
        ticks: usize,
        window: usize,
        col: usize,
    ) {
        let mut row_state = OwnedDecay::try_new(window, window, pool(1 << 20)).unwrap();
        let mut dense_state = OwnedDecay::try_new(window, window, pool(1 << 20)).unwrap();
        let seed = [Some(10.0), None, Some(20.0), Some(30.0)];
        row_state.seed(seed);
        dense_state.seed(seed);
        for tick in 0..ticks {
            let sample = values[tick * width + col];
            row_state.advance(Some(sample));
            let dense_out = if tick < window {
                dense_state.advance(Some(sample));
                dense_state.latest.unwrap()
            } else {
                dense_state.step_dense_steady(values, width, tick, col)
            };
            assert_eq!(
                dense_out.to_bits(),
                row_state.latest.unwrap().to_bits(),
                "col={col}, tick={tick}"
            );
        }
        dense_state.sync_dense_tail(values, width, ticks, col, row_state.latest.unwrap());
        assert_eq!(dense_state.rows, row_state.rows);
        assert_eq!(dense_state.summary.bits(), row_state.summary.bits());
        assert_eq!(dense_state.since_seed, row_state.since_seed);
        assert_eq!(
            dense_state.latest.unwrap().to_bits(),
            row_state.latest.unwrap().to_bits()
        );
        row_state.advance(Some(42.5));
        dense_state.advance(Some(42.5));
        assert_eq!(
            dense_state.latest.unwrap().to_bits(),
            row_state.latest.unwrap().to_bits()
        );
    }

    #[test]
    fn dense_steady_decay_matches_row_advance_bit_for_bit() {
        let width = 4_usize;
        let window = 20_usize;
        let ticks = 85_usize;
        let values: Vec<f64> = (0..ticks)
            .flat_map(|tick| (0..width).map(move |col| dense_decay_sample(tick, col)))
            .collect();
        for col in 0..width {
            verify_dense_steady_column(&values, width, ticks, window, col);
        }
    }
}
