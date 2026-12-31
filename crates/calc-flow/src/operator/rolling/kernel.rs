//! Typed, allocation-bounded rolling kernels selected from the semantic plan.
//!
//! This module deliberately owns no watermark or checkpoint policy. Callers
//! may invoke a typed kernel only after the finality layer has established the
//! rows that are safe to process.

use std::{
    borrow::Cow,
    cmp::Ordering,
    collections::{HashMap, VecDeque},
    mem::size_of,
    sync::Arc,
    time::{Duration, Instant},
};

use datafusion::arrow::{
    array::{
        Array, ArrayRef, AsArray, Date32Array, Date64Array, DurationMicrosecondArray, Float64Array,
        Float64Builder, Int64Array, Int64Builder, StringArray, StringBuilder,
        Time64MicrosecondArray, TimestampMicrosecondArray, UInt64Array, UInt64Builder,
        new_null_array,
    },
    compute::{cast, interleave},
    datatypes::{DataType, Int64Type, Schema, TimeUnit, TimestampMicrosecondType, UInt64Type},
    record_batch::RecordBatch,
    row::{RowConverter, SortField},
};
use sha2::{Digest, Sha256};

use super::budget::StateCharge;
use super::{
    CompiledAggregate, CompiledDifference, CompiledEvaluation, CompiledEwma, CompiledFloatReadout,
    CompiledFrame, CompiledPairAggregate, CompiledRollingOutput, CompiledWindowGroup,
    FloatRowsExtrema, FloatRowsUnique, PairAccumulator, ScanKind, Statistic, SumClass, SumState,
    WindowAccumulator,
    generated_kernel_manifest::{
        GeneratedComplexity, GeneratedTransition, generated_kernel_capability,
    },
    internal_error, operator_error,
};
use crate::accumulate::ArithmeticError;
use crate::array::{
    MacdOptions,
    indicators::{AtrKernel, MacdKernel, MacdParameters, RsiKernel},
};
#[cfg(test)]
use crate::operator::periodic_utf8::UTF8_LAG_CHECKS;
use crate::operator::periodic_utf8::{
    REPEATED_UTF8_MAX_PERIOD, proves_periodic_order, repeated_utf8_period,
};
use crate::{
    Result,
    operator::rolling_metrics::{
        RollingMetricsRecorder, RollingStage, RollingWork, RollingWorkBatch,
    },
};

mod batch_entity_parallel;
pub(in crate::operator::rolling) mod batch_periodic;
#[cfg(test)]
mod batch_periodic_tests;
mod cumulative;
mod decay;
mod decay_rows;
mod duration;
mod extrema_rows;
#[cfg(test)]
mod extrema_rows_tests;
mod in_place;
mod mean;
mod numeric_rows;
mod pair_rows;
#[cfg(test)]
mod pair_rows_tests;
mod rank_rows;
#[cfg(test)]
mod rank_rows_tests;
mod signed_rows;
#[cfg(test)]
mod signed_rows_tests;
mod slab;
use cumulative::TypedCumulativeState;
pub(super) use slab::PERIODIC_MIN_PARALLEL_ROWS;
mod sorted;
pub(super) use sorted::SortedRollingState;
pub(super) mod entity_parallel;

#[cfg(test)]
pub(super) mod entity_parallel_tests;

#[cfg(test)]
pub(super) fn shared_rows_test_pool(
    pool: Arc<dyn datafusion::execution::memory_pool::MemoryPool>,
) -> impl Drop {
    numeric_rows::test_pool_scope(pool)
}

const ROLLING_KERNEL_PLAN_VERSION: u32 = 1;
pub(in crate::operator::rolling) const ENTITY_PARALLEL_MIN_ROWS: usize = 64_000;

#[cfg(test)]
thread_local! {
    static GENERIC_ROW_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static EXACT_ROW_UPDATES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static GENERIC_F64_BUILDER_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static INSTALLATION_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ENTITY_SIZE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static DIRECT_ORDER_COMPARISONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static DIRECT_ENTITY_KEY_ENCODINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static DENSE_ENTITY_ROUTE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn record_direct_entity_key_encodings(count: usize) {
    DIRECT_ENTITY_KEY_ENCODINGS.with(|counter| counter.set(counter.get() + count));
}

#[cfg(test)]
pub(super) fn take_direct_entity_key_encodings() -> usize {
    DIRECT_ENTITY_KEY_ENCODINGS.with(|counter| counter.replace(0))
}

/// Selected executable family for one immutable rolling kernel plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum KernelSelection {
    /// Columnar primitive numeric aggregates and EWMA recurrence.
    OrderedPrimitive,
    /// The semantic shape requires the general row kernel.
    General,
}

/// Per-row transition complexity advertised by the selected kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum KernelComplexity {
    AmortizedConstant,
    General,
}

pub(super) struct KernelOrder {
    state_layout_version: u32,
    event_time_index: usize,
    order_columns: Vec<usize>,
    partition_columns: Vec<usize>,
    sequence_columns: Vec<usize>,
}

impl KernelOrder {
    pub(super) fn new(
        state_layout_version: u32,
        event_time_index: usize,
        order_columns: Vec<usize>,
        partition_columns: Vec<usize>,
        sequence_columns: Vec<usize>,
    ) -> Self {
        Self {
            state_layout_version,
            event_time_index,
            order_columns,
            partition_columns,
            sequence_columns,
        }
    }
}

/// Immutable execution plan derived from a validated rolling declaration.
#[derive(Clone, Debug)]
pub(super) struct RollingKernelPlan {
    version: u32,
    state_layout_version: u32,
    selection: KernelSelection,
    complexity: KernelComplexity,
    event_time_index: usize,
    order_columns: Vec<usize>,
    partition_columns: Vec<usize>,
    sequence_columns: Vec<usize>,
    nan_as_value: bool,
    groups: Vec<TypedGroupPlan>,
    shared_rows: Option<numeric_rows::SharedRowsShape>,
    outputs: Vec<TypedOutputPlan>,
    fallback_reason: Option<String>,
    estimated_state_bytes_per_entity: usize,
    fingerprint: String,
    checkpoint_fingerprint: Option<String>,
    decay_pool: Option<Arc<dyn datafusion::execution::memory_pool::MemoryPool>>,
}

#[derive(Clone, Copy, Debug)]
enum TypedGroupPlan {
    Cumulative {
        input_index: usize,
        statistic: Statistic,
        storage: OutputStorage,
    },
    Numeric {
        input_index: usize,
        frame: TypedFrame,
        dispersion: bool,
    },
    Count {
        input_index: usize,
        frame: TypedFrame,
    },
    Signed {
        input_index: usize,
        frame: TypedFrame,
        dispersion: bool,
    },
    Unsigned {
        input_index: usize,
        frame: TypedFrame,
        dispersion: bool,
    },
    Extrema {
        input_index: usize,
        frame: TypedFrame,
        descending: bool,
        storage: OutputStorage,
    },
    Pair {
        left_index: usize,
        right_index: usize,
        frame: TypedFrame,
    },
    Ewma {
        input_index: usize,
        alpha: f64,
        cumulative: bool,
    },
    Scan {
        input_index: usize,
        kind: ScanKind,
        window: usize,
        storage: OutputStorage,
    },
    DurationScan {
        input_index: usize,
        kind: ScanKind,
        duration: u64,
        storage: OutputStorage,
    },
    Lag {
        input_index: usize,
        periods: usize,
        storage: OutputStorage,
    },
    Macd {
        input_index: usize,
        options: MacdOptions,
    },
    Rsi {
        input_index: usize,
        period: u64,
    },
    Atr {
        inputs: [usize; 3],
        period: u64,
    },
}

impl TypedGroupPlan {
    const fn frame(self) -> Option<TypedFrame> {
        match self {
            Self::Numeric { frame, .. }
            | Self::Count { frame, .. }
            | Self::Signed { frame, .. }
            | Self::Unsigned { frame, .. }
            | Self::Extrema { frame, .. }
            | Self::Pair { frame, .. } => Some(frame),
            Self::Scan { window, .. } => Some(TypedFrame::Rows(window)),
            Self::DurationScan { duration, .. } => Some(TypedFrame::Duration(duration)),
            Self::Lag { periods, .. } => {
                Some(TypedFrame::Rows(if periods == 0 { 1 } else { periods }))
            }
            Self::Ewma { .. }
            | Self::Cumulative { .. }
            | Self::Macd { .. }
            | Self::Rsi { .. }
            | Self::Atr { .. } => None,
        }
    }
    fn dispersion_mut(&mut self) -> Option<&mut bool> {
        match self {
            Self::Numeric { dispersion, .. }
            | Self::Signed { dispersion, .. }
            | Self::Unsigned { dispersion, .. } => Some(dispersion),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum TypedFrame {
    Rows(usize),
    Duration(u64),
}

impl TypedFrame {
    const fn estimated_samples(self) -> usize {
        match self {
            Self::Rows(rows) => rows,
            Self::Duration(_) => 0,
        }
    }
}

impl TryFrom<CompiledFrame> for TypedFrame {
    type Error = String;

    fn try_from(frame: CompiledFrame) -> std::result::Result<Self, Self::Error> {
        match frame {
            CompiledFrame::Rows(rows) => usize::try_from(rows)
                .map(Self::Rows)
                .map_err(|_| "row window does not fit the platform usize".to_owned()),
            CompiledFrame::Duration(micros) => Ok(Self::Duration(micros)),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TypedOutputPlan {
    group: usize,
    kind: TypedOutputKind,
    storage: OutputStorage,
    min_periods: u64,
    ddof: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TypedOutputKind {
    Statistic(Statistic),
    Covariance,
    Correlation,
    Ewma,
    Scan(ScanKind),
    Lag,
    Delta,
    Macd(usize),
    Rsi,
    Atr,
    Difference {
        left: TypedFloatReadout,
        right: TypedFloatReadout,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TypedFloatReadout {
    group: usize,
    kind: TypedFloatReadoutKind,
    min_periods: u64,
    ddof: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TypedFloatReadoutKind {
    Mean,
    Variance,
    Stddev,
    Ewma,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OutputStorage {
    Count,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float32,
    Float64,
    Value,
    Utf8,
    TimestampMicrosecond,
    TimestampMicrosecondUtc,
    Date32,
    Date64,
    Time64Microsecond,
    DurationMicrosecond,
}

impl OutputStorage {
    const fn is_signed(self) -> bool {
        matches!(
            self,
            Self::Int8
                | Self::Int16
                | Self::Int32
                | Self::Int64
                | Self::TimestampMicrosecond
                | Self::TimestampMicrosecondUtc
                | Self::Date32
                | Self::Date64
                | Self::Time64Microsecond
                | Self::DurationMicrosecond
        )
    }

    const fn is_unsigned(self) -> bool {
        matches!(
            self,
            Self::UInt8 | Self::UInt16 | Self::UInt32 | Self::UInt64
        )
    }

    const fn is_float(self) -> bool {
        matches!(self, Self::Float32 | Self::Float64)
    }

    fn data_type(self) -> DataType {
        match self {
            Self::Count | Self::UInt64 => DataType::UInt64,
            Self::Int8 => DataType::Int8,
            Self::Int16 => DataType::Int16,
            Self::Int32 => DataType::Int32,
            Self::Int64 => DataType::Int64,
            Self::UInt8 => DataType::UInt8,
            Self::UInt16 => DataType::UInt16,
            Self::UInt32 => DataType::UInt32,
            Self::Float32 => DataType::Float32,
            Self::Float64 => DataType::Float64,
            Self::Value => unreachable!("Arrow value outputs carry their input type"),
            Self::Utf8 => DataType::Utf8,
            Self::TimestampMicrosecond => DataType::Timestamp(TimeUnit::Microsecond, None),
            Self::TimestampMicrosecondUtc => {
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
            }
            Self::Date32 => DataType::Date32,
            Self::Date64 => DataType::Date64,
            Self::Time64Microsecond => DataType::Time64(TimeUnit::Microsecond),
            Self::DurationMicrosecond => DataType::Duration(TimeUnit::Microsecond),
        }
    }
}

enum TypedGroupInput {
    DecayReference(Box<decay::ReferenceInput>),
    Single(Float64Array),
    Values(ArrayRef),
    Utf8(StringArray),
    Signed(Int64Array),
    Unsigned(UInt64Array),
    Pair(Float64Array, Float64Array),
    Rsi(Float64Array, String, u64),
    Atr([Float64Array; 3], [String; 3], u64),
}

/// Stage-level facts from one typed kernel invocation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct RollingKernelMetrics {
    pub input_validation_ns: u64,
    pub order_proof_ns: u64,
    pub sort_permutation_ns: u64,
    pub gather_ns: u64,
    pub entity_encode_ns: u64,
    pub kernel_ns: u64,
    pub output_build_ns: u64,
    pub order_proof_rows: usize,
    pub entities: usize,
    pub input_rows: usize,
    pub output_rows: usize,
    pub state_bytes: usize,
    pub scalar_value_conversions: usize,
    pub sort_count: usize,
}

struct OrderProof {
    last_identity: Option<Vec<u8>>,
    elapsed_ns: u64,
}

/// Row-encoded canonical identities of a batch's first and last rows.
type OrderBounds = (Vec<u8>, Vec<u8>);

/// The first adjacent pair that breaks strict canonical order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OrderViolation {
    Duplicate(usize),
    Descending,
}

struct OrderScan {
    violation: Option<OrderViolation>,
    bounds: Option<OrderBounds>,
}

/// A proven batch carries its bounds unless it is empty.
enum CanonicalOrder {
    Unproven,
    Proven(Option<OrderBounds>),
}

/// Non-null single-column entity array compared and routed without row encoding.
#[derive(Clone, Copy)]
pub(super) enum DirectEntities<'a> {
    Utf8(&'a StringArray),
    Signed(&'a [i64]),
    Unsigned(&'a [u64]),
}

impl<'a> DirectEntities<'a> {
    pub(super) fn from_array(array: &'a dyn Array) -> Option<Self> {
        if array.null_count() != 0 {
            return None;
        }
        match array.data_type() {
            DataType::Utf8 => array.as_string_opt::<i32>().map(Self::Utf8),
            DataType::Int64 => array
                .as_primitive_opt::<Int64Type>()
                .map(|a| Self::Signed(a.values())),
            DataType::UInt64 => array
                .as_primitive_opt::<UInt64Type>()
                .map(|a| Self::Unsigned(a.values())),
            _ => None,
        }
    }

    pub(super) fn len(self) -> usize {
        match self {
            Self::Utf8(arr) => arr.len(),
            Self::Signed(vals) => vals.len(),
            Self::Unsigned(vals) => vals.len(),
        }
    }

    pub(super) fn compare(self, left: usize, right: usize) -> Ordering {
        match self {
            Self::Utf8(arr) => arr.value(left).as_bytes().cmp(arr.value(right).as_bytes()),
            Self::Signed(vals) => vals[left].cmp(&vals[right]),
            Self::Unsigned(vals) => vals[left].cmp(&vals[right]),
        }
    }

    pub(super) fn compare_with(self, left: usize, other: Self, right: usize) -> Ordering {
        match (self, other) {
            (Self::Utf8(a), Self::Utf8(b)) => {
                a.value(left).as_bytes().cmp(b.value(right).as_bytes())
            }
            (Self::Signed(a), Self::Signed(b)) => a[left].cmp(&b[right]),
            (Self::Unsigned(a), Self::Unsigned(b)) => a[left].cmp(&b[right]),
            _ => Ordering::Equal,
        }
    }
}

/// Non-null microsecond time, Utf8/Int64/UInt64 entity, and 64-bit integer
/// sequence columns, compared in place in the same order as their Arrow row
/// encoding.
struct DirectOrderColumns<'a> {
    times: &'a [i64],
    entities: DirectEntities<'a>,
    sequences: DirectSequences<'a>,
}

enum DirectSequences<'a> {
    Signed(&'a [i64]),
    Unsigned(&'a [u64]),
}

impl DirectSequences<'_> {
    fn compare(&self, left: usize, right: usize) -> Ordering {
        match self {
            Self::Signed(values) => values[left].cmp(&values[right]),
            Self::Unsigned(values) => values[left].cmp(&values[right]),
        }
    }
}

impl<'a> DirectOrderColumns<'a> {
    fn new(plan: &RollingKernelPlan, input: &'a RecordBatch) -> Option<Self> {
        let (time, entity, sequence) = direct_order_indices(plan)?;
        let times = input
            .column(time)
            .as_primitive_opt::<TimestampMicrosecondType>()
            .filter(|col| col.null_count() == 0)?;
        let entities = DirectEntities::from_array(input.column(entity).as_ref())?;
        let sequences = direct_sequences_from_array(input.column(sequence).as_ref())?;
        Some(Self {
            times: times.values(),
            entities,
            sequences,
        })
    }

    fn compare(&self, left: usize, right: usize) -> Ordering {
        #[cfg(test)]
        DIRECT_ORDER_COMPARISONS.set(DIRECT_ORDER_COMPARISONS.get() + 1);
        self.times[left]
            .cmp(&self.times[right])
            .then_with(|| self.entities.compare(left, right))
            .then_with(|| self.sequences.compare(left, right))
    }
}

fn direct_order_indices(plan: &RollingKernelPlan) -> Option<(usize, usize, usize)> {
    // A repeated column cannot break a tie left by its first occurrence.
    // Only the comparison view changes; encoded boundaries keep the plan.
    let mut columns = plan
        .order_columns
        .iter()
        .enumerate()
        .filter_map(|(position, &index)| {
            (!plan.order_columns[..position].contains(&index)).then_some(index)
        });
    let (Some(time), Some(entity), Some(sequence), None) = (
        columns.next(),
        columns.next(),
        columns.next(),
        columns.next(),
    ) else {
        return None;
    };
    let valid = time == plan.event_time_index
        && plan.partition_columns == [entity]
        && plan.sequence_columns.contains(&sequence)
        && plan
            .sequence_columns
            .iter()
            .all(|index| [time, entity, sequence].contains(index));
    valid.then_some((time, entity, sequence))
}

fn direct_sequences_from_array(array: &dyn Array) -> Option<DirectSequences<'_>> {
    if array.null_count() != 0 {
        return None;
    }
    match array.data_type() {
        DataType::Int64 => array
            .as_primitive_opt::<Int64Type>()
            .map(|col| DirectSequences::Signed(col.values())),
        DataType::UInt64 => array
            .as_primitive_opt::<UInt64Type>()
            .map(|col| DirectSequences::Unsigned(col.values())),
        _ => None,
    }
}

/// Typed columns and execution facts produced without rebuilding input rows.
#[derive(Debug)]
pub(super) struct RollingKernelExecution {
    pub columns: Vec<ArrayRef>,
    pub entity_ids: Vec<usize>,
    /// Stream routing facts per dense entity; empty for batch execution.
    pub entity_rows: EntityRows,
    pub metrics: RollingKernelMetrics,
    pub state: RollingKernelState,
}

/// Row count and first input offset for one batch-local dense entity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct EntityRow {
    pub(super) count: usize,
    pub(super) first: usize,
}

/// Routing one input row stores both values inline.
pub(super) type EntityRows = smallvec::SmallVec<[EntityRow; 1]>;

pub(super) type ChunkedColumns = Vec<(std::ops::Range<usize>, Vec<ArrayRef>)>;

pub(super) fn concat_chunked_columns(chunks: &ChunkedColumns) -> Vec<ArrayRef> {
    let Some((_, first)) = chunks.first() else {
        return Vec::new();
    };
    let col_count = first.len();
    (0..col_count)
        .map(|col_idx| {
            let refs: Vec<&dyn Array> = chunks
                .iter()
                .map(|(_, cols)| cols[col_idx].as_ref())
                .collect();
            datafusion::arrow::compute::concat(&refs).expect("validated rolling chunk columns")
        })
        .collect()
}

/// A transactional update of only the entities touched by a stream batch.
pub(crate) struct StreamKernelUpdate {
    execution: RollingKernelExecution,
    chunked_columns: Option<ChunkedColumns>,
    in_place: Option<in_place::InPlaceUpdate>,
    slab: Option<slab::SlabUpdate>,
}

/// Durable recurrences which cannot be reconstructed from a retained row tail.
#[derive(Clone, Debug)]
pub(super) enum RecurrenceSeed {
    Ewma(u64, f64),
    Cumulative(super::CumulativeAccumulator),
}

impl StreamKernelUpdate {
    pub(super) fn entity_ids(&self) -> Cow<'_, [usize]> {
        let ids = &self.execution.entity_ids;
        if self.slab.is_some() {
            slab::row_ids(ids, self.execution.metrics.input_rows)
        } else {
            Cow::Borrowed(ids)
        }
    }

    pub(super) const fn entity_rows(&self) -> &EntityRows {
        &self.execution.entity_rows
    }

    pub(super) fn take_chunked_columns(&mut self) -> Option<ChunkedColumns> {
        self.chunked_columns.take()
    }

    pub(super) fn take_columns(&mut self) -> Vec<ArrayRef> {
        if let Some(chunks) = self.chunked_columns.take() {
            return concat_chunked_columns(&chunks);
        }
        std::mem::take(&mut self.execution.columns)
    }

    /// Yields only recurrences that a retained row tail cannot reconstruct.
    pub(super) fn recurrence_seeds(
        &self,
        entity: usize,
    ) -> impl Iterator<Item = (usize, RecurrenceSeed)> + '_ {
        let groups: &[TypedWindowState] = if self.slab.is_some() || self.in_place.is_some() {
            &[]
        } else {
            &self.execution.state.states[entity].groups
        };
        groups.iter().enumerate().filter_map(|(index, group)| {
            let seed = match group {
                TypedWindowState::Ewma(state) if state.valid_count > 0 => {
                    RecurrenceSeed::Ewma(state.valid_count, state.value)
                }
                TypedWindowState::Cumulative(state) => {
                    RecurrenceSeed::Cumulative(state.accumulator.clone())
                }
                _ => return None,
            };
            Some((index, seed))
        })
    }

    pub(super) fn charge_change(
        &self,
        base: &RollingKernelState,
        node_id: &str,
    ) -> Result<(StateCharge, StateCharge)> {
        if let Some(slab) = &self.slab {
            return slab.charge_change(base, node_id);
        }
        if let Some(in_place) = &self.in_place {
            return in_place.charge_change(base, node_id);
        }
        let mut old = StateCharge::default();
        let mut new = StateCharge::default();
        for (key, &index) in &self.execution.state.entities {
            let entity = &self.execution.state.states[index];
            let next = entity.charge(key.len(), node_id)?;
            new = new.checked_add(next, node_id)?;
            if let Some(&base_index) = base.entities.get(key) {
                let previous = base.states[base_index].charge(key.len(), node_id)?;
                old = old.checked_add(previous, node_id)?;
            }
        }
        Ok((old, new))
    }

    pub(super) fn rollback(&mut self, base: &mut RollingKernelState) {
        if let Some(slab) = self.slab.take() {
            slab.rollback(base);
            return;
        }
        if let Some(in_place) = self.in_place.take() {
            in_place.rollback(base);
        }
    }

    pub(super) fn commit(self, base: &mut RollingKernelState) {
        let local = self.execution.state;
        if let Some(slab) = self.slab {
            slab.commit(base);
            base.kernel_fingerprint = local.kernel_fingerprint;
            if local.last_identity.is_some() {
                base.last_identity = local.last_identity;
            }
            return;
        }
        if self.in_place.is_some() {
            base.kernel_fingerprint = local.kernel_fingerprint;
            if local.last_identity.is_some() {
                base.last_identity = local.last_identity;
            }
            return;
        }
        let mut keys = vec![Vec::new(); local.states.len()];
        for (key, index) in local.entities {
            keys[index] = key;
        }
        for (key, updated) in keys.into_iter().zip(local.states) {
            if let Some(&index) = base.entities.get(&key) {
                base.states[index] = updated;
            } else {
                let index = base.states.len();
                base.entities.insert(key, index);
                base.states.push(updated);
            }
        }
        base.kernel_fingerprint = local.kernel_fingerprint;
        if local.last_identity.is_some() {
            base.last_identity = local.last_identity;
        }
    }
}

/// A stream update paired with the reconstructed state it was prepared
/// against, if the resident state was not warm.
pub(super) struct TypedStreamTransition {
    restored: Option<RollingKernelState>,
    update: StreamKernelUpdate,
}

impl TypedStreamTransition {
    pub(super) fn charge_change(
        &self,
        current: &RollingKernelState,
        node_id: &str,
    ) -> Result<(StateCharge, StateCharge)> {
        self.update
            .charge_change(self.restored.as_ref().unwrap_or(current), node_id)
    }

    /// An owned `prior` was reconstructed for this update and becomes resident.
    pub(super) fn new(prior: Cow<'_, RollingKernelState>, update: StreamKernelUpdate) -> Self {
        let restored = match prior {
            Cow::Owned(restored) => Some(restored),
            Cow::Borrowed(_) => None,
        };
        Self { restored, update }
    }

    /// Installs `next` as the resident state; `None` clears the typed state.
    pub(super) fn replace(next: Option<Self>, resident: &mut Option<Box<RollingKernelState>>) {
        let Some(transition) = next else {
            *resident = None;
            return;
        };
        let base = match transition.restored {
            Some(restored) => resident.insert(Box::new(restored)),
            None => resident.get_or_insert_with(Box::default),
        };
        transition.update.commit(base);
    }
}

/// Opaque, cloneable transition state for one typed kernel plan.
#[derive(Clone, Debug, Default)]
pub(super) struct RollingKernelState {
    share_durations: bool,
    kernel_fingerprint: Option<String>,
    entities: HashMap<Vec<u8>, usize>,
    direct_entities: HashMap<String, (usize, usize)>,
    states: Vec<Arc<TypedEntityState>>,
    slab: Option<crate::state::StateTable>,
    last_identity: Option<Vec<u8>>,
}

struct PreparedStreamState {
    state: RollingKernelState,
    entity_ids: Vec<usize>,
    entity_rows: EntityRows,
    last_identity: Option<Vec<u8>>,
    metrics: RollingKernelMetrics,
}

/// Entity routing for one batch over the state that will absorb it.
struct ResolvedEntities {
    state: RollingKernelState,
    entity_ids: Vec<usize>,
    entity_rows: EntityRows,
    elapsed_ns: u64,
}

/// Input validation and canonical-order facts for one typed batch.
struct BatchProof {
    input_validation_ns: u64,
    order: OrderProof,
}

impl BatchProof {
    fn prepare(self, resolved: ResolvedEntities, input: &RecordBatch) -> PreparedStreamState {
        PreparedStreamState {
            state: resolved.state,
            entity_ids: resolved.entity_ids,
            entity_rows: resolved.entity_rows,
            last_identity: self.order.last_identity,
            metrics: RollingKernelMetrics {
                input_validation_ns: self.input_validation_ns,
                order_proof_ns: self.order.elapsed_ns,
                entity_encode_ns: resolved.elapsed_ns,
                order_proof_rows: input.num_rows(),
                input_rows: input.num_rows(),
                output_rows: input.num_rows(),
                ..RollingKernelMetrics::default()
            },
        }
    }
}

struct PreparedTypedFill {
    columns: Vec<TypedGroupInput>,
    event_times: TimestampMicrosecondArray,
    row_count: usize,
    stream: PreparedStreamState,
}

impl RollingKernelPlan {
    /// Prepares a private ordered-buffer transition without cloning resident
    /// state for inactive entities. The caller has already validated order,
    /// duplicates, required values, and finality while buffering these columns.
    #[cfg(test)]
    pub(super) fn prepare_ordered_stream(
        &self,
        state: &RollingKernelState,
        input: &RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<StreamKernelUpdate> {
        self.prepare_ordered_stream_with_history(state, input, None, node_id, observer)
    }

    pub(super) fn prepare_ordered_stream_with_history(
        &self,
        state: &RollingKernelState,
        input: &RecordBatch,
        histories: Option<&super::RollingHistories>,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<StreamKernelUpdate> {
        let stream = self.prepare_ordered_stream_state(state, input, node_id, observer)?;
        let mut fill = self.prepare_typed_fill(input, stream, node_id, observer)?;
        decay::prepare_inputs(self, &mut fill, input, histories, node_id, observer)?;
        self.finish_typed_fill(fill, node_id, observer)
            .map(|execution| StreamKernelUpdate {
                execution,
                chunked_columns: None,
                in_place: None,
                slab: None,
            })
    }

    fn prepare_ordered_stream_state(
        &self,
        state: &RollingKernelState,
        input: &RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<PreparedStreamState> {
        self.validate_state(state, node_id)?;
        let ResolvedEntities {
            state,
            entity_ids,
            entity_rows,
            elapsed_ns: entity_encode_ns,
        } = self.prepare_touched_entities(state, input, node_id, observer)?;
        let last_identity = self.last_ordered_identity(input, node_id)?;
        Ok(PreparedStreamState {
            state,
            entity_ids,
            entity_rows,
            last_identity,
            metrics: RollingKernelMetrics {
                entity_encode_ns,
                input_rows: input.num_rows(),
                output_rows: input.num_rows(),
                ..RollingKernelMetrics::default()
            },
        })
    }

    fn last_ordered_identity(&self, input: &RecordBatch, node_id: &str) -> Result<Option<Vec<u8>>> {
        let Some(index) = input.num_rows().checked_sub(1) else {
            return Ok(None);
        };
        encode_row(input, index, &self.order_columns, node_id).map(Some)
    }

    /// Proves strict ordering without extracting generic scalar values.
    pub(super) fn ordered_stream_bounds(
        &self,
        input: &RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<Option<(Vec<u8>, Vec<u8>)>> {
        {
            let _stage = observer.map(|recorder| recorder.stage(RollingStage::InputValidation));
            self.validate_required_values(input, node_id)?;
        }
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::OrderingProof));
        if let Some(recorder) = observer {
            recorder.add(RollingWork::OrderProofRows, input.num_rows());
        }
        Ok(match self.canonical_order_bounds(input, None, node_id)? {
            CanonicalOrder::Proven(bounds) => bounds,
            CanonicalOrder::Unproven => None,
        })
    }

    pub(super) fn compile(
        input_schema: &Schema,
        order: KernelOrder,
        outputs: &[CompiledRollingOutput],
        window_groups: &[CompiledWindowGroup],
        indicator_groups: &[super::indicators::Group],
    ) -> Self {
        let order_columns = std::iter::once(order.event_time_index)
            .chain(order.partition_columns.iter().copied())
            .chain(order.sequence_columns.iter().copied())
            .collect::<Vec<_>>();
        Self::compile_with_order(
            input_schema,
            KernelOrder::new(
                order.state_layout_version,
                order.event_time_index,
                order_columns,
                order.partition_columns,
                order.sequence_columns,
            ),
            outputs,
            window_groups,
            indicator_groups,
        )
    }

    pub(super) fn compile_with_order(
        input_schema: &Schema,
        order: KernelOrder,
        outputs: &[CompiledRollingOutput],
        window_groups: &[CompiledWindowGroup],
        indicator_groups: &[super::indicators::Group],
    ) -> Self {
        let KernelOrder {
            state_layout_version,
            event_time_index,
            order_columns,
            partition_columns,
            sequence_columns,
        } = order;
        let compiled = compile_typed_plan(input_schema, outputs, window_groups, indicator_groups);
        let allow_order_peers = order_columns.first() != Some(&event_time_index);
        let (selection, complexity, groups, typed_outputs, fallback_reason) = match compiled {
            Ok((groups, typed_outputs)) => (
                KernelSelection::OrderedPrimitive,
                KernelComplexity::AmortizedConstant,
                groups,
                typed_outputs,
                None,
            ),
            Err(reason) => (
                KernelSelection::General,
                KernelComplexity::General,
                Vec::new(),
                Vec::new(),
                Some(reason),
            ),
        };
        let estimated_state_bytes_per_entity = groups.iter().fold(0_usize, |total, group| {
            total.saturating_add(
                size_of::<TypedWindowState>().saturating_add(
                    group
                        .frame()
                        .map_or(0, TypedFrame::estimated_samples)
                        .saturating_mul(size_of::<TimedSample<f64>>()),
                ),
            )
        });
        let identity_reason = cumulative::legacy_fallback_reason(input_schema, window_groups)
            .or_else(|| decay::legacy_fallback_reason(input_schema, outputs, window_groups));
        let fingerprint_input = KernelFingerprintInput {
            input_schema,
            state_layout_version,
            selection,
            complexity,
            event_time_index,
            order_columns: &order_columns,
            partition_columns: &partition_columns,
            allow_order_peers,
            groups: &groups,
            outputs: &typed_outputs,
            fallback_reason: fallback_reason.as_deref(),
        };
        let fingerprint = kernel_fingerprint(&fingerprint_input);
        let checkpoint_fingerprint = identity_reason
            .as_deref()
            .map(|reason| checkpoint_kernel_fingerprint(fingerprint_input, reason));
        let decay_pool = groups
            .iter()
            .any(|group| {
                matches!(
                    group,
                    TypedGroupPlan::Scan {
                        kind: ScanKind::Decay,
                        storage: OutputStorage::Float64,
                        ..
                    }
                )
            })
            .then(decay::cache_pool);
        let mut plan = Self {
            version: ROLLING_KERNEL_PLAN_VERSION,
            state_layout_version,
            selection,
            complexity,
            event_time_index,
            order_columns,
            partition_columns,
            sequence_columns,
            nan_as_value: false,
            shared_rows: None,
            groups,
            outputs: typed_outputs,
            fallback_reason,
            estimated_state_bytes_per_entity,
            fingerprint,
            checkpoint_fingerprint,
            decay_pool,
        };
        plan.shared_rows = plan.shared_rows_shape().filter(|_| {
            matches!(plan.groups.first(), Some(TypedGroupPlan::Numeric { input_index, dispersion: _, ..
            })
                if input_schema.field(*input_index).data_type() == &DataType::Float64)
        });
        plan
    }

    fn shared_rows_shape(&self) -> Option<numeric_rows::SharedRowsShape> {
        mean::MeanKernel::compile(self)?;
        numeric_rows::SharedRowsShape::compile(&self.groups)
    }

    #[cfg(test)]
    pub(super) fn decay_pool_for_test(
        &self,
    ) -> Arc<dyn datafusion::execution::memory_pool::MemoryPool> {
        self.decay_pool
            .as_ref()
            .expect("decay plan owns a cache pool")
            .clone()
    }

    #[cfg(test)]
    pub(super) fn set_decay_pool_for_test(&mut self, bytes: usize) {
        self.decay_pool = Some(Arc::new(
            datafusion::execution::memory_pool::GreedyMemoryPool::new(bytes),
        ));
    }

    pub(super) const fn selection(&self) -> KernelSelection {
        self.selection
    }

    pub(super) fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    pub(super) fn fingerprint(&self) -> &str {
        self.checkpoint_fingerprint
            .as_deref()
            .unwrap_or(&self.fingerprint)
    }

    pub(super) const fn numeric_contract() -> &'static str {
        "compensated-sliding-1"
    }

    pub(super) fn with_nan_as_value(mut self) -> Self {
        self.nan_as_value = true;
        self.fingerprint = hex::encode(Sha256::digest(
            format!("{}|nan=value", self.fingerprint).as_bytes(),
        ));
        self
    }

    pub(super) const fn version(&self) -> u32 {
        self.version
    }

    pub(super) const fn state_layout_version(&self) -> u32 {
        self.state_layout_version
    }

    pub(super) const fn complexity(&self) -> KernelComplexity {
        self.complexity
    }

    pub(super) const fn estimated_state_bytes_per_entity(&self) -> usize {
        self.estimated_state_bytes_per_entity
    }

    pub(super) const fn supports_typed_transition(&self) -> bool {
        matches!(self.selection, KernelSelection::OrderedPrimitive)
    }

    pub(super) fn supports_deferred_history(&self) -> bool {
        self.supports_typed_transition()
            && self.decay_pool.is_none()
            && !self.groups.is_empty()
            && self
                .groups
                .iter()
                .all(|group| matches!(group, TypedGroupPlan::Numeric { dispersion: _, .. }))
    }

    pub(super) fn typed_group_count(&self) -> usize {
        self.groups.len()
    }

    /// Executes one already-final, canonical-order candidate batch.
    ///
    pub(super) fn order_columns(&self) -> &[usize] {
        &self.order_columns
    }

    pub(super) fn validate_required_values_batch(
        &self,
        input: &RecordBatch,
        node_id: &str,
    ) -> Result<()> {
        self.validate_required_values(input, node_id)
    }

    pub(super) fn check_canonical_order(&self, input: &RecordBatch, node_id: &str) -> Result<bool> {
        let CanonicalOrder::Proven(_) = self.canonical_order_bounds(input, None, node_id)? else {
            return Ok(false);
        };
        Ok(true)
    }

    /// Executes a typed batch whose rows are already validated and strictly
    /// ordered in canonical order.
    pub(super) fn open_and_fill_canonical(
        &self,
        input: &RecordBatch,
        node_id: &str,
        options: &BatchFillOptions<'_>,
    ) -> Result<RollingKernelExecution> {
        let state = RollingKernelState::default();
        let resolved = self.resolve_batch_entities(&state, input, node_id)?;
        let stream = PreparedStreamState {
            state: resolved.state,
            entity_ids: resolved.entity_ids,
            entity_rows: resolved.entity_rows,
            last_identity: None,
            metrics: RollingKernelMetrics {
                entity_encode_ns: resolved.elapsed_ns,
                input_rows: input.num_rows(),
                output_rows: input.num_rows(),
                ..RollingKernelMetrics::default()
            },
        };
        self.fill_typed_with_options(input, stream, node_id, None, options)
    }

    /// `Ok(None)` means ordering was not proven and the caller must use the
    /// general sort-capable path. Semantic or Arrow validation failures remain
    /// errors and never silently fall back.
    pub(super) fn open_and_fill(
        &self,
        input: &RecordBatch,
        node_id: &str,
    ) -> Result<Option<RollingKernelExecution>> {
        self.update_and_fill(&RollingKernelState::default(), input, node_id)
    }

    /// Rebuilds finite windows without replaying durable recurrences or
    /// reading temporary tail aggregates. The caller installs saved recurrence
    /// summaries and transition counts before making the state resident.
    pub(super) fn rebuild_history(
        &self,
        input: &RecordBatch,
        node_id: &str,
    ) -> Result<Option<RollingKernelState>> {
        let mut replay = self.clone();
        replay.groups.retain(|group| group.frame().is_some());
        replay.outputs.clear();
        let Some(mut rebuilt) = replay.open_and_fill(input, node_id)? else {
            return Ok(None);
        };
        for entity in &mut rebuilt.state.states {
            self.restore_group_positions(Arc::make_mut(entity))?;
        }
        Ok(Some(rebuilt.state))
    }

    fn restore_group_positions(&self, entity: &mut TypedEntityState) -> Result<()> {
        let mut replayed = std::mem::take(&mut entity.groups).into_iter();
        entity.groups = self
            .groups
            .iter()
            .map(|group| {
                if group.frame().is_some() {
                    replayed
                        .next()
                        .ok_or_else(|| internal_error("typed restore history group is missing"))
                } else {
                    Ok(TypedWindowState::new(*group, 0))
                }
            })
            .collect::<Result<Box<[_]>>>()?;
        Ok(())
    }

    /// Installs durable per-entity transition counts and EWMA recurrence values
    /// into an otherwise reconstructed typed state. This is used only after
    /// checkpoint restore; ordinary live transitions keep both values directly.
    pub(super) fn seed_restored_state(
        &self,
        state: &RollingKernelState,
        entities: &RecordBatch,
        transition_counts: &[u64],
        seeds: &[Vec<Option<RecurrenceSeed>>],
        node_id: &str,
    ) -> Result<RollingKernelState> {
        self.validate_state(state, node_id)?;
        if entities.num_rows() != seeds.len() || seeds.len() != transition_counts.len() {
            return Err(internal_error(
                "typed rolling restore entity metadata counts differ",
            ));
        }
        let entity_rows = encode_rows(entities, &self.partition_columns, node_id)?;
        let entity_keys = encoded_keys(&entity_rows, entities.num_rows());
        let mut seeded = state.clone();
        seeded
            .kernel_fingerprint
            .get_or_insert_with(|| self.fingerprint.clone());
        let entity_ids = seeded.resolve_entities(entity_keys, &self.groups);
        for (row_index, values) in seeds.iter().enumerate() {
            let entity = Arc::make_mut(&mut seeded.states[entity_ids[row_index]]);
            self.seed_restored_entity(entity, transition_counts[row_index], values, node_id)?;
        }
        Ok(seeded)
    }

    fn seed_restored_entity(
        &self,
        entity: &mut TypedEntityState,
        transition_count: u64,
        values: &[Option<RecurrenceSeed>],
        _node_id: &str,
    ) -> Result<()> {
        entity.transition_count = transition_count;
        self.seed_recurrence_entity(entity, values)
    }

    fn seed_recurrence_entity(
        &self,
        entity: &mut TypedEntityState,
        seeds: &[Option<RecurrenceSeed>],
    ) -> Result<()> {
        if seeds.len() != self.groups.len() {
            return Err(internal_error(
                "typed EWMA restore seed width differs from the kernel plan",
            ));
        }
        for ((group, state), seed) in self.groups.iter().zip(&mut entity.groups).zip(seeds) {
            if let TypedGroupPlan::Cumulative { .. } = group {
                let (
                    TypedWindowState::Cumulative(state),
                    Some(RecurrenceSeed::Cumulative(summary)),
                ) = (state, seed)
                else {
                    return Err(internal_error(
                        "typed cumulative restore summary is missing",
                    ));
                };
                state.accumulator = summary.clone();
                continue;
            }
            let TypedGroupPlan::Ewma {
                alpha, cumulative, ..
            } = group
            else {
                if seed.is_some() {
                    return Err(internal_error(
                        "typed EWMA restore populated a non-EWMA group",
                    ));
                }
                continue;
            };
            let TypedWindowState::Ewma(state) = state else {
                return Err(internal_error("typed EWMA restore state mismatch"));
            };
            *state = TypedEwmaState::new(*alpha, *cumulative);
            if let Some(RecurrenceSeed::Ewma(valid_count, value)) = seed {
                if *valid_count == 0 {
                    return Err(internal_error(
                        "typed EWMA restore populated a zero sample count",
                    ));
                }
                state.valid_count = *valid_count;
                state.value = *value;
            } else if seed.is_some() {
                return Err(internal_error("typed EWMA restore seed type mismatch"));
            }
        }
        Ok(())
    }

    /// Applies one canonical micro-batch to a scratch clone and returns the
    /// next state only after every transition and output succeeds.
    pub(super) fn update_and_fill(
        &self,
        state: &RollingKernelState,
        input: &RecordBatch,
        node_id: &str,
    ) -> Result<Option<RollingKernelExecution>> {
        let Some(proof) = self.prove_batch(state, input, true, node_id, None)? else {
            return Ok(None);
        };
        let resolved = self.resolve_batch_entities(state, input, node_id)?;
        self.fill_typed(input, proof.prepare(resolved, input), node_id, None)
            .map(Some)
    }

    /// Applies one finalized stream micro-batch to private copies of only the
    /// entities it touches; the caller commits the update after success.
    ///
    /// Watermark delivery can split equal event-time peers across envelopes,
    /// so only the current finalized batch has a global canonical-order proof.
    /// Per-entity transition order remains guaranteed by the rolling buffer.
    #[cfg(test)]
    pub(super) fn prepare_stream(
        &self,
        state: &RollingKernelState,
        input: &RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<Option<StreamKernelUpdate>> {
        self.prepare_stream_with_history(state, input, None, node_id, observer)
    }

    pub(super) fn prepare_stream_with_history(
        &self,
        state: &RollingKernelState,
        input: &RecordBatch,
        histories: Option<&super::RollingHistories>,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<Option<StreamKernelUpdate>> {
        let Some(proof) = self.prove_batch(state, input, false, node_id, observer)? else {
            return Ok(None);
        };
        let resolved = self.prepare_touched_entities(state, input, node_id, observer)?;
        let mut fill =
            self.prepare_typed_fill(input, proof.prepare(resolved, input), node_id, observer)?;
        decay::prepare_inputs(self, &mut fill, input, histories, node_id, observer)?;
        self.finish_typed_fill(fill, node_id, observer)
            .map(|execution| {
                Some(StreamKernelUpdate {
                    execution,
                    chunked_columns: None,
                    in_place: None,
                    slab: None,
                })
            })
    }

    /// Validates required values and proves canonical order; `Ok(None)` asks
    /// the caller to use the general sort-capable path.
    fn prove_batch(
        &self,
        state: &RollingKernelState,
        input: &RecordBatch,
        compare_prior_order: bool,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<Option<BatchProof>> {
        if self.selection != KernelSelection::OrderedPrimitive {
            return Ok(None);
        }
        self.validate_state(state, node_id)?;
        let input_validation_ns = {
            let _stage = observer.map(|recorder| recorder.stage(RollingStage::InputValidation));
            self.validate_input_timed(input, node_id)?
        };
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::OrderingProof));
        if let Some(recorder) = observer {
            recorder.add(RollingWork::OrderProofRows, input.num_rows());
        }
        let order = self.prove_input_order(input, compare_prior_order.then_some(state), node_id)?;
        Ok(order.map(|order| BatchProof {
            input_validation_ns,
            order,
        }))
    }

    fn validate_input_timed(&self, input: &RecordBatch, node_id: &str) -> Result<u64> {
        let started = Instant::now();
        self.validate_required_values(input, node_id)?;
        Ok(nanos(started.elapsed()))
    }

    fn prove_input_order(
        &self,
        input: &RecordBatch,
        prior_state: Option<&RollingKernelState>,
        node_id: &str,
    ) -> Result<Option<OrderProof>> {
        let started = Instant::now();
        let prior = prior_state.and_then(|state| state.last_identity.as_deref());
        let CanonicalOrder::Proven(bounds) = self.canonical_order_bounds(input, prior, node_id)?
        else {
            return Ok(None);
        };
        Ok(Some(OrderProof {
            last_identity: bounds.map(|(_, last)| last),
            elapsed_ns: nanos(started.elapsed()),
        }))
    }

    pub(in crate::operator::rolling) fn build_periodic_batch_output(
        &self,
        table: &crate::TableBatch,
        output_schema: &datafusion::arrow::datatypes::SchemaRef,
        node_id: &str,
        budget: crate::operator::StateBudget,
    ) -> Result<Option<Vec<RecordBatch>>> {
        batch_periodic::build_periodic_batch_output(table, self, output_schema, node_id, budget)
    }

    fn resolve_batch_entities(
        &self,
        state: &RollingKernelState,
        input: &RecordBatch,
        node_id: &str,
    ) -> Result<ResolvedEntities> {
        let started = Instant::now();
        let mut state = state.clone();
        state
            .kernel_fingerprint
            .get_or_insert_with(|| self.fingerprint.clone());
        let entity_ids = if let Some(entities) = direct_entity_column(self, input) {
            let expected = state.states.len().max(16);
            let routing = direct_entity_routing(entities, expected, node_id, false)?;
            state.resolve_direct_entities(routing, &self.groups)
        } else {
            let rows = encode_rows(input, &self.partition_columns, node_id)?;
            let keys = encoded_keys(&rows, input.num_rows());
            state.resolve_entities(keys, &self.groups)
        };
        Ok(ResolvedEntities {
            state,
            entity_ids,
            entity_rows: EntityRows::default(),
            elapsed_ns: nanos(started.elapsed()),
        })
    }

    fn prepare_touched_entities(
        &self,
        state: &RollingKernelState,
        input: &RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<ResolvedEntities> {
        let started = Instant::now();
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::EntityResolution));
        // Resident entities bound the usual touched set of a stream batch.
        let expected = state.states.len().max(16);
        let routing = match direct_entity_column(self, input) {
            Some(entities) => direct_entity_routing(entities, expected, node_id, false)?,
            None => self.encoded_entity_routing(input, expected, node_id)?,
        };
        let (state, entity_ids, entity_rows) =
            state.prepare_stream_entities(routing, &self.groups, &self.fingerprint, observer);
        Ok(ResolvedEntities {
            state,
            entity_ids,
            entity_rows,
            elapsed_ns: nanos(started.elapsed()),
        })
    }

    fn encoded_entity_routing(
        &self,
        input: &RecordBatch,
        expected_entities: usize,
        node_id: &str,
    ) -> Result<EntityRouting> {
        let rows = encode_rows(input, &self.partition_columns, node_id)?;
        let keys = encoded_keys(&rows, input.num_rows());
        let (keys, rows, entity_ids) = dense_entity_ids(keys, expected_entities);
        Ok(EntityRouting {
            keys: keys.into_iter().map(<[u8]>::to_vec).collect(),
            rows,
            entity_ids,
        })
    }

    fn validate_state(&self, state: &RollingKernelState, node_id: &str) -> Result<()> {
        if state
            .kernel_fingerprint
            .as_deref()
            .is_some_and(|fingerprint| fingerprint != self.fingerprint)
        {
            return Err(operator_error(
                node_id,
                "typed rolling state belongs to a different kernel plan",
            ));
        }
        Ok(())
    }

    /// Within-batch ordering is always proven. Callers that receive a globally
    /// ordered sequence can additionally include the prior batch boundary.
    fn canonical_order_bounds(
        &self,
        input: &RecordBatch,
        prior: Option<&[u8]>,
        node_id: &str,
    ) -> Result<CanonicalOrder> {
        let scan = self.scan_order(input, node_id)?;
        let first = scan.bounds.as_ref().map(|(first, _)| first.as_slice());
        let boundary = prior
            .zip(first)
            .map(|(previous, current)| previous.cmp(current))
            .and_then(|ordering| self.order_violation(ordering, 0));
        match boundary.or(scan.violation) {
            Some(OrderViolation::Duplicate(row)) => Err(duplicate_identity_error(
                input,
                self.event_time_index,
                row,
                node_id,
            )?),
            Some(OrderViolation::Descending) => Ok(CanonicalOrder::Unproven),
            None => Ok(CanonicalOrder::Proven(scan.bounds)),
        }
    }

    fn order_violation(&self, ordering: Ordering, row: usize) -> Option<OrderViolation> {
        match ordering {
            Ordering::Less => None,
            Ordering::Equal if self.allows_order_peers() => None,
            Ordering::Equal => Some(OrderViolation::Duplicate(row)),
            Ordering::Greater => Some(OrderViolation::Descending),
        }
    }

    /// Compares Arrow values in place for the compiled stream order shape and
    /// row-encodes every other shape.
    fn scan_order(&self, input: &RecordBatch, node_id: &str) -> Result<OrderScan> {
        let Some(columns) = DirectOrderColumns::new(self, input) else {
            return self.encoded_order_scan(input, node_id);
        };
        let violation = match columns.entities {
            DirectEntities::Utf8(entities) if proves_periodic_order(columns.times, entities) => {
                None
            }
            _ => (1..input.num_rows())
                .find_map(|row| self.order_violation(columns.compare(row - 1, row), row)),
        };
        let bounds = input
            .num_rows()
            .checked_sub(1)
            .map(|last| encode_bounds(input, last, &self.order_columns, node_id))
            .transpose()?;
        Ok(OrderScan { violation, bounds })
    }

    fn encoded_order_scan(&self, input: &RecordBatch, node_id: &str) -> Result<OrderScan> {
        let rows = encode_rows(input, &self.order_columns, node_id)?;
        let violation = (1..input.num_rows())
            .find_map(|row| self.order_violation(rows.row(row - 1).cmp(&rows.row(row)), row));
        let bounds = input
            .num_rows()
            .checked_sub(1)
            .map(|last| (rows.row(0).data().to_vec(), rows.row(last).data().to_vec()));
        Ok(OrderScan { violation, bounds })
    }

    fn allows_order_peers(&self) -> bool {
        self.order_columns.first() != Some(&self.event_time_index)
    }

    fn fill_typed(
        &self,
        input: &RecordBatch,
        stream: PreparedStreamState,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<RollingKernelExecution> {
        let options = BatchFillOptions {
            workers: batch_periodic::runtime_workers(),
            indicator_ordered_errors: false,
            cancel: None,
        };
        self.fill_typed_with_options(input, stream, node_id, observer, &options)
    }

    fn fill_typed_with_options(
        &self,
        input: &RecordBatch,
        stream: PreparedStreamState,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
        options: &BatchFillOptions<'_>,
    ) -> Result<RollingKernelExecution> {
        let mut fill = self.prepare_typed_fill(input, stream, node_id, observer)?;
        decay::prepare_inputs(self, &mut fill, input, None, node_id, observer)?;
        if batch_entity_parallel::should_run_parallel(
            options.workers,
            fill.row_count,
            fill.stream.state.states.len(),
        ) {
            return self.finish_typed_fill_parallel(fill, node_id, observer, options);
        }
        if options.indicator_ordered_errors || options.cancel.is_some() {
            return self.finish_typed_fill_checked_serial(fill, node_id, observer, options);
        }
        self.finish_typed_fill(fill, node_id, observer)
    }

    fn finish_typed_fill_parallel(
        &self,
        fill: PreparedTypedFill,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
        options: &BatchFillOptions<'_>,
    ) -> Result<RollingKernelExecution> {
        let PreparedTypedFill {
            columns: inputs,
            event_times,
            stream,
            ..
        } = fill;
        let PreparedStreamState {
            mut state,
            entity_ids,
            entity_rows,
            last_identity,
            mut metrics,
        } = stream;
        let row_inputs = TypedRowInputs {
            columns: &inputs,
            event_times: &event_times,
            entity_ids: &entity_ids,
        };
        let par_opts = batch_entity_parallel::ParallelFillOptions {
            workers: options.workers,
            indicator_ordered_errors: options.indicator_ordered_errors,
            cancel: options.cancel,
        };
        let out = batch_entity_parallel::fill_parallel(
            self,
            row_inputs,
            &mut state.states,
            node_id,
            &par_opts,
        )?;
        if self.decay_pool.is_some() {
            decay::record_work(&mut state.states, &entity_ids, &entity_rows, observer);
        }
        let state_bytes = state
            .states
            .iter()
            .map(|entity| entity.estimated_bytes())
            .sum();
        if last_identity.is_some() {
            state.last_identity = last_identity;
        }
        metrics.kernel_ns = out.kernel_ns;
        metrics.output_build_ns = out.output_build_ns;
        metrics.entities = state.states.len();
        metrics.state_bytes = state_bytes;
        Ok(RollingKernelExecution {
            columns: out.columns,
            entity_ids,
            entity_rows,
            metrics,
            state,
        })
    }

    fn finish_typed_fill_checked_serial(
        &self,
        fill: PreparedTypedFill,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
        options: &BatchFillOptions<'_>,
    ) -> Result<RollingKernelExecution> {
        let PreparedTypedFill {
            columns: inputs,
            event_times,
            row_count,
            stream,
        } = fill;
        let PreparedStreamState {
            mut state,
            entity_ids,
            entity_rows,
            last_identity,
            mut metrics,
        } = stream;
        let row_inputs = TypedRowInputs {
            columns: &inputs,
            event_times: &event_times,
            entity_ids: &entity_ids,
        };
        let mut builders = self
            .outputs
            .iter()
            .map(|output| DerivedBuilder::new_with_inputs(*output, row_count, &inputs))
            .collect::<Result<Vec<_>>>()?;
        let kernel_start = Instant::now();
        fill_checked_serial_rows(
            self,
            row_inputs,
            &mut state.states,
            &mut builders,
            node_id,
            options,
        )?;
        let kernel_ns = nanos(kernel_start.elapsed());
        if self.decay_pool.is_some() {
            decay::record_work(&mut state.states, &entity_ids, &entity_rows, observer);
        }
        let output_start = Instant::now();
        let columns = builders
            .into_iter()
            .map(DerivedBuilder::finish)
            .collect::<Result<Vec<_>>>()?;
        let output_build_ns = nanos(output_start.elapsed());
        let state_bytes = state
            .states
            .iter()
            .map(|entity| entity.estimated_bytes())
            .sum();
        if last_identity.is_some() {
            state.last_identity = last_identity;
        }
        metrics.kernel_ns = kernel_ns;
        metrics.output_build_ns = output_build_ns;
        metrics.entities = state.states.len();
        metrics.state_bytes = state_bytes;
        Ok(RollingKernelExecution {
            columns,
            entity_ids,
            entity_rows,
            metrics,
            state,
        })
    }

    fn prepare_typed_fill(
        &self,
        input: &RecordBatch,
        stream: PreparedStreamState,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<PreparedTypedFill> {
        let validation = observer.map(|recorder| recorder.stage(RollingStage::InputValidation));
        let inputs = self.typed_inputs(input, node_id)?;
        let event_times = input
            .column(self.event_time_index)
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .ok_or_else(|| {
                operator_error(
                    node_id,
                    "rolling event-time value is not a microsecond timestamp",
                )
            })?
            .clone();
        drop(validation);
        Ok(PreparedTypedFill {
            columns: inputs,
            event_times,
            row_count: input.num_rows(),
            stream,
        })
    }

    fn finish_typed_fill(
        &self,
        fill: PreparedTypedFill,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<RollingKernelExecution> {
        let PreparedTypedFill {
            columns: inputs,
            event_times,
            row_count,
            stream,
        } = fill;
        let PreparedStreamState {
            mut state,
            entity_ids,
            entity_rows,
            last_identity,
            mut metrics,
        } = stream;
        let inputs = TypedRowInputs {
            columns: &inputs,
            event_times: &event_times,
            entity_ids: &entity_ids,
        };
        let (columns, kernel_ns, output_build_ns) = if let Some(kernel) =
            mean::MeanKernel::compile(self)
        {
            let kernel_start = Instant::now();
            let _stage = observer.map(|recorder| recorder.stage(RollingStage::NumericUpdate));
            let (columns, output_build_ns) =
                mean::fill_mean_rows(self, &kernel, inputs, &mut state.states, node_id, observer)?;
            let elapsed = nanos(kernel_start.elapsed());
            (
                columns,
                elapsed.saturating_sub(output_build_ns),
                output_build_ns,
            )
        } else if let Some(fast) = self.try_fill_single_decay(
            inputs,
            &mut state.states,
            &entity_rows,
            row_count,
            node_id,
            observer,
        )? {
            decay::record_work(&mut state.states, &entity_ids, &entity_rows, observer);
            fast
        } else {
            let result =
                self.fill_generic_columns(inputs, &mut state.states, row_count, node_id, observer);
            if self.decay_pool.is_some() {
                decay::record_work(&mut state.states, &entity_ids, &entity_rows, observer);
            }
            result?
        };
        let state_bytes = state
            .states
            .iter()
            .map(|entity| entity.estimated_bytes())
            .sum();
        if last_identity.is_some() {
            state.last_identity = last_identity;
        }
        metrics.kernel_ns = kernel_ns;
        metrics.output_build_ns = output_build_ns;
        metrics.entities = state.states.len();
        metrics.state_bytes = state_bytes;
        Ok(RollingKernelExecution {
            columns,
            entity_ids,
            entity_rows,
            metrics,
            state,
        })
    }

    fn is_single_decay_plan(&self) -> bool {
        self.decay_pool.is_some()
            && matches!(
                self.groups.as_slice(),
                [TypedGroupPlan::Scan {
                    kind: ScanKind::Decay,
                    ..
                }]
            )
            && matches!(
                self.outputs.as_slice(),
                [TypedOutputPlan {
                    group: 0,
                    kind: TypedOutputKind::Scan(ScanKind::Decay),
                    storage: OutputStorage::Float64,
                    ..
                }]
            )
    }

    /// Generic typed transitions; returns columns and kernel/output times.
    fn single_decay_source<'a>(&self, inputs: &'a TypedRowInputs<'a>) -> Option<&'a Float64Array> {
        if !self.is_single_decay_plan() {
            return None;
        }
        match &inputs.columns[0] {
            TypedGroupInput::Single(source) => Some(source),
            _ => None,
        }
    }

    fn prepare_one_decay_slot<'a>(
        slot: &'a mut Arc<TypedEntityState>,
        count: usize,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<&'a mut decay::OwnedDecay> {
        let copied = observer.is_some() && Arc::strong_count(slot) > 1;
        let entity = Arc::make_mut(slot);
        if copied && let Some(recorder) = observer {
            recorder.add(RollingWork::CopiedEntities, 1);
        }
        let delta = u64::try_from(count)
            .map_err(|_| operator_error(node_id, "rolling entity transition count overflowed"))?;
        entity.transition_count = entity
            .transition_count
            .checked_add(delta)
            .ok_or_else(|| operator_error(node_id, "rolling entity transition count overflowed"))?;
        let Some(TypedWindowState::Decay(Some(cache))) = entity.groups.first_mut() else {
            unreachable!("verified decay cache presence above");
        };
        Ok(Arc::get_mut(cache).expect("decay cache is privately admitted before fill"))
    }

    fn prepare_single_decay_states<'a>(
        states: &'a mut [Arc<TypedEntityState>],
        count_for: &impl Fn(usize) -> usize,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<Vec<Option<&'a mut decay::OwnedDecay>>> {
        let mut decays = Vec::with_capacity(states.len());
        for (eid, slot) in states.iter_mut().enumerate() {
            let count = count_for(eid);
            if count == 0 {
                decays.push(None);
                continue;
            }
            decays.push(Some(Self::prepare_one_decay_slot(
                slot, count, node_id, observer,
            )?));
        }
        Ok(decays)
    }

    #[inline]
    fn fill_single_decay_rows(
        source: &Float64Array,
        entity_ids: &[usize],
        decays: &mut [Option<&mut decay::OwnedDecay>],
        min_periods: u64,
        row_count: usize,
    ) -> (
        Vec<f64>,
        Option<datafusion::arrow::array::BooleanBufferBuilder>,
    ) {
        let mut values = Vec::with_capacity(row_count);
        let mut validity: Option<datafusion::arrow::array::BooleanBufferBuilder> = None;
        let dense = (source.null_count() == 0).then(|| source.values().as_ref());
        for (row_index, &entity_id) in entity_ids.iter().enumerate() {
            let sample = match dense {
                Some(slice) => {
                    let raw = slice[row_index];
                    (!raw.is_nan()).then_some(raw)
                }
                None => valid_float64(source, row_index, false),
            };
            let decay = decays[entity_id]
                .as_deref_mut()
                .expect("touched entity has decay cache");
            decay.advance(sample);
            if decay.valid_count() >= min_periods
                && let Some(value) = decay.latest
            {
                values.push(value);
            } else {
                let mask = validity.get_or_insert_with(|| {
                    let mut builder =
                        datafusion::arrow::array::BooleanBufferBuilder::new(row_count);
                    builder.append_n(row_count, true);
                    builder
                });
                mask.set_bit(row_index, false);
                values.push(0.0);
            }
        }
        (values, validity)
    }

    fn all_touched_entities_have_decay(
        states: &[Arc<TypedEntityState>],
        count_for: &impl Fn(usize) -> usize,
    ) -> bool {
        states.iter().enumerate().all(|(eid, entity)| {
            count_for(eid) == 0
                || matches!(
                    entity.groups.first(),
                    Some(TypedWindowState::Decay(Some(_)))
                )
        })
    }

    fn try_fill_single_decay(
        &self,
        inputs: TypedRowInputs<'_>,
        states: &mut [Arc<TypedEntityState>],
        entity_rows: &EntityRows,
        row_count: usize,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<Option<(Vec<ArrayRef>, u64, u64)>> {
        let Some(source) = self.single_decay_source(&inputs) else {
            return Ok(None);
        };
        let counts: Option<Vec<usize>> = (entity_rows.len() != states.len()).then(|| {
            let mut c = vec![0_usize; states.len()];
            for &eid in inputs.entity_ids {
                c[eid] += 1;
            }
            c
        });
        let count_for = |eid: usize| {
            counts
                .as_ref()
                .map_or_else(|| entity_rows[eid].count, |c| c[eid])
        };
        if !Self::all_touched_entities_have_decay(states, &count_for) {
            return Ok(None);
        }
        if let Some((array, kernel_ns, output_ns)) = decay_rows::try_fill_periodic(
            source,
            inputs.entity_ids,
            states,
            self.outputs[0].min_periods,
            observer,
        ) {
            return Ok(Some((vec![array], kernel_ns, output_ns)));
        }
        let kernel_start = Instant::now();
        let numeric_stage = observer.map(|recorder| recorder.stage(RollingStage::NumericUpdate));
        let mut decays = Self::prepare_single_decay_states(states, &count_for, node_id, observer)?;
        let (values, validity) = Self::fill_single_decay_rows(
            source,
            inputs.entity_ids,
            &mut decays,
            self.outputs[0].min_periods,
            row_count,
        );
        if let Some(recorder) = observer {
            recorder.add(RollingWork::NumericRows, row_count);
        }
        let kernel_ns = nanos(kernel_start.elapsed());
        drop(numeric_stage);
        let output_start = Instant::now();
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
        let nulls =
            validity.map(|mut mask| datafusion::arrow::buffer::NullBuffer::new(mask.finish()));
        let array: ArrayRef = Arc::new(Float64Array::new(values.into(), nulls));
        Ok(Some((
            vec![array],
            kernel_ns,
            nanos(output_start.elapsed()),
        )))
    }

    fn fill_generic_columns(
        &self,
        inputs: TypedRowInputs<'_>,
        states: &mut [Arc<TypedEntityState>],
        row_count: usize,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<(Vec<ArrayRef>, u64, u64)> {
        if let Some(direct) = self.try_fill_direct_scan(inputs, states, observer) {
            return Ok(direct);
        }
        let arrow_stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
        let mut builders = self
            .outputs
            .iter()
            .map(|output| DerivedBuilder::new_with_inputs(*output, row_count, inputs.columns))
            .collect::<Result<Vec<_>>>()?;
        drop(arrow_stage);

        let kernel_start = Instant::now();
        let numeric_stage = observer.map(|recorder| recorder.stage(RollingStage::NumericUpdate));
        fill_typed_rows(self, inputs, states, &mut builders, node_id, observer)?;
        let kernel_ns = nanos(kernel_start.elapsed());
        drop(numeric_stage);

        let output_start = Instant::now();
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
        let columns = builders
            .into_iter()
            .map(DerivedBuilder::finish)
            .collect::<Result<Vec<_>>>()?;
        Ok((columns, kernel_ns, nanos(output_start.elapsed())))
    }

    fn try_fill_direct_scan(
        &self,
        inputs: TypedRowInputs<'_>,
        states: &mut [Arc<TypedEntityState>],
        observer: Option<&RollingMetricsRecorder>,
    ) -> Option<(Vec<ArrayRef>, u64, u64)> {
        let kernel_start = Instant::now();
        let numeric_stage = observer.map(|recorder| recorder.stage(RollingStage::NumericUpdate));
        let column = extrema_rows::try_fill_direct(self, inputs, states, observer)?;
        let kernel_ns = nanos(kernel_start.elapsed());
        drop(numeric_stage);
        Some((vec![column], kernel_ns, 0))
    }

    fn validate_required_values(&self, input: &RecordBatch, node_id: &str) -> Result<()> {
        let event_time_index = self.event_time_index;
        if input.column(event_time_index).null_count() > 0 {
            return Err(operator_error(
                node_id,
                "rolling event-time value is null or not a microsecond timestamp",
            ));
        }
        if self
            .sequence_columns
            .iter()
            .any(|&index| input.column(index).null_count() > 0)
        {
            return Err(operator_error(
                node_id,
                "rolling sequence key value is null",
            ));
        }
        Ok(())
    }

    fn typed_inputs(&self, input: &RecordBatch, node_id: &str) -> Result<Vec<TypedGroupInput>> {
        self.groups
            .iter()
            .map(|group| typed_group_input(group, input, node_id))
            .collect()
    }
}

fn typed_group_input(
    group: &TypedGroupPlan,
    input: &RecordBatch,
    node_id: &str,
) -> Result<TypedGroupInput> {
    match *group {
        TypedGroupPlan::Extrema {
            input_index,
            storage,
            ..
        }
        | TypedGroupPlan::Cumulative {
            input_index,
            storage,
            ..
        }
        | TypedGroupPlan::Scan {
            input_index,
            storage,
            ..
        }
        | TypedGroupPlan::DurationScan {
            input_index,
            storage,
            ..
        } => extrema_group_input(input.column(input_index), storage, node_id),
        TypedGroupPlan::Count { input_index, .. } => {
            Ok(TypedGroupInput::Values(input.column(input_index).clone()))
        }
        TypedGroupPlan::Signed {
            input_index,
            dispersion: _,
            ..
        } => cast_signed(input.column(input_index), node_id).map(TypedGroupInput::Signed),
        TypedGroupPlan::Unsigned {
            input_index,
            dispersion: _,
            ..
        } => cast_unsigned(input.column(input_index), node_id).map(TypedGroupInput::Unsigned),
        TypedGroupPlan::Pair {
            left_index,
            right_index,
            ..
        } => Ok(TypedGroupInput::Pair(
            cast_float64(input.column(left_index), node_id)?,
            cast_float64(input.column(right_index), node_id)?,
        )),
        TypedGroupPlan::Numeric {
            input_index,
            dispersion: _,
            ..
        }
        | TypedGroupPlan::Ewma { input_index, .. }
        | TypedGroupPlan::Macd { input_index, .. } => Ok(TypedGroupInput::Single(cast_float64(
            input.column(input_index),
            node_id,
        )?)),
        TypedGroupPlan::Rsi {
            input_index,
            period,
        } => Ok(TypedGroupInput::Rsi(
            cast_float64(input.column(input_index), node_id)?,
            input.schema().field(input_index).name().to_owned(),
            period,
        )),
        TypedGroupPlan::Atr { inputs, period } => Ok(TypedGroupInput::Atr(
            [
                cast_float64(input.column(inputs[0]), node_id)?,
                cast_float64(input.column(inputs[1]), node_id)?,
                cast_float64(input.column(inputs[2]), node_id)?,
            ],
            inputs.map(|index| input.schema().field(index).name().to_owned()),
            period,
        )),
        TypedGroupPlan::Lag {
            input_index,
            storage,
            ..
        } => lag_group_input(input.column(input_index), storage, node_id),
    }
}

fn lag_group_input(
    input: &ArrayRef,
    storage: OutputStorage,
    node_id: &str,
) -> Result<TypedGroupInput> {
    match storage {
        OutputStorage::Date32 => {
            return input
                .as_any()
                .downcast_ref::<Date32Array>()
                .map(|values| {
                    TypedGroupInput::Signed(
                        values.iter().map(|value| value.map(i64::from)).collect(),
                    )
                })
                .ok_or_else(|| internal_error("typed Date32 lag input type mismatch"));
        }
        OutputStorage::Date64 => {
            return input
                .as_any()
                .downcast_ref::<Date64Array>()
                .map(|values| TypedGroupInput::Signed(values.iter().collect()))
                .ok_or_else(|| internal_error("typed Date64 lag input type mismatch"));
        }
        OutputStorage::Time64Microsecond => {
            return input
                .as_any()
                .downcast_ref::<Time64MicrosecondArray>()
                .map(|values| TypedGroupInput::Signed(values.iter().collect()))
                .ok_or_else(|| internal_error("typed Time64 lag input type mismatch"));
        }
        OutputStorage::DurationMicrosecond => {
            return input
                .as_any()
                .downcast_ref::<DurationMicrosecondArray>()
                .map(|values| TypedGroupInput::Signed(values.iter().collect()))
                .ok_or_else(|| internal_error("typed Duration lag input type mismatch"));
        }
        _ => {}
    }
    if matches!(
        storage,
        OutputStorage::TimestampMicrosecond | OutputStorage::TimestampMicrosecondUtc
    ) {
        return input
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .map(|values| TypedGroupInput::Signed(values.iter().collect()))
            .ok_or_else(|| internal_error("typed timestamp lag input type mismatch"));
    }
    if storage == OutputStorage::Value {
        return Ok(TypedGroupInput::Values(input.clone()));
    }
    if storage == OutputStorage::Utf8 {
        return input
            .as_any()
            .downcast_ref::<StringArray>()
            .cloned()
            .map(TypedGroupInput::Utf8)
            .ok_or_else(|| internal_error("typed Utf8 lag input did not produce StringArray"));
    }
    if storage.is_signed() {
        cast_signed(input, node_id).map(TypedGroupInput::Signed)
    } else if storage.is_unsigned() {
        cast_unsigned(input, node_id).map(TypedGroupInput::Unsigned)
    } else if storage.is_float() {
        cast_float64(input, node_id).map(TypedGroupInput::Single)
    } else {
        Err(internal_error("typed lag/delta has non-primitive storage"))
    }
}

fn extrema_group_input(
    input: &ArrayRef,
    storage: OutputStorage,
    node_id: &str,
) -> Result<TypedGroupInput> {
    if storage == OutputStorage::Value {
        Ok(TypedGroupInput::Values(input.clone()))
    } else if storage.is_signed() {
        cast_signed(input, node_id).map(TypedGroupInput::Signed)
    } else if storage.is_unsigned() {
        cast_unsigned(input, node_id).map(TypedGroupInput::Unsigned)
    } else if storage.is_float() {
        cast_float64(input, node_id).map(TypedGroupInput::Single)
    } else {
        Err(internal_error(
            "typed extrema group has count output storage",
        ))
    }
}

fn cast_signed(array: &ArrayRef, node_id: &str) -> Result<Int64Array> {
    cast_primitive(array, &DataType::Int64, node_id)?
        .as_any()
        .downcast_ref::<Int64Array>()
        .cloned()
        .ok_or_else(|| internal_error("signed rolling cast did not produce Int64"))
}

fn cast_unsigned(array: &ArrayRef, node_id: &str) -> Result<UInt64Array> {
    cast_primitive(array, &DataType::UInt64, node_id)?
        .as_any()
        .downcast_ref::<UInt64Array>()
        .cloned()
        .ok_or_else(|| internal_error("unsigned rolling cast did not produce UInt64"))
}

fn cast_float64(array: &ArrayRef, node_id: &str) -> Result<Float64Array> {
    cast_primitive(array, &DataType::Float64, node_id)?
        .as_any()
        .downcast_ref::<Float64Array>()
        .cloned()
        .ok_or_else(|| internal_error("floating rolling cast did not produce Float64"))
}

fn cast_primitive(array: &ArrayRef, target: &DataType, node_id: &str) -> Result<ArrayRef> {
    if array.data_type() == target {
        return Ok(array.clone());
    }
    cast(array, target).map_err(|error| {
        operator_error(
            node_id,
            &format!("typed rolling input cast to {target} failed: {error}"),
        )
    })
}

impl RollingKernelState {
    #[cfg(test)]
    pub(super) fn direct_entities_for_test(&self) -> &HashMap<String, (usize, usize)> {
        &self.direct_entities
    }

    #[cfg(test)]
    pub(super) fn canonical_state_for_test(&self) -> String {
        let entities = self
            .entities
            .iter()
            .collect::<std::collections::BTreeMap<_, _>>();
        format!(
            "{:?}",
            (
                &self.kernel_fingerprint,
                entities,
                &self.states,
                &self
                    .slab
                    .as_ref()
                    .map(crate::state::StateTable::canonical_state_for_test),
                &self.last_identity
            )
        )
    }

    #[cfg(test)]
    pub(super) fn total_charge_for_test(&self, node_id: &str) -> Result<StateCharge> {
        let mut total = StateCharge::default();
        for (key, &index) in &self.entities {
            let charge = self.states[index].charge(key.len(), node_id)?;
            total = total.checked_add(charge, node_id)?;
        }
        Ok(total)
    }

    #[cfg(test)]
    pub(super) fn shared_rows_count(&self) -> usize {
        self.states
            .iter()
            .filter(|entity| entity.shared_rows.is_some())
            .count()
    }

    #[cfg(test)]
    pub(super) fn numeric_queue_shapes_for_test(&self) -> Vec<Vec<(usize, usize)>> {
        self.states
            .iter()
            .map(|entity| {
                entity
                    .groups
                    .iter()
                    .filter_map(|group| match group {
                        TypedWindowState::Numeric(state) => {
                            Some((state.samples.len(), state.samples.values.capacity()))
                        }
                        _ => None,
                    })
                    .collect()
            })
            .collect()
    }

    #[cfg(test)]
    pub(super) fn shared_rows_owner_addresses(&self) -> Vec<usize> {
        self.states
            .iter()
            .filter_map(|entity| entity.shared_rows.as_ref())
            .map(|owner| Arc::as_ptr(owner) as usize)
            .collect()
    }

    pub(super) const fn shares_durations(&self) -> bool {
        self.share_durations
    }

    pub(super) fn unused_shared_durations(&self) -> bool {
        self.share_durations && self.states.is_empty()
    }

    pub(super) fn configure_deferred_durations(&mut self, plan: &RollingKernelPlan, enabled: bool) {
        if self.states.is_empty() {
            self.share_durations = enabled && duration::eligible(&plan.groups);
        }
    }

    #[cfg(test)]
    pub(super) fn physical_duration_samples(&self) -> usize {
        self.states
            .iter()
            .map(|state| {
                state.shared_duration.as_ref().map_or(0, |s| s.len())
                    + state
                        .groups
                        .iter()
                        .filter_map(|group| match group {
                            TypedWindowState::Numeric(state) => Some(state.samples.len()),
                            _ => None,
                        })
                        .sum::<usize>()
            })
            .sum()
    }

    fn prepare_stream_entities(
        &self,
        routing: EntityRouting,
        groups: &[TypedGroupPlan],
        fingerprint: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> (Self, Vec<usize>, EntityRows) {
        let EntityRouting {
            keys,
            rows,
            entity_ids,
        } = routing;
        if let Some(recorder) = observer {
            recorder.add(RollingWork::ResolvedRows, entity_ids.len());
            recorder.add(RollingWork::TouchedEntities, keys.len());
        }
        let state_stage = observer.map(|recorder| recorder.stage(RollingStage::StatePreparation));
        let mut copied = 0;
        let states = keys
            .iter()
            .zip(&rows)
            .map(|(key, row)| {
                self.entities.get(key.as_slice()).map_or_else(
                    || {
                        Arc::new(TypedEntityState::with_duration_storage(
                            groups,
                            row.count,
                            self.share_durations,
                        ))
                    },
                    |&index| {
                        copied += 1;
                        // The prepared stream update owns each touched state
                        // before serial or parallel execution is selected.
                        Arc::new(self.states[index].as_ref().clone())
                    },
                )
            })
            .collect();
        if let Some(recorder) = observer {
            recorder.add(RollingWork::CopiedEntities, copied);
        }
        drop(state_stage);
        let entities = keys
            .into_iter()
            .enumerate()
            .map(|(index, key)| (key, index))
            .collect();
        (
            Self {
                share_durations: self.share_durations,
                kernel_fingerprint: Some(fingerprint.into()),
                entities,
                direct_entities: HashMap::new(),
                states,
                slab: None,
                last_identity: None,
            },
            entity_ids,
            rows,
        )
    }

    fn ensure_direct_entity(
        &mut self,
        key: Vec<u8>,
        row_count: usize,
        groups: &[TypedGroupPlan],
    ) -> usize {
        if let Some(&entity_id) = self.entities.get(key.as_slice()) {
            return entity_id;
        }
        let entity_id = self.states.len();
        self.entities.insert(key, entity_id);
        self.states
            .push(Arc::new(TypedEntityState::with_duration_storage(
                groups,
                row_count,
                self.share_durations,
            )));
        entity_id
    }

    fn resolve_direct_entities(
        &mut self,
        routing: EntityRouting,
        groups: &[TypedGroupPlan],
    ) -> Vec<usize> {
        if self.states.is_empty() {
            self.entities.reserve(routing.keys.len());
            self.states.reserve(routing.keys.len());
            for (entity_id, (key, row)) in routing.keys.into_iter().zip(routing.rows).enumerate() {
                self.entities.insert(key, entity_id);
                self.states
                    .push(Arc::new(TypedEntityState::with_duration_storage(
                        groups,
                        row.count,
                        self.share_durations,
                    )));
            }
            return routing.entity_ids;
        }
        let mapping: Vec<usize> = routing
            .keys
            .into_iter()
            .zip(routing.rows)
            .map(|(key, row)| self.ensure_direct_entity(key, row.count, groups))
            .collect();
        routing
            .entity_ids
            .into_iter()
            .map(|id| mapping[id])
            .collect()
    }

    fn resolve_entities<'a>(
        &mut self,
        keys: impl ExactSizeIterator<Item = &'a [u8]> + Clone,
        groups: &[TypedGroupPlan],
    ) -> Vec<usize> {
        // Resident entities already own their window capacities. Counting
        // their rows again cannot improve allocation sizing.
        let mut resolved = Vec::with_capacity(keys.len());
        for key in keys.clone() {
            let Some(&entity_id) = self.entities.get(key) else {
                return self.resolve_new_entities(keys, groups);
            };
            resolved.push(entity_id);
        }
        resolved
    }

    fn resolve_new_entities<'a>(
        &mut self,
        keys: impl ExactSizeIterator<Item = &'a [u8]> + Clone,
        groups: &[TypedGroupPlan],
    ) -> Vec<usize> {
        let mut counts = HashMap::<&[u8], usize>::new();
        for key in keys.clone() {
            let count = counts.entry(key).or_default();
            *count = count.saturating_add(1);
        }
        keys.map(|key| {
            if let Some(&entity_id) = self.entities.get(key) {
                return entity_id;
            }
            let entity_id = self.states.len();
            let row_count = counts[key];
            self.entities.insert(key.to_vec(), entity_id);
            self.states
                .push(Arc::new(TypedEntityState::with_duration_storage(
                    groups,
                    row_count,
                    self.share_durations,
                )));
            entity_id
        })
        .collect()
    }
}

pub(super) struct BatchFillOptions<'a> {
    pub(super) workers: usize,
    pub(super) indicator_ordered_errors: bool,
    pub(super) cancel: Option<&'a (dyn Fn() -> Result<()> + Sync)>,
}

fn fill_checked_serial_rows(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    states: &mut [Arc<TypedEntityState>],
    builders: &mut [DerivedBuilder],
    node_id: &str,
    options: &BatchFillOptions<'_>,
) -> Result<()> {
    numeric_rows::prepare_typed_entities(plan.shared_rows, states, inputs.entity_ids, None);
    let has_decay = plan.decay_pool.is_some();
    for (row_index, &entity_id) in inputs.entity_ids.iter().enumerate() {
        if row_index.is_multiple_of(4_096)
            && let Some(check) = options.cancel
        {
            check()?;
        }
        let entity = Arc::make_mut(&mut states[entity_id]);
        entity.transition_count = entity
            .transition_count
            .checked_add(1)
            .ok_or_else(|| operator_error(node_id, "rolling entity transition count overflowed"))?;
        let update_res = update_typed_groups(
            inputs.columns,
            inputs.event_times.value(row_index),
            entity,
            row_index,
            plan.nan_as_value,
            node_id,
        );
        if let Err(err) = update_res {
            return Err(if options.indicator_ordered_errors {
                super::indicators::numeric_error(
                    err,
                    node_id,
                    super::indicators::Coordinate::OrderedPosition(entity.transition_count - 1),
                )
            } else {
                err
            });
        }
        if has_decay {
            append_typed_outputs::<true>(
                &plan.outputs,
                builders,
                entity,
                inputs.columns,
                row_index,
                node_id,
            )?;
        } else {
            append_typed_outputs::<false>(
                &plan.outputs,
                builders,
                entity,
                inputs.columns,
                row_index,
                node_id,
            )?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct TypedRowInputs<'a> {
    columns: &'a [TypedGroupInput],
    event_times: &'a TimestampMicrosecondArray,
    entity_ids: &'a [usize],
}

fn fill_typed_rows(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    states: &mut [Arc<TypedEntityState>],
    builders: &mut [DerivedBuilder],
    node_id: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<()> {
    if plan.decay_pool.is_some() {
        fill_typed_rows_impl::<true>(plan, inputs, states, builders, node_id, observer)
    } else if signed_rows::try_fill(plan, inputs, states, builders, node_id, observer)?
        || extrema_rows::try_fill(plan, inputs, states, builders, node_id, observer)?
        || pair_rows::try_fill(plan, inputs, states, builders, node_id, observer)?
        || rank_rows::try_fill(plan, inputs, states, builders, observer)?
    {
        Ok(())
    } else {
        fill_typed_rows_impl::<false>(plan, inputs, states, builders, node_id, observer)
    }
}

// A full extra tick guarantees that the retained window and its last
// eviction are both in this batch, in entity id order.
fn complete_cycles(ids: &[usize], width: usize, window: usize, values: &Float64Array) -> bool {
    values.len() == ids.len()
        && values.null_count() == 0
        && (1..=REPEATED_UTF8_MAX_PERIOD).contains(&width)
        && ids.len().is_multiple_of(width)
        && ids.len() / width > window
        && ids[..width].iter().copied().eq(0..width)
        && ids[width..] == ids[..ids.len() - width]
}

fn visit_single_rows(
    states: &mut [Arc<TypedEntityState>],
    ids: &[usize],
    node: &str,
    observer: Option<&RollingMetricsRecorder>,
    mut update: impl FnMut(&mut TypedWindowState, usize) -> Result<()>,
) -> Result<()> {
    let mut entities = mean::touched_entities(states, ids, None, observer);
    let mut processed = 0;
    let result = ids.iter().enumerate().try_for_each(|(row, &id)| {
        let entity = entities[id].as_deref_mut().expect("touched entity");
        entity.transition_count = entity
            .transition_count
            .checked_add(1)
            .ok_or_else(|| operator_error(node, "rolling entity transition count overflowed"))?;
        processed += 1;
        let [group] = entity.groups.as_mut() else {
            return Err(internal_error("single rolling window state mismatch"));
        };
        update(group, row)
    });
    if let Some(recorder) = observer {
        recorder.add(RollingWork::NumericRows, processed);
    }
    result
}

fn fill_typed_rows_impl<const HAS_DECAY: bool>(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    states: &mut [Arc<TypedEntityState>],
    builders: &mut [DerivedBuilder],
    node_id: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<()> {
    numeric_rows::prepare_typed_entities(plan.shared_rows, states, inputs.entity_ids, observer);
    let mut processed = 0;
    let result = (|| {
        for (row_index, &entity_id) in inputs.entity_ids.iter().enumerate() {
            #[cfg(test)]
            GENERIC_ROW_VISITS.set(GENERIC_ROW_VISITS.get() + 1);
            let entity = typed_entity_for_row(states, entity_id, observer);
            entity.transition_count = entity.transition_count.checked_add(1).ok_or_else(|| {
                operator_error(node_id, "rolling entity transition count overflowed")
            })?;
            processed += 1;
            update_typed_groups(
                inputs.columns,
                inputs.event_times.value(row_index),
                entity,
                row_index,
                plan.nan_as_value,
                node_id,
            )?;
            append_typed_outputs::<HAS_DECAY>(
                &plan.outputs,
                builders,
                entity,
                inputs.columns,
                row_index,
                node_id,
            )?;
        }
        Ok(())
    })();
    if let Some(recorder) = observer {
        recorder.add(RollingWork::NumericRows, processed);
    }
    result
}

fn typed_entity_for_row<'a>(
    states: &'a mut [Arc<TypedEntityState>],
    entity_id: usize,
    observer: Option<&RollingMetricsRecorder>,
) -> &'a mut TypedEntityState {
    let copied = observer.is_some() && Arc::strong_count(&states[entity_id]) > 1;
    let entity = Arc::make_mut(&mut states[entity_id]);
    if copied && let Some(recorder) = observer {
        recorder.add(RollingWork::CopiedEntities, 1);
    }
    entity
}

fn update_typed_groups(
    inputs: &[TypedGroupInput],
    event_time: i64,
    entity: &mut TypedEntityState,
    row_index: usize,
    nan_as_value: bool,
    node_id: &str,
) -> Result<()> {
    if let Some(samples) = &mut entity.shared_duration {
        let sample = samples.update(
            &mut entity.groups,
            &inputs[0],
            row_index,
            event_time,
            nan_as_value,
            node_id,
        )?;
        samples.commit(sample, |_| {});
        return Ok(());
    }
    if entity.shared_rows.is_some() {
        return numeric_rows::update_shared_groups(
            entity,
            inputs,
            row_index,
            nan_as_value,
            node_id,
        );
    }
    for (state, input) in entity.groups.iter_mut().zip(inputs) {
        state.update(event_time, input, row_index, nan_as_value, node_id)?;
    }
    Ok(())
}

fn append_typed_outputs<const HAS_DECAY: bool>(
    outputs: &[TypedOutputPlan],
    builders: &mut [DerivedBuilder],
    entity: &TypedEntityState,
    inputs: &[TypedGroupInput],
    row_index: usize,
    node_id: &str,
) -> Result<()> {
    for (builder, output) in builders.iter_mut().zip(outputs) {
        if HAS_DECAY
            && output.kind == TypedOutputKind::Scan(ScanKind::Decay)
            && matches!(
                entity.groups.get(output.group),
                Some(TypedWindowState::Decay(None))
            )
        {
            decay::append_reference(builder, output, &inputs[output.group], row_index)?;
        } else {
            builder.append(&entity.groups, output, node_id)?;
        }
    }
    Ok(())
}

fn lag_storage(data_type: &DataType, delta: bool) -> std::result::Result<OutputStorage, String> {
    match data_type {
        DataType::Utf8 if !delta => Ok(OutputStorage::Utf8),
        DataType::Utf8 => Err("typed delta requires a numeric input".into()),
        DataType::Timestamp(TimeUnit::Microsecond, timezone)
            if timezone.as_deref() == Some("UTC") && !delta =>
        {
            Ok(OutputStorage::TimestampMicrosecondUtc)
        }
        DataType::Timestamp(TimeUnit::Microsecond, None) if !delta => {
            Ok(OutputStorage::TimestampMicrosecond)
        }
        DataType::Date32 if !delta => Ok(OutputStorage::Date32),
        DataType::Date64 if !delta => Ok(OutputStorage::Date64),
        DataType::Time64(TimeUnit::Microsecond) if !delta => Ok(OutputStorage::Time64Microsecond),
        DataType::Duration(TimeUnit::Microsecond) if !delta => {
            Ok(OutputStorage::DurationMicrosecond)
        }
        _ => Ok(extrema_storage(data_type)),
    }
}

fn compile_lag_group(
    output: &CompiledRollingOutput,
    periods: u64,
    groups: &mut Vec<TypedGroupPlan>,
    delta: bool,
) -> std::result::Result<(), String> {
    if output.input_type != output.output_type {
        return Err("typed lag/delta requires matching input and output types".into());
    }
    let storage = lag_storage(&output.input_type, delta)?;
    let periods =
        usize::try_from(periods).map_err(|_| "lag/delta periods do not fit the platform usize")?;
    if !groups.iter().any(|group| {
        matches!(group,
            TypedGroupPlan::Lag { input_index, periods: existing, .. }
            if *input_index == output.input_index && *existing == periods
        )
    }) {
        groups.push(TypedGroupPlan::Lag {
            input_index: output.input_index,
            periods,
            storage,
        });
    }
    Ok(())
}

fn compile_scan_group(
    output: &CompiledRollingOutput,
    scan: super::CompiledScan,
    groups: &mut Vec<TypedGroupPlan>,
) -> std::result::Result<(), String> {
    let storage = extrema_storage(&output.input_type);
    if storage == OutputStorage::Value && scan.kind != ScanKind::UniqueCount {
        return Err("typed non-numeric scans require unique_count".into());
    }
    match scan.frame {
        CompiledFrame::Rows(rows) => compile_rows_scan_group(output, scan, rows, storage, groups),
        CompiledFrame::Duration(duration) => {
            compile_duration_scan_group(output, scan, duration, storage, groups);
            Ok(())
        }
    }
}

fn compile_rows_scan_group(
    output: &CompiledRollingOutput,
    scan: super::CompiledScan,
    rows: u64,
    storage: OutputStorage,
    groups: &mut Vec<TypedGroupPlan>,
) -> std::result::Result<(), String> {
    let window = usize::try_from(rows)
        .map_err(|_| "scan row window does not fit the platform usize")?
        .max(1);
    if !groups.iter().any(|group| {
        matches!(group,
            TypedGroupPlan::Scan { input_index, kind, window: existing, .. }
            if *input_index == output.input_index && *kind == scan.kind && *existing == window
        )
    }) {
        groups.push(TypedGroupPlan::Scan {
            input_index: output.input_index,
            kind: scan.kind,
            window,
            storage,
        });
    }
    Ok(())
}

fn compile_duration_scan_group(
    output: &CompiledRollingOutput,
    scan: super::CompiledScan,
    duration: u64,
    storage: OutputStorage,
    groups: &mut Vec<TypedGroupPlan>,
) {
    if !groups.iter().any(|group| {
        matches!(group,
            TypedGroupPlan::DurationScan { input_index, kind, duration: existing, .. }
            if *input_index == output.input_index && *kind == scan.kind && *existing == duration
        )
    }) {
        groups.push(TypedGroupPlan::DurationScan {
            input_index: output.input_index,
            kind: scan.kind,
            duration,
            storage,
        });
    }
}

fn compile_indicator_group(group: &super::indicators::Group) -> TypedGroupPlan {
    match group {
        super::indicators::Group::Macd(group) => TypedGroupPlan::Macd {
            input_index: group.input(),
            options: group.options(),
        },
        super::indicators::Group::Rsi { input, period, .. } => TypedGroupPlan::Rsi {
            input_index: *input,
            period: *period,
        },
        super::indicators::Group::Atr { inputs, period, .. } => TypedGroupPlan::Atr {
            inputs: *inputs,
            period: *period,
        },
    }
}

fn compile_typed_plan(
    input_schema: &Schema,
    outputs: &[CompiledRollingOutput],
    window_groups: &[CompiledWindowGroup],
    indicator_groups: &[super::indicators::Group],
) -> std::result::Result<(Vec<TypedGroupPlan>, Vec<TypedOutputPlan>), String> {
    let mut groups = compile_typed_groups(input_schema, window_groups)?;
    for group in indicator_groups {
        groups.push(compile_indicator_group(group));
    }
    for output in outputs {
        match &output.evaluation {
            CompiledEvaluation::Lag { periods } => {
                compile_lag_group(output, *periods, &mut groups, false)?;
            }
            CompiledEvaluation::Delta { periods } => {
                compile_lag_group(output, *periods, &mut groups, true)?;
            }
            CompiledEvaluation::Scan(scan) => compile_scan_group(output, *scan, &mut groups)?,
            _ => {}
        }
    }
    let typed_outputs = compile_typed_outputs(outputs, &groups, indicator_groups)?;
    mark_dispersion_groups(&mut groups, &typed_outputs);
    if groups.is_empty() || typed_outputs.is_empty() {
        return Err("requires at least one typed rolling output".into());
    }
    Ok((groups, typed_outputs))
}

fn mark_dispersion_groups(groups: &mut [TypedGroupPlan], outputs: &[TypedOutputPlan]) {
    for output in outputs {
        match output.kind {
            TypedOutputKind::Statistic(Statistic::Variance | Statistic::Stddev) => {
                if let Some(dispersion) = groups[output.group].dispersion_mut() {
                    *dispersion = true;
                }
            }
            TypedOutputKind::Difference { left, right } => {
                for readout in [left, right] {
                    if matches!(
                        readout.kind,
                        TypedFloatReadoutKind::Variance | TypedFloatReadoutKind::Stddev
                    ) && let Some(dispersion) = groups[readout.group].dispersion_mut()
                    {
                        *dispersion = true;
                    }
                }
            }
            _ => {}
        }
    }
}

fn compile_typed_groups(
    input_schema: &Schema,
    window_groups: &[CompiledWindowGroup],
) -> std::result::Result<Vec<TypedGroupPlan>, String> {
    let mut groups = Vec::with_capacity(window_groups.len());
    for group in window_groups {
        groups.push(compile_typed_group(input_schema, group)?);
    }
    Ok(groups)
}

fn compile_typed_group(
    input_schema: &Schema,
    group: &CompiledWindowGroup,
) -> std::result::Result<TypedGroupPlan, String> {
    match group {
        CompiledWindowGroup::Cumulative {
            input_index,
            statistic,
        } => cumulative::compile_group(input_schema, *input_index, *statistic),
        CompiledWindowGroup::Numeric {
            input_index,
            frame,
            sum_class,
        } => compile_numeric_group(input_schema, *input_index, *frame, *sum_class),
        CompiledWindowGroup::Extrema {
            input_index,
            frame,
            descending,
        } => compile_extrema_group(input_schema, *input_index, *frame, *descending),
        CompiledWindowGroup::Pair {
            left_index,
            right_index,
            frame,
        } => compile_pair_group(input_schema, *left_index, *right_index, *frame),
        CompiledWindowGroup::Ewma {
            input_index,
            alpha,
            span,
        } => {
            require_numeric_type(input_schema, *input_index)?;
            Ok(TypedGroupPlan::Ewma {
                input_index: *input_index,
                alpha: *alpha,
                cumulative: *span == 0,
            })
        }
    }
}

fn compile_numeric_group(
    input_schema: &Schema,
    input_index: usize,
    frame: CompiledFrame,
    sum_class: SumClass,
) -> std::result::Result<TypedGroupPlan, String> {
    let frame = TypedFrame::try_from(frame)?;
    match sum_class {
        SumClass::Float
            if matches!(
                input_schema.field(input_index).data_type(),
                DataType::Float32 | DataType::Float64
            ) =>
        {
            Ok(TypedGroupPlan::Numeric {
                input_index,
                frame,
                dispersion: false,
            })
        }
        SumClass::Signed => Ok(TypedGroupPlan::Signed {
            input_index,
            frame,
            dispersion: false,
        }),
        SumClass::Unsigned => Ok(TypedGroupPlan::Unsigned {
            input_index,
            frame,
            dispersion: false,
        }),
        SumClass::CountOnly => Ok(TypedGroupPlan::Count { input_index, frame }),
        SumClass::Float => Err("requires primitive numeric window groups".into()),
    }
}

fn compile_extrema_group(
    input_schema: &Schema,
    input_index: usize,
    frame: CompiledFrame,
    descending: bool,
) -> std::result::Result<TypedGroupPlan, String> {
    let frame = TypedFrame::try_from(frame)?;
    Ok(TypedGroupPlan::Extrema {
        input_index,
        frame,
        descending,
        storage: extrema_storage(input_schema.field(input_index).data_type()),
    })
}

fn extrema_storage(data_type: &DataType) -> OutputStorage {
    match data_type {
        DataType::Int8 => OutputStorage::Int8,
        DataType::Int16 => OutputStorage::Int16,
        DataType::Int32 => OutputStorage::Int32,
        DataType::Int64 => OutputStorage::Int64,
        DataType::UInt8 => OutputStorage::UInt8,
        DataType::UInt16 => OutputStorage::UInt16,
        DataType::UInt32 => OutputStorage::UInt32,
        DataType::UInt64 => OutputStorage::UInt64,
        DataType::Float32 => OutputStorage::Float32,
        DataType::Float64 => OutputStorage::Float64,
        _ => OutputStorage::Value,
    }
}

fn compile_pair_group(
    input_schema: &Schema,
    left_index: usize,
    right_index: usize,
    frame: CompiledFrame,
) -> std::result::Result<TypedGroupPlan, String> {
    require_numeric_type(input_schema, left_index)?;
    require_numeric_type(input_schema, right_index)?;
    Ok(TypedGroupPlan::Pair {
        left_index,
        right_index,
        frame: TypedFrame::try_from(frame)?,
    })
}

fn require_numeric_type(input_schema: &Schema, index: usize) -> std::result::Result<(), String> {
    if matches!(
        input_schema.field(index).data_type(),
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
    ) {
        Ok(())
    } else {
        Err("requires primitive numeric pair inputs".into())
    }
}

fn compile_typed_outputs(
    outputs: &[CompiledRollingOutput],
    groups: &[TypedGroupPlan],
    indicator_groups: &[super::indicators::Group],
) -> std::result::Result<Vec<TypedOutputPlan>, String> {
    let mut typed_outputs = Vec::with_capacity(outputs.len());
    for output in outputs {
        let plan = compile_typed_output(output, groups, indicator_groups)?;
        if !typed_output_groups_are_valid(&plan, groups.len()) {
            return Err("aggregate group index is outside the typed plan".into());
        }
        typed_outputs.push(plan);
    }
    Ok(typed_outputs)
}

fn compile_typed_output(
    output: &CompiledRollingOutput,
    groups: &[TypedGroupPlan],
    indicator_groups: &[super::indicators::Group],
) -> std::result::Result<TypedOutputPlan, String> {
    match &output.evaluation {
        CompiledEvaluation::Cumulative(aggregate) => cumulative::compile_output(output, aggregate),
        CompiledEvaluation::Aggregate(aggregate) => compile_aggregate_output(aggregate, groups),
        CompiledEvaluation::Pair(pair) => compile_pair_output(pair),
        CompiledEvaluation::Ewma(ewma) => compile_ewma_output(ewma, groups),
        CompiledEvaluation::Difference(difference) => compile_difference_output(difference),
        CompiledEvaluation::Lag { periods } => compile_lag_output(output, *periods, groups, false),
        CompiledEvaluation::Delta { periods } => compile_lag_output(output, *periods, groups, true),
        CompiledEvaluation::Scan(scan) => compile_scan_output(output, *scan, groups),
        CompiledEvaluation::Indicator(readout) => {
            compile_indicator_output(*readout, groups, indicator_groups)
        }
    }
}

fn compile_indicator_output(
    readout: usize,
    groups: &[TypedGroupPlan],
    indicator_groups: &[super::indicators::Group],
) -> std::result::Result<TypedOutputPlan, String> {
    let base = groups.len() - indicator_groups.len();
    let mut remaining = readout;
    for (index, group) in indicator_groups.iter().enumerate() {
        let width = if matches!(group, super::indicators::Group::Macd(_)) {
            3
        } else {
            1
        };
        if remaining < width {
            let kind = match group {
                super::indicators::Group::Macd(_) => TypedOutputKind::Macd(remaining),
                super::indicators::Group::Rsi { .. } => TypedOutputKind::Rsi,
                super::indicators::Group::Atr { .. } => TypedOutputKind::Atr,
            };
            return Ok(TypedOutputPlan {
                group: base + index,
                kind,
                storage: OutputStorage::Float64,
                min_periods: 0,
                ddof: 0,
            });
        }
        remaining -= width;
    }
    Err("indicator readout is outside the typed plan".into())
}

fn compile_lag_output(
    output: &CompiledRollingOutput,
    periods: u64,
    groups: &[TypedGroupPlan],
    delta: bool,
) -> std::result::Result<TypedOutputPlan, String> {
    require_generated_transition(
        if delta { "delta" } else { "lag" },
        GeneratedTransition::Lag,
    )?;
    let periods =
        usize::try_from(periods).map_err(|_| "lag/delta periods do not fit the platform usize")?;
    let group = groups
        .iter()
        .position(|group| {
            matches!(group,
                TypedGroupPlan::Lag { input_index, periods: existing, .. }
                if *input_index == output.input_index && *existing == periods
            )
        })
        .ok_or_else(|| "typed lag/delta group is missing".to_owned())?;
    let TypedGroupPlan::Lag { storage, .. } = groups[group] else {
        unreachable!("typed lag/delta group kind was checked")
    };
    Ok(TypedOutputPlan {
        group,
        kind: if delta {
            TypedOutputKind::Delta
        } else {
            TypedOutputKind::Lag
        },
        storage,
        min_periods: 0,
        ddof: 0,
    })
}

fn compile_scan_output(
    output: &CompiledRollingOutput,
    scan: super::CompiledScan,
    groups: &[TypedGroupPlan],
) -> std::result::Result<TypedOutputPlan, String> {
    let primitive = scan_primitive(scan.kind);
    if !matches!(scan.kind, ScanKind::Rank | ScanKind::Quantile) {
        require_generated_transition(primitive, GeneratedTransition::Scan)?;
    }
    let frame = TypedFrame::try_from(scan.frame)?;
    let group = groups
        .iter()
        .position(|group| scan_group_matches(group, output.input_index, scan.kind, frame))
        .ok_or_else(|| "typed scan group is missing".to_owned())?;
    Ok(TypedOutputPlan {
        group,
        kind: TypedOutputKind::Scan(scan.kind),
        storage: if matches!(scan.kind, ScanKind::Decay | ScanKind::Quantile) {
            OutputStorage::Float64
        } else {
            OutputStorage::Count
        },
        min_periods: scan.min_periods,
        ddof: 0,
    })
}

fn scan_primitive(kind: ScanKind) -> &'static str {
    match kind {
        ScanKind::Argmax => "argmax",
        ScanKind::Argmin => "argmin",
        ScanKind::Rank => "rank",
        ScanKind::Quantile => "quantile",
        ScanKind::UniqueCount => "unique_count",
        ScanKind::Decay => "decay",
    }
}

fn scan_group_matches(
    group: &TypedGroupPlan,
    input_index: usize,
    kind: ScanKind,
    frame: TypedFrame,
) -> bool {
    match (group, frame) {
        (
            TypedGroupPlan::Scan {
                input_index: existing_input,
                kind: existing_kind,
                window,
                ..
            },
            TypedFrame::Rows(rows),
        ) => *existing_input == input_index && *existing_kind == kind && *window == rows.max(1),
        (
            TypedGroupPlan::DurationScan {
                input_index: existing_input,
                kind: existing_kind,
                duration,
                ..
            },
            TypedFrame::Duration(expected),
        ) => *existing_input == input_index && *existing_kind == kind && *duration == expected,
        _ => false,
    }
}

fn compile_aggregate_output(
    aggregate: &CompiledAggregate,
    groups: &[TypedGroupPlan],
) -> std::result::Result<TypedOutputPlan, String> {
    let transition = if matches!(aggregate.statistic, Statistic::Min | Statistic::Max) {
        GeneratedTransition::Extrema
    } else {
        GeneratedTransition::Numeric
    };
    require_generated_transition(aggregate.statistic.name(), transition)?;
    Ok(TypedOutputPlan {
        group: aggregate.group,
        kind: TypedOutputKind::Statistic(aggregate.statistic),
        storage: output_storage(aggregate, groups)?,
        min_periods: aggregate.min_periods,
        ddof: aggregate.ddof,
    })
}

fn compile_pair_output(
    pair: &CompiledPairAggregate,
) -> std::result::Result<TypedOutputPlan, String> {
    let primitive = if pair.correlation {
        "correlation"
    } else {
        "covariance"
    };
    require_generated_transition(primitive, GeneratedTransition::Pair)?;
    Ok(TypedOutputPlan {
        group: pair.group,
        kind: if pair.correlation {
            TypedOutputKind::Correlation
        } else {
            TypedOutputKind::Covariance
        },
        storage: OutputStorage::Float64,
        min_periods: pair.min_periods,
        ddof: pair.ddof,
    })
}

fn compile_ewma_output(
    ewma: &CompiledEwma,
    groups: &[TypedGroupPlan],
) -> std::result::Result<TypedOutputPlan, String> {
    let primitive = match groups.get(ewma.group) {
        Some(TypedGroupPlan::Ewma {
            cumulative: true, ..
        }) => "cumulative_mean",
        Some(TypedGroupPlan::Ewma { .. }) => "ewma",
        _ => return Err("typed EWMA group is missing".into()),
    };
    require_generated_transition(primitive, GeneratedTransition::Ewma)?;
    Ok(TypedOutputPlan {
        group: ewma.group,
        kind: TypedOutputKind::Ewma,
        storage: OutputStorage::Float64,
        min_periods: ewma.min_periods,
        ddof: 0,
    })
}

fn compile_difference_output(
    difference: &CompiledDifference,
) -> std::result::Result<TypedOutputPlan, String> {
    require_generated_transition("difference", GeneratedTransition::FusedDifference)?;
    Ok(TypedOutputPlan {
        group: 0,
        kind: TypedOutputKind::Difference {
            left: compile_typed_readout(difference.left)?,
            right: compile_typed_readout(difference.right)?,
        },
        storage: OutputStorage::Float64,
        min_periods: 0,
        ddof: 0,
    })
}

fn require_generated_transition(
    primitive: &str,
    expected: GeneratedTransition,
) -> std::result::Result<(), String> {
    let capability = generated_kernel_capability(primitive)
        .ok_or_else(|| format!("kernel census is missing primitive {primitive}"))?;
    if !capability.batch || !capability.stream {
        return Err(format!(
            "kernel census does not declare batch and stream support for {primitive}"
        ));
    }
    if capability.typed_transition != Some(expected)
        || capability.complexity != GeneratedComplexity::AmortizedConstant
    {
        return Err(format!(
            "kernel census does not declare the required typed transition for {primitive}"
        ));
    }
    Ok(())
}

pub(super) fn supports_datafusion_primitive(primitive: &str) -> bool {
    generated_kernel_capability(primitive).is_some_and(|capability| {
        capability.batch
            && capability.stream
            && capability.datafusion
            && capability.typed_transition.is_some()
            && capability.complexity == GeneratedComplexity::AmortizedConstant
    })
}

fn compile_typed_readout(
    readout: CompiledFloatReadout,
) -> std::result::Result<TypedFloatReadout, String> {
    match readout {
        CompiledFloatReadout::Ewma(readout) => Ok(TypedFloatReadout {
            group: readout.group,
            kind: TypedFloatReadoutKind::Ewma,
            min_periods: readout.min_periods,
            ddof: 0,
        }),
        CompiledFloatReadout::Aggregate(readout) => {
            let kind = match readout.statistic {
                Statistic::Mean => TypedFloatReadoutKind::Mean,
                Statistic::Variance => TypedFloatReadoutKind::Variance,
                Statistic::Stddev => TypedFloatReadoutKind::Stddev,
                _ => return Err("fused difference requires floating readouts".into()),
            };
            Ok(TypedFloatReadout {
                group: readout.group,
                kind,
                min_periods: readout.min_periods,
                ddof: readout.ddof,
            })
        }
    }
}

const fn typed_output_groups_are_valid(output: &TypedOutputPlan, group_count: usize) -> bool {
    match output.kind {
        TypedOutputKind::Difference { left, right } => {
            left.group < group_count && right.group < group_count
        }
        _ => output.group < group_count,
    }
}

fn output_storage(
    aggregate: &CompiledAggregate,
    groups: &[TypedGroupPlan],
) -> std::result::Result<OutputStorage, String> {
    if aggregate.statistic == Statistic::Count {
        return Ok(OutputStorage::Count);
    }
    if matches!(aggregate.statistic, Statistic::Min | Statistic::Max) {
        return match groups.get(aggregate.group) {
            Some(TypedGroupPlan::Extrema { storage, .. }) => Ok(*storage),
            _ => Err("typed rolling extrema output does not reference an extrema group".into()),
        };
    }
    if aggregate.statistic != Statistic::Sum {
        return Ok(OutputStorage::Float64);
    }
    match groups.get(aggregate.group) {
        Some(TypedGroupPlan::Signed { dispersion: _, .. }) => Ok(OutputStorage::Int64),
        Some(TypedGroupPlan::Unsigned { dispersion: _, .. }) => Ok(OutputStorage::UInt64),
        Some(TypedGroupPlan::Numeric { dispersion: _, .. }) => Ok(OutputStorage::Float64),
        _ => Err("typed rolling sum does not reference a numeric group".into()),
    }
}

fn duplicate_identity_error(
    input: &RecordBatch,
    event_time_index: usize,
    row_index: usize,
    node_id: &str,
) -> Result<crate::CalcFlowError> {
    let event_time = input
        .column(event_time_index)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .ok_or_else(|| {
            operator_error(
                node_id,
                "rolling event-time value is not a microsecond timestamp",
            )
        })?
        .value(row_index);
    Ok(operator_error(
        node_id,
        &format!("duplicate row identity at event_time_micros={event_time}"),
    ))
}

struct KernelFingerprintInput<'a> {
    input_schema: &'a Schema,
    state_layout_version: u32,
    selection: KernelSelection,
    complexity: KernelComplexity,
    event_time_index: usize,
    order_columns: &'a [usize],
    partition_columns: &'a [usize],
    allow_order_peers: bool,
    groups: &'a [TypedGroupPlan],
    outputs: &'a [TypedOutputPlan],
    fallback_reason: Option<&'a str>,
}

fn checkpoint_kernel_fingerprint<'a>(
    mut input: KernelFingerprintInput<'a>,
    legacy_reason: &'a str,
) -> String {
    input.selection = KernelSelection::General;
    input.complexity = KernelComplexity::General;
    input.groups = &[];
    input.outputs = &[];
    input.fallback_reason = Some(legacy_reason);
    kernel_fingerprint(&input)
}

fn kernel_fingerprint(input: &KernelFingerprintInput<'_>) -> String {
    let schema = input
        .input_schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            format!(
                "{index}:{}:{:?}:{}",
                field.name(),
                field.data_type(),
                field.is_nullable()
            )
        })
        .collect::<Vec<_>>();
    let descriptor = format!(
        "version={ROLLING_KERNEL_PLAN_VERSION}|state={}|numeric={}|selection={:?}|complexity={:?}|schema={schema:?}|event_time={}|order={:?}|partition={:?}|duplicates={:?}|groups={:?}|outputs={:?}|fallback={:?}",
        input.state_layout_version,
        "compensated-sliding-1",
        input.selection,
        input.complexity,
        input.event_time_index,
        input.order_columns,
        input.partition_columns,
        input.allow_order_peers,
        input.groups,
        input.outputs,
        input.fallback_reason,
    );
    hex::encode(Sha256::digest(descriptor.as_bytes()))
}

fn encode_rows(
    input: &RecordBatch,
    indices: &[usize],
    node_id: &str,
) -> Result<datafusion::arrow::row::Rows> {
    let arrays = indices
        .iter()
        .map(|&index| input.column(index).clone())
        .collect::<Vec<_>>();
    encode_arrays(&arrays, node_id)
}

fn encode_arrays(arrays: &[ArrayRef], node_id: &str) -> Result<datafusion::arrow::row::Rows> {
    let fields = arrays
        .iter()
        .map(|array| SortField::new(array.data_type().clone()))
        .collect::<Vec<_>>();
    RowConverter::new(fields)
        .and_then(|converter| converter.convert_columns(arrays))
        .map_err(|error| {
            operator_error(
                node_id,
                &format!("typed rolling key encoding failed: {error}"),
            )
        })
}

/// Batch-local dense entity IDs with one persistent key per distinct entity.
struct EntityRouting {
    keys: Vec<Vec<u8>>,
    rows: EntityRows,
    entity_ids: Vec<usize>,
}

/// Assigns first-appearance dense IDs; returns distinct keys and their rows.
fn dense_entity_ids<K: Copy + Eq + std::hash::Hash>(
    keys: impl ExactSizeIterator<Item = K>,
    expected_entities: usize,
) -> (Vec<K>, EntityRows, Vec<usize>) {
    if keys.len() == 1 {
        return (
            keys.collect(),
            smallvec::smallvec![EntityRow { count: 1, first: 0 }],
            vec![0],
        );
    }
    let mut router = DenseRouter::with_capacity(expected_entities.min(keys.len()));
    let entity_ids = keys
        .enumerate()
        .map(|(row, key)| router.route(row, key))
        .collect();
    (router.distinct, router.rows, entity_ids)
}

/// Batch-local routing; resident state keeps its own map and hasher.
/// Streams usually repeat their entity order, so every ID remembers the
/// entity that last followed it and a verified guess skips the hash lookup.
struct DenseRouter<K> {
    ids: datafusion::common::HashMap<K, usize>,
    distinct: Vec<K>,
    successors: Vec<usize>,
    previous: Option<usize>,
    rows: EntityRows,
}

impl<K: Copy + Eq + std::hash::Hash> DenseRouter<K> {
    fn with_capacity(entities: usize) -> Self {
        let mut ids = datafusion::common::HashMap::default();
        ids.reserve(entities);
        Self {
            ids,
            distinct: Vec::with_capacity(entities),
            successors: Vec::with_capacity(entities),
            previous: None,
            rows: EntityRows::with_capacity(entities),
        }
    }

    fn route(&mut self, row: usize, key: K) -> usize {
        #[cfg(test)]
        DENSE_ENTITY_ROUTE_VISITS.with(|counter| counter.set(counter.get() + 1));
        let guess = self
            .previous
            .map(|previous| self.successors[previous])
            .filter(|&candidate| self.distinct.get(candidate) == Some(&key));
        let id = guess.unwrap_or_else(|| self.lookup(row, key));
        if let Some(previous) = self.previous {
            self.successors[previous] = id;
        }
        self.previous = Some(id);
        self.rows[id].count += 1;
        id
    }

    fn lookup(&mut self, row: usize, key: K) -> usize {
        *self.ids.entry(key).or_insert_with(|| {
            self.distinct.push(key);
            self.successors.push(usize::MAX);
            self.rows.push(EntityRow {
                count: 0,
                first: row,
            });
            self.distinct.len() - 1
        })
    }
}

/// The single non-null `Utf8`, `Int64`, or `UInt64` entity column routed without
/// full-column row encoding.
fn direct_entity_column<'a>(
    plan: &RollingKernelPlan,
    input: &'a RecordBatch,
) -> Option<DirectEntities<'a>> {
    let [entity] = *plan.partition_columns.as_slice() else {
        return None;
    };
    DirectEntities::from_array(input.column(entity).as_ref())
}

fn repeated_primitive_entity_ids<T: Copy + Eq + std::hash::Hash>(
    values: &[T],
    keep_cycle: bool,
) -> Option<(Vec<T>, EntityRows, Vec<usize>)> {
    if values.len() < 2 {
        return None;
    }
    let max_period = values.len().min(REPEATED_UTF8_MAX_PERIOD);
    let first = values[0];
    let period = (1..max_period).find(|&idx| values[idx] == first)?;
    if values[period..] != values[..values.len() - period] {
        return None;
    }
    let (keys, mut rows, cycle) = dense_entity_ids(values[..period].iter().copied(), period);
    if keys.len() != period {
        return None;
    }
    let full_cycles = values.len() / period;
    let tail = values.len() % period;
    for (index, row) in rows.iter_mut().enumerate() {
        row.count = full_cycles + usize::from(index < tail);
    }
    if keep_cycle {
        return Some((keys, rows, cycle));
    }
    let mut ids = Vec::new();
    ids.try_reserve_exact(values.len()).ok()?;
    ids.extend_from_slice(&cycle);
    while ids.len() < values.len() {
        let copy = ids.len().min(values.len() - ids.len());
        ids.extend_from_within(..copy);
    }
    Some((keys, rows, ids))
}

fn repeated_utf8_entity_ids(
    entities: &StringArray,
    keep_cycle: bool,
) -> Option<(Vec<&str>, EntityRows, Vec<usize>)> {
    let period = repeated_utf8_period(entities)?;
    let (keys, mut rows, cycle) =
        dense_entity_ids((0..period).map(|row| entities.value(row)), period);
    if keys.len() != period {
        return None;
    }
    let full_cycles = entities.len() / period;
    let tail = entities.len() % period;
    for (index, row) in rows.iter_mut().enumerate() {
        row.count = full_cycles + usize::from(index < tail);
    }
    // Distinct keys in the first period imply local IDs 0..period. The
    // UTF-8 lag proof covers the partial last tick as well as every full one.
    if keep_cycle {
        return Some((keys, rows, cycle));
    }
    let mut ids = Vec::new();
    ids.try_reserve_exact(entities.len()).ok()?;
    ids.extend_from_slice(&cycle);
    while ids.len() < entities.len() {
        let copy = ids.len().min(entities.len() - ids.len());
        ids.extend_from_within(..copy);
    }
    Some((keys, rows, ids))
}

/// Routes by Utf8/Int64/UInt64 value and row-encodes each distinct entity once.
fn direct_entity_routing(
    entities: DirectEntities<'_>,
    expected_entities: usize,
    node_id: &str,
    keep_cycle: bool,
) -> Result<EntityRouting> {
    let (distinct, entity_rows, entity_ids): (ArrayRef, EntityRows, Vec<usize>) = match entities {
        DirectEntities::Utf8(arr) => {
            let (distinct, rows, ids) =
                repeated_utf8_entity_ids(arr, keep_cycle).unwrap_or_else(|| {
                    let values = (0..arr.len()).map(|row| arr.value(row));
                    dense_entity_ids(values, expected_entities)
                });
            (Arc::new(StringArray::from_iter_values(distinct)), rows, ids)
        }
        DirectEntities::Signed(vals) => {
            let (distinct, rows, ids) = repeated_primitive_entity_ids(vals, keep_cycle)
                .unwrap_or_else(|| dense_entity_ids(vals.iter().copied(), expected_entities));
            (Arc::new(Int64Array::from(distinct)), rows, ids)
        }
        DirectEntities::Unsigned(vals) => {
            let (distinct, rows, ids) = repeated_primitive_entity_ids(vals, keep_cycle)
                .unwrap_or_else(|| dense_entity_ids(vals.iter().copied(), expected_entities));
            (Arc::new(UInt64Array::from(distinct)), rows, ids)
        }
    };
    let rows = encode_arrays(&[distinct], node_id)?;
    #[cfg(test)]
    record_direct_entity_key_encodings(rows.num_rows());
    Ok(EntityRouting {
        keys: (0..rows.num_rows())
            .map(|row| rows.row(row).data().to_vec())
            .collect(),
        rows: entity_rows,
        entity_ids,
    })
}

fn encode_row(
    input: &RecordBatch,
    row: usize,
    indices: &[usize],
    node_id: &str,
) -> Result<Vec<u8>> {
    Ok(encode_rows(&input.slice(row, 1), indices, node_id)?
        .row(0)
        .data()
        .to_vec())
}

/// Encodes the first and `last` rows with one converter.
fn encode_bounds(
    input: &RecordBatch,
    last: usize,
    indices: &[usize],
    node_id: &str,
) -> Result<OrderBounds> {
    let fields = indices
        .iter()
        .map(|&index| SortField::new(input.column(index).data_type().clone()))
        .collect();
    let encode = |converter: &RowConverter, row: usize| {
        let arrays = indices
            .iter()
            .map(|&index| input.column(index).slice(row, 1))
            .collect::<Vec<_>>();
        converter
            .convert_columns(&arrays)
            .map(|rows| rows.row(0).data().to_vec())
    };
    RowConverter::new(fields)
        .and_then(|converter| Ok((encode(&converter, 0)?, encode(&converter, last)?)))
        .map_err(|error| {
            operator_error(
                node_id,
                &format!("typed rolling key encoding failed: {error}"),
            )
        })
}

fn encoded_keys(
    entity_rows: &datafusion::arrow::row::Rows,
    row_count: usize,
) -> impl ExactSizeIterator<Item = &[u8]> + Clone {
    (0..row_count).map(|row_index| entity_rows.row(row_index).data())
}

#[derive(Clone, Debug)]
struct TypedEntityState {
    groups: Box<[TypedWindowState]>,
    shared_duration: Option<Box<duration::DurationSamples>>,
    shared_rows: Option<Arc<numeric_rows::RowsTape>>,
    transition_count: u64,
}

impl TypedEntityState {
    fn new(groups: &[TypedGroupPlan], entity_rows: usize) -> Self {
        Self::with_duration_storage(groups, entity_rows, false)
    }

    fn with_duration_storage(groups: &[TypedGroupPlan], entity_rows: usize, shared: bool) -> Self {
        Self {
            shared_duration: shared.then(|| Box::new(duration::DurationSamples::new(groups.len()))),
            groups: groups
                .iter()
                .map(|group| TypedWindowState::new(*group, entity_rows))
                .collect(),
            transition_count: 0,
            shared_rows: None,
        }
    }

    fn estimated_bytes(&self) -> usize {
        #[cfg(test)]
        ENTITY_SIZE_VISITS.set(ENTITY_SIZE_VISITS.get() + 1);
        size_of::<Self>()
            + self
                .groups
                .iter()
                .map(TypedWindowState::estimated_bytes)
                .sum::<usize>()
            + self.shared_rows.as_ref().map_or(0, |tape| tape.bytes())
            + self.shared_duration.as_ref().map_or(0, |tape| tape.bytes())
    }

    fn charge(&self, key_bytes: usize, node_id: &str) -> Result<StateCharge> {
        let rows = self.shared_rows.as_ref().map_or_else(
            || {
                self.groups
                    .iter()
                    .map(TypedWindowState::retained_rows)
                    .sum::<usize>()
            },
            |tape| tape.len(),
        );
        let rows = rows
            + self
                .shared_duration
                .as_ref()
                .map_or(0, |samples| samples.len());
        let bytes = self
            .estimated_bytes()
            .saturating_add(key_bytes)
            .saturating_add(size_of::<Arc<Self>>());
        Ok(StateCharge {
            rows: u64::try_from(rows)
                .map_err(|_| operator_error(node_id, "typed state row charge overflowed"))?,
            bytes: u64::try_from(bytes)
                .map_err(|_| operator_error(node_id, "typed state byte charge overflowed"))?,
        })
    }
}

#[derive(Clone, Debug)]
enum TypedWindowState {
    Cumulative(TypedCumulativeState),
    Numeric(Float64NumericState),
    Count(TypedCountState),
    Exact(ExactNumericState),
    Extrema(TypedExtremaState),
    ValueExtrema(TypedValueExtremaState),
    Pair(Float64PairState),
    Ewma(TypedEwmaState),
    Scan(TypedScanState),
    FloatRowsExtrema(FloatRowsExtrema),
    FloatRowsUnique(FloatRowsUnique),
    ValueScan(TypedValueScanState),
    Lag(TypedLagState),
    Utf8Lag(TypedUtf8LagState),
    ValueLag(TypedValueLagState),
    Macd(TypedMacdState),
    Rsi(TypedRsiState),
    Atr(TypedAtrState),
    Decay(Option<Arc<decay::OwnedDecay>>),
}

#[derive(Clone, Debug)]
struct TypedCountState {
    samples: SlidingSampleQueue<()>,
    valid_count: u64,
}

impl TypedCountState {
    fn new(frame: TypedFrame, entity_rows: usize) -> Self {
        Self {
            samples: SlidingSampleQueue::new(frame, entity_rows),
            valid_count: 0,
        }
    }

    fn update(&mut self, event_time: i64, valid: bool, node_id: &str) -> Result<()> {
        if valid {
            self.valid_count = self
                .valid_count
                .checked_add(1)
                .ok_or_else(|| operator_error(node_id, "typed rolling count overflowed"))?;
        }
        self.samples.push(event_time, valid.then_some(()));
        self.samples.expire(event_time, |()| {
            self.valid_count = self
                .valid_count
                .checked_sub(1)
                .ok_or_else(|| internal_error("typed rolling count removal without an add"))?;
            Ok(())
        })
    }

    fn estimated_bytes(&self) -> usize {
        self.samples
            .estimated_bytes(size_of::<Self>(), size_of::<TimedSample<()>>())
    }
}

#[derive(Clone, Copy, Debug)]
enum TypedScanValue {
    Float(f64),
    Signed(i64),
    Unsigned(u64),
}

impl TypedScanValue {
    fn compare(self, other: Self) -> Result<Ordering> {
        match (self, other) {
            (Self::Float(left), Self::Float(right)) => {
                Ok(left.partial_cmp(&right).unwrap_or(Ordering::Equal))
            }
            (Self::Signed(left), Self::Signed(right)) => Ok(left.cmp(&right)),
            (Self::Unsigned(left), Self::Unsigned(right)) => Ok(left.cmp(&right)),
            _ => Err(internal_error(
                "typed rolling scan values have mixed storage",
            )),
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "decay readouts use the existing Float64 conversion contract"
    )]
    fn as_f64(self) -> f64 {
        match self {
            Self::Float(value) => value,
            Self::Signed(value) => value as f64,
            Self::Unsigned(value) => value as f64,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum TypedScanKey {
    Float(u64),
    Signed(i64),
    Unsigned(u64),
}

impl TypedScanKey {
    fn new(value: TypedScanValue) -> Self {
        match value {
            TypedScanValue::Float(value) => {
                Self::Float(if value == 0.0 { 0 } else { value.to_bits() })
            }
            TypedScanValue::Signed(value) => Self::Signed(value),
            TypedScanValue::Unsigned(value) => Self::Unsigned(value),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TypedScanSample {
    ordinal: u64,
    event_time: i64,
    value: Option<TypedScanValue>,
}

#[derive(Clone, Debug)]
struct TypedScanState {
    kind: ScanKind,
    frame: TypedFrame,
    recent: VecDeque<TypedScanSample>,
    candidates: VecDeque<(u64, TypedScanValue)>,
    counts: HashMap<TypedScanKey, usize>,
    valid_count: u64,
    next_ordinal: u64,
    latest_count: Option<u64>,
    latest_float: Option<f64>,
}

impl TypedScanState {
    fn new(kind: ScanKind, frame: TypedFrame, entity_rows: usize) -> Self {
        let capacity = frame.estimated_samples().min(entity_rows);
        Self {
            kind,
            frame,
            recent: VecDeque::with_capacity(capacity),
            candidates: VecDeque::with_capacity(capacity),
            counts: HashMap::new(),
            valid_count: 0,
            next_ordinal: 0,
            latest_count: None,
            latest_float: None,
        }
    }

    fn update(
        &mut self,
        event_time: i64,
        sample: Option<TypedScanValue>,
        node_id: &str,
    ) -> Result<()> {
        let ordinal = self.next_ordinal;
        self.next_ordinal = self
            .next_ordinal
            .checked_add(1)
            .ok_or_else(|| operator_error(node_id, "typed rolling scan ordinal overflowed"))?;
        match self.kind {
            ScanKind::Argmax | ScanKind::Argmin => self.add_extrema(ordinal, sample, node_id)?,
            ScanKind::UniqueCount => self.add_unique(sample, node_id)?,
            ScanKind::Rank | ScanKind::Quantile | ScanKind::Decay => {
                if sample.is_some() {
                    self.valid_count = self.valid_count.checked_add(1).ok_or_else(|| {
                        operator_error(node_id, "typed rolling scan count overflowed")
                    })?;
                }
            }
        }
        self.recent.push_back(TypedScanSample {
            ordinal,
            event_time,
            value: sample,
        });
        self.expire(event_time, node_id)?;
        self.refresh(sample, node_id)
    }

    fn add_extrema(
        &mut self,
        ordinal: u64,
        sample: Option<TypedScanValue>,
        node_id: &str,
    ) -> Result<()> {
        let Some(sample) = sample else {
            return Ok(());
        };
        self.valid_count = self
            .valid_count
            .checked_add(1)
            .ok_or_else(|| operator_error(node_id, "typed rolling scan count overflowed"))?;
        while let Some((_, previous)) = self.candidates.back().copied() {
            let ordering = previous.compare(sample)?;
            let remove = if self.kind == ScanKind::Argmax {
                ordering == Ordering::Less
            } else {
                ordering == Ordering::Greater
            };
            if !remove {
                break;
            }
            self.candidates.pop_back();
        }
        self.candidates.push_back((ordinal, sample));
        Ok(())
    }

    fn add_unique(&mut self, sample: Option<TypedScanValue>, node_id: &str) -> Result<()> {
        let Some(key) = sample.map(TypedScanKey::new) else {
            return Ok(());
        };
        self.valid_count = self
            .valid_count
            .checked_add(1)
            .ok_or_else(|| operator_error(node_id, "typed rolling scan count overflowed"))?;
        let count = self.counts.entry(key).or_default();
        *count = count
            .checked_add(1)
            .ok_or_else(|| operator_error(node_id, "typed rolling unique count overflowed"))?;
        Ok(())
    }

    fn expire(&mut self, event_time: i64, _node_id: &str) -> Result<()> {
        loop {
            let remove = match self.frame {
                TypedFrame::Rows(window) => self.recent.len() > window,
                TypedFrame::Duration(micros) => {
                    let bound = i128::from(event_time) - i128::from(micros);
                    self.recent
                        .front()
                        .is_some_and(|sample| i128::from(sample.event_time) <= bound)
                }
            };
            if !remove {
                return Ok(());
            }
            let leaving = self.recent.pop_front().expect("recent sample exists");
            if let Some(value) = leaving.value {
                self.valid_count = self
                    .valid_count
                    .checked_sub(1)
                    .ok_or_else(|| internal_error("typed rolling scan removal without an add"))?;
                if self.kind == ScanKind::UniqueCount {
                    let key = TypedScanKey::new(value);
                    let count = self.counts.get_mut(&key).expect("recent key is counted");
                    *count -= 1;
                    if *count == 0 {
                        self.counts.remove(&key);
                    }
                } else if self
                    .candidates
                    .front()
                    .is_some_and(|(position, _)| *position == leaving.ordinal)
                {
                    self.candidates.pop_front();
                }
            }
            if matches!(self.frame, TypedFrame::Rows(_)) {
                return Ok(());
            }
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "rank, quantile, and decay readouts are defined as Float64"
    )]
    fn refresh(&mut self, current: Option<TypedScanValue>, node_id: &str) -> Result<()> {
        self.latest_count = None;
        self.latest_float = None;
        match self.kind {
            ScanKind::Argmax | ScanKind::Argmin => {
                self.latest_count = self
                    .candidates
                    .front()
                    .map(|(position, _)| self.next_ordinal - 1 - position);
            }
            ScanKind::UniqueCount => {
                self.latest_count = Some(
                    u64::try_from(self.counts.len())
                        .map_err(|_| operator_error(node_id, "rolling unique-count overflowed"))?,
                );
            }
            ScanKind::Rank | ScanKind::Quantile => {
                let Some(current) = current else {
                    return Ok(());
                };
                let mut rank = 0_usize;
                for value in self.recent.iter().filter_map(|sample| sample.value) {
                    if value.compare(current)? == Ordering::Less {
                        rank = rank.checked_add(1).ok_or_else(|| {
                            operator_error(node_id, "typed rolling rank overflowed")
                        })?;
                    }
                }
                self.latest_count = Some(
                    u64::try_from(rank)
                        .map_err(|_| operator_error(node_id, "typed rolling rank overflowed"))?,
                );
                self.latest_float =
                    (self.valid_count > 1).then_some(rank as f64 / (self.valid_count - 1) as f64);
            }
            ScanKind::Decay => {
                let count = self
                    .recent
                    .iter()
                    .filter(|sample| sample.value.is_some())
                    .count();
                if count == 0 {
                    return Ok(());
                }
                let size = match self.frame {
                    TypedFrame::Rows(window) => window,
                    TypedFrame::Duration(_) => count,
                };
                let first_weight = size - count + 1;
                let (weighted_sum, total_weight) = self
                    .recent
                    .iter()
                    .filter_map(|sample| sample.value)
                    .enumerate()
                    .fold((0.0, 0.0), |(sum, total), (index, value)| {
                        let weight = (first_weight + index) as f64;
                        (sum + weight * value.as_f64(), total + weight)
                    });
                self.latest_float = Some(weighted_sum / total_weight);
            }
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(
                self.recent
                    .capacity()
                    .saturating_mul(size_of::<TypedScanSample>()),
            )
            .saturating_add(
                self.candidates
                    .capacity()
                    .saturating_mul(size_of::<(u64, TypedScanValue)>()),
            )
            .saturating_add(
                self.counts
                    .capacity()
                    .saturating_mul(size_of::<(TypedScanKey, usize)>()),
            )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum LagValue {
    Float(Option<f64>),
    Signed(Option<i64>),
    Unsigned(Option<u64>),
}

impl LagValue {
    fn null_for(storage: OutputStorage) -> Self {
        if storage.is_signed() {
            Self::Signed(None)
        } else if storage.is_unsigned() {
            Self::Unsigned(None)
        } else {
            Self::Float(None)
        }
    }

    const fn null(self) -> Self {
        match self {
            Self::Float(_) => Self::Float(None),
            Self::Signed(_) => Self::Signed(None),
            Self::Unsigned(_) => Self::Unsigned(None),
        }
    }
}

#[derive(Clone, Debug)]
struct TypedLagState {
    periods: usize,
    history: VecDeque<LagValue>,
    current: LagValue,
    reference: LagValue,
}

impl TypedLagState {
    fn new(periods: usize, storage: OutputStorage) -> Self {
        Self {
            periods,
            history: VecDeque::with_capacity(periods),
            current: LagValue::null_for(storage),
            reference: LagValue::null_for(storage),
        }
    }

    fn update(&mut self, sample: LagValue) {
        self.current = sample;
        self.reference = if self.periods == 0 {
            sample
        } else if self.history.len() >= self.periods {
            self.history[self.history.len() - self.periods]
        } else {
            sample.null()
        };
        if self.periods > 0 {
            self.history.push_back(sample);
            if self.history.len() > self.periods {
                self.history.pop_front();
            }
        }
    }
}

#[derive(Clone, Debug)]
struct TypedUtf8LagState {
    periods: usize,
    history: VecDeque<Option<String>>,
    current: Option<String>,
    reference: Option<String>,
}

impl TypedUtf8LagState {
    fn new(periods: usize) -> Self {
        Self {
            periods,
            history: VecDeque::with_capacity(periods),
            current: None,
            reference: None,
        }
    }

    fn update(&mut self, sample: Option<String>) {
        self.current.clone_from(&sample);
        self.reference = if self.periods == 0 {
            sample.clone()
        } else if self.history.len() >= self.periods {
            self.history[self.history.len() - self.periods].clone()
        } else {
            None
        };
        if self.periods > 0 {
            self.history.push_back(sample);
            if self.history.len() > self.periods {
                self.history.pop_front();
            }
        }
    }
}

#[derive(Clone, Debug)]
struct TypedValueLagState {
    periods: usize,
    history: VecDeque<ArrayRef>,
    reference: Option<ArrayRef>,
}

impl TypedValueLagState {
    fn new(periods: usize) -> Self {
        Self {
            periods,
            history: VecDeque::with_capacity(periods),
            reference: None,
        }
    }

    fn update(&mut self, sample: ArrayRef) {
        self.reference = if self.periods == 0 {
            Some(sample.clone())
        } else if self.history.len() >= self.periods {
            Some(self.history[self.history.len() - self.periods].clone())
        } else {
            None
        };
        if self.periods > 0 {
            self.history.push_back(sample);
            if self.history.len() > self.periods {
                self.history.pop_front();
            }
        }
    }

    fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(
                self.history
                    .capacity()
                    .saturating_mul(size_of::<ArrayRef>()),
            )
            .saturating_add(
                self.history
                    .iter()
                    .chain(&self.reference)
                    .map(Array::get_array_memory_size)
                    .sum::<usize>(),
            )
    }
}

#[derive(Clone)]
struct TypedMacdState {
    kernel: MacdKernel,
    parameters: MacdParameters,
    latest: [Option<f64>; 3],
}

impl std::fmt::Debug for TypedMacdState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TypedMacdState")
            .field("latest", &self.latest)
            .finish_non_exhaustive()
    }
}

impl TypedMacdState {
    fn new(options: MacdOptions) -> Self {
        Self {
            kernel: MacdKernel::default(),
            parameters: MacdParameters::new(options),
            latest: [None; 3],
        }
    }

    fn update(&mut self, sample: Option<f64>) -> Result<()> {
        self.latest = self.kernel.push(sample, &self.parameters)?;
        Ok(())
    }
}

#[derive(Clone)]
struct TypedRsiState {
    kernel: RsiKernel,
    latest: Option<f64>,
}

impl std::fmt::Debug for TypedRsiState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TypedRsiState")
            .field("latest", &self.latest)
            .finish_non_exhaustive()
    }
}

impl TypedRsiState {
    fn new() -> Self {
        Self {
            kernel: RsiKernel::default(),
            latest: None,
        }
    }

    fn update(&mut self, sample: Option<f64>, period: u64, field: &str) -> Result<()> {
        self.latest = self.kernel.push(sample, period, field)?;
        Ok(())
    }
}

#[derive(Clone)]
struct TypedAtrState {
    kernel: AtrKernel,
    latest: Option<f64>,
}

impl std::fmt::Debug for TypedAtrState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TypedAtrState")
            .field("latest", &self.latest)
            .finish_non_exhaustive()
    }
}

impl TypedAtrState {
    fn new() -> Self {
        Self {
            kernel: AtrKernel::default(),
            latest: None,
        }
    }

    fn update(&mut self, values: [Option<f64>; 3], period: u64, fields: [&str; 3]) -> Result<()> {
        self.latest = self.kernel.push(values, period, fields)?;
        Ok(())
    }
}

#[cfg(test)]
mod lag_state_tests {
    use super::{LagValue, OutputStorage, TypedLagState};

    #[test]
    fn lag_preserves_null_nan_and_zero_period_references() {
        let mut state = TypedLagState::new(1, OutputStorage::Float64);
        state.update(LagValue::Float(Some(1.0)));
        assert_eq!(state.reference, LagValue::Float(None));
        state.update(LagValue::Float(Some(f64::NAN)));
        assert_eq!(state.reference, LagValue::Float(Some(1.0)));
        state.update(LagValue::Float(None));
        assert!(matches!(
            state.reference,
            LagValue::Float(Some(value)) if value.is_nan()
        ));
        state.update(LagValue::Float(Some(3.0)));
        assert_eq!(state.reference, LagValue::Float(None));
        assert_eq!(state.current, LagValue::Float(Some(3.0)));

        let mut zero = TypedLagState::new(0, OutputStorage::Float64);
        zero.update(LagValue::Float(Some(4.0)));
        assert_eq!(zero.reference, LagValue::Float(Some(4.0)));
        zero.update(LagValue::Float(Some(5.0)));
        assert_eq!(zero.reference, LagValue::Float(Some(5.0)));
    }
}

impl TypedWindowState {
    #[allow(
        clippy::too_many_lines,
        reason = "typed state construction is one explicit variant dispatch"
    )]
    fn new(group: TypedGroupPlan, entity_rows: usize) -> Self {
        match group {
            TypedGroupPlan::Cumulative { statistic, .. } => {
                Self::Cumulative(TypedCumulativeState::new(statistic))
            }
            TypedGroupPlan::Numeric {
                frame, dispersion, ..
            } => Self::Numeric(Float64NumericState::with_dispersion(
                frame,
                entity_rows,
                dispersion,
            )),
            TypedGroupPlan::Count { frame, .. } => {
                Self::Count(TypedCountState::new(frame, entity_rows))
            }
            TypedGroupPlan::Signed {
                frame, dispersion, ..
            } => Self::Exact(ExactNumericState::with_dispersion(
                frame,
                SumClass::Signed,
                entity_rows,
                dispersion,
            )),
            TypedGroupPlan::Unsigned {
                frame, dispersion, ..
            } => Self::Exact(ExactNumericState::with_dispersion(
                frame,
                SumClass::Unsigned,
                entity_rows,
                dispersion,
            )),
            TypedGroupPlan::Extrema {
                frame,
                descending,
                storage: OutputStorage::Value,
                ..
            } => Self::ValueExtrema(TypedValueExtremaState::new(frame, descending, entity_rows)),
            TypedGroupPlan::Extrema {
                frame, descending, ..
            } => Self::Extrema(TypedExtremaState::new(frame, descending, entity_rows)),
            TypedGroupPlan::Pair { frame, .. } => {
                Self::Pair(Float64PairState::new(frame, entity_rows))
            }
            TypedGroupPlan::Ewma {
                alpha, cumulative, ..
            } => Self::Ewma(TypedEwmaState::new(alpha, cumulative)),
            TypedGroupPlan::Scan {
                kind: ScanKind::UniqueCount,
                window,
                storage: OutputStorage::Value,
                ..
            } => Self::ValueScan(TypedValueScanState::new(
                TypedFrame::Rows(window),
                entity_rows,
            )),
            TypedGroupPlan::DurationScan {
                kind: ScanKind::UniqueCount,
                duration,
                storage: OutputStorage::Value,
                ..
            } => Self::ValueScan(TypedValueScanState::new(
                TypedFrame::Duration(duration),
                entity_rows,
            )),
            TypedGroupPlan::Scan {
                kind: ScanKind::Decay,
                storage: OutputStorage::Float64,
                ..
            } => Self::Decay(None),
            TypedGroupPlan::Scan {
                kind: ScanKind::UniqueCount,
                window,
                storage: OutputStorage::Float64,
                ..
            } => Self::FloatRowsUnique(FloatRowsUnique::new(window)),
            TypedGroupPlan::Scan {
                kind: kind @ (ScanKind::Argmax | ScanKind::Argmin),
                window,
                storage: OutputStorage::Float64,
                ..
            } => Self::FloatRowsExtrema(FloatRowsExtrema::new(window, kind == ScanKind::Argmax)),
            TypedGroupPlan::Scan { kind, window, .. } => Self::Scan(TypedScanState::new(
                kind,
                TypedFrame::Rows(window),
                entity_rows,
            )),
            TypedGroupPlan::DurationScan { kind, duration, .. } => Self::Scan(TypedScanState::new(
                kind,
                TypedFrame::Duration(duration),
                entity_rows,
            )),
            TypedGroupPlan::Rsi { .. } => Self::Rsi(TypedRsiState::new()),
            TypedGroupPlan::Atr { .. } => Self::Atr(TypedAtrState::new()),
            TypedGroupPlan::Macd { options, .. } => Self::Macd(TypedMacdState::new(options)),
            TypedGroupPlan::Lag {
                periods,
                storage: OutputStorage::Utf8,
                ..
            } => Self::Utf8Lag(TypedUtf8LagState::new(periods)),
            TypedGroupPlan::Lag {
                periods,
                storage: OutputStorage::Value,
                ..
            } => Self::ValueLag(TypedValueLagState::new(periods)),
            TypedGroupPlan::Lag {
                periods, storage, ..
            } => Self::Lag(TypedLagState::new(periods, storage)),
        }
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "the typed transition keeps row, numerical, and DataFusion NaN policy explicit"
    )]
    fn update(
        &mut self,
        event_time: i64,
        input: &TypedGroupInput,
        row_index: usize,
        nan_as_value: bool,
        node_id: &str,
    ) -> Result<()> {
        match (self, input) {
            (Self::Cumulative(state), input) => state.update(input, row_index, node_id),
            (Self::Numeric(state), TypedGroupInput::Single(input)) => state.update(
                event_time,
                valid_float64(input, row_index, nan_as_value),
                node_id,
            ),
            (Self::Count(state), TypedGroupInput::Values(input)) => {
                state.update(event_time, input.is_valid(row_index), node_id)
            }
            (Self::Exact(state), input) => {
                update_exact_input(state, input, event_time, row_index, node_id)
            }
            (Self::Extrema(state), input) => {
                update_extrema_input(state, input, event_time, row_index, node_id)
            }
            (Self::ValueExtrema(state), TypedGroupInput::Values(input)) => {
                state.update(event_time, input.slice(row_index, 1), node_id)
            }
            (Self::Pair(state), TypedGroupInput::Pair(left, right)) => state.update(
                event_time,
                valid_float64_pair(left, right, row_index),
                node_id,
            ),
            (Self::Ewma(state), TypedGroupInput::Single(input)) => {
                state.update(valid_float64(input, row_index, false), node_id)
            }
            (Self::FloatRowsUnique(state), TypedGroupInput::Single(input)) => {
                state.advance(valid_float64(input, row_index, false));
                Ok(())
            }
            (Self::FloatRowsExtrema(state), TypedGroupInput::Single(input)) => {
                let position = state.position.checked_add(1).ok_or_else(|| {
                    operator_error(node_id, "typed rolling scan ordinal overflowed")
                })?;
                state.advance(position, valid_float64(input, row_index, false));
                Ok(())
            }
            (Self::Scan(state), TypedGroupInput::Single(input)) => state.update(
                event_time,
                valid_float64(input, row_index, false).map(TypedScanValue::Float),
                node_id,
            ),
            (Self::Scan(state), TypedGroupInput::Signed(input)) => state.update(
                event_time,
                input
                    .is_valid(row_index)
                    .then(|| TypedScanValue::Signed(input.value(row_index))),
                node_id,
            ),
            (Self::Scan(state), TypedGroupInput::Unsigned(input)) => state.update(
                event_time,
                input
                    .is_valid(row_index)
                    .then(|| TypedScanValue::Unsigned(input.value(row_index))),
                node_id,
            ),
            (Self::ValueScan(state), TypedGroupInput::Values(input)) => {
                state.update(event_time, input.slice(row_index, 1), node_id)
            }
            (Self::Lag(state), TypedGroupInput::Single(input)) => {
                state.update(LagValue::Float(
                    input.is_valid(row_index).then_some(input.value(row_index)),
                ));
                Ok(())
            }
            (Self::Lag(state), TypedGroupInput::Signed(input)) => {
                state.update(LagValue::Signed(
                    input.is_valid(row_index).then_some(input.value(row_index)),
                ));
                Ok(())
            }
            (Self::Lag(state), TypedGroupInput::Unsigned(input)) => {
                state.update(LagValue::Unsigned(
                    input.is_valid(row_index).then_some(input.value(row_index)),
                ));
                Ok(())
            }
            (Self::Utf8Lag(state), TypedGroupInput::Utf8(input)) => {
                state.update(
                    input
                        .is_valid(row_index)
                        .then(|| input.value(row_index).to_owned()),
                );
                Ok(())
            }
            (Self::ValueLag(state), TypedGroupInput::Values(input)) => {
                state.update(input.slice(row_index, 1));
                Ok(())
            }
            (Self::Rsi(state), TypedGroupInput::Rsi(input, field, period)) => state.update(
                input.is_valid(row_index).then_some(input.value(row_index)),
                *period,
                field,
            ),
            (Self::Atr(state), TypedGroupInput::Atr(inputs, fields, period)) => {
                let [high, low, close] = inputs;
                state.update(
                    [
                        high.is_valid(row_index).then_some(high.value(row_index)),
                        low.is_valid(row_index).then_some(low.value(row_index)),
                        close.is_valid(row_index).then_some(close.value(row_index)),
                    ],
                    *period,
                    fields.each_ref().map(String::as_str),
                )
            }
            (Self::Macd(state), TypedGroupInput::Single(input)) => {
                state.update(input.is_valid(row_index).then_some(input.value(row_index)))
            }
            (Self::Decay(state), input) => {
                if let Some(state) = state {
                    let values = match input {
                        TypedGroupInput::Single(values) => values,
                        TypedGroupInput::DecayReference(reference) => &reference.source,
                        _ => return Err(internal_error("typed decay input mismatch")),
                    };
                    Arc::get_mut(state)
                        .expect("decay cache is privately admitted before fill")
                        .advance(valid_float64(values, row_index, false));
                }
                Ok(())
            }
            _ => Err(internal_error(
                "typed rolling group state does not match its input plan",
            )),
        }
    }

    fn estimated_bytes(&self) -> usize {
        match self {
            Self::Cumulative(_) => size_of::<TypedCumulativeState>(),
            Self::Numeric(state) => state.estimated_bytes(),
            Self::Count(state) => state.estimated_bytes(),
            Self::Exact(state) => state.estimated_bytes(),
            Self::Extrema(state) => state.estimated_bytes(),
            Self::ValueExtrema(state) => state.estimated_bytes(),
            Self::Pair(state) => state.estimated_bytes(),
            Self::Ewma(_) => TypedEwmaState::estimated_bytes(),
            Self::FloatRowsUnique(state) => size_of::<Self>().saturating_add(state.heap_bytes()),
            Self::FloatRowsExtrema(state) => {
                size_of::<FloatRowsExtrema>().saturating_add(state.heap_bytes())
            }
            Self::Scan(state) => state.estimated_bytes(),
            Self::ValueScan(state) => state.estimated_bytes(),
            Self::Lag(state) => size_of::<TypedLagState>().saturating_add(
                state
                    .history
                    .capacity()
                    .saturating_mul(size_of::<LagValue>()),
            ),
            Self::Utf8Lag(state) => size_of::<TypedUtf8LagState>()
                .saturating_add(
                    state
                        .history
                        .capacity()
                        .saturating_mul(size_of::<Option<String>>()),
                )
                .saturating_add(
                    state
                        .history
                        .iter()
                        .chain([&state.current, &state.reference])
                        .map(|value| value.as_ref().map_or(0, String::capacity))
                        .sum::<usize>(),
                ),
            Self::ValueLag(state) => state.estimated_bytes(),
            Self::Rsi(_) => size_of::<TypedRsiState>(),
            Self::Atr(_) => size_of::<TypedAtrState>(),
            Self::Macd(_) => size_of::<TypedMacdState>(),
            Self::Decay(state) => state.as_ref().map_or(0, |state| state.bytes()),
        }
    }

    fn retained_rows(&self) -> usize {
        match self {
            Self::Numeric(state) => state.samples.len(),
            Self::Count(state) => state.samples.len(),
            Self::Exact(state) => state.samples.len(),
            Self::Extrema(state) => state.values.len(),
            Self::ValueExtrema(state) => state.values.len(),
            Self::Pair(state) => state.samples.len(),
            _ => self.retained_scan_or_lag_rows(),
        }
    }

    fn retained_scan_or_lag_rows(&self) -> usize {
        match self {
            Self::Lag(state) => state.history.len(),
            Self::FloatRowsExtrema(state) => state.retained_rows,
            Self::FloatRowsUnique(state) => state.retained_len(),
            Self::Scan(state) => state.recent.len(),
            Self::ValueScan(state) => state.values.len(),
            Self::Utf8Lag(state) => state.history.len(),
            Self::ValueLag(state) => state.history.len(),
            _ => 0,
        }
    }
}

fn update_exact_input(
    state: &mut ExactNumericState,
    input: &TypedGroupInput,
    event_time: i64,
    row: usize,
    node: &str,
) -> Result<()> {
    let sample = match input {
        TypedGroupInput::Signed(input) => input
            .is_valid(row)
            .then(|| ExactValue::Signed(input.value(row))),
        TypedGroupInput::Unsigned(input) => input
            .is_valid(row)
            .then(|| ExactValue::Unsigned(input.value(row))),
        _ => {
            return Err(internal_error(
                "typed rolling group state does not match its input plan",
            ));
        }
    };
    state.update(event_time, sample, node)
}

fn update_extrema_input(
    state: &mut TypedExtremaState,
    input: &TypedGroupInput,
    event_time: i64,
    row: usize,
    node: &str,
) -> Result<()> {
    let sample = match input {
        TypedGroupInput::Single(input) => valid_float64(input, row, false).map(ExtremaValue::Float),
        TypedGroupInput::Signed(input) => input
            .is_valid(row)
            .then(|| ExtremaValue::Signed(input.value(row))),
        TypedGroupInput::Unsigned(input) => input
            .is_valid(row)
            .then(|| ExtremaValue::Unsigned(input.value(row))),
        TypedGroupInput::Pair(..)
        | TypedGroupInput::Values(_)
        | TypedGroupInput::Utf8(_)
        | TypedGroupInput::Rsi(..)
        | TypedGroupInput::Atr(..)
        | TypedGroupInput::DecayReference(_) => {
            return Err(internal_error(
                "typed rolling group state does not match its input plan",
            ));
        }
    };
    state.update(event_time, sample, node)
}

#[inline]
fn valid_float64(input: &Float64Array, row_index: usize, nan_as_value: bool) -> Option<f64> {
    if input.is_null(row_index) || (!nan_as_value && input.value(row_index).is_nan()) {
        None
    } else {
        Some(input.value(row_index))
    }
}

fn valid_float64_pair(
    left: &Float64Array,
    right: &Float64Array,
    row_index: usize,
) -> Option<(f64, f64)> {
    valid_float64(left, row_index, false).zip(valid_float64(right, row_index, false))
}

/// One timed sample in a sliding window queue.
#[derive(Clone, Copy, Debug)]
struct TimedSample<V> {
    event_time: i64,
    value: Option<V>,
}

/// The frame-bounded sample queue every typed numeric state shares.
///
/// Each state keeps its own accumulator; the queue owns only the push,
/// expire, and front-removal mechanics so the Rows/Duration policy is
/// written once. `expire` takes the per-state removal callback so the
/// accumulator stays outside the generic.
#[derive(Debug)]
struct SlidingSampleQueue<V> {
    frame: TypedFrame,
    values: VecDeque<TimedSample<V>>,
}

impl<V: Clone> Clone for SlidingSampleQueue<V> {
    fn clone(&self) -> Self {
        let capacity = match self.frame {
            TypedFrame::Rows(_) => self.values.capacity(),
            // A slide pushes before expiring. Keep one spare slot without
            // retaining a historical burst's unused capacity in every copy.
            TypedFrame::Duration(_) => self
                .values
                .len()
                .saturating_add(usize::from(!self.values.is_empty())),
        };
        let mut values = VecDeque::with_capacity(capacity);
        values.extend(self.values.iter().cloned());
        Self {
            frame: self.frame,
            values,
        }
    }
}

impl<V: Copy> SlidingSampleQueue<V> {
    fn new(frame: TypedFrame, entity_rows: usize) -> Self {
        let capacity = frame.estimated_samples().min(entity_rows);
        Self {
            frame,
            values: VecDeque::with_capacity(capacity),
        }
    }

    fn push(&mut self, event_time: i64, value: Option<V>) {
        self.values.push_back(TimedSample { event_time, value });
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn expire(
        &mut self,
        event_time: i64,
        mut on_remove: impl FnMut(V) -> Result<()>,
    ) -> Result<()> {
        match self.frame {
            TypedFrame::Rows(window) => {
                if self.values.len() > window {
                    self.remove_front(&mut on_remove)?;
                }
            }
            TypedFrame::Duration(micros) => {
                let bound = i128::from(event_time) - i128::from(micros);
                while self
                    .values
                    .front()
                    .is_some_and(|sample| i128::from(sample.event_time) <= bound)
                {
                    self.remove_front(&mut on_remove)?;
                }
            }
        }
        Ok(())
    }

    fn remove_front(&mut self, mut on_remove: impl FnMut(V) -> Result<()>) -> Result<()> {
        if let Some(Some(value)) = self.values.pop_front().map(|sample| sample.value) {
            on_remove(value)?;
        }
        Ok(())
    }

    /// Byte estimate with the caller's per-sample size so each state keeps
    /// its historical accounting basis (the float state sizes by the bare
    /// `Option<f64>`, not the full timed sample).
    fn estimated_bytes(&self, state_bytes: usize, sample_bytes: usize) -> usize {
        state_bytes + self.values.capacity() * sample_bytes
    }
}

#[derive(Clone, Debug)]
struct Float64NumericState {
    samples: SlidingSampleQueue<f64>,
    accumulator: WindowAccumulator,
}

#[derive(Clone, Debug)]
struct ExactNumericState {
    samples: SlidingSampleQueue<ExactValue>,
    accumulator: WindowAccumulator,
}

#[derive(Clone, Copy, Debug)]
enum ExactValue {
    Signed(i64),
    Unsigned(u64),
}

impl ExactNumericState {
    #[cfg(test)]
    fn new(frame: TypedFrame, sum_class: SumClass, entity_rows: usize) -> Self {
        Self::with_dispersion(frame, sum_class, entity_rows, true)
    }

    fn with_dispersion(
        frame: TypedFrame,
        sum_class: SumClass,
        entity_rows: usize,
        dispersion: bool,
    ) -> Self {
        Self {
            samples: SlidingSampleQueue::new(frame, entity_rows),
            accumulator: WindowAccumulator::with_dispersion(sum_class, dispersion),
        }
    }

    fn update(&mut self, event_time: i64, value: Option<ExactValue>, node_id: &str) -> Result<()> {
        #[cfg(test)]
        EXACT_ROW_UPDATES.set(EXACT_ROW_UPDATES.get() + 1);
        if let Some(value) = value {
            add_exact_sum(&mut self.accumulator, value, node_id)?;
        }
        match self.samples.frame {
            TypedFrame::Rows(window) => {
                let leaving = (self.samples.values.len() >= window)
                    .then(|| self.samples.values.front().and_then(|sample| sample.value))
                    .flatten();
                if let Some(leaving) = leaving {
                    remove_exact_sum(&mut self.accumulator, leaving)?;
                }
                self.accumulator
                    .numeric
                    .rows(leaving.map(exact_as_f64), value.map(exact_as_f64))
                    .map_err(|error| float_arithmetic_error(error, node_id))?;
                self.samples.push(event_time, value);
                if self.samples.values.len() > window {
                    self.samples.values.pop_front();
                }
                let history = self
                    .samples
                    .values
                    .iter()
                    .map(|sample| sample.value.map(exact_as_f64));
                self.accumulator
                    .numeric
                    .finish_rows(window, history)
                    .map_err(|error| float_arithmetic_error(error, node_id))?;
            }
            TypedFrame::Duration(_) => {
                self.expire(event_time)?;
                self.accumulator.numeric.reset_if_empty();
                if let Some(value) = value {
                    self.accumulator
                        .numeric
                        .insert(exact_as_f64(value))
                        .map_err(|error| float_arithmetic_error(error, node_id))?;
                }
                self.samples.push(event_time, value);
                let history = self
                    .samples
                    .values
                    .iter()
                    .map(|sample| sample.value.map(exact_as_f64));
                self.accumulator
                    .numeric
                    .finish_duration(history)
                    .map_err(|error| float_arithmetic_error(error, node_id))?;
            }
        }
        Ok(())
    }

    fn expire(&mut self, event_time: i64) -> Result<()> {
        let accumulator = &mut self.accumulator;
        self.samples
            .expire(event_time, |value| remove_exact(accumulator, value))
    }

    fn estimated_bytes(&self) -> usize {
        self.samples
            .estimated_bytes(size_of::<Self>(), size_of::<TimedSample<ExactValue>>())
    }
}

impl Float64NumericState {
    #[cfg(test)]
    fn new(frame: TypedFrame, entity_rows: usize) -> Self {
        Self::with_dispersion(frame, entity_rows, true)
    }

    fn with_dispersion(frame: TypedFrame, entity_rows: usize, dispersion: bool) -> Self {
        Self {
            samples: SlidingSampleQueue::new(frame, entity_rows),
            accumulator: WindowAccumulator::with_dispersion(SumClass::Float, dispersion),
        }
    }

    #[inline]
    fn update(&mut self, event_time: i64, sample: Option<f64>, node_id: &str) -> Result<()> {
        match self.samples.frame {
            TypedFrame::Rows(window) => {
                let leaving = (self.samples.values.len() >= window)
                    .then(|| self.samples.values.front().and_then(|sample| sample.value))
                    .flatten();
                self.accumulator
                    .numeric
                    .rows(leaving, sample)
                    .map_err(|error| float_arithmetic_error(error, node_id))?;
                self.samples.push(event_time, sample);
                if self.samples.values.len() > window {
                    self.samples.values.pop_front();
                }
                self.accumulator
                    .numeric
                    .finish_rows(
                        window,
                        self.samples.values.iter().map(|sample| sample.value),
                    )
                    .map_err(|error| float_arithmetic_error(error, node_id))?;
            }
            TypedFrame::Duration(_) => {
                self.expire(event_time)?;
                self.accumulator.numeric.reset_if_empty();
                if let Some(sample) = sample {
                    add_float64(&mut self.accumulator, sample, node_id)?;
                }
                self.samples.push(event_time, sample);
                self.accumulator
                    .numeric
                    .finish_duration(self.samples.values.iter().map(|sample| sample.value))
                    .map_err(|error| float_arithmetic_error(error, node_id))?;
            }
        }
        Ok(())
    }

    #[inline]
    fn expire(&mut self, event_time: i64) -> Result<()> {
        let accumulator = &mut self.accumulator;
        self.samples
            .expire(event_time, |value| remove_float64(accumulator, value))
    }

    fn estimated_bytes(&self) -> usize {
        // Historical basis: the float state sizes by the bare Option<f64>,
        // not the full timed sample; preserve it exactly.
        self.samples
            .estimated_bytes(size_of::<Self>(), size_of::<Option<f64>>())
    }
}

#[derive(Clone, Debug)]
struct TypedExtremaState {
    frame: TypedFrame,
    descending: bool,
    values: VecDeque<TimedExtremaSample>,
    candidates: VecDeque<(u64, ExtremaValue)>,
    valid_count: u64,
    next_ordinal: u64,
}

#[derive(Clone, Copy, Debug)]
struct TimedExtremaSample {
    ordinal: u64,
    event_time: i64,
    value: Option<ExtremaValue>,
}

#[derive(Clone, Copy, Debug)]
enum ExtremaValue {
    Signed(i64),
    Unsigned(u64),
    Float(f64),
}

impl ExtremaValue {
    fn total_cmp(self, other: Self) -> Result<Ordering> {
        match (self, other) {
            (Self::Signed(left), Self::Signed(right)) => Ok(left.cmp(&right)),
            (Self::Unsigned(left), Self::Unsigned(right)) => Ok(left.cmp(&right)),
            (Self::Float(left), Self::Float(right)) => Ok(left.total_cmp(&right)),
            _ => Err(internal_error(
                "typed rolling extrema candidates have mismatched storage",
            )),
        }
    }
}

impl TypedExtremaState {
    fn new(frame: TypedFrame, descending: bool, entity_rows: usize) -> Self {
        let capacity = frame.estimated_samples().min(entity_rows);
        Self {
            frame,
            descending,
            values: VecDeque::with_capacity(capacity),
            candidates: VecDeque::with_capacity(capacity),
            valid_count: 0,
            next_ordinal: 0,
        }
    }

    fn update(
        &mut self,
        event_time: i64,
        value: Option<ExtremaValue>,
        node_id: &str,
    ) -> Result<()> {
        let ordinal = self.next_ordinal;
        self.next_ordinal = self
            .next_ordinal
            .checked_add(1)
            .ok_or_else(|| operator_error(node_id, "rolling extrema ordinal overflowed"))?;
        if let Some(value) = value {
            self.add_candidate(ordinal, value, node_id)?;
        }
        self.values.push_back(TimedExtremaSample {
            ordinal,
            event_time,
            value,
        });
        self.expire(event_time)
    }

    fn add_candidate(&mut self, ordinal: u64, value: ExtremaValue, node_id: &str) -> Result<()> {
        self.valid_count = self
            .valid_count
            .checked_add(1)
            .ok_or_else(|| operator_error(node_id, "rolling extrema count overflowed"))?;
        while let Some((_, back)) = self.candidates.back() {
            let ordering = back.total_cmp(value)?;
            let should_remove = if self.descending {
                ordering != Ordering::Greater
            } else {
                ordering != Ordering::Less
            };
            if !should_remove {
                break;
            }
            self.candidates.pop_back();
        }
        self.candidates.push_back((ordinal, value));
        Ok(())
    }

    fn expire(&mut self, event_time: i64) -> Result<()> {
        match self.frame {
            TypedFrame::Rows(window) => {
                if self.values.len() > window {
                    self.remove_front()?;
                }
            }
            TypedFrame::Duration(micros) => {
                let bound = i128::from(event_time) - i128::from(micros);
                while self
                    .values
                    .front()
                    .is_some_and(|sample| i128::from(sample.event_time) <= bound)
                {
                    self.remove_front()?;
                }
            }
        }
        Ok(())
    }

    fn remove_front(&mut self) -> Result<()> {
        let Some(expiring) = self.values.pop_front() else {
            return Ok(());
        };
        if expiring.value.is_some() {
            self.valid_count = self
                .valid_count
                .checked_sub(1)
                .ok_or_else(|| internal_error("rolling extrema removal without an add"))?;
        }
        if self
            .candidates
            .front()
            .is_some_and(|(ordinal, _)| *ordinal == expiring.ordinal)
        {
            self.candidates.pop_front();
        }
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + self.values.capacity() * size_of::<TimedExtremaSample>()
            + self.candidates.capacity() * size_of::<(u64, ExtremaValue)>()
    }
}

#[derive(Clone, Debug)]
struct TimedValueSample {
    event_time: i64,
    value: ArrayRef,
}

#[derive(Clone, Debug)]
struct TypedValueExtremaState {
    frame: TypedFrame,
    descending: bool,
    values: VecDeque<TimedValueSample>,
    valid_count: u64,
    latest: Option<ArrayRef>,
}

impl TypedValueExtremaState {
    fn new(frame: TypedFrame, descending: bool, entity_rows: usize) -> Self {
        Self {
            frame,
            descending,
            values: VecDeque::with_capacity(frame.estimated_samples().min(entity_rows)),
            valid_count: 0,
            latest: None,
        }
    }

    fn update(&mut self, event_time: i64, sample: ArrayRef, node_id: &str) -> Result<()> {
        if sample.is_valid(0) {
            self.valid_count = self
                .valid_count
                .checked_add(1)
                .ok_or_else(|| operator_error(node_id, "typed rolling extrema count overflowed"))?;
        }
        self.values.push_back(TimedValueSample {
            event_time,
            value: sample,
        });
        self.expire(event_time, node_id)?;
        self.refresh(node_id)
    }

    fn expire(&mut self, event_time: i64, _node_id: &str) -> Result<()> {
        loop {
            let should_remove = match self.frame {
                TypedFrame::Rows(window) => self.values.len() > window,
                TypedFrame::Duration(micros) => {
                    let bound = i128::from(event_time) - i128::from(micros);
                    self.values
                        .front()
                        .is_some_and(|sample| i128::from(sample.event_time) <= bound)
                }
            };
            if !should_remove {
                return Ok(());
            }
            let removed = self.values.pop_front().expect("an expiring sample exists");
            if removed.value.is_valid(0) {
                self.valid_count = self.valid_count.checked_sub(1).ok_or_else(|| {
                    internal_error("typed rolling extrema removal without an add")
                })?;
            }
            if matches!(self.frame, TypedFrame::Rows(_)) {
                return Ok(());
            }
        }
    }

    fn refresh(&mut self, node_id: &str) -> Result<()> {
        let mut latest: Option<ArrayRef> = None;
        for candidate in self
            .values
            .iter()
            .map(|sample| &sample.value)
            .filter(|value| value.is_valid(0))
        {
            let replace = match &latest {
                None => true,
                Some(current) => {
                    arrow_value_ordering(candidate, current, self.descending, node_id)?
                }
            };
            if replace {
                latest = Some(candidate.clone());
            }
        }
        self.latest = latest;
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(
                self.values
                    .capacity()
                    .saturating_mul(size_of::<TimedValueSample>()),
            )
            .saturating_add(
                self.values
                    .iter()
                    .map(|sample| sample.value.get_array_memory_size())
                    .sum::<usize>(),
            )
    }
}

fn arrow_value_ordering(
    candidate: &ArrayRef,
    current: &ArrayRef,
    descending: bool,
    node_id: &str,
) -> Result<bool> {
    let ordering = if descending {
        datafusion::arrow::compute::kernels::cmp::gt(candidate, current)
    } else {
        datafusion::arrow::compute::kernels::cmp::lt(candidate, current)
    }
    .map_err(|error| {
        operator_error(
            node_id,
            &format!("rolling value comparison failed: {error}"),
        )
    })?;
    Ok(ordering.value(0))
}

#[derive(Clone, Debug)]
struct TypedValueScanState {
    frame: TypedFrame,
    values: VecDeque<TimedValueSample>,
    valid_count: u64,
    latest: Option<u64>,
}

impl TypedValueScanState {
    fn new(frame: TypedFrame, entity_rows: usize) -> Self {
        Self {
            frame,
            values: VecDeque::with_capacity(frame.estimated_samples().min(entity_rows)),
            valid_count: 0,
            latest: None,
        }
    }

    fn update(&mut self, event_time: i64, sample: ArrayRef, node_id: &str) -> Result<()> {
        if sample.is_valid(0) {
            self.valid_count = self
                .valid_count
                .checked_add(1)
                .ok_or_else(|| operator_error(node_id, "typed rolling scan count overflowed"))?;
        }
        self.values.push_back(TimedValueSample {
            event_time,
            value: sample,
        });
        self.expire(event_time, node_id)?;
        self.refresh(node_id)
    }

    fn expire(&mut self, event_time: i64, _node_id: &str) -> Result<()> {
        loop {
            let remove = match self.frame {
                TypedFrame::Rows(window) => self.values.len() > window,
                TypedFrame::Duration(micros) => {
                    let bound = i128::from(event_time) - i128::from(micros);
                    self.values
                        .front()
                        .is_some_and(|sample| i128::from(sample.event_time) <= bound)
                }
            };
            if !remove {
                return Ok(());
            }
            let removed = self.values.pop_front().expect("an expiring sample exists");
            if removed.value.is_valid(0) {
                self.valid_count = self
                    .valid_count
                    .checked_sub(1)
                    .ok_or_else(|| internal_error("typed rolling scan removal without an add"))?;
            }
            if matches!(self.frame, TypedFrame::Rows(_)) {
                return Ok(());
            }
        }
    }

    fn refresh(&mut self, node_id: &str) -> Result<()> {
        let mut distinct = Vec::<ArrayRef>::new();
        for candidate in self
            .values
            .iter()
            .map(|sample| &sample.value)
            .filter(|value| value.is_valid(0))
        {
            let mut duplicate = false;
            for existing in &distinct {
                let equal = datafusion::arrow::compute::kernels::cmp::eq(candidate, existing)
                    .map_err(|error| {
                        operator_error(
                            node_id,
                            &format!("rolling unique-count comparison failed: {error}"),
                        )
                    })?;
                if equal.value(0) {
                    duplicate = true;
                    break;
                }
            }
            if !duplicate {
                distinct.push(candidate.clone());
            }
        }
        self.latest = Some(
            u64::try_from(distinct.len())
                .map_err(|_| operator_error(node_id, "rolling unique-count overflowed"))?,
        );
        Ok(())
    }

    fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            .saturating_add(
                self.values
                    .capacity()
                    .saturating_mul(size_of::<TimedValueSample>()),
            )
            .saturating_add(
                self.values
                    .iter()
                    .map(|sample| sample.value.get_array_memory_size())
                    .sum::<usize>(),
            )
    }
}

#[derive(Clone, Debug)]
struct Float64PairState {
    samples: SlidingSampleQueue<(f64, f64)>,
    accumulator: PairAccumulator,
}

impl Float64PairState {
    fn new(frame: TypedFrame, entity_rows: usize) -> Self {
        Self {
            samples: SlidingSampleQueue::new(frame, entity_rows),
            accumulator: PairAccumulator::default(),
        }
    }

    fn update(&mut self, event_time: i64, value: Option<(f64, f64)>, node_id: &str) -> Result<()> {
        match self.samples.frame {
            TypedFrame::Rows(window) => {
                let leaving = (self.samples.values.len() >= window)
                    .then(|| self.samples.values.front().and_then(|sample| sample.value))
                    .flatten();
                self.accumulator.rows_values(leaving, value, node_id)?;
                self.samples.push(event_time, value);
                if self.samples.values.len() > window {
                    self.samples.values.pop_front();
                }
                self.accumulator.finish_rows(
                    window,
                    self.samples.values.iter().map(|sample| sample.value),
                )?;
            }
            TypedFrame::Duration(_) => {
                self.expire(event_time)?;
                self.accumulator.reset_if_empty();
                if let Some((left, right)) = value {
                    self.accumulator.add_values(left, right, node_id)?;
                }
                self.samples.push(event_time, value);
                self.accumulator
                    .finish_duration(self.samples.values.iter().map(|sample| sample.value))?;
            }
        }
        Ok(())
    }

    fn expire(&mut self, event_time: i64) -> Result<()> {
        let accumulator = &mut self.accumulator;
        self.samples.expire(event_time, |(left, right)| {
            accumulator.remove_values(left, right)
        })
    }

    fn estimated_bytes(&self) -> usize {
        self.samples
            .estimated_bytes(size_of::<Self>(), size_of::<TimedSample<(f64, f64)>>())
    }
}

#[derive(Clone, Copy, Debug)]
struct TypedEwmaState {
    alpha: f64,
    cumulative: bool,
    valid_count: u64,
    value: f64,
}

impl TypedEwmaState {
    const fn new(alpha: f64, cumulative: bool) -> Self {
        Self {
            alpha,
            cumulative,
            valid_count: 0,
            value: 0.0,
        }
    }

    #[inline]
    fn update(&mut self, sample: Option<f64>, node_id: &str) -> Result<()> {
        let (valid_count, value) = crate::array::rolling::next_ewma(
            self.valid_count,
            self.value,
            sample,
            self.alpha,
            self.cumulative,
        )
        .ok_or_else(|| operator_error(node_id, "rolling EWMA sample count overflowed"))?;
        self.value = value;
        self.valid_count = valid_count;
        Ok(())
    }

    const fn estimated_bytes() -> usize {
        size_of::<Self>()
    }
}

pub(super) fn float_arithmetic_error(
    error: ArithmeticError,
    node_id: &str,
) -> crate::CalcFlowError {
    match error {
        ArithmeticError::CountOverflow => {
            operator_error(node_id, "rolling valid sample count overflowed")
        }
        ArithmeticError::FiniteCountOverflow => {
            operator_error(node_id, "rolling finite sample count overflowed")
        }
        ArithmeticError::RemovalWithoutAdd => {
            internal_error("rolling removal without a matching add")
        }
        ArithmeticError::NonFloatingSum => {
            internal_error("typed Float64 rolling group has a non-floating sum state")
        }
    }
}

#[inline]
fn add_float64(accumulator: &mut WindowAccumulator, sample: f64, node_id: &str) -> Result<()> {
    if !matches!(accumulator.sum, Some(SumState::Float)) {
        return Err(float_arithmetic_error(
            ArithmeticError::NonFloatingSum,
            node_id,
        ));
    }
    accumulator
        .numeric
        .insert(sample)
        .map_err(|error| float_arithmetic_error(error, node_id))
}

#[inline]
fn remove_float64(accumulator: &mut WindowAccumulator, sample: f64) -> Result<()> {
    if !matches!(accumulator.sum, Some(SumState::Float)) {
        return Err(float_arithmetic_error(ArithmeticError::NonFloatingSum, ""));
    }
    accumulator
        .numeric
        .evict(sample)
        .map_err(|error| float_arithmetic_error(error, ""))
}

fn add_exact_sum(
    accumulator: &mut WindowAccumulator,
    value: ExactValue,
    node_id: &str,
) -> Result<()> {
    match (&mut accumulator.sum, value) {
        (Some(SumState::Signed(total)), ExactValue::Signed(value)) => {
            *total = total
                .checked_add(i128::from(value))
                .ok_or_else(|| operator_error(node_id, "rolling integer sum overflowed"))?;
        }
        (Some(SumState::Unsigned(total)), ExactValue::Unsigned(value)) => {
            *total = total
                .checked_add(u128::from(value))
                .ok_or_else(|| operator_error(node_id, "rolling integer sum overflowed"))?;
        }
        _ => {
            return Err(internal_error(
                "typed exact rolling value does not match its sum class",
            ));
        }
    }
    Ok(())
}

fn remove_exact(accumulator: &mut WindowAccumulator, value: ExactValue) -> Result<()> {
    remove_exact_sum(accumulator, value)?;
    accumulator
        .numeric
        .evict(exact_as_f64(value))
        .map_err(|error| float_arithmetic_error(error, ""))
}

fn remove_exact_sum(accumulator: &mut WindowAccumulator, value: ExactValue) -> Result<()> {
    match (&mut accumulator.sum, value) {
        (Some(SumState::Signed(total)), ExactValue::Signed(value)) => {
            *total = total
                .checked_sub(i128::from(value))
                .ok_or_else(|| internal_error("rolling signed sum removal overflowed"))?;
        }
        (Some(SumState::Unsigned(total)), ExactValue::Unsigned(value)) => {
            *total = total
                .checked_sub(u128::from(value))
                .ok_or_else(|| internal_error("rolling unsigned sum removal overflowed"))?;
        }
        _ => {
            return Err(internal_error(
                "typed exact rolling value does not match its sum class",
            ));
        }
    }
    Ok(())
}

#[allow(
    clippy::cast_precision_loss,
    reason = "the frozen integer mean and variance output type is Float64"
)]
fn exact_as_f64(value: ExactValue) -> f64 {
    match value {
        ExactValue::Signed(value) => value as f64,
        ExactValue::Unsigned(value) => value as f64,
    }
}

#[cfg(test)]
fn add_pair_float64(
    accumulator: &mut PairAccumulator,
    left: f64,
    right: f64,
    node_id: &str,
) -> Result<()> {
    accumulator.add_values(left, right, node_id)
}

enum DerivedBuilder {
    Count(UInt64Builder),
    Signed(Int64Builder, OutputStorage),
    Unsigned(UInt64Builder, OutputStorage),
    Float(Float64Builder, OutputStorage),
    Utf8(StringBuilder),
    Values {
        null: ArrayRef,
        values: Vec<ArrayRef>,
        indices: Vec<(usize, usize)>,
    },
}

impl DerivedBuilder {
    #[cfg(test)]
    fn new(output: TypedOutputPlan, capacity: usize) -> Self {
        Self::new_with_inputs(output, capacity, &[])
            .expect("non-value test output does not need an input array")
    }

    fn new_with_inputs(
        output: TypedOutputPlan,
        capacity: usize,
        inputs: &[TypedGroupInput],
    ) -> Result<Self> {
        let storage = output.storage;
        if storage == OutputStorage::Value {
            let Some(TypedGroupInput::Values(input)) = inputs.get(output.group) else {
                return Err(internal_error(
                    "typed Arrow value output does not reference its value input",
                ));
            };
            return Ok(Self::Values {
                null: new_null_array(input.data_type(), 1),
                values: Vec::with_capacity(capacity),
                indices: Vec::with_capacity(capacity),
            });
        }
        Ok(if storage == OutputStorage::Utf8 {
            Self::Utf8(StringBuilder::with_capacity(capacity, capacity * 8))
        } else if storage == OutputStorage::Count {
            Self::Count(UInt64Builder::with_capacity(capacity))
        } else if storage.is_signed() {
            Self::Signed(Int64Builder::with_capacity(capacity), storage)
        } else if storage.is_unsigned() {
            Self::Unsigned(UInt64Builder::with_capacity(capacity), storage)
        } else {
            Self::Float(Float64Builder::with_capacity(capacity), storage)
        })
    }

    fn append(
        &mut self,
        states: &[TypedWindowState],
        output: &TypedOutputPlan,
        node_id: &str,
    ) -> Result<()> {
        #[cfg(test)]
        if matches!(self, Self::Float(_, OutputStorage::Float64)) {
            GENERIC_F64_BUILDER_VISITS.set(GENERIC_F64_BUILDER_VISITS.get() + 1);
        }
        if let TypedOutputKind::Difference { left, right } = output.kind {
            return self.append_difference(states, left, right);
        }
        let state = states
            .get(output.group)
            .ok_or_else(|| internal_error("typed rolling output group is out of bounds"))?;
        if matches!(state, TypedWindowState::Decay(None)) {
            return Err(internal_error(
                "reference decay requires its prepared input",
            ));
        }
        if typed_valid_count(state) < output.min_periods {
            self.append_null();
            return Ok(());
        }
        self.append_state(state, output, node_id)
    }

    fn append_state(
        &mut self,
        state: &TypedWindowState,
        output: &TypedOutputPlan,
        node_id: &str,
    ) -> Result<()> {
        match state {
            TypedWindowState::Cumulative(state) => state.append(self, output, node_id),
            TypedWindowState::Numeric(state) => self.append_numeric(state, output),
            TypedWindowState::Count(state) => match (self, output.kind) {
                (Self::Count(builder), TypedOutputKind::Statistic(Statistic::Count)) => {
                    builder.append_value(state.valid_count);
                    Ok(())
                }
                _ => Err(typed_output_mismatch()),
            },
            TypedWindowState::Exact(state) => self.append_exact(state, output, node_id),
            TypedWindowState::Extrema(state) => self.append_extrema(state, output),
            TypedWindowState::ValueExtrema(state) => match (self, output.kind) {
                (
                    builder @ Self::Values { .. },
                    TypedOutputKind::Statistic(Statistic::Min | Statistic::Max),
                ) => {
                    builder.append_value_array(state.latest.as_ref());
                    Ok(())
                }
                _ => Err(typed_output_mismatch()),
            },
            TypedWindowState::Pair(state) => self.append_pair(state, output),
            TypedWindowState::Ewma(state) => self.append_ewma(state, output),
            TypedWindowState::FloatRowsUnique(state) => {
                self.append_unique(output.kind, Some(state.distinct_count()))
            }
            TypedWindowState::FloatRowsExtrema(state) => match (self, output.kind) {
                (
                    Self::Count(builder),
                    TypedOutputKind::Scan(ScanKind::Argmax | ScanKind::Argmin),
                ) => {
                    builder.append_option(state.age());
                    Ok(())
                }
                _ => Err(typed_output_mismatch()),
            },
            TypedWindowState::Scan(state) => self.append_scan(state, output),
            TypedWindowState::ValueScan(state) => self.append_unique(output.kind, state.latest),
            TypedWindowState::Lag(state) => self.append_lag(state, output, node_id),
            TypedWindowState::Utf8Lag(state) => match (self, output.kind) {
                (Self::Utf8(builder), TypedOutputKind::Lag) => {
                    if let Some(value) = state.reference.as_deref() {
                        builder.append_value(value);
                    } else {
                        builder.append_null();
                    }
                    Ok(())
                }
                _ => Err(typed_output_mismatch()),
            },
            TypedWindowState::ValueLag(state) => match (self, output.kind) {
                (builder @ Self::Values { .. }, TypedOutputKind::Lag) => {
                    builder.append_value_array(state.reference.as_ref());
                    Ok(())
                }
                _ => Err(typed_output_mismatch()),
            },
            TypedWindowState::Rsi(state) => match (self, output.kind) {
                (Self::Float(builder, _), TypedOutputKind::Rsi) => {
                    builder.append_option(state.latest);
                    Ok(())
                }
                _ => Err(typed_output_mismatch()),
            },
            TypedWindowState::Atr(state) => match (self, output.kind) {
                (Self::Float(builder, _), TypedOutputKind::Atr) => {
                    builder.append_option(state.latest);
                    Ok(())
                }
                _ => Err(typed_output_mismatch()),
            },
            TypedWindowState::Macd(state) => match (self, output.kind) {
                (Self::Float(builder, _), TypedOutputKind::Macd(component)) => {
                    let value = state
                        .latest
                        .get(component)
                        .ok_or_else(|| internal_error("typed MACD component is out of bounds"))?;
                    builder.append_option(*value);
                    Ok(())
                }
                _ => Err(typed_output_mismatch()),
            },
            TypedWindowState::Decay(Some(state)) => match (self, output.kind) {
                (Self::Float(builder, _), TypedOutputKind::Scan(ScanKind::Decay)) => {
                    builder.append_option(state.latest);
                    Ok(())
                }
                _ => Err(typed_output_mismatch()),
            },
            TypedWindowState::Decay(None) => Err(internal_error(
                "reference decay requires its prepared input",
            )),
        }
    }

    fn append_numeric(
        &mut self,
        state: &Float64NumericState,
        output: &TypedOutputPlan,
    ) -> Result<()> {
        match (self, output.kind) {
            (Self::Count(builder), TypedOutputKind::Statistic(Statistic::Count)) => {
                builder.append_value(state.accumulator.valid_count);
                Ok(())
            }
            (Self::Float(builder, _), TypedOutputKind::Statistic(statistic)) => {
                append_float(builder, &state.accumulator, statistic, output.ddof)
            }
            _ => Err(typed_output_mismatch()),
        }
    }

    fn append_exact(
        &mut self,
        state: &ExactNumericState,
        output: &TypedOutputPlan,
        node_id: &str,
    ) -> Result<()> {
        match (self, output.kind) {
            (Self::Signed(builder, _), TypedOutputKind::Statistic(Statistic::Sum)) => {
                append_signed_sum(builder, &state.accumulator, node_id)
            }
            (Self::Unsigned(builder, _), TypedOutputKind::Statistic(Statistic::Sum)) => {
                append_unsigned_sum(builder, &state.accumulator, node_id)
            }
            (Self::Count(builder), TypedOutputKind::Statistic(Statistic::Count)) => {
                builder.append_value(state.accumulator.valid_count);
                Ok(())
            }
            (Self::Float(builder, _), TypedOutputKind::Statistic(statistic)) => {
                append_exact_float(builder, &state.accumulator, statistic, output.ddof)
            }
            _ => Err(typed_output_mismatch()),
        }
    }

    fn append_extrema(
        &mut self,
        state: &TypedExtremaState,
        output: &TypedOutputPlan,
    ) -> Result<()> {
        if !matches!(
            output.kind,
            TypedOutputKind::Statistic(Statistic::Min | Statistic::Max)
        ) {
            return Err(typed_output_mismatch());
        }
        match self {
            Self::Float(builder, _) => append_float_extrema(builder, state),
            Self::Signed(builder, _) => append_signed_extrema(builder, state),
            Self::Unsigned(builder, _) => append_unsigned_extrema(builder, state),
            Self::Count(_) | Self::Utf8(_) | Self::Values { .. } => Err(typed_output_mismatch()),
        }
    }

    fn append_pair(&mut self, state: &Float64PairState, output: &TypedOutputPlan) -> Result<()> {
        match (self, output.kind) {
            (
                Self::Float(builder, _),
                TypedOutputKind::Covariance | TypedOutputKind::Correlation,
            ) => append_pair(builder, &state.accumulator, output),
            _ => Err(typed_output_mismatch()),
        }
    }

    fn append_ewma(&mut self, state: &TypedEwmaState, output: &TypedOutputPlan) -> Result<()> {
        match (self, output.kind) {
            (Self::Float(builder, _), TypedOutputKind::Ewma) => {
                builder.append_value(state.value);
                Ok(())
            }
            _ => Err(typed_output_mismatch()),
        }
    }

    fn append_lag(
        &mut self,
        state: &TypedLagState,
        output: &TypedOutputPlan,
        node_id: &str,
    ) -> Result<()> {
        match (self, output.kind, state.current, state.reference) {
            (Self::Float(builder, _), TypedOutputKind::Lag, _, LagValue::Float(reference)) => {
                builder.append_option(reference);
            }
            (Self::Signed(builder, _), TypedOutputKind::Lag, _, LagValue::Signed(reference)) => {
                builder.append_option(reference);
            }
            (
                Self::Unsigned(builder, _),
                TypedOutputKind::Lag,
                _,
                LagValue::Unsigned(reference),
            ) => {
                builder.append_option(reference);
            }
            (
                Self::Float(builder, _),
                TypedOutputKind::Delta,
                LagValue::Float(current),
                LagValue::Float(reference),
            ) => match current.zip(reference) {
                Some((current, reference)) => builder.append_value(current - reference),
                None => builder.append_null(),
            },
            (
                Self::Signed(builder, _),
                TypedOutputKind::Delta,
                LagValue::Signed(current),
                LagValue::Signed(reference),
            ) => match current.zip(reference) {
                Some((current, reference)) => {
                    builder.append_value(current.checked_sub(reference).ok_or_else(|| {
                        operator_error(node_id, "rolling signed delta overflowed")
                    })?);
                }
                None => builder.append_null(),
            },
            (
                Self::Unsigned(builder, _),
                TypedOutputKind::Delta,
                LagValue::Unsigned(current),
                LagValue::Unsigned(reference),
            ) => match current.zip(reference) {
                Some((current, reference)) => {
                    builder.append_value(current.checked_sub(reference).ok_or_else(|| {
                        operator_error(node_id, "rolling unsigned delta underflowed")
                    })?);
                }
                None => builder.append_null(),
            },
            _ => return Err(typed_output_mismatch()),
        }
        Ok(())
    }

    fn append_unique(&mut self, kind: TypedOutputKind, count: Option<u64>) -> Result<()> {
        match (self, kind) {
            (Self::Count(builder), TypedOutputKind::Scan(ScanKind::UniqueCount)) => {
                builder.append_option(count);
                Ok(())
            }
            _ => Err(typed_output_mismatch()),
        }
    }

    fn append_scan(&mut self, state: &TypedScanState, output: &TypedOutputPlan) -> Result<()> {
        match (self, output.kind) {
            (
                Self::Count(builder),
                TypedOutputKind::Scan(
                    ScanKind::Argmax | ScanKind::Argmin | ScanKind::Rank | ScanKind::UniqueCount,
                ),
            ) => {
                builder.append_option(state.latest_count);
                Ok(())
            }
            (
                Self::Float(builder, _),
                TypedOutputKind::Scan(ScanKind::Quantile | ScanKind::Decay),
            ) => {
                builder.append_option(state.latest_float);
                Ok(())
            }
            _ => Err(typed_output_mismatch()),
        }
    }

    fn append_difference(
        &mut self,
        states: &[TypedWindowState],
        left: TypedFloatReadout,
        right: TypedFloatReadout,
    ) -> Result<()> {
        let Self::Float(builder, _) = self else {
            return Err(typed_output_mismatch());
        };
        match (
            read_typed_float(states, left)?,
            read_typed_float(states, right)?,
        ) {
            (Some(left), Some(right)) => builder.append_value(left - right),
            _ => builder.append_null(),
        }
        Ok(())
    }

    fn append_value_array(&mut self, value: Option<&ArrayRef>) {
        let Self::Values {
            null,
            values,
            indices,
        } = self
        else {
            unreachable!("Arrow value append requires the value builder");
        };
        let value = value.cloned().unwrap_or_else(|| null.clone());
        let array_index = values.len();
        values.push(value);
        indices.push((array_index, 0));
    }

    fn append_null(&mut self) {
        match self {
            Self::Count(builder) | Self::Unsigned(builder, _) => builder.append_null(),
            Self::Signed(builder, _) => builder.append_null(),
            Self::Float(builder, _) => builder.append_null(),
            Self::Utf8(builder) => builder.append_null(),
            Self::Values { .. } => self.append_value_array(None),
        }
    }

    fn finish(self) -> Result<ArrayRef> {
        match self {
            Self::Count(mut builder) => Ok(Arc::new(builder.finish())),
            Self::Signed(mut builder, storage) => {
                finish_with_storage(Arc::new(builder.finish()), storage)
            }
            Self::Unsigned(mut builder, storage) => {
                finish_with_storage(Arc::new(builder.finish()), storage)
            }
            Self::Float(mut builder, storage) => {
                finish_with_storage(Arc::new(builder.finish()), storage)
            }
            Self::Utf8(mut builder) => Ok(Arc::new(builder.finish())),
            Self::Values {
                null,
                values,
                indices,
            } => {
                if indices.is_empty() {
                    return Ok(new_null_array(null.data_type(), 0));
                }
                let values = values.iter().map(AsRef::as_ref).collect::<Vec<_>>();
                interleave(&values, &indices).map_err(|error| {
                    internal_error(format!("typed rolling value interleave failed: {error}"))
                })
            }
        }
    }
}

fn append_numeric_float64(
    builder: &mut Float64Builder,
    states: &[TypedWindowState],
    output: &TypedOutputPlan,
    node_id: &str,
) -> Result<()> {
    if let TypedOutputKind::Difference { left, right } = output.kind {
        let left = read_typed_float(states, left)?;
        let right = read_typed_float(states, right)?;
        builder.append_option(left.zip(right).map(|(left, right)| left - right));
        return Ok(());
    }
    if let (Some(TypedWindowState::Numeric(state)), TypedOutputKind::Statistic(statistic)) =
        (states.get(output.group), output.kind)
    {
        if state.accumulator.valid_count < output.min_periods {
            builder.append_null();
            return Ok(());
        }
        return append_float(builder, &state.accumulator, statistic, output.ddof);
    }
    with_float64_builder(builder, |builder| builder.append(states, output, node_id))
}

fn with_float64_builder(
    builder: &mut Float64Builder,
    append: impl FnOnce(&mut DerivedBuilder) -> Result<()>,
) -> Result<()> {
    let mut derived = DerivedBuilder::Float(
        std::mem::replace(builder, Float64Builder::with_capacity(0)),
        OutputStorage::Float64,
    );
    let result = append(&mut derived);
    let DerivedBuilder::Float(values, _) = derived else {
        unreachable!("the fallback cannot replace its owned builder");
    };
    *builder = values;
    result
}

fn typed_output_mismatch() -> crate::CalcFlowError {
    internal_error("typed rolling output builder does not match its statistic")
}

fn finish_with_storage(array: ArrayRef, storage: OutputStorage) -> Result<ArrayRef> {
    let data_type = storage.data_type();
    if array.data_type() == &data_type {
        return Ok(array);
    }
    cast(&array, &data_type).map_err(|error| {
        internal_error(format!(
            "typed rolling output cast to {data_type} failed: {error}"
        ))
    })
}

fn append_float_extrema(builder: &mut Float64Builder, state: &TypedExtremaState) -> Result<()> {
    match state.candidates.front().map(|(_, value)| value) {
        Some(ExtremaValue::Float(value)) => builder.append_value(*value),
        None => builder.append_null(),
        _ => {
            return Err(internal_error(
                "typed Float64 extrema has the wrong candidate storage",
            ));
        }
    }
    Ok(())
}

fn append_signed_extrema(builder: &mut Int64Builder, state: &TypedExtremaState) -> Result<()> {
    match state.candidates.front().map(|(_, value)| value) {
        Some(ExtremaValue::Signed(value)) => builder.append_value(*value),
        None => builder.append_null(),
        _ => {
            return Err(internal_error(
                "typed signed extrema has the wrong candidate storage",
            ));
        }
    }
    Ok(())
}

fn append_unsigned_extrema(builder: &mut UInt64Builder, state: &TypedExtremaState) -> Result<()> {
    match state.candidates.front().map(|(_, value)| value) {
        Some(ExtremaValue::Unsigned(value)) => builder.append_value(*value),
        None => builder.append_null(),
        _ => {
            return Err(internal_error(
                "typed unsigned extrema has the wrong candidate storage",
            ));
        }
    }
    Ok(())
}

fn typed_valid_count(state: &TypedWindowState) -> u64 {
    match state {
        TypedWindowState::Cumulative(state) => state.accumulator.valid_count(),
        TypedWindowState::Numeric(state) => state.accumulator.valid_count,
        TypedWindowState::Count(state) => state.valid_count,
        TypedWindowState::Exact(state) => state.accumulator.valid_count,
        TypedWindowState::Extrema(state) => state.valid_count,
        TypedWindowState::ValueExtrema(state) => state.valid_count,
        TypedWindowState::Pair(state) => state.accumulator.valid_count,
        TypedWindowState::Ewma(state) => state.valid_count,
        TypedWindowState::FloatRowsExtrema(state) => state.valid_count(),
        TypedWindowState::FloatRowsUnique(state) => state.valid_count,
        TypedWindowState::Scan(state) => state.valid_count,
        TypedWindowState::Lag(state) => u64::try_from(state.history.len()).unwrap_or(u64::MAX),
        TypedWindowState::ValueScan(state) => state.valid_count,
        TypedWindowState::Utf8Lag(state) => u64::try_from(state.history.len()).unwrap_or(u64::MAX),
        TypedWindowState::ValueLag(state) => u64::try_from(state.history.len()).unwrap_or(u64::MAX),
        TypedWindowState::Rsi(state) => state.kernel.positions,
        TypedWindowState::Atr(state) => state.kernel.positions,
        TypedWindowState::Macd(state) => state.kernel.positions,
        TypedWindowState::Decay(state) => state.as_ref().map_or(0, |state| state.valid_count()),
    }
}

fn read_typed_float(
    states: &[TypedWindowState],
    readout: TypedFloatReadout,
) -> Result<Option<f64>> {
    let state = states
        .get(readout.group)
        .ok_or_else(|| internal_error("typed fused readout group is out of bounds"))?;
    if typed_valid_count(state) < readout.min_periods {
        return Ok(None);
    }
    if readout.kind == TypedFloatReadoutKind::Ewma {
        let TypedWindowState::Ewma(state) = state else {
            return Err(internal_error("typed fused EWMA readout state mismatch"));
        };
        return Ok(Some(state.value));
    }
    let accumulator = match state {
        TypedWindowState::Numeric(state) => &state.accumulator,
        TypedWindowState::Exact(state) => &state.accumulator,
        _ => {
            return Err(internal_error(
                "typed fused aggregate readout state mismatch",
            ));
        }
    };
    match readout.kind {
        TypedFloatReadoutKind::Mean => Ok(Some(float_mean(accumulator))),
        TypedFloatReadoutKind::Variance | TypedFloatReadoutKind::Stddev => Ok(dispersion_value(
            accumulator,
            readout.kind == TypedFloatReadoutKind::Stddev,
            readout.ddof,
        )),
        TypedFloatReadoutKind::Ewma => unreachable!("EWMA readouts return before aggregation"),
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "the frozen variance output type is Float64"
)]
fn dispersion_value(
    accumulator: &WindowAccumulator,
    standard_deviation: bool,
    ddof: u8,
) -> Option<f64> {
    let divisor = accumulator.valid_count - u64::from(ddof);
    if divisor == 0 {
        return None;
    }
    let variance = accumulator.numeric.variance(ddof);
    Some(if standard_deviation {
        variance.sqrt()
    } else {
        variance
    })
}

fn append_signed_sum(
    builder: &mut Int64Builder,
    accumulator: &WindowAccumulator,
    node_id: &str,
) -> Result<()> {
    let Some(SumState::Signed(total)) = accumulator.sum else {
        return Err(internal_error("typed signed sum has the wrong accumulator"));
    };
    builder.append_value(
        i64::try_from(total)
            .map_err(|_| operator_error(node_id, "rolling integer sum overflowed"))?,
    );
    Ok(())
}

fn append_unsigned_sum(
    builder: &mut UInt64Builder,
    accumulator: &WindowAccumulator,
    node_id: &str,
) -> Result<()> {
    let Some(SumState::Unsigned(total)) = accumulator.sum else {
        return Err(internal_error(
            "typed unsigned sum has the wrong accumulator",
        ));
    };
    builder.append_value(
        u64::try_from(total)
            .map_err(|_| operator_error(node_id, "rolling integer sum overflowed"))?,
    );
    Ok(())
}

fn append_exact_float(
    builder: &mut Float64Builder,
    accumulator: &WindowAccumulator,
    statistic: Statistic,
    ddof: u8,
) -> Result<()> {
    match statistic {
        Statistic::Mean => {
            builder.append_value(accumulator.mean_value());
            Ok(())
        }
        Statistic::Variance | Statistic::Stddev => {
            append_dispersion(builder, accumulator, statistic, ddof);
            Ok(())
        }
        _ => Err(internal_error(
            "typed exact rolling output requires mean, variance, or stddev",
        )),
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "the frozen pair output type is Float64"
)]
fn append_pair(
    builder: &mut Float64Builder,
    accumulator: &PairAccumulator,
    output: &TypedOutputPlan,
) -> Result<()> {
    let divisor = accumulator.valid_count - u64::from(output.ddof);
    if divisor == 0 {
        builder.append_null();
        return Ok(());
    }
    if accumulator.holds_infinity() {
        builder.append_value(f64::NAN);
        return Ok(());
    }
    match output.kind {
        TypedOutputKind::Covariance => {
            builder.append_value(
                accumulator
                    .family
                    .covariance(accumulator.valid_count, output.ddof),
            );
        }
        TypedOutputKind::Correlation => {
            append_correlation(builder, accumulator);
        }
        TypedOutputKind::Statistic(_) => {
            return Err(internal_error(
                "typed pair state received a scalar statistic",
            ));
        }
        TypedOutputKind::Ewma => {
            return Err(internal_error("typed pair state received an EWMA output"));
        }
        TypedOutputKind::Scan(_)
        | TypedOutputKind::Lag
        | TypedOutputKind::Delta
        | TypedOutputKind::Macd(_)
        | TypedOutputKind::Rsi
        | TypedOutputKind::Atr => {
            return Err(internal_error(
                "typed pair state received a non-pair output",
            ));
        }
        TypedOutputKind::Difference { .. } => {
            return Err(internal_error(
                "typed pair state received a fused difference output",
            ));
        }
    }
    Ok(())
}

fn append_correlation(builder: &mut Float64Builder, accumulator: &PairAccumulator) {
    if let Some(value) = accumulator.family.correlation(accumulator.valid_count) {
        builder.append_value(value);
    } else {
        builder.append_null();
    }
}

fn append_float(
    builder: &mut Float64Builder,
    accumulator: &WindowAccumulator,
    statistic: Statistic,
    ddof: u8,
) -> Result<()> {
    match statistic {
        Statistic::Sum => append_sum(builder, accumulator),
        Statistic::Mean => {
            builder.append_value(float_mean(accumulator));
            Ok(())
        }
        Statistic::Variance | Statistic::Stddev => {
            append_dispersion(builder, accumulator, statistic, ddof);
            Ok(())
        }
        _ => Err(internal_error(
            "typed rolling float builder received a non-floating statistic",
        )),
    }
}

fn append_sum(builder: &mut Float64Builder, accumulator: &WindowAccumulator) -> Result<()> {
    let Some(SumState::Float) = accumulator.sum else {
        return Err(internal_error(
            "typed Float64 sum has a non-floating accumulator",
        ));
    };
    builder.append_value(accumulator.numeric.sum());
    Ok(())
}

#[inline]
fn float_mean(accumulator: &WindowAccumulator) -> f64 {
    accumulator.mean_value()
}

#[allow(
    clippy::cast_precision_loss,
    reason = "the frozen variance output type is Float64"
)]
fn append_dispersion(
    builder: &mut Float64Builder,
    accumulator: &WindowAccumulator,
    statistic: Statistic,
    ddof: u8,
) {
    if let Some(value) = dispersion_value(accumulator, statistic == Statistic::Stddev, ddof) {
        builder.append_value(value);
    } else {
        builder.append_null();
    }
}

fn nanos(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    #[test]
    fn cloned_batch_state_copies_only_touched_entities() {
        let keys = [vec![1], vec![2]];
        let mut state = RollingKernelState::default();
        state.resolve_entities(keys.iter().map(Vec::as_slice), &[]);
        let mut next = state.clone();
        assert!(Arc::ptr_eq(&state.states[0], &next.states[0]));
        assert!(Arc::ptr_eq(&state.states[1], &next.states[1]));
        Arc::make_mut(&mut next.states[0]).transition_count = 1;
        assert_eq!(state.states[0].transition_count, 0);
        assert_eq!(next.states[0].transition_count, 1);
        assert!(!Arc::ptr_eq(&state.states[0], &next.states[0]));
        assert!(Arc::ptr_eq(&state.states[1], &next.states[1]));
    }

    #[test]
    fn batch_update_preserves_untouched_resident_entities() {
        let kernel = numeric_plan();
        let first = batch(
            vec![Some(1), Some(2)],
            vec![Some(1), Some(2)],
            vec!["a", "b"],
            vec![Some(1.0), Some(2.0)],
        );
        let initial = kernel.open_and_fill(&first, "r").unwrap().unwrap();
        let second = batch(vec![Some(3)], vec![Some(3)], vec!["a"], vec![Some(3.0)]);
        let next = kernel
            .update_and_fill(&initial.state, &second, "r")
            .unwrap()
            .unwrap();
        assert!(!Arc::ptr_eq(
            &initial.state.states[0],
            &next.state.states[0]
        ));
        assert!(Arc::ptr_eq(&initial.state.states[1], &next.state.states[1]));
        assert_eq!(initial.state.states[0].transition_count, 1);
        assert_eq!(next.state.states[0].transition_count, 2);
    }

    #[test]
    fn stream_update_copies_only_touched_entities_until_commit() {
        let kernel = numeric_plan();
        let first = batch(
            vec![Some(1), Some(2)],
            vec![Some(1), Some(2)],
            vec!["a", "b"],
            vec![Some(1.0), Some(2.0)],
        );
        let mut resident = kernel.open_and_fill(&first, "r").unwrap().unwrap().state;
        let second = batch(
            vec![Some(3), Some(4), Some(5)],
            vec![Some(3), Some(4), Some(5)],
            vec!["a", "c", "a"],
            vec![Some(3.0), Some(4.0), Some(5.0)],
        );
        let expected = kernel
            .update_and_fill(&resident, &second, "r")
            .unwrap()
            .unwrap();
        let untouched = Arc::clone(&resident.states[1]);

        let mut update = kernel
            .prepare_stream(&resident, &second, "r", None)
            .unwrap()
            .unwrap();
        assert_eq!(update.entity_ids().as_ref(), [0, 1, 0]);
        assert_eq!(update.execution.state.states.len(), 2);
        assert_eq!(update.take_columns(), expected.columns);
        assert_eq!(resident.states[0].transition_count, 1);
        assert_eq!(resident.states.len(), 2);

        update.commit(&mut resident);
        assert_eq!(resident.entities, expected.state.entities);
        assert_eq!(
            format!("{:?}", resident.states),
            format!("{:?}", expected.state.states)
        );
        assert_eq!(resident.last_identity, expected.state.last_identity);
        assert_eq!(
            resident.kernel_fingerprint,
            expected.state.kernel_fingerprint
        );
        assert!(Arc::ptr_eq(&resident.states[1], &untouched));
    }

    #[test]
    fn prepared_stream_entities_are_owned_before_parallel_admission() {
        let kernel = numeric_plan();
        let first = batch(
            vec![Some(1), Some(2)],
            vec![Some(1), Some(2)],
            vec!["a", "b"],
            vec![Some(1.0), Some(2.0)],
        );
        let resident = kernel.open_and_fill(&first, "r").unwrap().unwrap().state;
        let next = batch(
            vec![Some(3), Some(4)],
            vec![Some(3), Some(4)],
            vec!["a", "b"],
            vec![Some(3.0), Some(4.0)],
        );
        let prepared = kernel
            .prepare_ordered_stream_state(&resident, &next, "r", None)
            .unwrap();
        for (old, new) in resident.states.iter().zip(&prepared.state.states) {
            assert!(!Arc::ptr_eq(old, new));
            assert_eq!(Arc::strong_count(new), 1);
        }
    }

    #[test]
    fn resident_entity_resolution_allocates_only_the_result() {
        let keys = (0_u8..64).map(|key| vec![key]).collect::<Vec<_>>();
        let mut state = RollingKernelState::default();
        let expected = state.resolve_entities(keys.iter().map(Vec::as_slice), &[]);
        let measured = allocation_counter::measure(|| {
            assert_eq!(
                state.resolve_entities(keys.iter().map(Vec::as_slice), &[]),
                expected
            );
        });
        assert_eq!(measured.count_total, 1);
        let mixed = [vec![63], vec![64], vec![64], vec![0]];
        assert_eq!(
            state.resolve_entities(mixed.iter().map(Vec::as_slice), &[]),
            vec![63, 64, 64, 0]
        );
        assert_eq!(state.states.len(), 65);
        assert!(state.resolve_entities(std::iter::empty(), &[]).is_empty());
    }

    use std::sync::Arc;

    use datafusion::arrow::{
        array::{Array, Float64Array, StringArray},
        datatypes::{Field, TimeUnit},
    };

    use super::*;

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                true,
            ),
            Field::new("sequence", DataType::UInt64, true),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("price", DataType::Float64, true),
        ]))
    }

    fn batch(
        event_times: Vec<Option<i64>>,
        sequences: Vec<Option<u64>>,
        symbols: Vec<&str>,
        prices: Vec<Option<f64>>,
    ) -> RecordBatch {
        RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(TimestampMicrosecondArray::from(event_times)),
                Arc::new(UInt64Array::from(sequences)),
                Arc::new(StringArray::from(symbols)),
                Arc::new(Float64Array::from(prices)),
            ],
        )
        .unwrap()
    }

    pub(super) fn plan(
        groups: Vec<TypedGroupPlan>,
        outputs: Vec<TypedOutputPlan>,
    ) -> RollingKernelPlan {
        let mut plan = RollingKernelPlan {
            version: ROLLING_KERNEL_PLAN_VERSION,
            state_layout_version: 3,
            selection: KernelSelection::OrderedPrimitive,
            complexity: KernelComplexity::AmortizedConstant,
            event_time_index: 0,
            order_columns: vec![0, 1],
            partition_columns: vec![2],
            sequence_columns: vec![1],
            nan_as_value: false,
            shared_rows: None,
            groups,
            outputs,
            fallback_reason: None,
            estimated_state_bytes_per_entity: 0,
            fingerprint: "test-kernel".to_owned(),
            checkpoint_fingerprint: None,
            decay_pool: None,
        };
        plan.shared_rows = plan.shared_rows_shape();
        plan
    }

    fn numeric_plan() -> RollingKernelPlan {
        plan(
            vec![TypedGroupPlan::Numeric {
                input_index: 3,
                frame: TypedFrame::Rows(2),
                dispersion: true,
            }],
            vec![TypedOutputPlan {
                group: 0,
                kind: TypedOutputKind::Statistic(Statistic::Mean),
                storage: OutputStorage::Float64,
                min_periods: 1,
                ddof: 0,
            }],
        )
    }

    fn duration_sum_plan() -> RollingKernelPlan {
        plan(
            vec![TypedGroupPlan::Numeric {
                input_index: 3,
                frame: TypedFrame::Duration(60),
                dispersion: false,
            }],
            vec![TypedOutputPlan {
                group: 0,
                kind: TypedOutputKind::Statistic(Statistic::Sum),
                storage: OutputStorage::Float64,
                min_periods: 1,
                ddof: 0,
            }],
        )
    }

    #[test]
    fn in_place_duration_sizes_entities_only_for_budget_accounting() {
        let kernel = duration_sum_plan();
        let input = |start| {
            batch(
                vec![Some(start), Some(start + 1)],
                vec![Some(1), Some(2)],
                vec!["a", "b"],
                vec![Some(1.0), Some(2.0)],
            )
        };
        let mut state = RollingKernelState::default();
        let seed = input(1);
        assert!(kernel.supports_inplace_ordered_stream(&seed));
        kernel
            .prepare_ordered_stream_in_place(&mut state, &seed, "r", None)
            .unwrap()
            .unwrap()
            .commit(&mut state);
        let prior = state.total_charge_for_test("r").unwrap();
        let before = state.canonical_state_for_test();
        ENTITY_SIZE_VISITS.set(0);
        let mut update = kernel
            .prepare_ordered_stream_in_place(&mut state, &input(3), "r", None)
            .unwrap()
            .unwrap();
        let (old, new) = update.charge_change(&state, "r").unwrap();
        let visits = ENTITY_SIZE_VISITS.get();
        assert_eq!(old, prior);
        assert_eq!(new, state.total_charge_for_test("r").unwrap());
        assert_eq!(new.rows, 4);
        update.rollback(&mut state);
        assert_eq!(state.canonical_state_for_test(), before);
        assert_eq!(
            visits, 4,
            "two size estimates per touched entity for its before and after budget"
        );
    }

    #[test]
    fn test_duration_history_without_recurrences_needs_no_seed_allocations() {
        let kernel = duration_sum_plan();
        let names = (0..64)
            .map(|i| format!("entity-{i:02}"))
            .collect::<Vec<_>>();
        let input = batch(
            (0..64).map(Some).collect(),
            (0..64).map(Some).collect(),
            names.iter().map(String::as_str).collect(),
            vec![Some(3.0); 64],
        );
        let mut state = RollingKernelState::default();
        let mut update = kernel
            .prepare_ordered_stream_with_history(
                &state,
                &input,
                Some(&super::super::RollingHistories::default()),
                "r",
                None,
            )
            .unwrap();
        assert!(update.in_place.is_none() && update.slab.is_none());
        assert_eq!(update.entity_rows().len(), 64);
        assert!(update.entity_rows().iter().all(|row| row.count == 1));
        let measured = allocation_counter::measure(|| {
            for entity in 0..update.entity_rows().len() {
                assert!(update.recurrence_seeds(entity).next().is_none());
            }
        });
        let columns = update.take_columns();
        let sums = columns[0].as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(sums.values().as_ref(), &[3.0; 64]);
        update.rollback(&mut state);
        assert!(state.states.is_empty());
        assert_eq!(measured.count_total, 0, "{measured:?}");
    }

    #[test]
    fn test_duration_sum_materializes_the_total_only_when_read() {
        let mut state = Float64NumericState::new(TypedFrame::Duration(2), 5);
        let mut output = Float64Builder::new();
        crate::accumulate::SUM_READS.set(0);
        for (time, value) in [(0, 1.0), (0, 2.0), (2, 4.0), (3, f64::NAN), (5, 8.0)] {
            state.update(time, Some(value), "r").unwrap();
            append_sum(&mut output, &state.accumulator).unwrap();
        }
        let reads = crate::accumulate::SUM_READS.get();
        let output = output.finish();
        // Admitted NaN-as-value is sticky partition state, including after its row expires.
        for (index, expected) in [1.0_f64, 3.0, 4.0, f64::NAN, f64::NAN]
            .into_iter()
            .enumerate()
        {
            if expected.is_nan() {
                assert!(output.value(index).is_nan());
            } else {
                assert_eq!(output.value(index).to_bits(), expected.to_bits());
            }
        }
        eprintln!("five timestamp SUM output rows materialized {reads} totals");
        assert_eq!(reads, 5);
    }

    #[test]
    fn test_duration_sum_prepares_the_widened_input_once() {
        const ROWS: u32 = 4_096;
        let kernel = plan(
            vec![TypedGroupPlan::Numeric {
                input_index: 3,
                frame: TypedFrame::Duration(5),
                dispersion: false,
            }],
            vec![TypedOutputPlan {
                group: 0,
                kind: TypedOutputKind::Statistic(Statistic::Sum),
                storage: OutputStorage::Float64,
                min_periods: 1,
                ddof: 0,
            }],
        );
        let prices = (0..ROWS)
            .map(|i| (i % 4 != 0).then(|| f64::from(i)))
            .collect::<Vec<_>>();
        let wide = batch(
            (0..ROWS).map(|i| Some(i64::from(i))).collect(),
            (0..ROWS).map(|i| Some(u64::from(i))).collect(),
            (0..ROWS)
                .map(|i| if i % 2 == 0 { "A" } else { "B" })
                .collect(),
            prices.clone(),
        );
        let mut columns = wide.columns().to_vec();
        columns[3] = cast(&columns[3], &DataType::Float32).unwrap();
        let narrow = RecordBatch::try_from_iter(
            wide.schema()
                .fields()
                .iter()
                .map(|field| field.name())
                .zip(columns),
        )
        .unwrap();
        let expected = (0..prices.len())
            .map(|i| {
                let mut terms = (i.saturating_sub(4)..=i)
                    .filter(|&j| j % 2 == i % 2)
                    .filter_map(|j| prices[j]);
                terms.next().map(|first| first + terms.sum::<f64>())
            })
            .collect::<Vec<_>>();
        let prepared_bytes = |input: &RecordBatch| {
            let mut state = RollingKernelState::default();
            let mut update = None;
            let work = allocation_counter::measure(|| {
                update = kernel
                    .prepare_ordered_stream_in_place(&mut state, input, "r", None)
                    .unwrap();
            });
            let mut update = update.unwrap();
            assert_eq!(
                update.entity_rows().as_slice(),
                &[
                    EntityRow {
                        count: 2_048,
                        first: 0
                    },
                    EntityRow {
                        count: 2_048,
                        first: 1
                    }
                ]
            );
            let columns = update.take_columns();
            assert_eq!(
                columns[0]
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>(),
                expected
            );
            update.rollback(&mut state);
            assert!(state.states.is_empty());
            work.bytes_total
        };
        let one_cast = allocation_counter::measure(|| {
            std::hint::black_box(cast_float64(narrow.column(3), "r").unwrap());
        })
        .bytes_total;
        let native_bytes = prepared_bytes(&wide);
        let widened_bytes = prepared_bytes(&narrow);
        println!(
            "duration SUM prepare allocated {native_bytes} bytes for Float64, {widened_bytes} for Float32"
        );
        assert!(
            widened_bytes <= native_bytes + one_cast,
            "native={native_bytes}, widened={widened_bytes}, one cast={one_cast}"
        );
    }

    #[test]
    fn ordered_stream_key_allocations_depend_on_entities_instead_of_rows() {
        fn allocations(row_count: usize, warm: bool) -> u64 {
            let kernel = numeric_plan();
            let input = batch(
                (0..row_count)
                    .map(|index| Some(i64::try_from(index).unwrap()))
                    .collect(),
                (0..row_count)
                    .map(|index| Some(u64::try_from(index).unwrap()))
                    .collect(),
                (0..row_count)
                    .map(|index| if index % 2 == 0 { "a" } else { "b" })
                    .collect(),
                vec![Some(1.0); row_count],
            );
            let mut state = RollingKernelState::default();
            if warm {
                kernel
                    .prepare_ordered_stream(&state, &input.slice(0, 2), "r", None)
                    .unwrap()
                    .commit(&mut state);
            }
            allocation_counter::measure(|| {
                let output = kernel
                    .prepare_ordered_stream(&state, &input, "r", None)
                    .unwrap();
                assert_eq!(output.entity_ids().len(), row_count);
            })
            .count_total
        }

        for warm in [false, true] {
            let small = allocations(32, warm);
            let large = allocations(4096, warm);
            println!("ordered key allocations: warm={warm}, rows32={small}, rows4096={large}");
            assert!(
                large <= small + 20,
                "two entities, warm={warm}: small={small}, large={large}"
            );
        }
    }

    /// The compiled stream order: event time, entity key, then sequence.
    fn stream_order_plan() -> RollingKernelPlan {
        RollingKernelPlan {
            order_columns: vec![0, 2, 1],
            ..numeric_plan()
        }
    }

    fn order_rows(rows: &[(i64, Option<&str>, u64)]) -> RecordBatch {
        let fields = schema()
            .fields()
            .iter()
            .map(|field| field.as_ref().clone().with_nullable(true))
            .collect::<Vec<_>>();
        RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            vec![
                Arc::new(TimestampMicrosecondArray::from_iter_values(
                    rows.iter().map(|row| row.0),
                )),
                Arc::new(UInt64Array::from_iter_values(rows.iter().map(|row| row.2))),
                Arc::new(rows.iter().map(|row| row.1).collect::<StringArray>()),
                Arc::new(Float64Array::from(vec![Some(1.0); rows.len()])),
            ],
        )
        .unwrap()
    }

    /// The historical all-row `RowConverter` proof the direct check must match.
    fn encoded_order_bounds(
        plan: &RollingKernelPlan,
        input: &RecordBatch,
    ) -> std::result::Result<Option<OrderBounds>, String> {
        plan.validate_required_values(input, "r")
            .map_err(|error| error.to_string())?;
        let rows = encode_rows(input, &plan.order_columns, "r").unwrap();
        for row in 1..input.num_rows() {
            match rows.row(row - 1).cmp(&rows.row(row)) {
                Ordering::Less => {}
                Ordering::Equal => {
                    return Err(duplicate_identity_error(input, 0, row, "r")
                        .unwrap()
                        .to_string());
                }
                Ordering::Greater => return Ok(None),
            }
        }
        Ok(input
            .num_rows()
            .checked_sub(1)
            .map(|last| (rows.row(0).data().to_vec(), rows.row(last).data().to_vec())))
    }

    fn assert_order_parity(plan: &RollingKernelPlan, input: &RecordBatch) {
        let actual = plan
            .ordered_stream_bounds(input, "r", None)
            .map_err(|error| error.to_string());
        assert_eq!(actual, encoded_order_bounds(plan, input), "{input:?}");
    }

    #[test]
    fn periodic_stream_order_skips_per_row_comparisons_on_sliced_input() {
        let keys = ["", "a", "ab", "é"];
        let rows = (0..4_104)
            .map(|i| (i64::try_from(i / 4).unwrap(), Some(keys[i % 4]), 0))
            .collect::<Vec<_>>();
        let input = order_rows(&rows).slice(4, 4_097);
        let plan = stream_order_plan();
        DIRECT_ORDER_COMPARISONS.set(0);
        assert_order_parity(&plan, &input);
        assert!(
            DIRECT_ORDER_COMPARISONS.get() <= keys.len(),
            "scalar comparisons = {}",
            DIRECT_ORDER_COMPARISONS.get()
        );
    }

    #[test]
    fn periodic_stream_order_rejects_bad_cycles_before_scanning_key_bytes() {
        let plan = stream_order_plan();
        let rows = (0..2_049)
            .map(|i| {
                (
                    i64::try_from(i / 4).unwrap(),
                    Some(["a", "bb", "ccc", "dddd"][i % 4]),
                    0,
                )
            })
            .collect::<Vec<_>>();
        let mut bad_key = rows.clone();
        for row in bad_key.iter_mut().skip(2).step_by(4) {
            row.1 = Some("aa");
        }
        let mut bad_wrap = rows.clone();
        bad_wrap[2_048].0 = 511;
        let mut bad_offsets = rows;
        bad_offsets[2_046].1 = Some("cccdddd");
        bad_offsets[2_047].1 = Some("");
        for input in [bad_key, bad_wrap, bad_offsets] {
            UTF8_LAG_CHECKS.set(0);
            assert_order_parity(&plan, &order_rows(&input));
            assert_eq!(UTF8_LAG_CHECKS.get(), 0);
        }
    }

    #[test]
    fn periodic_stream_order_preserves_first_violation_and_ties() {
        let plan = stream_order_plan();
        let keys = ["a", "bb", "ccc", "dddd"];
        let rows = (0..2_049)
            .map(|i| (i64::try_from(i / 4).unwrap(), Some(keys[i % 4]), 0))
            .collect::<Vec<_>>();
        for (index, replacement) in [
            (2_048, (511, Some("a"), 0)),    // no time advance at the wrap
            (2_047, (510, Some("dddd"), 0)), // descending inside a tick
            (2_047, (511, Some("ccc"), 0)),  // duplicate identity
            (2_047, (511, Some("ccc"), 1)),  // sequence breaks the tie
            (2_047, (511, Some("aaaa"), 1)), // changed bytes, same length
        ] {
            let mut changed = rows.clone();
            changed[index] = replacement;
            assert_order_parity(&plan, &order_rows(&changed));
        }

        // Repetition alone cannot rule out duplicate keys inside a cycle.
        let mut repeated = rows;
        for row in repeated.iter_mut().skip(2).step_by(4) {
            row.1 = Some("bb");
        }
        assert_order_parity(&plan, &order_rows(&repeated));
    }

    #[test]
    fn direct_stream_order_proof_does_not_encode_every_row() {
        fn bytes(row_count: usize) -> usize {
            let rows = (0..row_count)
                .map(|row| {
                    let index = i64::try_from(row).unwrap();
                    let key = ["alpha", "beta"][row % 2];
                    (index / 2, Some(key), u64::try_from(row).unwrap())
                })
                .collect::<Vec<_>>();
            let input = order_rows(&rows);
            let plan = stream_order_plan();
            allocation_counter::measure(|| {
                assert!(
                    plan.ordered_stream_bounds(&input, "r", None)
                        .unwrap()
                        .is_some()
                );
            })
            .bytes_total
            .try_into()
            .unwrap()
        }

        let small = bytes(32);
        let large = bytes(4096);
        println!("direct order proof bytes: rows32={small}, rows4096={large}");
        assert!(large <= small + 256, "small={small}, large={large}");
    }

    fn signed_order_rows(rows: &[(i64, Option<&str>, i64)]) -> RecordBatch {
        let fields = schema()
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                if index == 1 {
                    Field::new("sequence", DataType::Int64, true)
                } else {
                    field.as_ref().clone().with_nullable(true)
                }
            })
            .collect::<Vec<_>>();
        RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            vec![
                Arc::new(TimestampMicrosecondArray::from_iter_values(
                    rows.iter().map(|row| row.0),
                )),
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|row| row.2))),
                Arc::new(rows.iter().map(|row| row.1).collect::<StringArray>()),
                Arc::new(Float64Array::from(vec![Some(1.0); rows.len()])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn signed_stream_order_proof_does_not_encode_every_row() {
        let bytes = |row_count: usize| {
            let rows = (0..row_count)
                .map(|row| {
                    let index = i64::try_from(row).unwrap();
                    (index / 2, Some(["alpha", "beta"][row % 2]), index - 2048)
                })
                .collect::<Vec<_>>();
            let input = signed_order_rows(&rows);
            let plan = stream_order_plan();
            allocation_counter::measure(|| {
                assert!(
                    plan.ordered_stream_bounds(&input, "r", None)
                        .unwrap()
                        .is_some()
                );
            })
            .bytes_total
        };
        let small = bytes(32);
        let large = bytes(4096);
        assert!(large <= small + 256, "small={small}, large={large}");
    }

    #[test]
    fn redundant_stream_order_columns_do_not_encode_every_row() {
        let rows = (0_i64..4096)
            .map(|row| {
                (
                    row / 2,
                    Some(["alpha", "beta"][usize::try_from(row % 2).unwrap()]),
                    row - 2048,
                )
            })
            .collect::<Vec<_>>();
        let input = signed_order_rows(&rows);
        let plan = RollingKernelPlan {
            order_columns: vec![0, 2, 0, 1],
            sequence_columns: vec![0, 1],
            ..stream_order_plan()
        };
        assert_order_parity(&plan, &input);
        let measured = allocation_counter::measure(|| {
            assert!(
                plan.ordered_stream_bounds(&input, "r", None)
                    .unwrap()
                    .is_some()
            );
        });
        assert!(measured.bytes_total < 4096, "{measured:?}");
    }

    fn redundant_stream_order_plans() -> [RollingKernelPlan; 3] {
        [
            (vec![0, 2, 0, 1], vec![0, 1]),
            (vec![0, 2, 1, 1], vec![1]),
            (vec![0, 2, 0, 2, 1], vec![0, 2, 1]),
        ]
        .map(|(order_columns, sequence_columns)| RollingKernelPlan {
            order_columns,
            sequence_columns,
            ..stream_order_plan()
        })
    }

    #[test]
    fn redundant_stream_order_preserves_encoded_cross_batch_bounds() {
        let first = signed_order_rows(&[(1, Some("a"), i64::MIN)]);
        let next = signed_order_rows(&[(1, Some("a"), -1), (1, Some("a"), 0)]);
        for plan in redundant_stream_order_plans() {
            let (_, prior) = plan
                .ordered_stream_bounds(&first, "r", None)
                .unwrap()
                .unwrap();
            let CanonicalOrder::Proven(bounds) = plan
                .canonical_order_bounds(&next, Some(&prior), "r")
                .unwrap()
            else {
                panic!("ordered continuation must remain proven")
            };
            assert_eq!(bounds, encoded_order_bounds(&plan, &next).unwrap());
            assert!(
                plan.canonical_order_bounds(&first, Some(&prior), "r")
                    .is_err()
            );
        }
    }

    #[test]
    fn fourth_unique_stream_order_column_retains_encoded_fallback() {
        let input = signed_order_rows(&[(1, Some("a"), -1), (1, Some("a"), -1)]);
        let mut columns = input.columns().to_vec();
        columns[3] = Arc::new(Float64Array::from(vec![2.0, 1.0]));
        let input = RecordBatch::try_new(input.schema(), columns).unwrap();
        let plan = RollingKernelPlan {
            order_columns: vec![0, 2, 0, 1, 3],
            sequence_columns: vec![0, 1, 3],
            ..stream_order_plan()
        };
        assert_order_parity(&plan, &input);
        assert!(DirectOrderColumns::new(&plan, &input).is_none());
    }

    #[test]
    fn signed_stream_order_proof_matches_row_encoding_at_boundaries() {
        let plan = stream_order_plan();
        let cases: [&[(i64, Option<&str>, i64)]; 8] = [
            &[],
            &[(i64::MIN, Some(""), i64::MIN)],
            &[
                (1, Some("a"), i64::MIN),
                (1, Some("a"), -1),
                (1, Some("a"), 0),
                (1, Some("a"), i64::MAX),
            ],
            &[(1, Some("a"), -1), (1, Some("a"), -1)],
            &[(1, Some("a"), 0), (1, Some("a"), -1)],
            &[
                (1, Some("a"), i64::MAX),
                (1, Some("ab"), i64::MIN),
                (2, Some("a"), i64::MIN),
            ],
            &[(1, None, -1), (1, Some("a"), 0)],
            &[(1, Some("é"), -1), (1, Some("z"), 0), (1, Some("éa"), 1)],
        ];
        for rows in cases {
            assert_order_parity(&plan, &signed_order_rows(rows));
            for redundant in redundant_stream_order_plans() {
                assert_order_parity(&redundant, &signed_order_rows(rows));
            }
        }
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig {
            cases: 256,
            failure_persistence: None,
            ..proptest::prelude::ProptestConfig::default()
        })]

        #[test]
        fn signed_stream_order_proof_matches_row_encoding(
            rows in proptest::collection::vec(
                (proptest::num::i64::ANY,
                 proptest::option::weighted(0.95, 0_usize..4),
                 proptest::num::i64::ANY),
                0..16,
            ),
            sorted in proptest::bool::weighted(0.7),
        ) {
            const KEYS: [&str; 4] = ["", "a", "ab", "é"];
            let mut rows = rows.into_iter()
                .map(|(time, key, sequence)| (time, key.map(|key| KEYS[key]), sequence))
                .collect::<Vec<_>>();
            if sorted {
                rows.sort_unstable();
            }
            assert_order_parity(&stream_order_plan(), &signed_order_rows(&rows));
            for plan in redundant_stream_order_plans() {
                assert_order_parity(&plan, &signed_order_rows(&rows));
            }
        }
    }

    #[test]
    fn direct_stream_order_proof_matches_row_encoding_at_boundaries() {
        let plan = stream_order_plan();
        let cases: [&[(i64, Option<&str>, u64)]; 10] = [
            &[],
            &[(1, Some("a"), 1)],
            &[(1, Some("a"), 1), (1, Some("b"), 0), (2, Some("a"), 0)],
            &[(1, Some("a"), 1), (1, Some("a"), 1)],
            &[(1, Some("b"), 1), (1, Some("a"), 2)],
            &[(1, Some("a"), 1), (1, Some("ab"), 0), (1, Some("b"), 0)],
            &[(1, Some("ab"), 0), (1, Some("a"), 9)],
            &[
                (-1, Some(""), u64::MAX),
                (0, Some(""), 0),
                (i64::MAX, Some("z"), 0),
            ],
            &[(1, Some("a"), 2), (1, Some("a"), 1), (1, Some("a"), 1)],
            &[(1, None, 1), (1, Some("a"), 1), (1, None, 2)],
        ];
        for rows in cases {
            assert_order_parity(&plan, &order_rows(rows));
        }
        let unicode = order_rows(&[(1, Some("é"), 1), (1, Some("z"), 0), (1, Some("éa"), 0)]);
        assert_order_parity(&plan, &unicode);
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig {
            cases: 512,
            failure_persistence: None,
            ..proptest::prelude::ProptestConfig::default()
        })]

        #[test]
        fn direct_stream_order_proof_matches_row_encoding(
            rows in proptest::collection::vec(
                (0_i64..3, proptest::option::weighted(0.95, 0_usize..4), 0_u64..3),
                0..12,
            ),
            sorted in proptest::bool::weighted(0.7),
        ) {
            const KEYS: [&str; 4] = ["", "a", "ab", "b"];
            let mut rows = rows
                .into_iter()
                .map(|(time, key, sequence)| (time, key.map(|key| KEYS[key]), sequence))
                .collect::<Vec<_>>();
            if sorted {
                rows.sort_unstable();
            }
            let input = order_rows(&rows);
            assert_order_parity(&stream_order_plan(), &input);
            assert_order_parity(&numeric_plan(), &input);
            for plan in redundant_stream_order_plans() {
                assert_order_parity(&plan, &input);
            }
        }
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig {
            cases: 256,
            failure_persistence: None,
            ..proptest::prelude::ProptestConfig::default()
        })]

        #[test]
        fn direct_entity_routing_matches_encoded_routing(
            keys in proptest::collection::vec(0_usize..5, 0..24),
            resident in proptest::collection::vec(0_usize..5, 0..4),
        ) {
            const KEYS: [&str; 5] = ["", "a", "ab", "b", "é"];
            let rows = |keys: &[usize]| {
                keys.iter()
                    .enumerate()
                    .map(|(row, &key)| (i64::try_from(row).unwrap(), Some(KEYS[key]), 0))
                    .collect::<Vec<_>>()
            };
            let plan = stream_order_plan();
            let mut state = RollingKernelState::default();
            if !resident.is_empty() {
                plan.prepare_ordered_stream(&state, &order_rows(&rows(&resident)), "r", None)
                    .unwrap()
                    .commit(&mut state);
            }
            let input = order_rows(&rows(&keys));
            let direct = plan.prepare_touched_entities(&state, &input, "r", None).unwrap();
            let (encoded, entity_ids, entity_rows) = state.prepare_stream_entities(
                plan.encoded_entity_routing(&input, 16, "r").unwrap(),
                &plan.groups,
                &plan.fingerprint,
                None,
            );
            proptest::prop_assert_eq!(&direct.entity_ids, &entity_ids);
            proptest::prop_assert_eq!(&direct.entity_rows, &entity_rows);
            proptest::prop_assert_eq!(&direct.state.entities, &encoded.entities);
            proptest::prop_assert_eq!(
                format!("{:?}", direct.state.states),
                format!("{:?}", encoded.states)
            );
        }
    }

    #[test]
    fn test_repeated_utf8_routing_matches_encoded_routing_with_bounded_row_visits() {
        let symbols = (0..64)
            .map(|symbol| format!("S{symbol:03}"))
            .collect::<Vec<_>>();
        let fixed_width = symbols.iter().map(String::as_str).collect::<Vec<_>>();
        for cycle in [fixed_width.as_slice(), &["long", "é", "", "多"]] {
            let rows = 1_101;
            let entities = StringArray::from_iter_values(
                std::iter::once("outside")
                    .chain(cycle.iter().copied().cycle().take(rows + 1))
                    .chain(std::iter::once("outside suffix")),
            )
            .slice(2, rows);
            let visits = assert_repeated_utf8_routing_parity(&entities);
            assert!(
                visits <= cycle.len(),
                "{visits} DenseRouter row visits for {} distinct entities",
                cycle.len()
            );
        }
    }

    fn assert_repeated_utf8_routing_parity(entities: &StringArray) -> usize {
        DENSE_ENTITY_ROUTE_VISITS.with(|counter| counter.set(0));
        let actual = direct_entity_routing(DirectEntities::Utf8(entities), 16, "r", false).unwrap();
        let visits = DENSE_ENTITY_ROUTE_VISITS.with(|counter| counter.replace(0));
        let encoded = encode_arrays(&[Arc::new(entities.clone())], "r").unwrap();
        let (keys, rows, entity_ids) = dense_entity_ids(encoded_keys(&encoded, entities.len()), 16);
        assert_eq!(
            actual.keys.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            keys
        );
        assert_eq!(actual.rows, rows);
        assert_eq!(actual.entity_ids, entity_ids);
        visits
    }

    #[test]
    fn test_repeated_utf8_routing_rejects_inexact_cycles() {
        let mut changed_bytes = ["S000", "S001"].repeat(550);
        *changed_bytes.last_mut().unwrap() = "late";
        let mut changed_offsets = ["abc", "d"].repeat(550);
        changed_offsets[1098..].copy_from_slice(&["ab", "cd"]);
        for values in [
            changed_bytes,
            changed_offsets,
            ["S000", "S001", "S001", "S002"].repeat(275),
            vec![""; 1_100],
        ] {
            let entities = StringArray::from_iter_values(values);
            assert!(assert_repeated_utf8_routing_parity(&entities) >= entities.len());
        }
    }

    #[test]
    fn test_repeated_utf8_routing_handles_small_and_nullable_input() {
        for entities in [
            StringArray::from_iter_values(std::iter::empty::<&str>()),
            StringArray::from(vec!["once"]),
        ] {
            assert_eq!(assert_repeated_utf8_routing_parity(&entities), 0);
        }
        let nullable = order_rows(&[(1, Some("a"), 0), (2, None, 1)]);
        assert!(direct_entity_column(&stream_order_plan(), &nullable).is_none());
    }

    #[test]
    fn direct_entity_routing_encodes_each_distinct_key_once() {
        fn bytes(row_count: usize) -> usize {
            let rows = (0..row_count)
                .map(|row| {
                    let index = i64::try_from(row).unwrap();
                    let key = ["alpha", "beta"][row % 2];
                    (index / 2, Some(key), u64::try_from(row).unwrap())
                })
                .collect::<Vec<_>>();
            let input = order_rows(&rows);
            let plan = stream_order_plan();
            let state = RollingKernelState::default();
            allocation_counter::measure(|| {
                let resolved = plan
                    .prepare_touched_entities(&state, &input, "r", None)
                    .unwrap();
                assert_eq!(resolved.entity_ids.len(), row_count);
            })
            .bytes_total
            .try_into()
            .unwrap()
        }

        let small = bytes(32);
        let large = bytes(4096);
        let dense_ids = (4096 - 32) * size_of::<usize>();
        println!("direct entity routing bytes: rows32={small}, rows4096={large}");
        assert!(
            large <= small + dense_ids + 256,
            "small={small}, large={large}"
        );
    }

    #[test]
    fn batch_entity_resolution_uses_direct_routing_per_distinct_key() {
        let rows = (0..1024_usize)
            .map(|row| {
                let index = i64::try_from(row).unwrap();
                let key = ["alpha", "beta", "gamma", "delta"][row % 4];
                (index / 4, Some(key), u64::try_from(row).unwrap())
            })
            .collect::<Vec<_>>();
        let input = order_rows(&rows);
        let plan = stream_order_plan();
        let state = RollingKernelState::default();
        let _ = take_direct_entity_key_encodings();
        let resolved = plan.resolve_batch_entities(&state, &input, "r").unwrap();
        let encoded = take_direct_entity_key_encodings();
        assert_eq!(resolved.entity_ids.len(), rows.len());
        assert_eq!(encoded, 4);
    }

    #[test]
    fn stream_update_reports_entity_row_counts_and_first_rows() {
        let plan = stream_order_plan();
        let keys = ["b", "a", "b", "c", "b"];
        let rows = keys
            .iter()
            .enumerate()
            .map(|(row, key)| (i64::try_from(row).unwrap(), Some(*key), 0))
            .collect::<Vec<_>>();
        for input in [order_rows(&rows), order_rows(&[])] {
            let update = plan
                .prepare_ordered_stream(&RollingKernelState::default(), &input, "r", None)
                .unwrap();
            let expected = if input.num_rows() == 0 {
                EntityRows::default()
            } else {
                smallvec::smallvec![
                    EntityRow { count: 3, first: 0 },
                    EntityRow { count: 1, first: 1 },
                    EntityRow { count: 1, first: 3 }
                ]
            };
            assert_eq!(update.entity_rows(), &expected);
            assert_eq!(update.execution.state.states.len(), expected.len());
        }
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig {
            cases: 512,
            failure_persistence: None,
            ..proptest::prelude::ProptestConfig::default()
        })]

        #[test]
        fn dense_entity_ids_assign_first_appearance_ids(
            keys in proptest::collection::vec(0_u8..6, 0..64),
            period in 0_usize..8,
        ) {
            // Mix repeating cycles, which exercise successor reuse, with noise.
            let keys = keys
                .iter()
                .enumerate()
                .map(|(row, &key)| if period > 0 && key < 4 { u8::try_from(row % period).unwrap() } else { key })
                .collect::<Vec<_>>();
            let mut distinct = Vec::new();
            let mut expected = EntityRows::default();
            let ids = keys
                .iter()
                .enumerate()
                .map(|(row, key)| {
                    let id = distinct.iter().position(|seen| seen == key).unwrap_or_else(|| {
                        distinct.push(*key);
                        expected.push(EntityRow { count: 0, first: row });
                        distinct.len() - 1
                    });
                    expected[id].count += 1;
                    id
                })
                .collect::<Vec<_>>();
            let (actual_keys, actual_rows, actual_ids) = dense_entity_ids(keys.iter().copied(), period);
            proptest::prop_assert_eq!(actual_keys, distinct);
            proptest::prop_assert_eq!(actual_rows, expected);
            proptest::prop_assert_eq!(actual_ids, ids);
        }
    }

    #[test]
    fn single_row_routing_allocates_only_keys_and_ids() {
        // Prime the process-local hash builder just as earlier batches do.
        std::hint::black_box(dense_entity_ids(["a", "b"].into_iter(), 2));
        let expected = ["desk"];
        let measured = allocation_counter::measure(|| {
            let (keys, rows, ids) = dense_entity_ids(expected.iter().copied(), 4096);
            assert_eq!(keys, expected);
            assert_eq!(rows.as_slice(), &[EntityRow { count: 1, first: 0 }]);
            assert_eq!(ids, [0]);
        });
        println!("single row routing {measured:?}");
        assert!(measured.count_total <= 2, "{measured:?}");
        assert!(
            measured.bytes_total <= 3 * u64::from(usize::BITS / 8),
            "{measured:?}"
        );
    }

    #[test]
    fn prepared_window_clone_does_not_reallocate_on_its_first_slide() {
        let mut resident = Float64NumericState::new(TypedFrame::Rows(20), 32);
        for index in 1..=32_u32 {
            resident
                .update(i64::from(index), Some(f64::from(index)), "rolling")
                .unwrap();
        }
        let measured = allocation_counter::measure(|| {
            let mut prepared = resident.clone();
            prepared.update(33, Some(33.0), "rolling").unwrap();
            assert_eq!(prepared.accumulator.valid_count, 20);
            assert_eq!(
                prepared.accumulator.mean_value().to_bits(),
                23.5_f64.to_bits()
            );
        });
        assert_eq!(
            resident.accumulator.mean_value().to_bits(),
            22.5_f64.to_bits()
        );
        println!("prepared row-window copy allocations: {measured:?}");
        assert_eq!(measured.count_total, 1, "{measured:?}");
    }

    #[test]
    fn prepared_duration_clone_does_not_reallocate_on_its_first_slide() {
        let mut resident = Float64NumericState::new(TypedFrame::Duration(20), 32);
        for index in 1..=32_u32 {
            resident
                .update(i64::from(index), Some(f64::from(index)), "rolling")
                .unwrap();
        }
        let measured = allocation_counter::measure(|| {
            let mut prepared = resident.clone();
            prepared.update(33, Some(33.0), "rolling").unwrap();
            assert_eq!(prepared.accumulator.valid_count, 20);
            assert_eq!(
                prepared.accumulator.mean_value().to_bits(),
                23.5_f64.to_bits()
            );
        });
        assert_eq!(
            resident.accumulator.mean_value().to_bits(),
            22.5_f64.to_bits()
        );
        assert_eq!(measured.count_total, 1, "{measured:?}");
    }

    #[test]
    fn empty_duration_clone_does_not_allocate() {
        let resident = Float64NumericState::new(TypedFrame::Duration(20), 4096);
        let measured = allocation_counter::measure(|| {
            let copied = resident.clone();
            assert!(copied.samples.values.is_empty());
        });
        assert_eq!(measured.count_total, 0, "{measured:?}");
    }

    #[test]
    fn duration_clone_releases_unused_burst_capacity() {
        let mut resident = Float64NumericState::new(TypedFrame::Duration(20), 4096);
        for _count in 1..=4096_u64 {
            resident.update(0, Some(1.0), "rolling").unwrap();
        }
        resident.update(1000, Some(2.0), "rolling").unwrap();
        let copied = resident.clone();
        assert_eq!(copied.samples.len(), 1);
        assert!(copied.samples.values.capacity() < resident.samples.values.capacity() / 2);
        assert_eq!(
            copied.accumulator.mean_value().to_bits(),
            resident.accumulator.mean_value().to_bits()
        );
    }

    #[test]
    fn typed_dispersion_overflow_does_not_change_mean_bits() {
        let mut full = Float64NumericState::new(TypedFrame::Rows(2), 4);
        let mut mean_only = full.clone();
        mean_only.accumulator.numeric = crate::accumulate::NumericAccumulator::mean_only();
        for (index, sample) in [1e200, -1e200].into_iter().enumerate() {
            let time = i64::try_from(index).unwrap();
            full.update(time, Some(sample), "r").unwrap();
            mean_only.update(time, Some(sample), "r").unwrap();
            assert_eq!(
                full.accumulator.mean_value().to_bits(),
                mean_only.accumulator.mean_value().to_bits()
            );
        }
        assert!(full.accumulator.numeric.variance(0).is_nan());
    }

    #[test]
    fn unique_state_charges_the_typed_group_slot() {
        let state = TypedWindowState::new(
            TypedGroupPlan::Scan {
                input_index: 0,
                kind: ScanKind::UniqueCount,
                window: 64,
                storage: OutputStorage::Float64,
            },
            0,
        );
        assert_eq!(state.estimated_bytes(), size_of::<TypedWindowState>());
    }

    #[test]
    fn unique_state_retains_the_charge_for_allocated_hash_buckets() {
        const WINDOW: usize = 448;
        let mut state = FloatRowsUnique::new(WINDOW);
        for key in 0..448_u32 {
            state.advance(Some(f64::from(key)));
        }
        let full = state.heap_bytes();
        for _ in 0..WINDOW {
            state.advance(None);
            assert!(
                state.heap_bytes() >= full,
                "full {full}, now {}",
                state.heap_bytes()
            );
        }
        assert_eq!(state.distinct_count(), 0);
    }

    #[test]
    fn float_rows_unique_keeps_one_key_per_sample() {
        const WINDOW: usize = 256;
        let mut state = TypedWindowState::new(
            TypedGroupPlan::Scan {
                input_index: 0,
                kind: ScanKind::UniqueCount,
                window: WINDOW,
                storage: OutputStorage::Float64,
            },
            1_024,
        );
        let input = TypedGroupInput::Single(
            [
                Some(0.0),
                Some(-0.0),
                None,
                Some(f64::NAN),
                Some(f64::INFINITY),
            ]
            .into_iter()
            .cycle()
            .take(1_024)
            .collect::<Float64Array>(),
        );
        for row in 0..1_024 {
            state.update(0, &input, row, false, "unique").unwrap();
        }
        let valid = (1_024 - WINDOW..1_024)
            .filter(|row| matches!(row % 5, 0 | 1 | 4))
            .count();
        assert_eq!(typed_valid_count(&state), u64::try_from(valid).unwrap());
        assert_eq!(state.retained_rows(), WINDOW);
        let bytes = state.estimated_bytes();
        // Two distinct keys need one word per recent row plus a small frequency table.
        assert!(
            bytes <= size_of::<TypedWindowState>() + WINDOW * 8 + 256,
            "{bytes}"
        );
    }

    #[test]
    fn float_rows_arg_extrema_store_validity_and_surviving_candidates() {
        const WINDOW: usize = 256;
        for kind in [ScanKind::Argmax, ScanKind::Argmin] {
            let mut state = TypedWindowState::new(
                TypedGroupPlan::Scan {
                    input_index: 3,
                    kind,
                    window: WINDOW,
                    storage: OutputStorage::Float64,
                },
                1024,
            );
            let input = TypedGroupInput::Single(Float64Array::from_iter_values(
                (0..1024_i32).map(|i| f64::from(if kind == ScanKind::Argmax { i } else { -i })),
            ));
            for row in 0..1024 {
                state
                    .update(i64::try_from(row).unwrap(), &input, row, false, "r")
                    .unwrap();
            }
            assert_eq!(state.retained_rows(), WINDOW);
            assert_eq!(typed_valid_count(&state), 256);
            let bytes = state.estimated_bytes();
            // A strictly improving stream retains a validity window and one extremum.
            assert!(
                bytes <= size_of::<TypedWindowState>() + WINDOW * 4,
                "{kind:?}: {bytes} bytes"
            );
        }
    }

    #[test]
    fn typed_state_estimated_bytes_keep_their_historical_accounting_basis() {
        use std::mem::size_of;

        let frame = TypedFrame::Rows(4);
        let mut exact = ExactNumericState::new(frame, SumClass::Signed, 8);
        let mut float = Float64NumericState::new(frame, 8);
        let mut pair = Float64PairState::new(frame, 8);
        for index in 0..4i64 {
            #[allow(clippy::cast_precision_loss, reason = "fixture values 0..4")]
            let step = index as f64;
            let _ = exact.update(index, Some(ExactValue::Signed(index)), "node");
            let _ = float.update(index, Some(step), "node");
            let _ = pair.update(index, Some((step, 1.0)), "node");
        }

        // The exact and pair states size by the full timed sample; the float
        // state historically sizes by the bare Option<f64>. The shared queue
        // must preserve each basis exactly.
        assert_eq!(
            exact.estimated_bytes(),
            size_of::<ExactNumericState>()
                + exact.samples.values.capacity() * size_of::<TimedSample<ExactValue>>()
        );
        assert_eq!(
            pair.estimated_bytes(),
            size_of::<Float64PairState>()
                + pair.samples.values.capacity() * size_of::<TimedSample<(f64, f64)>>()
        );
        assert_eq!(
            float.estimated_bytes(),
            size_of::<Float64NumericState>()
                + float.samples.values.capacity() * size_of::<Option<f64>>()
        );
    }

    #[test]
    fn restored_typed_state_validates_and_seeds_recurrence_metadata() {
        let kernel = plan(
            vec![
                TypedGroupPlan::Numeric {
                    input_index: 3,
                    frame: TypedFrame::Rows(64),
                    dispersion: true,
                },
                TypedGroupPlan::Ewma {
                    input_index: 3,
                    alpha: 0.5,
                    cumulative: false,
                },
            ],
            Vec::new(),
        );
        let entities = batch(
            vec![Some(1), Some(2)],
            vec![Some(1), Some(1)],
            vec!["a", "b"],
            vec![None, None],
        );
        let seeds = vec![
            vec![None, Some(RecurrenceSeed::Ewma(3, 12.5))],
            vec![None, None],
        ];
        let seeded = kernel
            .seed_restored_state(
                &RollingKernelState::default(),
                &entities,
                &[64, 7],
                &seeds,
                "r",
            )
            .unwrap();

        assert_eq!(seeded.states.len(), 2);
        assert_eq!(seeded.states[0].transition_count, 64);
        let TypedWindowState::Ewma(ewma) = seeded.states[0].groups[1] else {
            panic!("expected EWMA state")
        };
        assert_eq!((ewma.valid_count, ewma.value), (3, 12.5));

        assert!(
            kernel
                .seed_restored_state(&RollingKernelState::default(), &entities, &[1], &seeds, "r",)
                .is_err()
        );
        assert!(
            kernel
                .seed_restored_state(
                    &RollingKernelState::default(),
                    &entities.slice(0, 1),
                    &[1],
                    &[vec![None]],
                    "r",
                )
                .is_err()
        );
        assert!(
            kernel
                .seed_restored_state(
                    &RollingKernelState::default(),
                    &entities.slice(0, 1),
                    &[1],
                    &[vec![Some(RecurrenceSeed::Ewma(1, 1.0)), None]],
                    "r",
                )
                .is_err()
        );
        assert!(
            kernel
                .seed_restored_state(
                    &RollingKernelState::default(),
                    &entities.slice(0, 1),
                    &[1],
                    &[vec![None, Some(RecurrenceSeed::Ewma(0, 1.0))]],
                    "r",
                )
                .is_err()
        );

        let foreign = RollingKernelState {
            kernel_fingerprint: Some("foreign".to_owned()),
            ..RollingKernelState::default()
        };
        assert!(
            kernel
                .seed_restored_state(&foreign, &entities, &[1, 1], &seeds, "r")
                .is_err()
        );
    }

    #[test]
    fn canonical_order_contract_covers_batch_and_stream_boundaries() {
        let kernel = numeric_plan();
        let first = batch(vec![Some(1)], vec![Some(1)], vec!["a"], vec![Some(1.0)]);
        let first_output = kernel.open_and_fill(&first, "r").unwrap().unwrap();

        let duplicate = kernel.update_and_fill(&first_output.state, &first, "r");
        assert!(duplicate.is_err());
        assert!(
            kernel
                .prepare_stream(&first_output.state, &first, "r", None)
                .unwrap()
                .is_some()
        );

        let duplicate_within_batch = batch(
            vec![Some(1), Some(1)],
            vec![Some(1), Some(1)],
            vec!["a", "a"],
            vec![Some(1.0), Some(2.0)],
        );
        assert!(kernel.open_and_fill(&duplicate_within_batch, "r").is_err());

        let unsorted = batch(
            vec![Some(2), Some(1)],
            vec![Some(2), Some(1)],
            vec!["a", "a"],
            vec![Some(2.0), Some(1.0)],
        );
        assert!(kernel.open_and_fill(&unsorted, "r").unwrap().is_none());

        let null_time = batch(vec![None], vec![Some(1)], vec!["a"], vec![Some(1.0)]);
        assert!(kernel.open_and_fill(&null_time, "r").is_err());
        let null_sequence = batch(vec![Some(1)], vec![None], vec!["a"], vec![Some(1.0)]);
        assert!(kernel.open_and_fill(&null_sequence, "r").is_err());

        let mut general = kernel;
        general.selection = KernelSelection::General;
        assert!(general.open_and_fill(&first, "r").unwrap().is_none());
    }

    #[test]
    fn typed_rebuilds_preserve_constant_and_pair_readouts() {
        let mut numeric = Float64NumericState::new(TypedFrame::Rows(2), 70);
        let mut pairs = Float64PairState::new(TypedFrame::Rows(2), 70);
        for transition in 1_i32..=70 {
            numeric
                .update(i64::from(transition), Some(7.0), "r")
                .unwrap();
            pairs
                .update(
                    i64::from(transition),
                    Some((f64::from(transition), f64::from(transition * 2))),
                    "r",
                )
                .unwrap();
        }
        assert_eq!(
            numeric.accumulator.mean_value().to_bits(),
            7.0_f64.to_bits()
        );
        assert_eq!(
            numeric.accumulator.numeric.variance(0).to_bits(),
            0.0_f64.to_bits()
        );
        assert!(
            pairs
                .accumulator
                .family
                .covariance(pairs.accumulator.valid_count, 0)
                > 0.0
        );
    }

    #[test]
    fn primitive_state_updates_preserve_expiration_and_type_invariants() {
        let mut signed = ExactNumericState::new(TypedFrame::Rows(1), SumClass::Signed, 2);
        signed.update(1, Some(ExactValue::Signed(4)), "r").unwrap();
        signed.update(2, Some(ExactValue::Signed(-1)), "r").unwrap();
        assert!(matches!(signed.accumulator.sum, Some(SumState::Signed(-1))));

        let mut unsigned = ExactNumericState::new(TypedFrame::Duration(2), SumClass::Unsigned, 0);
        unsigned
            .update(1, Some(ExactValue::Unsigned(4)), "r")
            .unwrap();
        unsigned
            .update(3, Some(ExactValue::Unsigned(2)), "r")
            .unwrap();
        assert!(matches!(
            unsigned.accumulator.sum,
            Some(SumState::Unsigned(2))
        ));

        let mut extrema = TypedExtremaState::new(TypedFrame::Rows(2), false, 3);
        extrema
            .update(1, Some(ExtremaValue::Signed(4)), "r")
            .unwrap();
        extrema
            .update(2, Some(ExtremaValue::Signed(2)), "r")
            .unwrap();
        extrema.update(3, None, "r").unwrap();
        assert!(matches!(
            extrema.candidates.front(),
            Some((_, ExtremaValue::Signed(2)))
        ));
        assert!(
            ExtremaValue::Signed(1)
                .total_cmp(ExtremaValue::Unsigned(1))
                .is_err()
        );

        let mut ewma = TypedEwmaState::new(0.5, false);
        ewma.update(None, "r").unwrap();
        ewma.update(Some(10.0), "r").unwrap();
        ewma.update(Some(14.0), "r").unwrap();
        assert_eq!((ewma.valid_count, ewma.value), (2, 12.0));

        let mut pair = Float64PairState::new(TypedFrame::Duration(2), 0);
        pair.update(1, Some((1.0, 2.0)), "r").unwrap();
        pair.update(3, Some((3.0, 6.0)), "r").unwrap();
        assert_eq!(pair.accumulator.valid_count, 1);
    }

    #[test]
    fn accumulator_boundaries_fail_closed_without_wraparound() {
        let mut ewma = TypedEwmaState {
            alpha: 0.5,
            cumulative: false,
            valid_count: u64::MAX,
            value: 1.0,
        };
        assert!(ewma.update(Some(2.0), "r").is_err());

        let mut wrong_float = WindowAccumulator::new(SumClass::Signed);
        assert!(add_float64(&mut wrong_float, 1.0, "r").is_err());
        let mut empty_float = WindowAccumulator::new(SumClass::Float);
        assert!(remove_float64(&mut empty_float, 1.0).is_err());
        let mut wrong_remove = WindowAccumulator::new(SumClass::Signed);
        wrong_remove.valid_count = 1;
        assert!(remove_float64(&mut wrong_remove, 1.0).is_err());

        let mut signed = WindowAccumulator::new(SumClass::Signed);
        assert!(add_exact_sum(&mut signed, ExactValue::Unsigned(1), "r").is_err());
        let mut unsigned = WindowAccumulator::new(SumClass::Unsigned);
        assert!(remove_exact(&mut unsigned, ExactValue::Unsigned(1)).is_err());
        unsigned.valid_count = 1;
        assert!(remove_exact(&mut unsigned, ExactValue::Unsigned(1)).is_err());
        let mut mismatched = WindowAccumulator::new(SumClass::Signed);
        mismatched.valid_count = 1;
        assert!(remove_exact(&mut mismatched, ExactValue::Unsigned(1)).is_err());

        let mut pair = PairAccumulator {
            valid_count: u64::MAX,
            ..PairAccumulator::default()
        };
        assert!(add_pair_float64(&mut pair, 1.0, 2.0, "r").is_err());
        let mut empty_pair = PairAccumulator::default();
        assert!(empty_pair.remove_values(1.0, 2.0).is_err());
        add_pair_float64(&mut empty_pair, f64::INFINITY, f64::NEG_INFINITY, "r").unwrap();
        empty_pair
            .remove_values(f64::INFINITY, f64::NEG_INFINITY)
            .unwrap();
        assert_eq!(empty_pair.valid_count, 0);
        assert_eq!(empty_pair.finite_count, 0);
        assert_eq!((empty_pair.pos_inf_x, empty_pair.neg_inf_y), (0, 0));
    }

    #[test]
    fn typed_readouts_and_builders_enforce_state_shape_contracts() {
        let mean = TypedOutputPlan {
            group: 0,
            kind: TypedOutputKind::Statistic(Statistic::Mean),
            storage: OutputStorage::Float64,
            min_periods: 1,
            ddof: 0,
        };
        let mut numeric = Float64NumericState::new(TypedFrame::Rows(2), 2);
        numeric.update(1, Some(4.0), "r").unwrap();
        let states = vec![TypedWindowState::Numeric(numeric.clone())];

        let mut wrong_builder = DerivedBuilder::new(
            TypedOutputPlan {
                storage: OutputStorage::Count,
                ..mean
            },
            1,
        );
        assert!(wrong_builder.append(&states, &mean, "r").is_err());
        let mut out_of_bounds = DerivedBuilder::new(mean, 1);
        assert!(
            out_of_bounds
                .append(&states, &TypedOutputPlan { group: 1, ..mean }, "r")
                .is_err()
        );

        let minimum_two = TypedOutputPlan {
            min_periods: 2,
            ..mean
        };
        let mut null_builder = DerivedBuilder::new(minimum_two, 1);
        null_builder.append(&states, &minimum_two, "r").unwrap();
        assert_eq!(null_builder.finish().unwrap().null_count(), 1);

        let bad_ewma_readout = TypedFloatReadout {
            group: 0,
            kind: TypedFloatReadoutKind::Ewma,
            min_periods: 1,
            ddof: 0,
        };
        assert!(read_typed_float(&states, bad_ewma_readout).is_err());
        assert!(
            read_typed_float(
                &states,
                TypedFloatReadout {
                    group: 1,
                    ..bad_ewma_readout
                }
            )
            .is_err()
        );
        let extrema_state =
            TypedWindowState::Extrema(TypedExtremaState::new(TypedFrame::Rows(1), false, 1));
        assert!(
            read_typed_float(
                &[extrema_state],
                TypedFloatReadout {
                    group: 0,
                    kind: TypedFloatReadoutKind::Mean,
                    min_periods: 0,
                    ddof: 0,
                }
            )
            .is_err()
        );
    }

    #[test]
    fn typed_builders_reject_mismatched_accumulator_storage() {
        let mut signed = ExactNumericState::new(TypedFrame::Rows(2), SumClass::Signed, 2);
        signed.update(1, Some(ExactValue::Signed(4)), "r").unwrap();
        let signed_sum_output = TypedOutputPlan {
            group: 0,
            kind: TypedOutputKind::Statistic(Statistic::Sum),
            storage: OutputStorage::Int64,
            min_periods: 1,
            ddof: 0,
        };
        let mut signed_sum = DerivedBuilder::new(signed_sum_output, 1);
        signed_sum
            .append(&[TypedWindowState::Exact(signed)], &signed_sum_output, "r")
            .unwrap();
        assert_eq!(signed_sum.finish().unwrap().len(), 1);

        let mut wrong_extrema = TypedExtremaState::new(TypedFrame::Rows(1), false, 1);
        wrong_extrema
            .candidates
            .push_back((0, ExtremaValue::Unsigned(1)));
        assert!(append_signed_extrema(&mut Int64Builder::new(), &wrong_extrema).is_err());
        assert!(append_float_extrema(&mut Float64Builder::new(), &wrong_extrema).is_err());
        wrong_extrema.candidates.clear();
        wrong_extrema
            .candidates
            .push_back((0, ExtremaValue::Signed(1)));
        assert!(append_unsigned_extrema(&mut UInt64Builder::new(), &wrong_extrema).is_err());
    }

    #[test]
    fn typed_pair_and_float_builders_reject_invalid_output_kinds() {
        let mut numeric = Float64NumericState::new(TypedFrame::Rows(2), 2);
        numeric.update(1, Some(4.0), "r").unwrap();
        let bad_ewma_readout = TypedFloatReadout {
            group: 0,
            kind: TypedFloatReadoutKind::Ewma,
            min_periods: 1,
            ddof: 0,
        };
        let mut pair = PairAccumulator::default();
        let mut pair_builder = Float64Builder::new();
        for kind in [
            TypedOutputKind::Statistic(Statistic::Mean),
            TypedOutputKind::Ewma,
            TypedOutputKind::Difference {
                left: bad_ewma_readout,
                right: bad_ewma_readout,
            },
        ] {
            pair.valid_count = 1;
            assert!(
                append_pair(
                    &mut pair_builder,
                    &pair,
                    &TypedOutputPlan {
                        group: 0,
                        kind,
                        storage: OutputStorage::Float64,
                        min_periods: 1,
                        ddof: 0,
                    },
                )
                .is_err()
            );
        }
        pair.valid_count = 0;
        append_pair(
            &mut pair_builder,
            &pair,
            &TypedOutputPlan {
                group: 0,
                kind: TypedOutputKind::Covariance,
                storage: OutputStorage::Float64,
                min_periods: 0,
                ddof: 0,
            },
        )
        .unwrap();
        pair.valid_count = 1;
        pair.pos_inf_x = 1;
        append_pair(
            &mut pair_builder,
            &pair,
            &TypedOutputPlan {
                group: 0,
                kind: TypedOutputKind::Correlation,
                storage: OutputStorage::Float64,
                min_periods: 1,
                ddof: 0,
            },
        )
        .unwrap();

        let mut invalid_float = WindowAccumulator::new(SumClass::Signed);
        invalid_float.valid_count = 1;
        assert!(append_sum(&mut Float64Builder::new(), &invalid_float).is_err());
        assert!(
            append_float(
                &mut Float64Builder::new(),
                &numeric.accumulator,
                Statistic::Count,
                0,
            )
            .is_err()
        );
        assert!(
            append_exact_float(
                &mut Float64Builder::new(),
                &invalid_float,
                Statistic::Sum,
                0,
            )
            .is_err()
        );
    }

    #[test]
    fn typed_compilation_rejects_non_numeric_and_invalid_group_shapes() {
        let all_types = Schema::new(vec![
            Field::new("i8", DataType::Int8, true),
            Field::new("i16", DataType::Int16, true),
            Field::new("i32", DataType::Int32, true),
            Field::new("i64", DataType::Int64, true),
            Field::new("u8", DataType::UInt8, true),
            Field::new("u16", DataType::UInt16, true),
            Field::new("u32", DataType::UInt32, true),
            Field::new("u64", DataType::UInt64, true),
            Field::new("f32", DataType::Float32, true),
            Field::new("f64", DataType::Float64, true),
            Field::new("text", DataType::Utf8, true),
        ]);
        for (index, storage) in [
            OutputStorage::Int8,
            OutputStorage::Int16,
            OutputStorage::Int32,
            OutputStorage::Int64,
            OutputStorage::UInt8,
            OutputStorage::UInt16,
            OutputStorage::UInt32,
            OutputStorage::UInt64,
            OutputStorage::Float32,
            OutputStorage::Float64,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(extrema_storage(all_types.field(index).data_type()), storage);
            require_numeric_type(&all_types, index).unwrap();
        }
        assert_eq!(extrema_storage(&DataType::Utf8), OutputStorage::Value);
        assert!(require_numeric_type(&all_types, 10).is_err());
        assert!(
            compile_typed_plan(&all_types, &[], &[], &[])
                .unwrap_err()
                .contains("at least one")
        );
        assert!(
            extrema_group_input(
                &(Arc::new(UInt64Array::from(vec![1])) as ArrayRef),
                OutputStorage::Count,
                "r",
            )
            .is_err()
        );
    }
}
