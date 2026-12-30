use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashMap, hash_map::Entry},
    fmt,
    io::Cursor,
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use datafusion::arrow::{
    array::{
        Array, ArrayRef, BooleanArray, Date32Array, Date64Array, FixedSizeBinaryArray,
        Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
        LargeBinaryArray, LargeStringArray, StringArray, TimestampMicrosecondArray,
        TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array,
        UInt16Array, UInt32Array, UInt64Array,
    },
    buffer::NullBuffer,
    datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit},
    ipc::{
        convert::IpcSchemaEncoder,
        reader::FileReader,
        writer::{DictionaryTracker, FileWriter},
    },
    record_batch::RecordBatch,
};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    Batch, BatchKind, CalcFlowError, EventTime, JsonMap, Port, Result, StateHandle,
    StreamCollector, StreamOperator, StreamOperatorContext, canonical_json,
    state::{SegmentDescriptor, SegmentKind, StateInventory, StateOperation, fold_state_segments},
};

use super::checkpoint::{checkpoint_mismatch, compile_error, internal_error, state_format};
use super::{
    LateMetricDelta, OperatorMetadata, StateBudget, accumulate_late_metrics, validate_operator_name,
};
use crate::runtime::streaming::morsel_pool::{
    ManagedMorsel, MorselCost, MorselLease, execute_managed,
};

mod partitioned;
pub(crate) use partitioned::{PreparedWindowPartitioning, configure_window_partitioning};

/// Maximum number of concrete hopping-window assignments for one input row.
pub const MAX_WINDOW_OVERLAP: u64 = 1_024;

pub(crate) const WINDOW_STATE_LAYOUT_VERSION: u32 = 1;
const WINDOW_SEGMENT_LAYOUT_VERSION: u32 = 2;
const MAX_GROUP_KEY_BYTES: usize = 65_536;
const MAX_WINDOW_DELTA_SEGMENTS: usize = 32;

mod batch_parallel;
#[path = "window/kernels.rs"]
mod kernels;
mod keys;
mod periodic_slab;
mod periodic_slab_columns;
mod periodic_sum;
#[path = "window/recovery.rs"]
mod recovery;
mod sum_output;

#[cfg(test)]
use recovery::decode_state_segment;
use recovery::{decode_state_segments, validate_snapshot_metadata};

#[cfg(test)]
#[path = "window/group_tests.rs"]
mod group_tests;

#[cfg(test)]
#[path = "window/kernel_tests.rs"]
mod kernel_tests;

#[cfg(test)]
#[path = "window/key_tests.rs"]
mod key_tests;

/// Aggregate function supported by the first built-in window operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AggregateFunction {
    /// Count non-null input values.
    Count,
    /// Sum numeric input values.
    Sum,
    /// Select the minimum supported scalar.
    Min,
    /// Select the maximum supported scalar.
    Max,
    /// Compute the arithmetic mean of numeric input values.
    Avg,
}

/// One declared window aggregate and its output column name.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AggregateSpec {
    /// Aggregate function.
    pub function: AggregateFunction,
    /// Input column name.
    pub column: String,
    /// Output column name.
    pub output: String,
}

/// Fixed UTC window geometry represented in exact microseconds.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum WindowGeometry {
    /// Non-overlapping windows of one fixed size.
    Tumbling {
        /// Window size in exact microseconds.
        size_micros: u64,
    },
    /// Fixed-size windows beginning at every slide coordinate.
    Hopping {
        /// Window size in exact microseconds.
        size_micros: u64,
        /// Window slide in exact microseconds.
        slide_micros: u64,
    },
}

/// Data-only declaration of one event-time window aggregation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WindowSpec {
    /// Input timestamp column used for window assignment.
    pub event_time_column: String,
    /// Group columns in semantic declaration order.
    pub group_by: Vec<String>,
    /// Fixed tumbling or hopping geometry.
    pub geometry: WindowGeometry,
    /// Aggregates in semantic declaration order.
    pub aggregates: Vec<AggregateSpec>,
}

impl WindowSpec {
    /// Creates a tumbling-window declaration.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when the event-time column
    /// is empty or `size` is zero, non-integral in microseconds, or outside
    /// the serialized microsecond range.
    pub fn tumbling(event_time_column: &str, size: Duration) -> Result<Self> {
        let size_micros = exact_duration_micros(size, "window.geometry.size")?;
        let spec = Self {
            event_time_column: event_time_column.into(),
            group_by: Vec::new(),
            geometry: WindowGeometry::Tumbling { size_micros },
            aggregates: Vec::new(),
        };
        spec.validate_arguments()?;
        Ok(spec)
    }

    /// Creates a hopping-window declaration.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when either duration is
    /// invalid, the size is not an exact multiple of the slide, or one row
    /// would receive more than [`MAX_WINDOW_OVERLAP`] assignments.
    pub fn hopping(event_time_column: &str, size: Duration, slide: Duration) -> Result<Self> {
        let size_micros = exact_duration_micros(size, "window.geometry.size")?;
        let slide_micros = exact_duration_micros(slide, "window.geometry.slide")?;
        let spec = Self {
            event_time_column: event_time_column.into(),
            group_by: Vec::new(),
            geometry: WindowGeometry::Hopping {
                size_micros,
                slide_micros,
            },
            aggregates: Vec::new(),
        };
        spec.validate_arguments()?;
        Ok(spec)
    }

    /// Returns a declaration with the exact ordered grouping columns.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for an empty, duplicate, or
    /// reserved group name, or a collision with an aggregate output.
    pub fn group_by<I, S>(mut self, columns: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.group_by = columns.into_iter().map(Into::into).collect();
        self.validate_arguments()?;
        Ok(self)
    }

    /// Appends one aggregate in semantic declaration order.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for an empty input/output
    /// name or a duplicate, reserved, or group-column output name.
    pub fn aggregate(
        mut self,
        function: AggregateFunction,
        column: &str,
        output: &str,
    ) -> Result<Self> {
        self.aggregates.push(AggregateSpec {
            function,
            column: column.into(),
            output: output.into(),
        });
        self.validate_arguments()?;
        Ok(self)
    }

    fn validate_arguments(&self) -> Result<()> {
        if self.event_time_column.is_empty() {
            return Err(invalid_argument(
                "window.event_time_column",
                "must not be empty",
            ));
        }
        validate_geometry(self.geometry)?;

        let group_names = validate_group_names(&self.group_by)?;
        validate_aggregate_names(&self.aggregates, &group_names)
    }
}

fn validate_group_names(columns: &[String]) -> Result<BTreeSet<&String>> {
    let mut names = BTreeSet::new();
    for (index, column) in columns.iter().enumerate() {
        let field = format!("window.group_by[{index}]");
        if column.is_empty() {
            return Err(invalid_argument(&field, "must not be empty"));
        }
        if is_reserved_output(column) {
            return Err(invalid_argument(
                &field,
                "collides with a reserved window output name",
            ));
        }
        if !names.insert(column) {
            return Err(invalid_argument(
                &field,
                "duplicates an earlier group column",
            ));
        }
    }
    Ok(names)
}

fn validate_aggregate_names(
    aggregates: &[AggregateSpec],
    group_names: &BTreeSet<&String>,
) -> Result<()> {
    let mut outputs = BTreeSet::new();
    for (index, aggregate) in aggregates.iter().enumerate() {
        if aggregate.column.is_empty() {
            return Err(invalid_argument(
                &format!("window.aggregates[{index}].column"),
                "must not be empty",
            ));
        }
        let output_field = format!("window.aggregates[{index}].output");
        if aggregate.output.is_empty() {
            return Err(invalid_argument(&output_field, "must not be empty"));
        }
        if is_reserved_output(&aggregate.output) || group_names.contains(&aggregate.output) {
            return Err(invalid_argument(
                &output_field,
                "collides with a reserved or group-column output name",
            ));
        }
        if !outputs.insert(&aggregate.output) {
            return Err(invalid_argument(
                &output_field,
                "duplicates an earlier aggregate output",
            ));
        }
    }
    Ok(())
}

/// Built-in stream-only event-time window aggregation operator.
pub struct WindowAggregateOperator {
    name: String,
    spec: WindowSpec,
    input_ports: [Port; 1],
    output_ports: [Port; 1],
    compiled: CompiledWindowSpec,
    state: WindowState,
    state_budget: StateBudget,
    max_delta_segments: usize,
    #[cfg(test)]
    force_rowwise: bool,
}

#[derive(Clone)]
struct CompiledWindowSpec {
    event_time_index: usize,
    group_columns: Vec<CompiledGroupColumn>,
    aggregates: Vec<CompiledAggregate>,
    geometry: CompiledWindowGeometry,
    // True when a string min/max aggregate can grow an existing entry's
    // dynamic byte charge; numeric-only aggregates never change it.
    tracks_dynamic_bytes: bool,
    #[allow(
        dead_code,
        reason = "the M4 persistence work package records the compiled configuration hash"
    )]
    configuration_hash: String,
    state_schema_fingerprint: String,
}

#[derive(Clone)]
struct CompiledGroupColumn {
    index: usize,
    data_type: DataType,
}

#[derive(Clone)]
struct CompiledAggregate {
    input_index: usize,
    input_type: DataType,
    output_type: DataType,
}

#[derive(Clone, Copy)]
struct CompiledWindowGeometry {
    size_micros: u64,
    slide_micros: u64,
    overlap: u64,
}

type WindowMap = BTreeMap<WindowKey, AccumulatorRow>;

#[derive(Default)]
struct WindowState {
    accumulators: WindowMap,
    periodic_slab: Option<periodic_slab::PeriodicSlab>,
    slab_dirty_since_checkpoint: bool,
    accumulator_bytes: u64,
    last_input_watermark: Option<EventTime>,
    next_output_sequence: u64,
    ended: bool,
    metrics: LateMetricDelta,
    prepared_segments: Vec<PreparedStateSegment>,
    retained_inventory: StateInventory,
    retained_segments: BTreeMap<String, crate::StateSegment>,
    replace_retained_on_checkpoint: bool,
    last_checkpoint_epoch: Option<crate::Epoch>,
    pipeline_fingerprint: Option<String>,
    operator_id: Option<String>,
    // Checkpoint delta bookkeeping: keys are only marked while batches and
    // watermarks stream by; the net operations encode once per checkpoint.
    checkpoint_marks: ScratchMap<WindowKey, CheckpointMark>,
}

/// Per-key delta bookkeeping between checkpoints: `created` tracks whether
/// the key opened since the last checkpoint (so an open-close pair cancels),
/// and `closed_group_values` carries the tombstone payload of an emitted
/// close that earlier checkpoints persisted.
struct CheckpointMark {
    created: bool,
    closed_group_values: Option<Arc<[Option<ScalarValue>]>>,
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct WindowKey {
    start: EventTime,
    end: EventTime,
    stable_group_key: Arc<[u8]>,
}

#[derive(Clone)]
struct AccumulatorRow {
    group_values: Arc<[Option<ScalarValue>]>,
    aggregates: Vec<AccumulatorValue>,
}

#[derive(Clone, Debug)]
enum ScalarValue {
    Boolean(bool),
    Signed(i64),
    Unsigned(u64),
    Float32(u32),
    Float64(u64),
    String(String),
    Date32(i32),
    Date64(i64),
    Timestamp(i64),
}

#[derive(Clone)]
enum AccumulatorValue {
    Count(u64),
    SignedSum(Option<i128>),
    UnsignedSum(Option<u128>),
    FloatSum(Option<CompensatedSum>),
    Min(Option<ScalarValue>),
    Max(Option<ScalarValue>),
    SignedAverage { sum: i128, count: u64 },
    UnsignedAverage { sum: u128, count: u64 },
    FloatAverage { sum: CompensatedSum, count: u64 },
}

#[derive(Clone, Copy)]
struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    const fn new(sum: f64) -> Self {
        Self {
            sum,
            correction: 0.0,
        }
    }

    fn add(&mut self, value: f64) {
        let next = canonicalize_float(self.sum + value);
        if self.sum.is_finite() && value.is_finite() && next.is_finite() {
            let correction = if self.sum.abs() >= value.abs() {
                (self.sum - next) + value
            } else {
                (value - next) + self.sum
            };
            self.correction = canonicalize_float(self.correction + correction);
        } else {
            self.correction = 0.0;
        }
        self.sum = next;
    }

    fn total(self) -> f64 {
        canonicalize_float(self.sum + self.correction)
    }
}

#[derive(Clone)]
struct StateOperationRow {
    key: WindowKey,
    entry: AccumulatorRow,
    tombstone: bool,
}

struct WindowEncodingWork {
    operations: Vec<StateOperationRow>,
    spec: WindowSpec,
    compiled: CompiledWindowSpec,
    pipeline_fingerprint: String,
    operator_id: String,
}

impl WindowEncodingWork {
    fn run(self, lease: &MorselLease) -> Result<Option<Vec<u8>>> {
        lease.check()?;
        let bytes = encode_state_segment(
            &self.operations,
            &self.spec,
            &self.compiled,
            &self.pipeline_fingerprint,
            &self.operator_id,
        )?;
        lease.check()?;
        Ok(Some(bytes))
    }
}

struct PreparedStateSegment {
    kind: SegmentKind,
    bytes: Vec<u8>,
}

/// One pending checkpoint encoding step: either the net per-epoch delta or
/// one compaction base replacing the whole retained inventory.
enum PendingEncoding {
    Delta(Vec<StateOperationRow>),
    Base(Vec<StateOperationRow>),
    EmptyBase,
}

#[derive(Clone, Copy)]
enum PendingEncodingKind {
    Delta,
    Base,
}

impl PendingEncoding {
    fn kind(&self) -> PendingEncodingKind {
        match self {
            Self::Delta(_) => PendingEncodingKind::Delta,
            Self::Base(_) | Self::EmptyBase => PendingEncodingKind::Base,
        }
    }
}

struct PreparedSnapshotSegments {
    descriptors: Vec<SegmentDescriptor>,
    bytes: BTreeMap<String, crate::StateSegment>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WindowSnapshotMetadata {
    state_layout_version: u32,
    configuration_hash: String,
    state_schema_fingerprint: String,
    epoch: crate::Epoch,
    #[serde(deserialize_with = "deserialize_required_option")]
    pipeline_fingerprint: Option<String>,
    #[serde(deserialize_with = "deserialize_required_option")]
    operator_id: Option<String>,
    #[serde(deserialize_with = "deserialize_required_option")]
    last_input_watermark: Option<EventTime>,
    next_output_sequence: u64,
    ended: bool,
    metrics: LateMetricDelta,
    segment_inventory: Vec<SegmentDescriptor>,
}

struct WindowInputContext<'a> {
    operator_id: &'a str,
    watermark: Option<EventTime>,
    run: Option<&'a crate::RunContext>,
}
impl WindowInputContext<'_> {
    fn operator_id(&self) -> &str {
        self.operator_id
    }
    fn input_watermark(&self) -> Option<EventTime> {
        self.watermark
    }
    fn check_cancelled(&self) -> Result<()> {
        self.run.map_or(Ok(()), crate::RunContext::check_cancelled)
    }
}

struct InputBatchUpdate {
    accumulators: WindowMap,
    // Whether each key, in `accumulators` order, was new to live state.
    created: Vec<bool>,
    usage: WindowStateUsage,
    metrics: LateMetricDelta,
}

#[derive(Clone, Copy)]
struct WindowStateUsage {
    rows: u64,
    bytes: u64,
}

/// One open window of one interned batch group.
#[derive(Clone, Copy)]
struct WindowSlot {
    start: EventTime,
    end: EventTime,
    group: usize,
}

/// The interned group of one scratch entry and whether live state lacked it.
#[derive(Clone, Copy)]
struct EntryOrigin {
    group: usize,
    created: bool,
}

#[derive(Clone, Copy)]
struct CachedWindowSlot {
    start: i64,
    index: usize,
}

/// The open window assignments of one latest window start, resolved once per
/// slide interval: rows sharing a start share every assignment and, under the
/// batch-constant watermark, their late classification too.
#[derive(Default)]
struct AssignmentPlan {
    latest_start: Option<i128>,
    open: Vec<(EventTime, EventTime)>,
    late: PreparedInputMetrics,
}

type ScratchMap<K, V> = HashMap<K, V, ahash::RandomState>;

/// Columnar accumulator storage for the numeric fast path: one dense vector
/// per declared aggregate, indexed by scratch slot. Per-slot updates apply in
/// row order, so compensated float state matches the row-wise reference bit
/// for bit.
enum SlotColumn {
    Count(Vec<u64>),
    SignedSum(Vec<Option<i128>>),
    UnsignedSum(Vec<Option<u128>>),
    FloatSum(Vec<Option<CompensatedSum>>),
    Min(ExtremeColumn),
    Max(ExtremeColumn),
    SignedAverage(Vec<(i128, u64)>),
    UnsignedAverage(Vec<(u128, u64)>),
    FloatAverage(Vec<(CompensatedSum, u64)>),
}

/// Per-slot min/max witnesses. Numeric witnesses keep their native
/// representation (floats as bits) so the update loops compare without
/// scalar dispatch; other types keep the generic scalar order.
enum ExtremeColumn {
    Signed(Vec<Option<i64>>),
    Unsigned(Vec<Option<u64>>),
    Float32(Vec<Option<u32>>),
    Float64(Vec<Option<u64>>),
    Scalar(Vec<Option<ScalarValue>>),
}

impl SlotColumn {
    /// Mirrors the default accumulator `new_accumulator_row` compiles, so the
    /// aggregate matrix has one source of truth.
    fn new(default: &AccumulatorValue, input_type: &DataType) -> Self {
        match default {
            AccumulatorValue::Count(_) => Self::Count(Vec::new()),
            AccumulatorValue::SignedSum(_) => Self::SignedSum(Vec::new()),
            AccumulatorValue::UnsignedSum(_) => Self::UnsignedSum(Vec::new()),
            AccumulatorValue::FloatSum(_) => Self::FloatSum(Vec::new()),
            AccumulatorValue::Min(_) => Self::Min(ExtremeColumn::new(input_type)),
            AccumulatorValue::Max(_) => Self::Max(ExtremeColumn::new(input_type)),
            AccumulatorValue::SignedAverage { .. } => Self::SignedAverage(Vec::new()),
            AccumulatorValue::UnsignedAverage { .. } => Self::UnsignedAverage(Vec::new()),
            AccumulatorValue::FloatAverage { .. } => Self::FloatAverage(Vec::new()),
        }
    }

    /// Seeds one slot from its live-state or default accumulator; the
    /// variants match by construction against the compiled aggregate matrix.
    fn push_seeded(&mut self, value: &AccumulatorValue) {
        match (self, value) {
            (Self::Count(values), AccumulatorValue::Count(value)) => values.push(*value),
            (Self::SignedSum(values), AccumulatorValue::SignedSum(value)) => values.push(*value),
            (Self::UnsignedSum(values), AccumulatorValue::UnsignedSum(value)) => {
                values.push(*value);
            }
            (Self::FloatSum(values), AccumulatorValue::FloatSum(value)) => values.push(*value),
            (Self::Min(values), AccumulatorValue::Min(value))
            | (Self::Max(values), AccumulatorValue::Max(value)) => values.push(value.as_ref()),
            (Self::SignedAverage(values), AccumulatorValue::SignedAverage { sum, count }) => {
                values.push((*sum, *count));
            }
            (Self::UnsignedAverage(values), AccumulatorValue::UnsignedAverage { sum, count }) => {
                values.push((*sum, *count));
            }
            (Self::FloatAverage(values), AccumulatorValue::FloatAverage { sum, count }) => {
                values.push((*sum, *count));
            }
            _ => unreachable!("compiled aggregate accumulator type mismatch"),
        }
    }

    fn take(&mut self, index: usize) -> AccumulatorValue {
        match self {
            Self::Count(values) => AccumulatorValue::Count(values[index]),
            Self::SignedSum(values) => AccumulatorValue::SignedSum(values[index]),
            Self::UnsignedSum(values) => AccumulatorValue::UnsignedSum(values[index]),
            Self::FloatSum(values) => AccumulatorValue::FloatSum(values[index]),
            Self::Min(values) => AccumulatorValue::Min(values.take(index)),
            Self::Max(values) => AccumulatorValue::Max(values.take(index)),
            Self::SignedAverage(values) => {
                let (sum, count) = values[index];
                AccumulatorValue::SignedAverage { sum, count }
            }
            Self::UnsignedAverage(values) => {
                let (sum, count) = values[index];
                AccumulatorValue::UnsignedAverage { sum, count }
            }
            Self::FloatAverage(values) => {
                let (sum, count) = values[index];
                AccumulatorValue::FloatAverage { sum, count }
            }
        }
    }
}

impl ExtremeColumn {
    fn new(input_type: &DataType) -> Self {
        match input_type {
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
                Self::Signed(Vec::new())
            }
            DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
                Self::Unsigned(Vec::new())
            }
            DataType::Float32 => Self::Float32(Vec::new()),
            DataType::Float64 => Self::Float64(Vec::new()),
            _ => Self::Scalar(Vec::new()),
        }
    }

    fn push(&mut self, value: Option<&ScalarValue>) {
        match (self, value) {
            (Self::Signed(values), Some(ScalarValue::Signed(value))) => values.push(Some(*value)),
            (Self::Unsigned(values), Some(ScalarValue::Unsigned(value)))
            | (Self::Float64(values), Some(ScalarValue::Float64(value))) => {
                values.push(Some(*value));
            }
            (Self::Float32(values), Some(ScalarValue::Float32(value))) => values.push(Some(*value)),
            (Self::Signed(values), None) => values.push(None),
            (Self::Unsigned(values) | Self::Float64(values), None) => values.push(None),
            (Self::Float32(values), None) => values.push(None),
            (Self::Scalar(values), value) => values.push(value.cloned()),
            _ => unreachable!("compiled extreme scalar type mismatch"),
        }
    }

    fn take(&mut self, index: usize) -> Option<ScalarValue> {
        match self {
            Self::Signed(values) => values[index].map(ScalarValue::Signed),
            Self::Unsigned(values) => values[index].map(ScalarValue::Unsigned),
            Self::Float32(values) => values[index].map(ScalarValue::Float32),
            Self::Float64(values) => values[index].map(ScalarValue::Float64),
            Self::Scalar(values) => std::mem::take(&mut values[index]),
        }
    }
}

struct UngroupedCursor {
    group: usize,
    last_raw: Option<i64>,
    active_window: Option<(EventTime, EventTime)>,
    active_slot: Option<(usize, usize)>,
}

/// Per-batch accumulator scratch: hashed while rows stream in, then sorted
/// once into the deterministic window-key order installs and encodes observe.
struct BatchScratch<'a> {
    group_ids: ScratchMap<Arc<[u8]>, usize>,
    string_group_ids: ScratchMap<Option<&'a str>, usize>,
    integer_group_ids: ScratchMap<keys::IntegerKey, usize>,
    group_keys: Vec<Arc<[u8]>>,
    // Keyed by (window start, group); the fixed geometry determines the end.
    slots: ScratchMap<(i64, usize), usize>,
    // `slot_cache_ways` cached slots per interned group, indexed by group, so
    // distinct groups never evict each other's windows.
    slot_cache: Vec<Option<CachedWindowSlot>>,
    slot_cache_ways: usize,
    entries: Vec<(WindowKey, AccumulatorRow)>,
    origins: Vec<EntryOrigin>,
    // Columnar fast path: per-aggregate dense accumulators aligned with
    // `entries`, and the per-record (slot, row) pair buffer of pass one.
    columns: Vec<SlotColumn>,
    column_defaults: Vec<AccumulatorValue>,
    pairs: Vec<(u32, u32)>,
    // Reused by the general composite-key path, without owned row scalars.
    encoded_group: Vec<u8>,
    // Previous-row reuse: the window slide interval and the resolved groups
    // of the last row, so adjacent rows skip the division and the hash.
    assignment_cache: Option<(i128, i128)>,
    assignment_plan: AssignmentPlan,
    integer_order: keys::GroupOrder<keys::IntegerKey>,
    string_order: keys::GroupOrder<Option<&'a str>>,
    usage: WindowStateUsage,
    metrics: PreparedInputMetrics,
}

impl<'a> BatchScratch<'a> {
    fn new(usage: WindowStateUsage, overlap: u64) -> Self {
        let slot_cache_ways = match overlap {
            1 => 1,
            2 => 2,
            3 | 4 => 4,
            _ => 0,
        };
        Self {
            group_ids: ScratchMap::default(),
            string_group_ids: ScratchMap::default(),
            integer_group_ids: ScratchMap::default(),
            group_keys: Vec::new(),
            slots: ScratchMap::default(),
            slot_cache: Vec::new(),
            slot_cache_ways,
            entries: Vec::new(),
            origins: Vec::new(),
            columns: Vec::new(),
            column_defaults: Vec::new(),
            pairs: Vec::new(),
            encoded_group: Vec::new(),
            assignment_cache: None,
            assignment_plan: AssignmentPlan::default(),
            integer_order: keys::GroupOrder::default(),
            string_order: keys::GroupOrder::default(),
            usage,
            metrics: PreparedInputMetrics::default(),
        }
    }

    fn intern_empty_group(&mut self) -> usize {
        if self.group_keys.is_empty() {
            self.group_keys.push(Arc::from([]));
        }
        0
    }

    /// Borrow single string keys directly from Arrow. Canonical keys are
    /// created only for a distinct batch group. Repeated integer and
    /// string keys can reuse a verified group index without hashing.
    fn intern_group(
        &mut self,
        columns: &RecordColumns<'a>,
        row: usize,
        operator_id: &str,
        names: &[String],
    ) -> Result<usize> {
        let integer_key = keys::IntegerKey::read(columns, row);
        if let Some(key) = integer_key {
            if let Some(group) = self.integer_order.predict(key, self.group_keys.len()) {
                return Ok(group);
            }
            #[cfg(test)]
            kernel_tests::INTEGER_GROUP_LOOKUPS.with(|calls| calls.set(calls.get() + 1));
            if let Some(&group) = self.integer_group_ids.get(&key) {
                self.integer_order.remember(key, group);
                return Ok(group);
            }
        }
        let string_key = match columns.groups.as_slice() {
            [(column, _)] => column.borrowed_string(row),
            _ => BorrowedString::Other,
        };
        if let BorrowedString::Value(key) = string_key {
            if let Some(group) = self.string_order.predict(key, self.group_keys.len()) {
                return Ok(group);
            }
            #[cfg(test)]
            kernel_tests::STRING_GROUP_LOOKUPS.with(|calls| calls.set(calls.get() + 1));
            if let Some(&group) = self.string_group_ids.get(&key) {
                self.string_order.remember(key, group);
                return Ok(group);
            }
        }
        encode_group_key(columns, row, operator_id, names, &mut self.encoded_group)?;
        if integer_key.is_none()
            && matches!(string_key, BorrowedString::Other)
            && let Some(&group) = self.group_ids.get(self.encoded_group.as_slice())
        {
            return Ok(group);
        }
        let key = Arc::<[u8]>::from(self.encoded_group.as_slice());
        let group = self.group_keys.len();
        self.group_keys.push(Arc::clone(&key));
        if let Some(value) = integer_key {
            self.integer_group_ids.insert(value, group);
            self.integer_order.remember(value, group);
        } else if let BorrowedString::Value(value) = string_key {
            self.string_group_ids.insert(value, group);
            self.string_order.remember(value, group);
        } else {
            self.group_ids.insert(key, group);
        }
        Ok(group)
    }

    fn into_sorted_entries(mut self) -> Vec<(WindowKey, AccumulatorRow)> {
        let ranks = group_ranks(&self.group_keys);
        let mut order = self
            .entries
            .iter()
            .zip(&self.origins)
            .enumerate()
            .map(|(index, ((key, _), origin))| (key.start, ranks[origin.group], index))
            .collect::<Vec<_>>();
        order.sort_unstable();
        let mut entries = std::mem::take(&mut self.entries)
            .into_iter()
            .map(Some)
            .collect::<Vec<_>>();
        order
            .into_iter()
            .map(|(_, _, index)| {
                let (key, mut row) = entries[index]
                    .take()
                    .expect("every scratch entry moves once");
                if !self.columns.is_empty() {
                    row.aggregates = self
                        .columns
                        .iter_mut()
                        .map(|column| column.take(index))
                        .collect();
                }
                (key, row)
            })
            .collect()
    }

    /// Orders entries by window start and the byte rank of their group key,
    /// which matches `WindowKey` order because every window shares one size,
    /// so the sort compares integers instead of key bytes.
    fn into_update(mut self) -> InputBatchUpdate {
        let ranks = group_ranks(&self.group_keys);
        let mut order = self
            .entries
            .iter()
            .zip(&self.origins)
            .enumerate()
            .map(|(index, ((key, _), origin))| (key.start, ranks[origin.group], index))
            .collect::<Vec<_>>();
        order.sort_unstable();
        let mut entries = std::mem::take(&mut self.entries)
            .into_iter()
            .map(Some)
            .collect::<Vec<_>>();
        let (sorted, created): (Vec<_>, Vec<_>) = order
            .into_iter()
            .map(|(_, _, index)| {
                let (key, mut row) = entries[index]
                    .take()
                    .expect("every scratch entry moves once");
                if !self.columns.is_empty() {
                    row.aggregates = self
                        .columns
                        .iter_mut()
                        .map(|column| column.take(index))
                        .collect();
                }
                ((key, row), self.origins[index].created)
            })
            .unzip();
        // `created` stays aligned with map order only while the rank order
        // equals `WindowKey` order.
        debug_assert!(sorted.windows(2).all(|pair| pair[0].0 < pair[1].0));
        InputBatchUpdate {
            accumulators: sorted.into_iter().collect(),
            created,
            usage: self.usage,
            metrics: self.metrics.into_delta(),
        }
    }

    fn cached_slot(&self, (start, group): (i64, usize)) -> Option<usize> {
        let ways = self.slot_cache_ways;
        if ways == 0 {
            return None;
        }
        let matching_slot = |entry: &CachedWindowSlot| {
            #[cfg(test)]
            group_tests::CACHE_KEY_COMPARISONS.with(|calls| calls.set(calls.get() + 1));
            (entry.start == start).then_some(entry.index)
        };
        if ways == 1 {
            return matching_slot(self.slot_cache.get(group)?.as_ref()?);
        }
        let base = group * ways;
        self.slot_cache
            .get(base..base + ways)?
            .iter()
            .flatten()
            .find_map(matching_slot)
    }

    /// Caches one slot in its group's ways, replacing an empty way first and
    /// otherwise the way holding the oldest scratch slot.
    fn cache_slot(&mut self, (start, group): (i64, usize), index: usize) {
        let ways = self.slot_cache_ways;
        if ways == 0 {
            return;
        }
        let base = group * ways;
        if self.slot_cache.len() < base + ways {
            self.slot_cache.resize(base + ways, None);
        }
        let entries = &mut self.slot_cache[base..base + ways];
        let offset = entries
            .iter()
            .enumerate()
            .min_by_key(|(_, entry)| entry.map(|entry| entry.index))
            .map_or(0, |(offset, _)| offset);
        entries[offset] = Some(CachedWindowSlot { start, index });
    }
}

/// The position of every interned group key in byte order.
fn group_ranks(keys: &[Arc<[u8]>]) -> Vec<usize> {
    let mut order = (0..keys.len()).collect::<Vec<_>>();
    order.sort_unstable_by(|&left, &right| keys[left].cmp(&keys[right]));
    let mut ranks = vec![0; keys.len()];
    for (rank, group) in order.into_iter().enumerate() {
        ranks[group] = rank;
    }
    ranks
}

/// Input columns of one record, downcast once so per-row reads skip dynamic
/// type dispatch.
struct RecordColumns<'a> {
    event_time: EventTimeColumn<'a>,
    groups: Vec<(ScalarColumn<'a>, &'a DataType)>,
    aggregates: Vec<(ScalarColumn<'a>, kernels::UpdateKernel)>,
}

impl<'a> RecordColumns<'a> {
    fn new(
        record: &'a RecordBatch,
        spec: &WindowSpec,
        compiled: &'a CompiledWindowSpec,
        operator_id: &str,
    ) -> Result<Self> {
        let groups = compiled
            .group_columns
            .iter()
            .map(|column| {
                ScalarColumn::new(
                    record.column(column.index).as_ref(),
                    &column.data_type,
                    operator_id,
                )
                .map(|values| (values, &column.data_type))
            })
            .collect::<Result<_>>()?;
        let aggregates = spec
            .aggregates
            .iter()
            .zip(&compiled.aggregates)
            .map(|(aggregate, compiled)| {
                aggregate_column(record, aggregate.function, compiled, operator_id).map(|column| {
                    (
                        column,
                        kernels::select(aggregate.function, &compiled.input_type),
                    )
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            event_time: EventTimeColumn::new(record, compiled.event_time_index, operator_id)?,
            groups,
            aggregates,
        })
    }
}

/// `count` accepts any input type and only reads validity, so its column
/// stays opaque; every other aggregate reads typed scalars.
fn aggregate_column<'a>(
    record: &'a RecordBatch,
    function: AggregateFunction,
    aggregate: &CompiledAggregate,
    operator_id: &str,
) -> Result<ScalarColumn<'a>> {
    let array = record.column(aggregate.input_index).as_ref();
    if function == AggregateFunction::Count {
        return Ok(ScalarColumn::opaque(array));
    }
    ScalarColumn::new(array, &aggregate.input_type, operator_id)
}

// Stable logical prices for retained map entries and scalar slots; variable
// key and string lengths are charged separately from these fixed costs.
const WINDOW_ENTRY_BASE_BYTES: u64 = 128;
const WINDOW_GROUP_VALUE_BYTES: u64 = 64;
const WINDOW_AGGREGATE_BYTES: u64 = 64;

fn logical_length(length: usize) -> u64 {
    u64::try_from(length).unwrap_or(u64::MAX)
}

fn scalar_dynamic_bytes(value: &ScalarValue) -> u64 {
    match value {
        ScalarValue::String(value) => logical_length(value.len()),
        _ => 0,
    }
}

fn aggregate_dynamic_bytes(entry: &AccumulatorRow) -> u64 {
    entry
        .aggregates
        .iter()
        .filter_map(|aggregate| match aggregate {
            AccumulatorValue::Min(value) | AccumulatorValue::Max(value) => value.as_ref(),
            _ => None,
        })
        .map(scalar_dynamic_bytes)
        .fold(0_u64, u64::saturating_add)
}

fn window_entry_bytes(key_bytes: u64, entry: &AccumulatorRow) -> u64 {
    entry_bytes_of_parts(
        key_bytes,
        &entry.group_values,
        entry.aggregates.len(),
        aggregate_dynamic_bytes(entry),
    )
}

fn entry_bytes_of_parts(
    key_bytes: u64,
    group_values: &[Option<ScalarValue>],
    aggregate_count: usize,
    aggregate_dynamic: u64,
) -> u64 {
    let group_bytes = logical_length(group_values.len())
        .saturating_mul(WINDOW_GROUP_VALUE_BYTES)
        .saturating_add(
            group_values
                .iter()
                .flatten()
                .map(scalar_dynamic_bytes)
                .fold(0_u64, u64::saturating_add),
        );
    let aggregate_bytes = logical_length(aggregate_count)
        .saturating_mul(WINDOW_AGGREGATE_BYTES)
        .saturating_add(aggregate_dynamic);
    WINDOW_ENTRY_BASE_BYTES
        .saturating_add(key_bytes)
        .saturating_add(group_bytes)
        .saturating_add(aggregate_bytes)
}

/// Merges one batch's accumulators into live state. `append` rebuilds both
/// trees in `O(live + batch)`, which beats `batch` logarithmic inserts once
/// the batch is large relative to live state.
fn merge_accumulators(
    live: &mut BTreeMap<WindowKey, AccumulatorRow>,
    mut batch: BTreeMap<WindowKey, AccumulatorRow>,
) {
    let insert_cost =
        logical_length(batch.len()).saturating_mul(u64::from(live.len().max(2).ilog2()));
    if insert_cost >= logical_length(live.len() + batch.len()) {
        live.append(&mut batch);
    } else {
        live.extend(batch);
    }
}

/// Charges one updated accumulator against the running usage: a new key adds
/// its whole entry, an existing key replaces its previous dynamic bytes.
fn charge_accumulator(
    usage: WindowStateUsage,
    previous_dynamic_bytes: Option<u64>,
    key_bytes: u64,
    accumulator: &AccumulatorRow,
) -> Result<WindowStateUsage> {
    let Some(previous_dynamic_bytes) = previous_dynamic_bytes else {
        return Ok(WindowStateUsage {
            rows: usage.rows.saturating_add(1),
            bytes: usage
                .bytes
                .saturating_add(window_entry_bytes(key_bytes, accumulator)),
        });
    };
    let bytes = usage
        .bytes
        .checked_sub(previous_dynamic_bytes)
        .ok_or_else(|| internal_error("window accumulator charge underflowed"))?
        .saturating_add(aggregate_dynamic_bytes(accumulator));
    Ok(WindowStateUsage {
        rows: usage.rows,
        bytes,
    })
}

fn can_rebuild_marks(
    marks: &ScratchMap<WindowKey, CheckpointMark>,
    closed: usize,
    remaining: usize,
) -> bool {
    (remaining == 0 || (closed >= 256 && remaining <= closed / 8))
        && marks.len() == closed.saturating_add(remaining)
        && marks.capacity() / 2 <= marks.len()
        && marks
            .values()
            .all(|m| m.created && m.closed_group_values.is_none())
}

/// Only after delivery succeeds, fold closed keys into the checkpoint delta.
/// Each creation mark without a tombstone refers to one live or just-closed
/// key. Equal counts across all lanes then prove there are no persisted keys
/// to delete. Rebuild from the small surviving tail instead of probing every
/// closed key. Skip sparse tables left over from a larger epoch.
fn mark_closed<const N: usize>(
    marks: &mut ScratchMap<WindowKey, CheckpointMark>,
    removed: [WindowMap; N],
    live: &[&WindowMap],
) {
    let closed = removed.iter().map(WindowMap::len).sum::<usize>();
    let remaining = live.iter().map(|map| map.len()).sum::<usize>();
    if can_rebuild_marks(marks, closed, remaining) {
        marks.clear();
        for key in live.iter().flat_map(|map| map.keys()) {
            marks.insert(
                key.clone(),
                CheckpointMark {
                    created: true,
                    closed_group_values: None,
                },
            );
        }
        return;
    }
    for (key, entry) in removed.into_iter().flatten() {
        #[cfg(test)]
        tests::CLOSE_MARK_PROBES.with(|calls| calls.set(calls.get() + 1));
        match marks.entry(key) {
            Entry::Occupied(slot) if slot.get().created => {
                slot.remove();
            }
            Entry::Occupied(mut slot) => {
                slot.get_mut().closed_group_values = Some(entry.group_values);
            }
            Entry::Vacant(slot) => {
                slot.insert(CheckpointMark {
                    created: false,
                    closed_group_values: Some(entry.group_values),
                });
            }
        }
    }
}

fn window_state_usage(accumulators: &BTreeMap<WindowKey, AccumulatorRow>) -> WindowStateUsage {
    WindowStateUsage {
        rows: logical_length(accumulators.len()),
        bytes: accumulators
            .iter()
            .map(|(key, entry)| {
                window_entry_bytes(logical_length(key.stable_group_key.len()), entry)
            })
            .fold(0_u64, u64::saturating_add),
    }
}

#[derive(Default)]
struct PreparedInputMetrics {
    late_rows: u64,
    max_lateness_micros: Option<u64>,
    null_event_time_rows: u64,
}

impl PreparedInputMetrics {
    fn into_delta(self) -> LateMetricDelta {
        LateMetricDelta {
            late_rows: self.late_rows,
            affected_batches: u64::from(self.late_rows > 0),
            max_lateness_micros: self.max_lateness_micros,
            null_event_time_rows: self.null_event_time_rows,
            null_event_time_batches: u64::from(self.null_event_time_rows > 0),
        }
    }
}

impl fmt::Debug for WindowAggregateOperator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WindowAggregateOperator")
            .field("name", &self.name)
            .field("spec", &self.spec)
            .field("input_ports", &self.input_ports)
            .field("output_ports", &self.output_ports)
            .finish_non_exhaustive()
    }
}

impl WindowAggregateOperator {
    /// Compiles one window declaration against an exact Arrow input schema.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for invalid declaration
    /// fields and [`CalcFlowError::Compile`] for missing, ambiguous, or
    /// unsupported input columns and aggregate combinations.
    pub fn new(name: &str, input_schema: SchemaRef, spec: WindowSpec) -> Result<Self> {
        validate_operator_name(name)?;
        spec.validate_arguments()?;
        let configuration = configuration(&spec)?;
        let compiled = compile_spec(&input_schema, &spec, &configuration)?;
        let output_schema = output_schema(&input_schema, &spec, &compiled);
        Ok(Self {
            name: name.into(),
            spec,
            input_ports: [Port::with_schema_ref(
                "input",
                BatchKind::Table,
                true,
                Some(input_schema),
            )?],
            output_ports: [Port::with_schema_ref(
                "output",
                BatchKind::Table,
                true,
                Some(output_schema),
            )?],
            compiled,
            state: WindowState::default(),
            state_budget: StateBudget::default(),
            max_delta_segments: MAX_WINDOW_DELTA_SEGMENTS,
            #[cfg(test)]
            force_rowwise: false,
        })
    }

    /// The row-major reference path remains for aggregates whose dynamic
    /// bytes change per row (string min/max); tests can force it directly.
    fn use_rowwise_kernel(&self) -> bool {
        #[cfg(test)]
        if self.force_rowwise {
            return true;
        }
        self.compiled.tracks_dynamic_bytes
    }

    /// Overrides the retained-delta compaction threshold; soak tests use a
    /// small value so compaction across restarts is exercised in a few
    /// epochs instead of the production 32.
    #[cfg(test)]
    pub(crate) fn set_delta_compaction_threshold(&mut self, threshold: usize) {
        self.max_delta_segments = threshold;
    }

    pub(super) fn live_row_count(&self) -> usize {
        self.state.accumulators.len().saturating_add(
            self.state
                .periodic_slab
                .as_ref()
                .map_or(0, periodic_slab::PeriodicSlab::live_rows),
        )
    }

    fn mark_materialized_entries(&mut self, entries: &[(WindowKey, AccumulatorRow)]) {
        self.state.checkpoint_marks.reserve(entries.len());
        for (key, _) in entries {
            if let Some(mark) = self.state.checkpoint_marks.get_mut(key) {
                mark.closed_group_values = None;
            } else {
                self.state.checkpoint_marks.insert(
                    key.clone(),
                    CheckpointMark {
                        created: true,
                        closed_group_values: None,
                    },
                );
            }
        }
    }

    fn has_retained_segments(&self) -> bool {
        !self.state.retained_inventory.segments().is_empty()
            || !self.state.prepared_segments.is_empty()
    }

    pub(super) fn materialize_periodic_slab(&mut self, checkpointing: bool) {
        let Some(slab) = self.state.periodic_slab.take() else {
            return;
        };
        let slab_dirty = std::mem::take(&mut self.state.slab_dirty_since_checkpoint);
        let entries = slab.into_materialized();
        if checkpointing && slab_dirty && self.has_retained_segments() {
            // A previous checkpoint captured slab state directly; supersede it
            // with a clean base snapshot once fallback materializes to BTreeMap.
            self.state.replace_retained_on_checkpoint = true;
        }
        if entries.is_empty() {
            return;
        }
        if checkpointing && !self.state.replace_retained_on_checkpoint {
            self.mark_materialized_entries(&entries);
        }
        let batch: WindowMap = entries.into_iter().collect();
        merge_accumulators(&mut self.state.accumulators, batch);
    }

    /// Sets the logical row and byte limit for retained window accumulators.
    ///
    /// The default uses the JSON counter range without a smaller implicit
    /// window-count or logical-byte limit.
    /// A window stops counting once its close is emitted. Existing state must
    /// fit the replacement budget. Checkpoint segment copies and process RSS
    /// are outside this limit.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] if existing state exceeds
    /// the requested budget.
    ///
    /// # Examples
    ///
    /// ```
    /// use calc_flow::{StateBudget, WindowAggregateOperator};
    /// fn configure(operator: &mut WindowAggregateOperator) -> calc_flow::Result<()> {
    ///     operator.set_state_budget(StateBudget::new(10_000, 64 << 20)?)
    /// }
    /// ```
    pub fn set_state_budget(&mut self, budget: StateBudget) -> Result<()> {
        if !budget.allows(
            u64::try_from(self.live_row_count()).unwrap_or(u64::MAX),
            self.state.accumulator_bytes,
        ) {
            return Err(invalid_argument(
                "window.state_budget",
                "existing accumulator state exceeds the requested budget",
            ));
        }
        self.state_budget = budget;
        Ok(())
    }

    fn prepare_input_batch(
        &self,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<InputBatchUpdate> {
        self.prepare_window_input(
            batch,
            &WindowInputContext {
                operator_id: context.operator_id(),
                watermark: context.input_watermark(),
                run: None,
            },
        )
    }

    fn prepare_finite_rowwise_entries(
        &self,
        batch: &Batch,
        context: &WindowInputContext<'_>,
    ) -> Result<Vec<(WindowKey, AccumulatorRow)>> {
        let table = batch.table_payload()?;
        let mut scratch = self.new_scratch();
        for record in table.batches() {
            context.check_cancelled()?;
            let columns =
                RecordColumns::new(record, &self.spec, &self.compiled, context.operator_id())?;
            for row in 0..record.num_rows() {
                self.prepare_row(&columns, row, context, &mut scratch)?;
            }
        }
        Ok(scratch.into_sorted_entries())
    }

    fn try_finite_periodic_sum(
        &self,
        columns: &RecordColumns<'_>,
        layout: Option<&partitioned::Utf8Tiles<'_>>,
        single_batch: bool,
        context: &WindowInputContext<'_>,
    ) -> Result<Option<Vec<(WindowKey, AccumulatorRow)>>> {
        if !single_batch {
            return Ok(None);
        }
        let Some(layout) = layout else {
            return Ok(None);
        };
        Ok(self
            .periodic_sum(columns, layout, context)?
            .map(|update| update.accumulators.into_iter().collect()))
    }

    fn prepare_finite_columnar_record<'a>(
        &'a self,
        record: &'a RecordBatch,
        single_batch: bool,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'a>,
    ) -> Result<Option<Vec<(WindowKey, AccumulatorRow)>>> {
        context.check_cancelled()?;
        let columns =
            RecordColumns::new(record, &self.spec, &self.compiled, context.operator_id())?;
        let layout = group_tile_layout(&columns, self.compiled.geometry.overlap);
        if let Some(entries) =
            self.try_finite_periodic_sum(&columns, layout.as_ref(), single_batch, context)?
        {
            return Ok(Some(entries));
        }
        let mut pairs = std::mem::take(&mut scratch.pairs);
        pairs.clear();
        pairs.reserve(record.num_rows());
        self.prepare_record_slots(&columns, layout.as_ref(), context, scratch, &mut pairs)?;
        Self::update_record_slots(scratch, &columns, &pairs, context.operator_id())?;
        scratch.pairs = pairs;
        Ok(None)
    }

    fn prepare_finite_columnar_entries(
        &self,
        batch: &Batch,
        context: &WindowInputContext<'_>,
    ) -> Result<Vec<(WindowKey, AccumulatorRow)>> {
        let table = batch.table_payload()?;
        let single_batch = table.batches().len() == 1;
        let mut scratch = self.new_columnar_scratch();
        for record in table.batches() {
            if let Some(entries) =
                self.prepare_finite_columnar_record(record, single_batch, context, &mut scratch)?
            {
                return Ok(entries);
            }
        }
        Ok(scratch.into_sorted_entries())
    }

    fn prepare_finite_serial_entries(
        &self,
        batch: &Batch,
        context: &WindowInputContext<'_>,
    ) -> Result<Vec<(WindowKey, AccumulatorRow)>> {
        if self.use_rowwise_kernel() {
            return self.prepare_finite_rowwise_entries(batch, context);
        }
        self.prepare_finite_columnar_entries(batch, context)
            .or_else(|_| self.prepare_finite_rowwise_entries(batch, context))
    }

    fn prepare_window_input(
        &self,
        batch: &Batch,
        context: &WindowInputContext<'_>,
    ) -> Result<InputBatchUpdate> {
        if self.state.ended {
            return Err(operator_error(
                context.operator_id(),
                "received data after end-of-input",
            ));
        }
        if self.use_rowwise_kernel() {
            return self.prepare_input_batch_rowwise(batch, context);
        }
        // The columnar passes visit rows aggregate by aggregate, so a rejected
        // batch replays row-wise to report the reference path's first error.
        self.prepare_input_batch_columnar(batch, context)
            .or_else(|_| self.prepare_input_batch_rowwise(batch, context))
    }

    fn new_scratch<'a>(&self) -> BatchScratch<'a> {
        BatchScratch::new(
            WindowStateUsage {
                rows: logical_length(self.live_row_count()),
                bytes: self.state.accumulator_bytes,
            },
            self.compiled.geometry.overlap,
        )
    }

    fn prepare_input_batch_rowwise(
        &self,
        batch: &Batch,
        context: &WindowInputContext<'_>,
    ) -> Result<InputBatchUpdate> {
        let table = batch.table_payload()?;
        let mut scratch = self.new_scratch();
        for record in table.batches() {
            context.check_cancelled()?;
            let columns =
                RecordColumns::new(record, &self.spec, &self.compiled, context.operator_id())?;
            for row in 0..record.num_rows() {
                self.prepare_row(&columns, row, context, &mut scratch)?;
            }
        }
        Ok(scratch.into_update())
    }

    fn new_columnar_scratch<'a>(&self) -> BatchScratch<'a> {
        let mut scratch = self.new_scratch();
        scratch.column_defaults =
            new_accumulator_row(&self.spec, &self.compiled, Arc::from([])).aggregates;
        scratch.columns = scratch
            .column_defaults
            .iter()
            .zip(&self.compiled.aggregates)
            .map(|(default, compiled)| SlotColumn::new(default, &compiled.input_type))
            .collect();
        scratch
    }

    fn update_record_slots(
        scratch: &mut BatchScratch<'_>,
        columns: &RecordColumns<'_>,
        pairs: &[(u32, u32)],
        operator_id: &str,
    ) -> Result<()> {
        for (ordinal, (column, _)) in columns.aggregates.iter().enumerate() {
            kernels::update_column(&mut scratch.columns[ordinal], column, pairs).map_err(
                |message| {
                    operator_error(
                        operator_id,
                        &format!("window.aggregates[{ordinal}] update failed: {message}"),
                    )
                },
            )?;
        }
        Ok(())
    }

    /// Columnar fast path: pass one resolves each row's slots, pass two runs
    /// one tight loop per aggregate over the (slot, row) pairs.
    fn prepare_input_batch_columnar(
        &self,
        batch: &Batch,
        context: &WindowInputContext<'_>,
    ) -> Result<InputBatchUpdate> {
        let table = batch.table_payload()?;
        let single_record = table.batches().len() == 1;
        let mut scratch = self.new_columnar_scratch();
        for record in table.batches() {
            if let Some(update) =
                self.prepare_record_columnar(record, single_record, context, &mut scratch)?
            {
                return Ok(update);
            }
        }
        Ok(scratch.into_update())
    }

    fn is_ungrouped_tumbling(&self) -> bool {
        self.spec.group_by.is_empty() && self.compiled.geometry.overlap == 1
    }

    fn prepare_record_columnar<'a>(
        &'a self,
        record: &'a RecordBatch,
        single_record: bool,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'a>,
    ) -> Result<Option<InputBatchUpdate>> {
        context.check_cancelled()?;
        let columns =
            RecordColumns::new(record, &self.spec, &self.compiled, context.operator_id())?;
        if self.is_ungrouped_tumbling() {
            self.prepare_ungrouped_tumbling_record(&columns, context, scratch)?;
            return Ok(None);
        }
        let layout = group_tile_layout(&columns, self.compiled.geometry.overlap);
        if let Some(update) =
            self.try_periodic_slab(single_record, &columns, layout.as_ref(), context)?
        {
            return Ok(Some(update));
        }
        self.prepare_grouped_record_slots(&columns, layout.as_ref(), context, scratch)?;
        Ok(None)
    }

    fn try_periodic_slab(
        &self,
        single_record: bool,
        columns: &RecordColumns<'_>,
        layout: Option<&partitioned::Utf8Tiles<'_>>,
        context: &WindowInputContext<'_>,
    ) -> Result<Option<InputBatchUpdate>> {
        if !single_record {
            return Ok(None);
        }
        match layout {
            Some(layout) => self.periodic_sum(columns, layout, context),
            None => Ok(None),
        }
    }

    fn prepare_grouped_record_slots<'a>(
        &self,
        columns: &RecordColumns<'a>,
        layout: Option<&partitioned::Utf8Tiles<'_>>,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'a>,
    ) -> Result<()> {
        let mut pairs = std::mem::take(&mut scratch.pairs);
        pairs.clear();
        pairs.reserve(columns.event_time.values.len());
        self.prepare_record_slots(columns, layout, context, scratch, &mut pairs)?;
        Self::update_record_slots(scratch, columns, &pairs, context.operator_id())?;
        scratch.pairs = pairs;
        Ok(())
    }

    fn prepare_ungrouped_tumbling_record<'a>(
        &self,
        columns: &RecordColumns<'a>,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'a>,
    ) -> Result<()> {
        let mut cursor = UngroupedCursor {
            group: scratch.intern_empty_group(),
            last_raw: None,
            active_window: None,
            active_slot: None,
        };
        let rows = columns.event_time.values.len();
        for row in 0..rows {
            if row.is_multiple_of(4_096) {
                context.check_cancelled()?;
            }
            self.advance_ungrouped_streaming_row(columns, row, &mut cursor, context, scratch)?;
        }
        batch_parallel::flush_ungrouped_run(
            scratch,
            columns,
            &mut cursor.active_slot,
            rows,
            context.operator_id(),
        )
    }

    fn advance_ungrouped_streaming_row<'a>(
        &self,
        columns: &RecordColumns<'a>,
        row: usize,
        cursor: &mut UngroupedCursor,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'a>,
    ) -> Result<()> {
        let op_id = context.operator_id();
        if !columns.event_time.is_valid(row) {
            batch_parallel::flush_ungrouped_run(
                scratch,
                columns,
                &mut cursor.active_slot,
                row,
                op_id,
            )?;
            cursor.last_raw = None;
            cursor.active_window = None;
            return record_null_event_time(&mut scratch.metrics, op_id);
        }
        let raw = columns.event_time.values[row];
        if cursor.last_raw != Some(raw) {
            self.plan_ungrouped_raw_time(columns, raw, context, scratch)?;
            cursor.last_raw = Some(raw);
        }
        record_planned_late(&mut scratch.metrics, &scratch.assignment_plan, op_id)?;
        self.apply_ungrouped_open_window(columns, row, cursor, scratch, op_id)
    }

    fn plan_ungrouped_raw_time(
        &self,
        columns: &RecordColumns<'_>,
        raw: i64,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'_>,
    ) -> Result<()> {
        let op_id = context.operator_id();
        let event_time = columns
            .event_time
            .normalize(raw, op_id, &self.spec.event_time_column)?;
        #[cfg(test)]
        kernel_tests::WINDOW_START_LOOKUPS.with(|calls| calls.set(calls.get() + 1));
        let latest = latest_window_start(
            event_time,
            self.compiled.geometry,
            &mut scratch.assignment_cache,
        );
        plan_assignments(
            &mut scratch.assignment_plan,
            latest,
            self.compiled.geometry,
            context.input_watermark(),
            op_id,
        )
    }

    fn apply_ungrouped_open_window<'a>(
        &self,
        columns: &RecordColumns<'a>,
        row: usize,
        cursor: &mut UngroupedCursor,
        scratch: &mut BatchScratch<'a>,
        op_id: &str,
    ) -> Result<()> {
        let Some(&win) = scratch.assignment_plan.open.first() else {
            batch_parallel::flush_ungrouped_run(
                scratch,
                columns,
                &mut cursor.active_slot,
                row,
                op_id,
            )?;
            cursor.active_window = None;
            return Ok(());
        };
        if cursor.active_window != Some(win) {
            batch_parallel::flush_ungrouped_run(
                scratch,
                columns,
                &mut cursor.active_slot,
                row,
                op_id,
            )?;
            let slot = self.slot_index_columnar(
                scratch,
                WindowSlot {
                    start: win.0,
                    end: win.1,
                    group: cursor.group,
                },
                columns,
                row,
                op_id,
            )?;
            cursor.active_window = Some(win);
            cursor.active_slot = Some((slot, row));
        }
        Ok(())
    }

    fn prepare_record_slots<'a>(
        &self,
        columns: &RecordColumns<'a>,
        layout: Option<&partitioned::Utf8Tiles<'_>>,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'a>,
        pairs: &mut Vec<(u32, u32)>,
    ) -> Result<()> {
        use partitioned::UTF8_TILE_ROWS as TILE;

        let rows = columns.event_time.values.len();
        let Some(layout) = layout else {
            return self.prepare_slot_range(columns, 0..rows, context, scratch, pairs);
        };
        self.prepare_slot_range(columns, 0..TILE, context, scratch, pairs)?;
        let next = repeat_group_slots(columns, layout, &scratch.assignment_plan, pairs, context)?;
        self.prepare_slot_range(columns, next..rows, context, scratch, pairs)
    }

    /// Keep one resolution loop for ordinary records, the first tile and
    /// the tail. Splitting the loop can force a function call per input row.
    fn prepare_slot_range<'a>(
        &self,
        columns: &RecordColumns<'a>,
        rows: std::ops::Range<usize>,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'a>,
        pairs: &mut Vec<(u32, u32)>,
    ) -> Result<()> {
        for row in rows {
            let Some(group) = self.resolve_next_row(columns, row, context, scratch)? else {
                continue;
            };
            let pair_row = u32::try_from(row)
                .map_err(|_| internal_error("window input row index does not fit u32"))?;
            for ordinal in 0..scratch.assignment_plan.open.len() {
                let (start, end) = scratch.assignment_plan.open[ordinal];
                let slot = WindowSlot { start, end, group };
                let index =
                    self.slot_index_columnar(scratch, slot, columns, row, context.operator_id())?;
                let index = u32::try_from(index)
                    .map_err(|_| internal_error("window slot index does not fit u32"))?;
                pairs.push((index, pair_row));
            }
        }
        Ok(())
    }

    /// Resolves the next sequential row of a record under one input watermark.
    /// A repeated valid timestamp shares its preceding row's assignments.
    /// `None` means the row opens no window.
    fn resolve_next_row<'a>(
        &self,
        columns: &RecordColumns<'a>,
        row: usize,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'a>,
    ) -> Result<Option<usize>> {
        let operator_id = context.operator_id();
        let times = &columns.event_time;
        if !times.is_valid(row) {
            record_null_event_time(&mut scratch.metrics, operator_id)?;
            return Ok(None);
        }
        let raw_time = times.values[row];
        if !times.repeats_previous(row, raw_time) {
            let event_time =
                times.normalize(raw_time, operator_id, &self.spec.event_time_column)?;
            #[cfg(test)]
            kernel_tests::WINDOW_START_LOOKUPS.with(|calls| calls.set(calls.get() + 1));
            let latest_start = latest_window_start(
                event_time,
                self.compiled.geometry,
                &mut scratch.assignment_cache,
            );
            plan_assignments(
                &mut scratch.assignment_plan,
                latest_start,
                self.compiled.geometry,
                context.input_watermark(),
                operator_id,
            )?;
        }
        record_planned_late(&mut scratch.metrics, &scratch.assignment_plan, operator_id)?;
        if scratch.assignment_plan.open.is_empty() {
            return Ok(None);
        }
        scratch
            .intern_group(columns, row, operator_id, &self.spec.group_by)
            .map(Some)
    }

    /// Finds or creates the batch scratch slot for one assignment in the
    /// columnar fast path, seeding its accumulator columns from live state.
    /// Only keys new to state are charged, at creation.
    #[expect(
        clippy::inline_always,
        reason = "the sharded caller otherwise forces an outlined call per serial input row"
    )]
    #[inline(always)]
    fn slot_index_columnar(
        &self,
        scratch: &mut BatchScratch<'_>,
        slot: WindowSlot,
        columns: &RecordColumns<'_>,
        row: usize,
        operator_id: &str,
    ) -> Result<usize> {
        let slot_key = (slot.start.as_micros(), slot.group);
        if let Some(index) = scratch.cached_slot(slot_key) {
            return Ok(index);
        }
        #[cfg(test)]
        group_tests::SLOT_LOOKUPS.with(|calls| calls.set(calls.get() + 1));
        if let Some(&index) = scratch.slots.get(&slot_key) {
            scratch.cache_slot(slot_key, index);
            return Ok(index);
        }
        let key = WindowKey {
            start: slot.start,
            end: slot.end,
            stable_group_key: Arc::clone(&scratch.group_keys[slot.group]),
        };
        let existing = self.state.accumulators.get(&key);
        let group_values = match existing {
            Some(entry) => entry.group_values.clone(),
            None => columns
                .groups
                .iter()
                .map(|(column, _)| column.scalar_at(row))
                .collect(),
        };
        if existing.is_none() {
            let next = WindowStateUsage {
                rows: scratch.usage.rows.saturating_add(1),
                bytes: scratch.usage.bytes.saturating_add(entry_bytes_of_parts(
                    logical_length(key.stable_group_key.len()),
                    &group_values,
                    scratch.columns.len(),
                    0,
                )),
            };
            if !self.state_budget.allows(next.rows, next.bytes) {
                return Err(operator_error(operator_id, "window state budget exceeded"));
            }
            scratch.usage = next;
        }
        let index = scratch.entries.len();
        scratch.entries.push((
            key,
            AccumulatorRow {
                group_values,
                aggregates: Vec::new(),
            },
        ));
        scratch.origins.push(EntryOrigin {
            group: slot.group,
            created: existing.is_none(),
        });
        let seeds = existing.map_or(scratch.column_defaults.as_slice(), |entry| {
            entry.aggregates.as_slice()
        });
        for (column, seed) in scratch.columns.iter_mut().zip(seeds) {
            column.push_seeded(seed);
        }
        scratch.slots.insert(slot_key, index);
        scratch.cache_slot(slot_key, index);
        Ok(index)
    }

    fn prepare_row<'a>(
        &self,
        columns: &RecordColumns<'a>,
        row: usize,
        context: &WindowInputContext<'_>,
        scratch: &mut BatchScratch<'a>,
    ) -> Result<()> {
        let Some(group) = self.resolve_next_row(columns, row, context, scratch)? else {
            return Ok(());
        };
        for ordinal in 0..scratch.assignment_plan.open.len() {
            let (start, end) = scratch.assignment_plan.open[ordinal];
            let slot = WindowSlot { start, end, group };
            self.prepare_assignment(columns, row, slot, scratch, context.operator_id())?;
        }
        Ok(())
    }

    fn prepare_assignment(
        &self,
        columns: &RecordColumns<'_>,
        row: usize,
        slot: WindowSlot,
        scratch: &mut BatchScratch<'_>,
        operator_id: &str,
    ) -> Result<()> {
        let (index, previous_dynamic_bytes) = self.accumulator_slot(scratch, slot, columns, row);
        let (key, accumulator) = &mut scratch.entries[index];
        update_accumulators(accumulator, columns, row, &self.spec, operator_id)?;
        // An existing entry's charge only changes when a string min/max
        // payload grows; numeric aggregates keep the entry's bytes constant.
        if !self.compiled.tracks_dynamic_bytes && previous_dynamic_bytes.is_some() {
            return Ok(());
        }
        let next = charge_accumulator(
            scratch.usage,
            previous_dynamic_bytes,
            logical_length(key.stable_group_key.len()),
            accumulator,
        )?;
        if !self.state_budget.allows(next.rows, next.bytes) {
            return Err(operator_error(operator_id, "window state budget exceeded"));
        }
        scratch.usage = next;
        Ok(())
    }

    /// Finds or creates the batch scratch entry for one window slot, seeding a
    /// new entry from live state. Returns the entry index and the dynamic
    /// bytes already charged for it, or `None` when the key is new to state.
    fn accumulator_slot(
        &self,
        scratch: &mut BatchScratch<'_>,
        slot: WindowSlot,
        columns: &RecordColumns<'_>,
        row: usize,
    ) -> (usize, Option<u64>) {
        let slot_key = (slot.start.as_micros(), slot.group);
        if let Some(index) = scratch.cached_slot(slot_key) {
            return (
                index,
                Some(aggregate_dynamic_bytes(&scratch.entries[index].1)),
            );
        }
        #[cfg(test)]
        group_tests::SLOT_LOOKUPS.with(|calls| calls.set(calls.get() + 1));
        if let Some(&index) = scratch.slots.get(&slot_key) {
            scratch.cache_slot(slot_key, index);
            return (
                index,
                Some(aggregate_dynamic_bytes(&scratch.entries[index].1)),
            );
        }
        let key = WindowKey {
            start: slot.start,
            end: slot.end,
            stable_group_key: Arc::clone(&scratch.group_keys[slot.group]),
        };
        let existing = self.state.accumulators.get(&key);
        let previous_dynamic_bytes = existing.map(aggregate_dynamic_bytes);
        let entry = existing.cloned().unwrap_or_else(|| {
            let values = columns
                .groups
                .iter()
                .map(|(column, _)| column.scalar_at(row))
                .collect();
            new_accumulator_row(&self.spec, &self.compiled, values)
        });
        let index = scratch.entries.len();
        scratch.entries.push((key, entry));
        scratch.origins.push(EntryOrigin {
            group: slot.group,
            created: existing.is_none(),
        });
        scratch.slots.insert(slot_key, index);
        scratch.cache_slot(slot_key, index);
        (index, previous_dynamic_bytes)
    }

    fn observe_context(&self, context: &StreamOperatorContext<'_>) -> Result<()> {
        if self
            .state
            .pipeline_fingerprint
            .as_deref()
            .is_some_and(|value| value != context.job().fingerprint())
        {
            return Err(operator_error(
                context.operator_id(),
                "window state was used with a different pipeline fingerprint",
            ));
        }
        if self
            .state
            .operator_id
            .as_deref()
            .is_some_and(|value| value != context.operator_id())
        {
            return Err(operator_error(
                context.operator_id(),
                "window state was used with a different operator ID",
            ));
        }
        Ok(())
    }

    fn install_context_identity(&mut self, context: &StreamOperatorContext<'_>) {
        self.state
            .pipeline_fingerprint
            .get_or_insert_with(|| context.job().fingerprint().to_owned());
        self.state
            .operator_id
            .get_or_insert_with(|| context.operator_id().to_owned());
    }

    async fn encode_operations(
        &self,
        operations: Vec<StateOperationRow>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<Vec<u8>>> {
        if operations.is_empty() {
            return Ok(None);
        }
        let work = WindowEncodingWork {
            spec: self.spec.clone(),
            compiled: self.compiled.clone(),
            pipeline_fingerprint: self.state_pipeline_fingerprint()?.to_owned(),
            operator_id: self.state_operator_id()?.to_owned(),
            operations,
        };
        let rows = work.operations.len();
        execute_managed(
            context.job(),
            context.operator_id(),
            context.task_id(),
            ManagedMorsel::new(
                work,
                MorselCost {
                    rows,
                    scratch_bytes: 0,
                    output_bytes: 0,
                },
                WindowEncodingWork::run,
            ),
            |error| match error {
                CalcFlowError::InvalidArgument { ref field, .. }
                    if matches!(
                        field.as_str(),
                        "morsel.rows" | "morsel.bytes" | "morsel.count"
                    ) =>
                {
                    internal_error(format!("window state encoder admission failed: {error}"))
                }
                error => error,
            },
        )
        .await
    }

    fn encode_operations_sync(&self, operations: &[StateOperationRow]) -> Result<Vec<u8>> {
        encode_state_segment(
            operations,
            &self.spec,
            &self.compiled,
            self.state_pipeline_fingerprint()?,
            self.state_operator_id()?,
        )
    }

    fn state_pipeline_fingerprint(&self) -> Result<&str> {
        self.state
            .pipeline_fingerprint
            .as_deref()
            .ok_or_else(|| internal_error("window state is missing its pipeline fingerprint"))
    }

    fn state_operator_id(&self) -> Result<&str> {
        self.state
            .operator_id
            .as_deref()
            .ok_or_else(|| internal_error("window state is missing its operator identity"))
    }

    /// Collects the net state operations since the last checkpoint: the
    /// latest value of every touched live key plus a tombstone for every
    /// closed key that earlier checkpoints persisted. Keys created and closed
    /// inside one epoch cancel out and encode nothing.
    fn pending_operations(&self) -> Vec<StateOperationRow> {
        let mut operations = Vec::with_capacity(self.state.checkpoint_marks.len());
        for (key, mark) in &self.state.checkpoint_marks {
            if let Some(group_values) = &mark.closed_group_values {
                operations.push(StateOperationRow {
                    key: key.clone(),
                    entry: new_accumulator_row(&self.spec, &self.compiled, group_values.clone()),
                    tombstone: true,
                });
            } else if let Some(entry) = self.state.accumulators.get(key) {
                operations.push(StateOperationRow {
                    key: key.clone(),
                    entry: entry.clone(),
                    tombstone: false,
                });
            }
        }
        operations.sort_unstable_by(|left, right| left.key.cmp(&right.key));
        operations
    }

    fn compaction_due(&self, pending_operations: bool) -> Result<bool> {
        if self
            .state
            .retained_inventory
            .needs_compaction(self.max_delta_segments, crate::MAX_MANIFEST_DOCUMENT_BYTES)?
        {
            return Ok(true);
        }
        if !pending_operations {
            return Ok(false);
        }
        let retained_delta_count = self
            .state
            .retained_inventory
            .segments()
            .iter()
            .filter(|segment| segment.kind == SegmentKind::Delta)
            .count();
        let prepared_delta_count = self
            .state
            .prepared_segments
            .iter()
            .filter(|segment| segment.kind == SegmentKind::Delta)
            .count();
        Ok(retained_delta_count
            .saturating_add(prepared_delta_count)
            .saturating_add(1)
            > self.max_delta_segments)
    }

    fn plan_slab_encoding(
        &self,
        slab: &periodic_slab::PeriodicSlab,
    ) -> Result<Option<PendingEncoding>> {
        if !self.state.slab_dirty_since_checkpoint {
            return Ok(None);
        }
        let operations = slab
            .snapshot_materialized()
            .into_iter()
            .map(|(key, entry)| StateOperationRow {
                key,
                entry,
                tombstone: false,
            })
            .collect::<Vec<_>>();
        let has_prior = !self.state.retained_inventory.segments().is_empty()
            || !self.state.prepared_segments.is_empty();
        if operations.is_empty() {
            return Ok(has_prior.then_some(PendingEncoding::EmptyBase));
        }
        if !has_prior && !self.compaction_due(true)? {
            return Ok(Some(PendingEncoding::Delta(operations)));
        }
        Ok(Some(PendingEncoding::Base(operations)))
    }

    /// Plans the next checkpoint encoding: one net delta, or one compaction
    /// base covering all live accumulators once the retained delta chain
    /// grows past its threshold.
    fn plan_pending_encoding(&self) -> Result<Option<PendingEncoding>> {
        if let Some(slab) = self.state.periodic_slab.as_ref() {
            debug_assert!(self.state.accumulators.is_empty());
            return self.plan_slab_encoding(slab);
        }
        let operations = self.pending_operations();
        if operations.is_empty() && self.state.replace_retained_on_checkpoint {
            // A prepared replacement base already supersedes the inventory;
            // re-planning would re-encode the same live state at capture.
            return Ok(None);
        }
        if self.compaction_due(!operations.is_empty())? {
            let operations = self
                .state
                .accumulators
                .iter()
                .map(|(key, entry)| StateOperationRow {
                    key: key.clone(),
                    entry: entry.clone(),
                    tombstone: false,
                })
                .collect::<Vec<_>>();
            return Ok(Some(if operations.is_empty() {
                PendingEncoding::EmptyBase
            } else {
                PendingEncoding::Base(operations)
            }));
        }
        Ok((!operations.is_empty()).then_some(PendingEncoding::Delta(operations)))
    }

    /// Synchronously encodes pending operations; direct `checkpoint` callers
    /// that skipped `prepare_checkpoint_async` rely on this fallback.
    fn prepare_pending_encoding_sync(&mut self) -> Result<()> {
        let Some(encoding) = self.plan_pending_encoding()? else {
            return Ok(());
        };
        let kind = encoding.kind();
        let bytes = match encoding {
            PendingEncoding::EmptyBase => None,
            PendingEncoding::Delta(operations) | PendingEncoding::Base(operations) => {
                Some(self.encode_operations_sync(&operations)?)
            }
        };
        self.finish_pending_encoding(kind, bytes);
        Ok(())
    }

    /// Installs encoded bytes as prepared segments and clears the delta
    /// bookkeeping: the bytes now carry everything the marked keys held.
    fn finish_pending_encoding(&mut self, kind: PendingEncodingKind, bytes: Option<Vec<u8>>) {
        match kind {
            PendingEncodingKind::Delta => {
                let bytes = bytes.expect("non-empty delta operations always encode");
                self.state.prepared_segments.push(PreparedStateSegment {
                    kind: SegmentKind::Delta,
                    bytes,
                });
            }
            PendingEncodingKind::Base => {
                self.state.prepared_segments = bytes
                    .map(|bytes| {
                        vec![PreparedStateSegment {
                            kind: SegmentKind::Base,
                            bytes,
                        }]
                    })
                    .unwrap_or_default();
                self.state.replace_retained_on_checkpoint = true;
            }
        }
        self.state.checkpoint_marks.clear();
        self.state.slab_dirty_since_checkpoint = false;
    }

    /// Splits the closed prefix off the ordered state in one operation: every
    /// key with `end <= watermark` sorts before the split key because all
    /// windows share the fixed geometry (`end == start + size`).
    fn take_closed(&mut self, watermark: EventTime) -> BTreeMap<WindowKey, AccumulatorRow> {
        let Some(split) = self.closed_prefix_split_key(watermark) else {
            // Degenerate geometry arithmetic falls back to per-key extraction.
            let keys = self
                .state
                .accumulators
                .keys()
                .filter(|key| key.end <= watermark)
                .cloned()
                .collect::<Vec<_>>();
            return keys
                .iter()
                .filter_map(|key| self.state.accumulators.remove_entry(key))
                .collect();
        };
        let tail = self.state.accumulators.split_off(&split);
        debug_assert!(tail.first_key_value().is_none_or(|(key, _)| {
            key.end.as_micros() - key.start.as_micros()
                == i64::try_from(self.compiled.geometry.size_micros).unwrap()
        }));
        std::mem::replace(&mut self.state.accumulators, tail)
    }

    fn closed_prefix_split_key(&self, watermark: EventTime) -> Option<WindowKey> {
        let size = i64::try_from(self.compiled.geometry.size_micros).ok()?;
        let threshold = watermark.as_micros().checked_sub(size)?.checked_add(1)?;
        Some(WindowKey {
            start: EventTime::from_micros(threshold),
            end: EventTime::from_micros(i64::MIN),
            stable_group_key: Arc::from([]),
        })
    }

    /// A rejected emission merges the prefix back into live state. Sequences
    /// of chunks already accepted before the rejection stay consumed.
    async fn emit_closed(
        &mut self,
        closed: BTreeMap<WindowKey, AccumulatorRow>,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<BTreeMap<WindowKey, AccumulatorRow>> {
        if closed.is_empty() {
            return Ok(closed);
        }
        let closed_bytes = match self.deliver_closed(&closed, context, output).await {
            Ok(bytes) => bytes,
            Err(error) => {
                self.restore_closed_prefix(closed);
                return Err(error);
            }
        };
        // Keep the owned tree for the checkpoint and shard bookkeeping.
        // Moving every row into another full-size allocation is unnecessary.
        let released = closed_bytes.unwrap_or_else(|| window_state_usage(&closed).bytes);
        self.state.accumulator_bytes = self.state.accumulator_bytes.saturating_sub(released);
        Ok(closed)
    }

    async fn deliver_closed(
        &mut self,
        closed: &BTreeMap<WindowKey, AccumulatorRow>,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<Option<u64>> {
        let id = context.operator_id();
        let budget = context.output_budget();
        if let Some(plan) = sum_output::plan(self, closed.iter(), budget) {
            self.deliver_sum_chunks(plan.chunks, closed.iter(), id, output)
                .await?;
            return Ok(Some(plan.closed_bytes));
        }
        let schema = self.output_ports[0]
            .schema()
            .expect("window output always has an exact schema");
        let record = build_output_record(closed, &self.spec, &self.compiled, schema, id)?;
        let batches = chunk_output_record(&record, id, self.state.next_output_sequence, budget)?;
        self.emit_chunks(batches, output).await?;
        Ok(None)
    }

    async fn deliver_sum_chunks<'a>(
        &mut self,
        chunks: Vec<sum_output::Chunk>,
        mut entries: impl Iterator<Item = (&'a WindowKey, &'a AccumulatorRow)> + Send,
        id: &str,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        super::output_chunk::validate_output_sequence_range(
            id,
            self.state.next_output_sequence,
            chunks.len(),
        )?;
        let schema = self.output_ports[0]
            .schema()
            .expect("window output always has an exact schema");
        for chunk in chunks {
            let batch = chunk.build(&mut entries, schema, id, self.state.next_output_sequence)?;
            output.emit("output", batch).await?;
            self.state.next_output_sequence += 1;
        }
        Ok(())
    }

    /// Merges an un-emitted closed prefix back into live state, restoring the
    /// exact pre-close contents.
    fn restore_closed_prefix(&mut self, mut closed: BTreeMap<WindowKey, AccumulatorRow>) {
        closed.append(&mut self.state.accumulators);
        self.state.accumulators = closed;
    }

    async fn emit_chunks(
        &mut self,
        batches: Vec<Batch>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        for batch in batches {
            output.emit("output", batch).await?;
            self.state.next_output_sequence = self
                .state
                .next_output_sequence
                .checked_add(1)
                .expect("all output sequences were prevalidated");
        }
        Ok(())
    }
}

/// Splits one window output record into edge-budget-sized messages via the
/// shared operator chunker.
fn chunk_output_record(
    record: &RecordBatch,
    operator_id: &str,
    first_sequence: u64,
    budget: crate::EdgeBudget,
) -> Result<Vec<Batch>> {
    super::output_chunk::chunk_output_record(
        record,
        operator_id,
        first_sequence,
        budget,
        super::output_chunk::OutputChunkErrors::WINDOW,
    )
}

impl OperatorMetadata for WindowAggregateOperator {
    fn name(&self) -> &str {
        &self.name
    }

    fn input_ports(&self) -> &[Port] {
        &self.input_ports
    }

    fn output_ports(&self) -> &[Port] {
        &self.output_ports
    }

    fn configuration(&self) -> JsonMap {
        configuration(&self.spec).expect("validated window configuration remains serializable")
    }
}

#[async_trait]
impl super::BatchOperator for WindowAggregateOperator {
    async fn process(
        &mut self,
        inputs: &BTreeMap<String, Batch>,
        context: &super::BatchOperatorContext<'_>,
    ) -> Result<BTreeMap<String, Batch>> {
        context.run.check_cancelled()?;
        if inputs.len() != 1 {
            return Err(operator_error(
                &self.name,
                "window requires exactly one input",
            ));
        }
        let batch = inputs
            .get("input")
            .ok_or_else(|| operator_error(&self.name, "missing input"))?;
        if batch.table_payload()?.schema() != self.input_ports[0].schema().expect("exact input") {
            return Err(operator_error(&self.name, "window input schema mismatch"));
        }
        let mut fresh = Self::new(
            &self.name,
            batch.table_payload()?.schema().clone(),
            self.spec.clone(),
        )?;
        fresh.state_budget = self.state_budget;
        let entries = batch_parallel::prepare_finite_entries(
            &fresh,
            batch,
            &WindowInputContext {
                operator_id: &self.name,
                watermark: None,
                run: Some(context.run),
            },
        )?;
        let record = build_output_record_slice(
            &entries,
            &self.spec,
            &self.compiled,
            self.output_ports[0].schema().expect("exact output"),
            &self.name,
        )?;
        context.run.check_cancelled()?;
        let mut records = Vec::new();
        crate::datafusion::push_bounded_sql_batch(
            &mut records,
            &mut 0,
            &mut 0,
            record,
            crate::datafusion::MAX_SQL_RESULT_ROWS,
            crate::datafusion::MAX_SQL_RESULT_BYTES,
        )?;
        let output = Batch::table(
            records,
            crate::BatchMetadata::new(&self.name, 0, BTreeMap::new())?,
        )?;
        Ok(BTreeMap::from([("output".into(), output)]))
    }
}

#[async_trait]
impl StreamOperator for WindowAggregateOperator {
    async fn process_data(
        &mut self,
        ingress: &str,
        batch: Batch,
        context: &StreamOperatorContext<'_>,
        _output: &mut dyn StreamCollector,
    ) -> Result<()> {
        self.validate_process_input(ingress, &batch, context)?;
        if self.state.ended {
            return Err(operator_error(
                context.operator_id(),
                "received data after end-of-input",
            ));
        }
        if self.try_periodic_slab_batch(&batch, context).await? {
            return Ok(());
        }
        self.materialize_periodic_slab(context.job().checkpointing());
        let update = self.prepare_input_batch(&batch, context)?;
        let next_metrics = accumulate_late_metrics(self.state.metrics, update.metrics)?;
        context.record_window_metrics(
            update.metrics.late_rows,
            update.metrics.max_lateness_micros,
            update.metrics.null_event_time_rows,
        )?;
        self.install_input_update(update, next_metrics, context.job().checkpointing(), context);
        Ok(())
    }

    async fn on_watermark(
        &mut self,
        watermark: EventTime,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        self.observe_context(context)?;
        if self
            .state
            .last_input_watermark
            .is_some_and(|previous| watermark <= previous)
        {
            return Err(operator_error(
                context.operator_id(),
                "input watermark did not advance strictly",
            ));
        }
        if self.state.periodic_slab.is_some() {
            match self
                .emit_slab_closed(Some(watermark), context, output)
                .await?
            {
                periodic_slab::SlabEmitOutcome::Emitted => {
                    self.install_context_identity(context);
                    self.state.last_input_watermark = Some(watermark);
                    return Ok(());
                }
                periodic_slab::SlabEmitOutcome::NeedsMaterialize => {
                    self.materialize_periodic_slab(context.job().checkpointing());
                }
            }
        }
        let closed = self.take_closed(watermark);
        let removed = self.emit_closed(closed, context, output).await?;
        if context.job().checkpointing() {
            mark_closed(
                &mut self.state.checkpoint_marks,
                [removed],
                &[&self.state.accumulators],
            );
        }
        self.install_context_identity(context);
        self.state.last_input_watermark = Some(watermark);
        Ok(())
    }

    async fn on_end(
        &mut self,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        self.observe_context(context)?;
        if self.state.ended {
            return Ok(());
        }
        if self.state.periodic_slab.is_some() {
            match self.emit_slab_closed(None, context, output).await? {
                periodic_slab::SlabEmitOutcome::Emitted => {
                    self.install_context_identity(context);
                    self.state.ended = true;
                    return Ok(());
                }
                periodic_slab::SlabEmitOutcome::NeedsMaterialize => {
                    self.materialize_periodic_slab(context.job().checkpointing());
                }
            }
        }
        let closed = std::mem::take(&mut self.state.accumulators);
        let removed = self.emit_closed(closed, context, output).await?;
        if context.job().checkpointing() {
            mark_closed(
                &mut self.state.checkpoint_marks,
                [removed],
                &[&self.state.accumulators],
            );
        }
        self.install_context_identity(context);
        self.state.ended = true;
        Ok(())
    }

    async fn prepare_checkpoint_async(
        &mut self,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        context.check_cancelled()?;
        if !context.job().checkpointing() {
            return Ok(());
        }
        self.install_context_identity(context);
        let Some(encoding) = self.plan_pending_encoding()? else {
            return Ok(());
        };
        let kind = encoding.kind();
        let bytes = match encoding {
            PendingEncoding::EmptyBase => None,
            PendingEncoding::Delta(operations) | PendingEncoding::Base(operations) => {
                self.encode_operations(operations, context).await?
            }
        };
        self.finish_pending_encoding(kind, bytes);
        Ok(())
    }

    fn checkpoint(&mut self, epoch: crate::Epoch) -> Result<crate::OperatorStateSnapshot> {
        if self
            .state
            .last_checkpoint_epoch
            .is_some_and(|previous| epoch <= previous)
        {
            return Err(checkpoint_mismatch(
                "window checkpoint epoch did not advance strictly",
            ));
        }
        self.prepare_pending_encoding_sync()?;
        let prepared = self.prepare_snapshot_segments(epoch)?;
        let retained_inventory = self.next_snapshot_inventory(prepared.descriptors)?;
        let retained_segments = self.next_snapshot_segments(&retained_inventory, prepared.bytes)?;
        let metadata = WindowSnapshotMetadata {
            state_layout_version: WINDOW_SEGMENT_LAYOUT_VERSION,
            configuration_hash: self.compiled.configuration_hash.clone(),
            state_schema_fingerprint: self.compiled.state_schema_fingerprint.clone(),
            epoch,
            pipeline_fingerprint: self.state.pipeline_fingerprint.clone(),
            operator_id: self.state.operator_id.clone(),
            last_input_watermark: self.state.last_input_watermark,
            next_output_sequence: self.state.next_output_sequence,
            ended: self.state.ended,
            metrics: self.state.metrics,
            segment_inventory: retained_inventory.segments().to_vec(),
        };
        let Value::Object(inline_metadata) =
            serde_json::to_value(metadata).map_err(|error| format_error(&error))?
        else {
            return Err(internal_error(
                "window snapshot metadata did not serialize as an object",
            ));
        };
        self.state.prepared_segments.clear();
        self.state.retained_inventory = retained_inventory;
        self.state.retained_segments = retained_segments.clone();
        self.state.replace_retained_on_checkpoint = false;
        self.state.last_checkpoint_epoch = Some(epoch);
        Ok(crate::OperatorStateSnapshot {
            inline_metadata: inline_metadata.into_iter().collect(),
            segments: retained_segments,
        })
    }

    fn restore(&mut self, snapshot: &crate::OperatorStateSnapshot) -> Result<()> {
        self.restore_snapshot(snapshot, Self::decode_snapshot_segments)
    }

    fn reset(&mut self) -> Result<()> {
        self.state = WindowState::default();
        Ok(())
    }
}

impl WindowAggregateOperator {
    fn restore_snapshot(
        &mut self,
        snapshot: &crate::OperatorStateSnapshot,
        decode: impl FnOnce(
            &Self,
            &crate::OperatorStateSnapshot,
            &WindowSnapshotMetadata,
        ) -> Result<BTreeMap<WindowKey, AccumulatorRow>>,
    ) -> Result<()> {
        if snapshot.inline_metadata.is_empty() && snapshot.segments.is_empty() {
            return self.reset();
        }
        let metadata = parse_snapshot_metadata(snapshot)?;
        let inventory =
            validate_snapshot_metadata(&metadata, &self.spec, &self.compiled, snapshot)?;
        let decoded = decode(self, snapshot, &metadata)?;
        self.install_restored_state(metadata, inventory, snapshot.segments.clone(), decoded)
    }

    fn prepare_snapshot_segments(&self, epoch: crate::Epoch) -> Result<PreparedSnapshotSegments> {
        let mut descriptors = Vec::with_capacity(self.state.prepared_segments.len());
        let mut segments = BTreeMap::new();
        for (ordinal, segment) in self.state.prepared_segments.iter().enumerate() {
            let kind = match segment.kind {
                SegmentKind::Base => "base",
                SegmentKind::Delta => "delta",
            };
            let segment_id = format!("{kind}-{:020}-{ordinal:08}", epoch.as_u64());
            // One shared allocation and one digest serve both the snapshot and
            // the manifest descriptor; nothing re-encodes or re-hashes here.
            let snapshot_segment = crate::StateSegment::new(segment.bytes.clone());
            let descriptor = self.snapshot_segment_descriptor(
                epoch,
                &segment_id,
                segment.kind,
                &snapshot_segment,
            )?;
            descriptors.push(descriptor);
            segments.insert(segment_id, snapshot_segment);
        }
        Ok(PreparedSnapshotSegments {
            descriptors,
            bytes: segments,
        })
    }

    fn snapshot_segment_descriptor(
        &self,
        epoch: crate::Epoch,
        segment_id: &str,
        kind: SegmentKind,
        segment: &crate::StateSegment,
    ) -> Result<SegmentDescriptor> {
        let operator_id = self.state.operator_id.as_deref().ok_or_else(|| {
            checkpoint_mismatch("window segment is missing its operator identity")
        })?;
        let relative_path = format!(
            "committed/{operator_id}/{:020}-{segment_id}.arrow",
            epoch.as_u64()
        );
        let byte_len = u64::try_from(segment.bytes().len())
            .map_err(|_| internal_error("window segment length does not fit u64"))?;
        Ok(SegmentDescriptor {
            kind,
            state_layout_version: WINDOW_SEGMENT_LAYOUT_VERSION,
            schema_fingerprint: self.compiled.state_schema_fingerprint.clone(),
            handle: StateHandle::new(
                operator_id,
                epoch,
                segment_id,
                &relative_path,
                byte_len,
                segment.sha256(),
            )?,
        })
    }

    fn next_snapshot_inventory(
        &self,
        new_descriptors: Vec<SegmentDescriptor>,
    ) -> Result<StateInventory> {
        if !self.state.replace_retained_on_checkpoint {
            let mut retained = self.state.retained_inventory.segments().to_vec();
            retained.extend(new_descriptors);
            return StateInventory::new(retained);
        }
        let Some((base, later)) = new_descriptors.split_first() else {
            return Ok(StateInventory::default());
        };
        if base.kind != SegmentKind::Base {
            return StateInventory::new(new_descriptors);
        }
        if self
            .state
            .retained_inventory
            .segments()
            .first()
            .is_some_and(|retained| {
                retained.state_layout_version != base.state_layout_version
                    || retained.schema_fingerprint != base.schema_fingerprint
            })
        {
            return StateInventory::new(new_descriptors);
        }
        let replacement = self
            .state
            .retained_inventory
            .replacement_after_full_compaction(base.clone())?;
        let mut retained = replacement.segments().to_vec();
        retained.extend_from_slice(later);
        StateInventory::new(retained)
    }

    fn next_snapshot_segments(
        &self,
        inventory: &StateInventory,
        new_segments: BTreeMap<String, crate::StateSegment>,
    ) -> Result<BTreeMap<String, crate::StateSegment>> {
        let mut retained = if self.state.replace_retained_on_checkpoint {
            BTreeMap::new()
        } else {
            self.state.retained_segments.clone()
        };
        for (segment_id, segment) in new_segments {
            if retained.insert(segment_id, segment).is_some() {
                return Err(checkpoint_mismatch(
                    "window checkpoint produced a duplicate segment ID",
                ));
            }
        }
        let expected_ids = inventory
            .segments()
            .iter()
            .map(|descriptor| descriptor.handle.segment_id())
            .collect::<Vec<_>>();
        let actual_ids = retained.keys().map(String::as_str).collect::<Vec<_>>();
        if expected_ids != actual_ids {
            return Err(checkpoint_mismatch(
                "window checkpoint segment data does not match its inventory",
            ));
        }
        Ok(retained)
    }

    fn validate_process_input(
        &self,
        ingress: &str,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        if ingress != "input" {
            return Err(CalcFlowError::Operator {
                node_id: self.name.clone(),
                message: format!("unknown ingress {ingress:?}; expected \"input\""),
            });
        }
        self.input_ports[0].validate(batch, &format!("{}.input", self.name))?;
        self.observe_context(context)
    }

    fn install_input_update(
        &mut self,
        update: InputBatchUpdate,
        next_metrics: LateMetricDelta,
        checkpointing: bool,
        context: &StreamOperatorContext<'_>,
    ) {
        self.install_context_identity(context);
        self.state.metrics = next_metrics;
        self.state.accumulator_bytes = update.usage.bytes;
        let InputBatchUpdate {
            accumulators,
            created,
            ..
        } = update;
        debug_assert_eq!(accumulators.len(), created.len());
        if checkpointing {
            self.mark_checkpoint_updates(&accumulators, &created);
        }
        merge_accumulators(&mut self.state.accumulators, accumulators);
    }

    fn mark_checkpoint_updates(
        &mut self,
        accumulators: &BTreeMap<WindowKey, AccumulatorRow>,
        created: &[bool],
    ) {
        self.state.checkpoint_marks.reserve(accumulators.len());
        for (key, &created) in accumulators.keys().zip(created) {
            if let Some(mark) = self.state.checkpoint_marks.get_mut(key) {
                // A persisted close re-opened by a lagging watermark owes its latest value.
                mark.closed_group_values = None;
                continue;
            }
            self.state.checkpoint_marks.insert(
                key.clone(),
                CheckpointMark {
                    created,
                    closed_group_values: None,
                },
            );
        }
    }

    fn decode_snapshot_segments(
        &self,
        snapshot: &crate::OperatorStateSnapshot,
        metadata: &WindowSnapshotMetadata,
    ) -> Result<BTreeMap<WindowKey, AccumulatorRow>> {
        let segments = snapshot_segments(snapshot, &metadata.segment_inventory)?;
        let spec = self.spec.clone();
        let compiled = self.compiled.clone();
        let pipeline_fingerprint = metadata.pipeline_fingerprint.clone();
        let operator_id = metadata.operator_id.clone();
        std::thread::spawn(move || {
            decode_state_segments(
                &segments,
                &spec,
                &compiled,
                pipeline_fingerprint.as_deref(),
                operator_id.as_deref(),
            )
        })
        .join()
        .map_err(|_| internal_error("window state decoder worker panicked"))?
    }

    fn install_restored_state(
        &mut self,
        metadata: WindowSnapshotMetadata,
        inventory: StateInventory,
        retained_segments: BTreeMap<String, crate::StateSegment>,
        decoded: BTreeMap<WindowKey, AccumulatorRow>,
    ) -> Result<()> {
        let usage = window_state_usage(&decoded);
        if !self.state_budget.allows(usage.rows, usage.bytes) {
            return Err(checkpoint_mismatch("window state budget exceeded"));
        }
        let migrate_legacy = metadata.state_layout_version == WINDOW_STATE_LAYOUT_VERSION;
        let prepared_segments = if migrate_legacy && !decoded.is_empty() {
            let pipeline_fingerprint =
                metadata.pipeline_fingerprint.as_deref().ok_or_else(|| {
                    checkpoint_mismatch("window legacy state is missing its pipeline fingerprint")
                })?;
            let operator_id = metadata.operator_id.as_deref().ok_or_else(|| {
                checkpoint_mismatch("window legacy state is missing its operator ID")
            })?;
            let operations = decoded
                .iter()
                .map(|(key, entry)| StateOperationRow {
                    key: key.clone(),
                    entry: entry.clone(),
                    tombstone: false,
                })
                .collect::<Vec<_>>();
            vec![PreparedStateSegment {
                kind: SegmentKind::Base,
                bytes: encode_state_segment(
                    &operations,
                    &self.spec,
                    &self.compiled,
                    pipeline_fingerprint,
                    operator_id,
                )?,
            }]
        } else {
            Vec::new()
        };
        self.state = WindowState {
            accumulators: decoded,
            periodic_slab: None,
            slab_dirty_since_checkpoint: false,
            accumulator_bytes: usage.bytes,
            last_input_watermark: metadata.last_input_watermark,
            next_output_sequence: metadata.next_output_sequence,
            ended: metadata.ended,
            metrics: metadata.metrics,
            retained_inventory: inventory,
            retained_segments,
            prepared_segments,
            replace_retained_on_checkpoint: migrate_legacy,
            last_checkpoint_epoch: Some(metadata.epoch),
            pipeline_fingerprint: metadata.pipeline_fingerprint,
            operator_id: metadata.operator_id,
            // The restored content is exactly what durable checkpoints
            // persist, so no operation is pending afterwards.
            checkpoint_marks: HashMap::default(),
        };
        Ok(())
    }
}

fn parse_snapshot_metadata(
    snapshot: &crate::OperatorStateSnapshot,
) -> Result<WindowSnapshotMetadata> {
    serde_json::from_value::<WindowSnapshotMetadata>(Value::Object(
        snapshot.inline_metadata.clone().into_iter().collect(),
    ))
    .map_err(|error| format_error(&error))
}

fn snapshot_segments(
    snapshot: &crate::OperatorStateSnapshot,
    inventory: &[SegmentDescriptor],
) -> Result<Vec<(u32, Arc<Vec<u8>>)>> {
    inventory
        .iter()
        .map(|descriptor| {
            let segment_id = descriptor.handle.segment_id();
            let segment = snapshot.segments.get(segment_id).ok_or_else(|| {
                checkpoint_mismatch(format!("window snapshot is missing segment {segment_id:?}"))
            })?;
            validate_snapshot_segment_bytes(descriptor, segment.bytes())?;
            Ok((descriptor.state_layout_version, segment.bytes_arc()))
        })
        .collect()
}

fn validate_snapshot_segment_bytes(descriptor: &SegmentDescriptor, bytes: &[u8]) -> Result<()> {
    if u64::try_from(bytes.len()).ok() != Some(descriptor.handle.byte_len()) {
        return Err(checkpoint_mismatch(
            "window snapshot segment byte length does not match its handle",
        ));
    }
    if hex::encode(Sha256::digest(bytes)) != descriptor.handle.sha256() {
        return Err(checkpoint_mismatch(
            "window snapshot segment checksum does not match its handle",
        ));
    }
    Ok(())
}

fn record_null_event_time(metrics: &mut PreparedInputMetrics, operator_id: &str) -> Result<()> {
    metrics.null_event_time_rows = metrics
        .null_event_time_rows
        .checked_add(1)
        .ok_or_else(|| operator_error(operator_id, "null event-time row counter overflowed"))?;
    Ok(())
}

fn group_tile_layout<'a>(
    columns: &RecordColumns<'a>,
    overlap: u64,
) -> Option<partitioned::Utf8Tiles<'a>> {
    let [(key, _)] = columns.groups.as_slice() else {
        return None;
    };
    let TypedValues::Utf8(keys) = key.values else {
        return None;
    };
    if overlap != 1
        || columns.event_time.unit != TimeUnit::Microsecond
        || columns.event_time.nulls.is_some()
        || u32::try_from(keys.len()).is_err()
    {
        return None;
    }
    partitioned::Utf8Tiles::new(
        keys,
        #[cfg(test)]
        None,
    )
}

/// Reuse the first tile's resolved slots only for an identical key layout
/// entirely inside one open tumbling window. The aggregate kernels still
/// consume each original row in order. Resume ordinary resolution at the
/// first differing tile, including any partial tail.
fn repeat_group_slots(
    columns: &RecordColumns<'_>,
    layout: &partitioned::Utf8Tiles<'_>,
    plan: &AssignmentPlan,
    pairs: &mut Vec<(u32, u32)>,
    context: &WindowInputContext<'_>,
) -> Result<usize> {
    use partitioned::UTF8_TILE_ROWS as TILE;

    #[cfg(test)]
    kernel_tests::GROUP_TILE_ATTEMPTS.with(|calls| calls.set(calls.get() + 1));
    let &[(start, end)] = plan.open.as_slice() else {
        return Ok(TILE);
    };
    if pairs.len() != TILE {
        return Ok(TILE);
    }
    let window = start.as_micros()..end.as_micros();
    let mut next = TILE;
    for (index, chunk) in columns.event_time.values.chunks_exact(TILE).enumerate() {
        context.check_cancelled()?;
        if !chunk.iter().all(|time| window.contains(time)) {
            break;
        }
        if index == 0 {
            continue;
        }
        if !layout.matches(next) {
            break;
        }
        for offset in 0..TILE {
            let row = u32::try_from(next + offset).expect("record length fits u32");
            pairs.push((pairs[offset].0, row));
        }
        next += TILE;
    }
    Ok(next)
}

/// Resolves the open assignments and late metrics of `latest_start` unless
/// the plan already holds them; the watermark is constant for one batch.
fn plan_assignments(
    plan: &mut AssignmentPlan,
    latest_start: i128,
    geometry: CompiledWindowGeometry,
    watermark: Option<EventTime>,
    operator_id: &str,
) -> Result<()> {
    if plan.latest_start == Some(latest_start) {
        return Ok(());
    }
    plan.latest_start = None;
    plan.open.clear();
    plan.late = PreparedInputMetrics::default();
    let assignments = assignments_from_latest(latest_start, geometry)
        .map_err(|message| operator_error(operator_id, &message))?;
    for (start, end) in assignments {
        if let Some(closing_watermark) = watermark.filter(|value| end <= *value) {
            record_late_assignment(&mut plan.late, closing_watermark, end, operator_id)?;
        } else {
            plan.open.push((start, end));
        }
    }
    plan.latest_start = Some(latest_start);
    Ok(())
}

/// Adds one row's planned late assignments to the batch metrics.
fn record_planned_late(
    metrics: &mut PreparedInputMetrics,
    plan: &AssignmentPlan,
    operator_id: &str,
) -> Result<()> {
    if plan.late.late_rows == 0 {
        return Ok(());
    }
    metrics.late_rows = metrics
        .late_rows
        .checked_add(plan.late.late_rows)
        .ok_or_else(|| operator_error(operator_id, "late row counter overflowed"))?;
    metrics.max_lateness_micros = metrics
        .max_lateness_micros
        .max(plan.late.max_lateness_micros);
    Ok(())
}

fn record_late_assignment(
    metrics: &mut PreparedInputMetrics,
    watermark: EventTime,
    end: EventTime,
    operator_id: &str,
) -> Result<()> {
    metrics.late_rows = metrics
        .late_rows
        .checked_add(1)
        .ok_or_else(|| operator_error(operator_id, "late row counter overflowed"))?;
    let lateness =
        u64::try_from(i128::from(watermark.as_micros()) - i128::from(end.as_micros()))
            .map_err(|_| operator_error(operator_id, "late assignment distance overflowed"))?;
    metrics.max_lateness_micros = Some(
        metrics
            .max_lateness_micros
            .map_or(lateness, |maximum| maximum.max(lateness)),
    );
    Ok(())
}

/// The event-time column downcast once per record; every supported unit
/// stores `i64` values.
struct EventTimeColumn<'a> {
    nulls: Option<&'a NullBuffer>,
    unit: TimeUnit,
    values: &'a [i64],
}

impl<'a> EventTimeColumn<'a> {
    fn new(record: &'a RecordBatch, index: usize, operator_id: &str) -> Result<Self> {
        let array = record.column(index).as_ref();
        let data_type = record.schema_ref().field(index).data_type();
        let unit = match data_type {
            DataType::Timestamp(TimeUnit::Second, timezone) => {
                validate_event_time_timezone(timezone.as_deref(), operator_id)?;
                TimeUnit::Second
            }
            DataType::Timestamp(TimeUnit::Millisecond, timezone) => {
                validate_event_time_timezone(timezone.as_deref(), operator_id)?;
                TimeUnit::Millisecond
            }
            DataType::Timestamp(TimeUnit::Microsecond, timezone) => {
                validate_event_time_timezone(timezone.as_deref(), operator_id)?;
                TimeUnit::Microsecond
            }
            DataType::Timestamp(TimeUnit::Nanosecond, timezone) => {
                validate_event_time_timezone(timezone.as_deref(), operator_id)?;
                TimeUnit::Nanosecond
            }
            _ => {
                return Err(operator_error(
                    operator_id,
                    "compiled event-time column is not a timestamp",
                ));
            }
        };
        let values = match unit {
            TimeUnit::Second => downcast_array::<TimestampSecondArray>(
                array,
                operator_id,
                "event-time timestamp(second)",
            )
            .map(|array| array.values().as_ref()),
            TimeUnit::Millisecond => downcast_array::<TimestampMillisecondArray>(
                array,
                operator_id,
                "event-time timestamp(millisecond)",
            )
            .map(|array| array.values().as_ref()),
            TimeUnit::Microsecond => downcast_array::<TimestampMicrosecondArray>(
                array,
                operator_id,
                "event-time timestamp(microsecond)",
            )
            .map(|array| array.values().as_ref()),
            TimeUnit::Nanosecond => downcast_array::<TimestampNanosecondArray>(
                array,
                operator_id,
                "event-time timestamp(nanosecond)",
            )
            .map(|array| array.values().as_ref()),
        }?;
        Ok(Self {
            nulls: array.nulls(),
            unit,
            values,
        })
    }

    fn is_valid(&self, row: usize) -> bool {
        self.nulls.is_none_or(|nulls| nulls.is_valid(row))
    }

    fn repeats_previous(&self, row: usize, raw_time: i64) -> bool {
        row > 0 && self.values[row - 1] == raw_time && self.is_valid(row - 1)
    }

    fn normalize(&self, raw_time: i64, operator_id: &str, column: &str) -> Result<EventTime> {
        #[cfg(test)]
        kernel_tests::TIMESTAMP_CONVERSIONS.with(|calls| calls.set(calls.get() + 1));
        EventTime::import_timestamp_unit(raw_time, self.unit, column).map_err(|error| {
            operator_error(
                operator_id,
                &format!("event-time conversion failed: {error}"),
            )
        })
    }
}

/// Validates the timezone once per record column; compilation already pins
/// it, so this is the defensive duplicate of `validate_event_time_type`.
fn validate_event_time_timezone(timezone: Option<&str>, operator_id: &str) -> Result<()> {
    if let Some(timezone) = timezone
        && timezone != "UTC"
    {
        return Err(operator_error(
            operator_id,
            &format!(
                "event-time columns must be timezone-naive (UTC) or \"UTC\", found {timezone:?}"
            ),
        ));
    }
    Ok(())
}

/// Returns the event's window assignments, earliest window first, without
/// allocating. Starts and ends grow monotonically with the window, so
/// validating the two extremes up front validates every assignment and keeps
/// the eager error precedence.
#[cfg(test)]
fn window_assignments(
    event_time: EventTime,
    geometry: CompiledWindowGeometry,
) -> std::result::Result<impl Iterator<Item = (EventTime, EventTime)> + Clone, String> {
    let slide = i128::from(geometry.slide_micros);
    let latest_start = i128::from(event_time.as_micros()).div_euclid(slide) * slide;
    assignments_from_latest(latest_start, geometry)
}

/// Resolves the latest window start for one event time, computing in `i64`
/// and reusing the cached slide interval while consecutive rows land in the
/// same one; degenerate arithmetic falls back to `i128` so error behavior is
/// unchanged.
fn latest_window_start(
    event_time: EventTime,
    geometry: CompiledWindowGeometry,
    cache: &mut Option<(i128, i128)>,
) -> i128 {
    let micros = i128::from(event_time.as_micros());
    if let Some((start, next)) = cache
        && micros >= *start
        && micros < *next
    {
        return *start;
    }
    let slide = i128::from(geometry.slide_micros);
    let start = match i64::try_from(geometry.slide_micros) {
        Ok(slide64) => match event_time
            .as_micros()
            .div_euclid(slide64)
            .checked_mul(slide64)
        {
            Some(start) => i128::from(start),
            None => micros.div_euclid(slide) * slide,
        },
        Err(_) => micros.div_euclid(slide) * slide,
    };
    *cache = Some((start, start + slide));
    start
}

fn assignments_from_latest(
    latest_start: i128,
    geometry: CompiledWindowGeometry,
) -> std::result::Result<impl Iterator<Item = (EventTime, EventTime)> + Clone, String> {
    let size = i128::from(geometry.size_micros);
    let slide = i128::from(geometry.slide_micros);
    let assignment = move |offset| window_assignment(latest_start, slide, size, offset);
    assignment(geometry.overlap - 1)?;
    assignment(0)?;
    Ok((0..geometry.overlap)
        .rev()
        .map(move |offset| assignment(offset).expect("window assignment extremes were validated")))
}

fn window_assignment(
    latest_start: i128,
    slide: i128,
    size: i128,
    offset: u64,
) -> std::result::Result<(EventTime, EventTime), String> {
    let start = latest_start
        .checked_sub(i128::from(offset) * slide)
        .ok_or_else(|| "window assignment start overflowed".to_string())?;
    let end = start
        .checked_add(size)
        .ok_or_else(|| "window assignment end overflowed".to_string())?;
    let start = i64::try_from(start)
        .map_err(|_| "window assignment start is outside EventTime".to_string())?;
    let end =
        i64::try_from(end).map_err(|_| "window assignment end is outside EventTime".to_string())?;
    Ok((EventTime::from_micros(start), EventTime::from_micros(end)))
}

/// Encodes the row's stable group key without allocating string scalars.
fn encode_group_key(
    columns: &RecordColumns<'_>,
    row: usize,
    operator_id: &str,
    names: &[String],
    encoded: &mut Vec<u8>,
) -> Result<()> {
    #[cfg(test)]
    key_tests::GROUP_ENCODINGS.with(|calls| calls.set(calls.get() + 1));
    encoded.clear();
    for (ordinal, (column, data_type)) in columns.groups.iter().enumerate() {
        let result = if let BorrowedString::Value(value) = column.borrowed_string(row) {
            match value {
                None => extend_group_encoding(encoded, &[0x00]),
                Some(value) => extend_group_encoding(encoded, &[0x01])
                    .and_then(|()| encode_group_string_bytes(encoded, value)),
            }
        } else {
            encode_group_scalar(encoded, data_type, column.scalar_at(row).as_ref())
        };
        result.map_err(|message| {
            operator_error(
                operator_id,
                &format!(
                    "window.group_by[{ordinal}] ({:?}) encoding failed: {message}",
                    names[ordinal]
                ),
            )
        })?;
    }
    Ok(())
}

fn encode_group_scalar(
    encoded: &mut Vec<u8>,
    data_type: &DataType,
    value: Option<&ScalarValue>,
) -> std::result::Result<(), String> {
    let Some(value) = value else {
        extend_group_encoding(encoded, &[0x00])?;
        return Ok(());
    };
    extend_group_encoding(encoded, &[0x01])?;
    match data_type {
        DataType::Boolean => encode_boolean_group(encoded, value),
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
            encode_signed_group(encoded, data_type, value)
        }
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
            encode_unsigned_group(encoded, data_type, value)
        }
        DataType::Float32 | DataType::Float64 => encode_float_group(encoded, data_type, value),
        DataType::Utf8 | DataType::LargeUtf8 => encode_string_group(encoded, value),
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(TimeUnit::Microsecond, _) => {
            encode_temporal_group(encoded, data_type, value)
        }
        _ => Err("compiled group scalar type mismatch".into()),
    }
}

fn encode_boolean_group(
    encoded: &mut Vec<u8>,
    value: &ScalarValue,
) -> std::result::Result<(), String> {
    let ScalarValue::Boolean(value) = value else {
        return Err("compiled group scalar type mismatch".into());
    };
    extend_group_encoding(encoded, &[u8::from(*value)])
}

fn encode_signed_group(
    encoded: &mut Vec<u8>,
    data_type: &DataType,
    value: &ScalarValue,
) -> std::result::Result<(), String> {
    let ScalarValue::Signed(value) = value else {
        return Err("compiled group scalar type mismatch".into());
    };
    match data_type {
        DataType::Int8 => encode_group_i8(encoded, *value),
        DataType::Int16 => encode_group_i16(encoded, *value),
        DataType::Int32 => encode_group_i32(encoded, *value),
        DataType::Int64 => extend_group_encoding(encoded, &ordered_i64(*value)),
        _ => Err("compiled group scalar type mismatch".into()),
    }
}

fn encode_group_i8(encoded: &mut Vec<u8>, value: i64) -> std::result::Result<(), String> {
    let value = i8::try_from(value).map_err(|_| "Int8 group scalar escaped its compiled range")?;
    extend_group_encoding(encoded, &[value.to_be_bytes()[0] ^ 0x80])
}

fn encode_group_i16(encoded: &mut Vec<u8>, value: i64) -> std::result::Result<(), String> {
    let value =
        i16::try_from(value).map_err(|_| "Int16 group scalar escaped its compiled range")?;
    let mut bytes = value.to_be_bytes();
    bytes[0] ^= 0x80;
    extend_group_encoding(encoded, &bytes)
}

fn encode_group_i32(encoded: &mut Vec<u8>, value: i64) -> std::result::Result<(), String> {
    let value =
        i32::try_from(value).map_err(|_| "Int32 group scalar escaped its compiled range")?;
    let mut bytes = value.to_be_bytes();
    bytes[0] ^= 0x80;
    extend_group_encoding(encoded, &bytes)
}

fn ordered_i64(value: i64) -> [u8; 8] {
    let mut bytes = value.to_be_bytes();
    bytes[0] ^= 0x80;
    bytes
}

fn encode_unsigned_group(
    encoded: &mut Vec<u8>,
    data_type: &DataType,
    value: &ScalarValue,
) -> std::result::Result<(), String> {
    let ScalarValue::Unsigned(value) = value else {
        return Err("compiled group scalar type mismatch".into());
    };
    match data_type {
        DataType::UInt8 => encode_group_u8(encoded, *value),
        DataType::UInt16 => encode_group_u16(encoded, *value),
        DataType::UInt32 => encode_group_u32(encoded, *value),
        DataType::UInt64 => extend_group_encoding(encoded, &value.to_be_bytes()),
        _ => Err("compiled group scalar type mismatch".into()),
    }
}

fn encode_group_u8(encoded: &mut Vec<u8>, value: u64) -> std::result::Result<(), String> {
    let value = u8::try_from(value).map_err(|_| "UInt8 group scalar escaped its compiled range")?;
    extend_group_encoding(encoded, &[value])
}

fn encode_group_u16(encoded: &mut Vec<u8>, value: u64) -> std::result::Result<(), String> {
    let value =
        u16::try_from(value).map_err(|_| "UInt16 group scalar escaped its compiled range")?;
    extend_group_encoding(encoded, &value.to_be_bytes())
}

fn encode_group_u32(encoded: &mut Vec<u8>, value: u64) -> std::result::Result<(), String> {
    let value =
        u32::try_from(value).map_err(|_| "UInt32 group scalar escaped its compiled range")?;
    extend_group_encoding(encoded, &value.to_be_bytes())
}

fn encode_float_group(
    encoded: &mut Vec<u8>,
    data_type: &DataType,
    value: &ScalarValue,
) -> std::result::Result<(), String> {
    match (data_type, value) {
        (DataType::Float32, ScalarValue::Float32(bits)) => {
            extend_group_encoding(encoded, &ordered_float32(*bits).to_be_bytes())
        }
        (DataType::Float64, ScalarValue::Float64(bits)) => {
            extend_group_encoding(encoded, &ordered_float64(*bits).to_be_bytes())
        }
        _ => Err("compiled group scalar type mismatch".into()),
    }
}

fn ordered_float32(bits: u32) -> u32 {
    if bits & (1 << 31) != 0 {
        !bits
    } else {
        bits | (1 << 31)
    }
}

fn ordered_float64(bits: u64) -> u64 {
    if bits & (1 << 63) != 0 {
        !bits
    } else {
        bits | (1 << 63)
    }
}

fn encode_string_group(
    encoded: &mut Vec<u8>,
    value: &ScalarValue,
) -> std::result::Result<(), String> {
    let ScalarValue::String(value) = value else {
        return Err("compiled group scalar type mismatch".into());
    };
    encode_group_string_bytes(encoded, value)
}

fn encode_group_string_bytes(
    encoded: &mut Vec<u8>,
    value: &str,
) -> std::result::Result<(), String> {
    for byte in value.as_bytes() {
        let escaped = if *byte == 0 {
            &[0x00, 0xff][..]
        } else {
            std::slice::from_ref(byte)
        };
        extend_group_encoding(encoded, escaped)?;
    }
    extend_group_encoding(encoded, &[0x00, 0x00])
}

fn encode_temporal_group(
    encoded: &mut Vec<u8>,
    data_type: &DataType,
    value: &ScalarValue,
) -> std::result::Result<(), String> {
    match (data_type, value) {
        (DataType::Date32, ScalarValue::Date32(value)) => {
            let mut bytes = value.to_be_bytes();
            bytes[0] ^= 0x80;
            extend_group_encoding(encoded, &bytes)
        }
        (DataType::Date64, ScalarValue::Date64(value))
        | (DataType::Timestamp(TimeUnit::Microsecond, _), ScalarValue::Timestamp(value)) => {
            extend_group_encoding(encoded, &ordered_i64(*value))
        }
        _ => Err("compiled group scalar type mismatch".into()),
    }
}

fn extend_group_encoding(encoded: &mut Vec<u8>, bytes: &[u8]) -> std::result::Result<(), String> {
    if encoded
        .len()
        .checked_add(bytes.len())
        .is_none_or(|length| length > MAX_GROUP_KEY_BYTES)
    {
        return Err(format!(
            "stable key exceeds the {MAX_GROUP_KEY_BYTES}-byte limit"
        ));
    }
    encoded.extend_from_slice(bytes);
    Ok(())
}

fn new_accumulator_row(
    spec: &WindowSpec,
    compiled: &CompiledWindowSpec,
    group_values: Arc<[Option<ScalarValue>]>,
) -> AccumulatorRow {
    let aggregates = spec
        .aggregates
        .iter()
        .zip(&compiled.aggregates)
        .map(|(aggregate, compiled)| match aggregate.function {
            AggregateFunction::Count => AccumulatorValue::Count(0),
            AggregateFunction::Sum => match compiled.output_type {
                DataType::Int64 => AccumulatorValue::SignedSum(None),
                DataType::UInt64 => AccumulatorValue::UnsignedSum(None),
                DataType::Float64 => AccumulatorValue::FloatSum(None),
                _ => unreachable!("aggregate matrix validated at construction"),
            },
            AggregateFunction::Min => AccumulatorValue::Min(None),
            AggregateFunction::Max => AccumulatorValue::Max(None),
            AggregateFunction::Avg => match compiled.input_type {
                DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
                    AccumulatorValue::SignedAverage { sum: 0, count: 0 }
                }
                DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
                    AccumulatorValue::UnsignedAverage { sum: 0, count: 0 }
                }
                DataType::Float32 | DataType::Float64 => AccumulatorValue::FloatAverage {
                    sum: CompensatedSum::new(0.0),
                    count: 0,
                },
                _ => unreachable!("aggregate matrix validated at construction"),
            },
        })
        .collect();
    AccumulatorRow {
        group_values,
        aggregates,
    }
}

fn update_accumulators(
    row: &mut AccumulatorRow,
    columns: &RecordColumns<'_>,
    row_index: usize,
    spec: &WindowSpec,
    operator_id: &str,
) -> Result<()> {
    for (ordinal, ((_, (column, update)), accumulator)) in spec
        .aggregates
        .iter()
        .zip(&columns.aggregates)
        .zip(&mut row.aggregates)
        .enumerate()
    {
        if column.is_null(row_index) {
            continue;
        }
        update(column, row_index, accumulator).map_err(|message| {
            operator_error(
                operator_id,
                &format!("window.aggregates[{ordinal}] update failed: {message}"),
            )
        })?;
    }
    Ok(())
}

#[cfg(test)]
fn aggregate_input(
    function: AggregateFunction,
    column: &ScalarColumn<'_>,
    row: usize,
) -> Option<ScalarValue> {
    if column.is_null(row) {
        None
    } else if function == AggregateFunction::Count {
        Some(ScalarValue::Unsigned(0))
    } else {
        Some(column.value(row))
    }
}

fn update_accumulator(
    accumulator: &mut AccumulatorValue,
    function: AggregateFunction,
    value: ScalarValue,
) -> std::result::Result<(), String> {
    match function {
        AggregateFunction::Count => update_count(accumulator),
        AggregateFunction::Sum => update_sum(accumulator, &value),
        AggregateFunction::Min => update_extreme(accumulator, value, Ordering::Less),
        AggregateFunction::Max => update_extreme(accumulator, value, Ordering::Greater),
        AggregateFunction::Avg => update_average(accumulator, &value),
    }
}

fn update_count(accumulator: &mut AccumulatorValue) -> std::result::Result<(), String> {
    let AccumulatorValue::Count(count) = accumulator else {
        return Err("compiled aggregate accumulator type mismatch".into());
    };
    *count = count
        .checked_add(1)
        .ok_or_else(|| "count overflowed UInt64".to_string())?;
    Ok(())
}

fn update_sum(
    accumulator: &mut AccumulatorValue,
    value: &ScalarValue,
) -> std::result::Result<(), String> {
    match accumulator {
        AccumulatorValue::SignedSum(sum) => update_signed_sum(sum, value),
        AccumulatorValue::UnsignedSum(sum) => update_unsigned_sum(sum, value),
        AccumulatorValue::FloatSum(sum) => {
            sum.get_or_insert(CompensatedSum::new(0.0))
                .add(float_value(value)?);
            Ok(())
        }
        _ => Err("compiled aggregate accumulator type mismatch".into()),
    }
}

fn update_signed_sum(
    sum: &mut Option<i128>,
    value: &ScalarValue,
) -> std::result::Result<(), String> {
    let updated = sum
        .unwrap_or(0)
        .checked_add(i128::from(signed_value(value)?))
        .ok_or_else(|| "signed sum overflowed its widened state".to_string())?;
    i64::try_from(updated).map_err(|_| "signed sum overflowed Int64".to_string())?;
    *sum = Some(updated);
    Ok(())
}

fn update_unsigned_sum(
    sum: &mut Option<u128>,
    value: &ScalarValue,
) -> std::result::Result<(), String> {
    let updated = sum
        .unwrap_or(0)
        .checked_add(u128::from(unsigned_value(value)?))
        .ok_or_else(|| "unsigned sum overflowed its widened state".to_string())?;
    u64::try_from(updated).map_err(|_| "unsigned sum overflowed UInt64".to_string())?;
    *sum = Some(updated);
    Ok(())
}

fn update_extreme(
    accumulator: &mut AccumulatorValue,
    value: ScalarValue,
    ordering: Ordering,
) -> std::result::Result<(), String> {
    let (AccumulatorValue::Min(current) | AccumulatorValue::Max(current)) = accumulator else {
        return Err("compiled aggregate accumulator type mismatch".into());
    };
    if current
        .as_ref()
        .is_none_or(|current| scalar_total_cmp(&value, current) == ordering)
    {
        *current = Some(value);
    }
    Ok(())
}

fn update_average(
    accumulator: &mut AccumulatorValue,
    value: &ScalarValue,
) -> std::result::Result<(), String> {
    match accumulator {
        AccumulatorValue::SignedAverage { sum, count } => update_signed_average(sum, count, value),
        AccumulatorValue::UnsignedAverage { sum, count } => {
            update_unsigned_average(sum, count, value)
        }
        AccumulatorValue::FloatAverage { sum, count } => {
            sum.add(float_value(value)?);
            increment_average_count(count)
        }
        _ => Err("compiled aggregate accumulator type mismatch".into()),
    }
}

fn update_signed_average(
    sum: &mut i128,
    count: &mut u64,
    value: &ScalarValue,
) -> std::result::Result<(), String> {
    *sum = sum
        .checked_add(i128::from(signed_value(value)?))
        .ok_or_else(|| "signed average sum overflowed Int128".to_string())?;
    increment_average_count(count)
}

fn update_unsigned_average(
    sum: &mut u128,
    count: &mut u64,
    value: &ScalarValue,
) -> std::result::Result<(), String> {
    *sum = sum
        .checked_add(u128::from(unsigned_value(value)?))
        .ok_or_else(|| "unsigned average sum overflowed UInt128".to_string())?;
    increment_average_count(count)
}

fn increment_average_count(count: &mut u64) -> std::result::Result<(), String> {
    *count = count
        .checked_add(1)
        .ok_or_else(|| "average count overflowed UInt64".to_string())?;
    Ok(())
}

fn build_output_record_slice(
    entries: &[(WindowKey, AccumulatorRow)],
    spec: &WindowSpec,
    compiled: &CompiledWindowSpec,
    schema: &SchemaRef,
    operator_id: &str,
) -> Result<RecordBatch> {
    let starts = entries
        .iter()
        .map(|(key, _)| key.start.as_micros())
        .collect::<Vec<_>>();
    let ends = entries
        .iter()
        .map(|(key, _)| key.end.as_micros())
        .collect::<Vec<_>>();
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(TimestampMicrosecondArray::from(starts).with_timezone("UTC")),
        Arc::new(TimestampMicrosecondArray::from(ends).with_timezone("UTC")),
    ];

    for (ordinal, group) in compiled.group_columns.iter().enumerate() {
        arrays.push(group_output_array_iter(
            entries.iter().map(|(_, row)| row),
            ordinal,
            &group.data_type,
            operator_id,
        )?);
    }
    for (ordinal, (aggregate, compiled_aggregate)) in
        spec.aggregates.iter().zip(&compiled.aggregates).enumerate()
    {
        arrays.push(aggregate_output_array_iter(
            entries.iter().map(|(_, row)| row),
            ordinal,
            &compiled_aggregate.output_type,
            operator_id,
        )?);
        debug_assert_eq!(
            schema
                .field(2 + compiled.group_columns.len() + ordinal)
                .name(),
            &aggregate.output
        );
    }
    RecordBatch::try_new(Arc::clone(schema), arrays).map_err(|error| {
        operator_error(
            operator_id,
            &format!("window output RecordBatch construction failed: {error}"),
        )
    })
}

fn float64_output_array<'a>(
    rows: impl Iterator<Item = &'a AccumulatorRow>,
    ordinal: usize,
) -> Result<ArrayRef> {
    let mut values = Vec::new();
    for entry in rows {
        let cell = match finalize_accumulator(&entry.aggregates[ordinal])? {
            None => None,
            Some(ScalarValue::Float64(bits)) => Some(f64::from_bits(bits)),
            Some(_) => return Err(internal_error("output scalar type mismatch")),
        };
        values.push(cell);
    }
    Ok(Arc::new(Float64Array::from(values)))
}

fn uint64_output_array<'a>(
    rows: impl Iterator<Item = &'a AccumulatorRow>,
    ordinal: usize,
) -> Result<ArrayRef> {
    let mut values = Vec::new();
    for entry in rows {
        let cell = match finalize_accumulator(&entry.aggregates[ordinal])? {
            None => None,
            Some(ScalarValue::Unsigned(v)) => Some(v),
            Some(_) => return Err(internal_error("output scalar type mismatch")),
        };
        values.push(cell);
    }
    Ok(Arc::new(UInt64Array::from(values)))
}

fn aggregate_output_array_iter<'a>(
    rows: impl Iterator<Item = &'a AccumulatorRow>,
    ordinal: usize,
    data_type: &DataType,
    operator_id: &str,
) -> Result<ArrayRef> {
    if *data_type == DataType::Float64 {
        return float64_output_array(rows, ordinal);
    }
    if *data_type == DataType::UInt64 {
        return uint64_output_array(rows, ordinal);
    }
    let values = rows
        .map(|entry| finalize_accumulator(&entry.aggregates[ordinal]))
        .collect::<Result<Vec<_>>>()?;
    scalar_array(data_type, &values, operator_id)
}

fn build_output_record(
    entries: &BTreeMap<WindowKey, AccumulatorRow>,
    spec: &WindowSpec,
    compiled: &CompiledWindowSpec,
    schema: &SchemaRef,
    operator_id: &str,
) -> Result<RecordBatch> {
    let starts = entries
        .keys()
        .map(|key| key.start.as_micros())
        .collect::<Vec<_>>();
    let ends = entries
        .keys()
        .map(|key| key.end.as_micros())
        .collect::<Vec<_>>();
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(TimestampMicrosecondArray::from(starts).with_timezone("UTC")),
        Arc::new(TimestampMicrosecondArray::from(ends).with_timezone("UTC")),
    ];

    for (ordinal, group) in compiled.group_columns.iter().enumerate() {
        arrays.push(group_output_array_iter(
            entries.values(),
            ordinal,
            &group.data_type,
            operator_id,
        )?);
    }
    for (ordinal, (aggregate, compiled_aggregate)) in
        spec.aggregates.iter().zip(&compiled.aggregates).enumerate()
    {
        arrays.push(aggregate_output_array_iter(
            entries.values(),
            ordinal,
            &compiled_aggregate.output_type,
            operator_id,
        )?);
        debug_assert_eq!(
            schema
                .field(2 + compiled.group_columns.len() + ordinal)
                .name(),
            &aggregate.output
        );
    }
    RecordBatch::try_new(Arc::clone(schema), arrays).map_err(|error| {
        operator_error(
            operator_id,
            &format!("window output RecordBatch construction failed: {error}"),
        )
    })
}

/// Builds one group column straight from owned entries: string values are
/// borrowed into the Arrow builder, skipping the per-cell `String` clone.
fn group_output_array_iter<'a>(
    entries: impl Iterator<Item = &'a AccumulatorRow>,
    ordinal: usize,
    data_type: &DataType,
    operator_id: &str,
) -> Result<ArrayRef> {
    match data_type {
        DataType::Utf8 => {
            let values = entries
                .map(|entry| borrowed_group_string(entry, ordinal))
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(StringArray::from(values)))
        }
        DataType::LargeUtf8 => {
            let values = entries
                .map(|entry| borrowed_group_string(entry, ordinal))
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(LargeStringArray::from(values)))
        }
        _ => {
            let values = entries
                .map(|entry| entry.group_values[ordinal].clone())
                .collect::<Vec<_>>();
            scalar_array(data_type, &values, operator_id)
        }
    }
}

fn borrowed_group_string(entry: &AccumulatorRow, ordinal: usize) -> Result<Option<&str>> {
    match &entry.group_values[ordinal] {
        Some(ScalarValue::String(value)) => Ok(Some(value.as_str())),
        None => Ok(None),
        Some(_) => Err(internal_error("string output scalar type mismatch")),
    }
}

fn finalize_accumulator(accumulator: &AccumulatorValue) -> Result<Option<ScalarValue>> {
    match accumulator {
        AccumulatorValue::Count(value) => Ok(Some(ScalarValue::Unsigned(*value))),
        AccumulatorValue::SignedSum(value) => value
            .map(|value| {
                i64::try_from(value)
                    .map(ScalarValue::Signed)
                    .map_err(|_| internal_error("signed sum escaped its output range"))
            })
            .transpose(),
        AccumulatorValue::UnsignedSum(value) => value
            .map(|value| {
                u64::try_from(value)
                    .map(ScalarValue::Unsigned)
                    .map_err(|_| internal_error("unsigned sum escaped its output range"))
            })
            .transpose(),
        AccumulatorValue::FloatSum(value) => {
            Ok(value.map(|value| ScalarValue::Float64(value.total().to_bits())))
        }
        AccumulatorValue::Min(value) | AccumulatorValue::Max(value) => Ok(value.clone()),
        AccumulatorValue::SignedAverage { sum, count } => {
            Ok((*count != 0).then(|| ScalarValue::Float64(signed_average(*sum, *count).to_bits())))
        }
        AccumulatorValue::UnsignedAverage { sum, count } => {
            Ok((*count != 0)
                .then(|| ScalarValue::Float64(unsigned_average(*sum, *count).to_bits())))
        }
        AccumulatorValue::FloatAverage { sum, count } => Ok((*count != 0)
            .then(|| ScalarValue::Float64(float_average(sum.total(), *count).to_bits()))),
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "the frozen average output type is Float64"
)]
fn signed_average(sum: i128, count: u64) -> f64 {
    sum as f64 / count as f64
}

#[allow(
    clippy::cast_precision_loss,
    reason = "the frozen average output type is Float64"
)]
fn unsigned_average(sum: u128, count: u64) -> f64 {
    sum as f64 / count as f64
}

#[allow(
    clippy::cast_precision_loss,
    reason = "the frozen average output type is Float64"
)]
fn float_average(sum: f64, count: u64) -> f64 {
    canonicalize_float(sum / count as f64)
}

fn canonicalize_float(value: f64) -> f64 {
    if value.is_nan() {
        f64::from_bits(0x7ff8_0000_0000_0000)
    } else {
        value
    }
}

#[allow(
    clippy::match_same_arms,
    reason = "distinct scalar variants intentionally preserve their logical Arrow types"
)]
fn scalar_total_cmp(left: &ScalarValue, right: &ScalarValue) -> Ordering {
    match (left, right) {
        (ScalarValue::Boolean(left), ScalarValue::Boolean(right)) => left.cmp(right),
        (ScalarValue::Signed(left), ScalarValue::Signed(right)) => left.cmp(right),
        (ScalarValue::Unsigned(left), ScalarValue::Unsigned(right)) => left.cmp(right),
        (ScalarValue::Float32(left), ScalarValue::Float32(right)) => {
            f32::from_bits(*left).total_cmp(&f32::from_bits(*right))
        }
        (ScalarValue::Float64(left), ScalarValue::Float64(right)) => {
            f64::from_bits(*left).total_cmp(&f64::from_bits(*right))
        }
        (ScalarValue::String(left), ScalarValue::String(right)) => left.cmp(right),
        (ScalarValue::Date32(left), ScalarValue::Date32(right)) => left.cmp(right),
        (ScalarValue::Date64(left), ScalarValue::Date64(right)) => left.cmp(right),
        (ScalarValue::Timestamp(left), ScalarValue::Timestamp(right)) => left.cmp(right),
        _ => unreachable!("compiled min/max scalars share one type"),
    }
}

fn signed_value(value: &ScalarValue) -> std::result::Result<i64, String> {
    if let ScalarValue::Signed(value) = value {
        Ok(*value)
    } else {
        Err("expected a signed integer scalar".into())
    }
}

fn unsigned_value(value: &ScalarValue) -> std::result::Result<u64, String> {
    if let ScalarValue::Unsigned(value) = value {
        Ok(*value)
    } else {
        Err("expected an unsigned integer scalar".into())
    }
}

fn float_value(value: &ScalarValue) -> std::result::Result<f64, String> {
    match value {
        ScalarValue::Float32(bits) => Ok(f64::from(f32::from_bits(*bits))),
        ScalarValue::Float64(bits) => Ok(f64::from_bits(*bits)),
        _ => Err("expected a floating-point scalar".into()),
    }
}

fn scalar_at(
    array: &dyn Array,
    data_type: &DataType,
    row: usize,
    operator_id: &str,
) -> Result<Option<ScalarValue>> {
    if array.is_null(row) {
        return Ok(None);
    }
    ScalarColumn::new(array, data_type, operator_id).map(|column| Some(column.value(row)))
}

/// One scalar column downcast once, so per-row reads skip dynamic type
/// dispatch. `Opaque` columns answer only validity checks.
#[derive(Clone, Copy)]
struct ScalarColumn<'a> {
    nulls: Option<&'a NullBuffer>,
    values: TypedValues<'a>,
}

#[derive(Clone, Copy)]
enum BorrowedString<'a> {
    Other,
    Value(Option<&'a str>),
}

#[derive(Clone, Copy)]
enum TypedValues<'a> {
    Opaque,
    Boolean(&'a BooleanArray),
    Int8(&'a Int8Array),
    Int16(&'a Int16Array),
    Int32(&'a Int32Array),
    Int64(&'a Int64Array),
    UInt8(&'a UInt8Array),
    UInt16(&'a UInt16Array),
    UInt32(&'a UInt32Array),
    UInt64(&'a UInt64Array),
    Float32(&'a Float32Array),
    Float64(&'a Float64Array),
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Date32(&'a Date32Array),
    Date64(&'a Date64Array),
    Timestamp(&'a TimestampMicrosecondArray),
}

impl<'a> ScalarColumn<'a> {
    /// Distinguish string columns, including their null group, from other types.
    fn borrowed_string(&self, row: usize) -> BorrowedString<'a> {
        let value = match self.values {
            TypedValues::Utf8(array) => (!self.is_null(row)).then(|| array.value(row)),
            TypedValues::LargeUtf8(array) => (!self.is_null(row)).then(|| array.value(row)),
            _ => return BorrowedString::Other,
        };
        BorrowedString::Value(value)
    }

    fn opaque(array: &'a dyn Array) -> Self {
        Self {
            nulls: array.nulls(),
            values: TypedValues::Opaque,
        }
    }

    fn new(array: &'a dyn Array, data_type: &DataType, operator_id: &str) -> Result<Self> {
        Ok(Self {
            nulls: array.nulls(),
            values: TypedValues::new(array, data_type, operator_id)?,
        })
    }

    fn is_null(&self, row: usize) -> bool {
        self.nulls.is_some_and(|nulls| nulls.is_null(row))
    }

    fn scalar_at(&self, row: usize) -> Option<ScalarValue> {
        (!self.is_null(row)).then(|| self.value(row))
    }

    fn value(&self, row: usize) -> ScalarValue {
        self.values.value(row)
    }
}

impl<'a> TypedValues<'a> {
    fn new(array: &'a dyn Array, data_type: &DataType, operator_id: &str) -> Result<Self> {
        match data_type {
            DataType::Boolean => downcast_array(array, operator_id, "Boolean").map(Self::Boolean),
            DataType::Int8 => downcast_array(array, operator_id, "Int8").map(Self::Int8),
            DataType::Int16 => downcast_array(array, operator_id, "Int16").map(Self::Int16),
            DataType::Int32 => downcast_array(array, operator_id, "Int32").map(Self::Int32),
            DataType::Int64 => downcast_array(array, operator_id, "Int64").map(Self::Int64),
            DataType::UInt8 => downcast_array(array, operator_id, "UInt8").map(Self::UInt8),
            DataType::UInt16 => downcast_array(array, operator_id, "UInt16").map(Self::UInt16),
            DataType::UInt32 => downcast_array(array, operator_id, "UInt32").map(Self::UInt32),
            DataType::UInt64 => downcast_array(array, operator_id, "UInt64").map(Self::UInt64),
            DataType::Float32 => downcast_array(array, operator_id, "Float32").map(Self::Float32),
            DataType::Float64 => downcast_array(array, operator_id, "Float64").map(Self::Float64),
            DataType::Utf8 => downcast_array(array, operator_id, "Utf8").map(Self::Utf8),
            DataType::LargeUtf8 => {
                downcast_array(array, operator_id, "LargeUtf8").map(Self::LargeUtf8)
            }
            DataType::Date32 => downcast_array(array, operator_id, "Date32").map(Self::Date32),
            DataType::Date64 => downcast_array(array, operator_id, "Date64").map(Self::Date64),
            DataType::Timestamp(TimeUnit::Microsecond, _) => {
                downcast_array(array, operator_id, "Timestamp(Microsecond)").map(Self::Timestamp)
            }
            _ => Err(operator_error(
                operator_id,
                &format!("compiled scalar type {data_type} is unsupported"),
            )),
        }
    }

    fn value(self, row: usize) -> ScalarValue {
        match self {
            Self::Opaque => unreachable!("opaque columns only answer validity checks"),
            Self::Boolean(array) => ScalarValue::Boolean(array.value(row)),
            Self::Int8(array) => ScalarValue::Signed(i64::from(array.value(row))),
            Self::Int16(array) => ScalarValue::Signed(i64::from(array.value(row))),
            Self::Int32(array) => ScalarValue::Signed(i64::from(array.value(row))),
            Self::Int64(array) => ScalarValue::Signed(array.value(row)),
            Self::UInt8(array) => ScalarValue::Unsigned(u64::from(array.value(row))),
            Self::UInt16(array) => ScalarValue::Unsigned(u64::from(array.value(row))),
            Self::UInt32(array) => ScalarValue::Unsigned(u64::from(array.value(row))),
            Self::UInt64(array) => ScalarValue::Unsigned(array.value(row)),
            Self::Float32(array) => ScalarValue::Float32(array.value(row).to_bits()),
            Self::Float64(array) => ScalarValue::Float64(array.value(row).to_bits()),
            Self::Utf8(array) => ScalarValue::String(array.value(row).into()),
            Self::LargeUtf8(array) => ScalarValue::String(array.value(row).into()),
            Self::Date32(array) => ScalarValue::Date32(array.value(row)),
            Self::Date64(array) => ScalarValue::Date64(array.value(row)),
            Self::Timestamp(array) => ScalarValue::Timestamp(array.value(row)),
        }
    }
}

macro_rules! primitive_scalar_array {
    ($values:expr, $array:ty, $pattern:pat => $value:expr) => {{
        let values = $values
            .iter()
            .map(|value| match value {
                None => Ok(None),
                Some($pattern) => Ok(Some($value)),
                Some(_) => Err(internal_error("output scalar type mismatch")),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(<$array>::from(values)) as ArrayRef)
    }};
}

fn scalar_array(
    data_type: &DataType,
    values: &[Option<ScalarValue>],
    operator_id: &str,
) -> Result<ArrayRef> {
    match data_type {
        DataType::Boolean => {
            primitive_scalar_array!(values, BooleanArray, ScalarValue::Boolean(value) => *value)
        }
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
            signed_scalar_array(data_type, values)
        }
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
            unsigned_scalar_array(data_type, values)
        }
        DataType::Float32 | DataType::Float64 => float_scalar_array(data_type, values),
        DataType::Utf8 | DataType::LargeUtf8 => string_scalar_array(data_type, values),
        DataType::Date32 | DataType::Date64 | DataType::Timestamp(TimeUnit::Microsecond, _) => {
            temporal_scalar_array(data_type, values)
        }
        _ => Err(operator_error(
            operator_id,
            &format!("cannot build window output array for type {data_type}"),
        )),
    }
}

fn signed_scalar_array(data_type: &DataType, values: &[Option<ScalarValue>]) -> Result<ArrayRef> {
    match data_type {
        DataType::Int8 => primitive_scalar_array!(values, Int8Array, ScalarValue::Signed(value) =>
            i8::try_from(*value).map_err(|_| internal_error("Int8 output scalar overflowed"))?),
        DataType::Int16 => {
            primitive_scalar_array!(values, Int16Array, ScalarValue::Signed(value) =>
            i16::try_from(*value).map_err(|_| internal_error("Int16 output scalar overflowed"))?)
        }
        DataType::Int32 => {
            primitive_scalar_array!(values, Int32Array, ScalarValue::Signed(value) =>
            i32::try_from(*value).map_err(|_| internal_error("Int32 output scalar overflowed"))?)
        }
        DataType::Int64 => {
            primitive_scalar_array!(values, Int64Array, ScalarValue::Signed(value) => *value)
        }
        _ => Err(internal_error("compiled signed output type mismatch")),
    }
}

fn unsigned_scalar_array(data_type: &DataType, values: &[Option<ScalarValue>]) -> Result<ArrayRef> {
    match data_type {
        DataType::UInt8 => {
            primitive_scalar_array!(values, UInt8Array, ScalarValue::Unsigned(value) =>
            u8::try_from(*value).map_err(|_| internal_error("UInt8 output scalar overflowed"))?)
        }
        DataType::UInt16 => {
            primitive_scalar_array!(values, UInt16Array, ScalarValue::Unsigned(value) =>
            u16::try_from(*value).map_err(|_| internal_error("UInt16 output scalar overflowed"))?)
        }
        DataType::UInt32 => {
            primitive_scalar_array!(values, UInt32Array, ScalarValue::Unsigned(value) =>
            u32::try_from(*value).map_err(|_| internal_error("UInt32 output scalar overflowed"))?)
        }
        DataType::UInt64 => {
            primitive_scalar_array!(values, UInt64Array, ScalarValue::Unsigned(value) => *value)
        }
        _ => Err(internal_error("compiled unsigned output type mismatch")),
    }
}

fn float_scalar_array(data_type: &DataType, values: &[Option<ScalarValue>]) -> Result<ArrayRef> {
    match data_type {
        DataType::Float32 => {
            primitive_scalar_array!(values, Float32Array, ScalarValue::Float32(value) => f32::from_bits(*value))
        }
        DataType::Float64 => {
            primitive_scalar_array!(values, Float64Array, ScalarValue::Float64(value) => f64::from_bits(*value))
        }
        _ => Err(internal_error("compiled float output type mismatch")),
    }
}

fn string_scalar_array(data_type: &DataType, values: &[Option<ScalarValue>]) -> Result<ArrayRef> {
    let values = values
        .iter()
        .map(|value| match value {
            None => Ok(None),
            Some(ScalarValue::String(value)) => Ok(Some(value.as_str())),
            Some(_) => Err(internal_error("string output scalar type mismatch")),
        })
        .collect::<Result<Vec<_>>>()?;
    match data_type {
        DataType::Utf8 => Ok(Arc::new(StringArray::from(values))),
        DataType::LargeUtf8 => Ok(Arc::new(LargeStringArray::from(values))),
        _ => Err(internal_error("compiled string output type mismatch")),
    }
}

fn temporal_scalar_array(data_type: &DataType, values: &[Option<ScalarValue>]) -> Result<ArrayRef> {
    match data_type {
        DataType::Date32 => {
            primitive_scalar_array!(values, Date32Array, ScalarValue::Date32(value) => *value)
        }
        DataType::Date64 => {
            primitive_scalar_array!(values, Date64Array, ScalarValue::Date64(value) => *value)
        }
        DataType::Timestamp(TimeUnit::Microsecond, timezone) => {
            timestamp_scalar_array(values, timezone.clone())
        }
        _ => Err(internal_error("compiled temporal output type mismatch")),
    }
}

fn timestamp_scalar_array(
    values: &[Option<ScalarValue>],
    timezone: Option<Arc<str>>,
) -> Result<ArrayRef> {
    let values = values
        .iter()
        .map(|value| match value {
            None => Ok(None),
            Some(ScalarValue::Timestamp(value)) => Ok(Some(*value)),
            Some(_) => Err(internal_error("timestamp output scalar type mismatch")),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Arc::new(
        TimestampMicrosecondArray::from(values).with_timezone_opt(timezone),
    ))
}

fn downcast_array<'a, T: 'static>(
    array: &'a dyn Array,
    operator_id: &str,
    expected: &str,
) -> Result<&'a T> {
    array.as_any().downcast_ref::<T>().ok_or_else(|| {
        operator_error(
            operator_id,
            &format!("compiled {expected} column has a different physical array"),
        )
    })
}

fn operator_error(node_id: &str, message: &str) -> CalcFlowError {
    CalcFlowError::Operator {
        node_id: node_id.into(),
        message: message.into(),
    }
}

fn compile_spec(
    input_schema: &Schema,
    spec: &WindowSpec,
    configuration: &JsonMap,
) -> Result<CompiledWindowSpec> {
    let event_time_index = exact_field_index(input_schema, &spec.event_time_column)?;
    validate_event_time_type(
        input_schema.field(event_time_index).data_type(),
        &spec.event_time_column,
    )?;
    let group_columns = compile_group_columns(input_schema, spec)?;
    let aggregates = compile_aggregates(input_schema, spec)?;
    let geometry = compile_geometry(spec.geometry);
    let tracks_dynamic_bytes =
        spec.aggregates
            .iter()
            .zip(&aggregates)
            .any(|(aggregate, compiled)| {
                matches!(
                    aggregate.function,
                    AggregateFunction::Min | AggregateFunction::Max
                ) && matches!(compiled.input_type, DataType::Utf8 | DataType::LargeUtf8)
            });
    let canonical = canonical_json(&Value::Object(configuration.clone().into_iter().collect()))?;
    let mut compiled = CompiledWindowSpec {
        event_time_index,
        group_columns,
        aggregates,
        geometry,
        tracks_dynamic_bytes,
        configuration_hash: hex::encode(Sha256::digest(canonical.as_bytes())),
        state_schema_fingerprint: String::new(),
    };
    compiled.state_schema_fingerprint = state_schema_fingerprint(spec, &compiled);
    Ok(compiled)
}

fn compile_group_columns(
    input_schema: &Schema,
    spec: &WindowSpec,
) -> Result<Vec<CompiledGroupColumn>> {
    spec.group_by
        .iter()
        .map(|column| {
            let index = exact_field_index(input_schema, column)?;
            let data_type = input_schema.field(index).data_type().clone();
            if !supports_group_type(&data_type) {
                return Err(compile_error(format!(
                    "window group column {column:?} has unsupported type {data_type}"
                )));
            }
            Ok(CompiledGroupColumn { index, data_type })
        })
        .collect()
}

fn compile_aggregates(input_schema: &Schema, spec: &WindowSpec) -> Result<Vec<CompiledAggregate>> {
    spec.aggregates
        .iter()
        .map(|aggregate| {
            let input_index = exact_field_index(input_schema, &aggregate.column)?;
            let input_type = input_schema.field(input_index).data_type().clone();
            let output_type =
                aggregate_output_type(aggregate.function, &input_type).ok_or_else(|| {
                    compile_error(format!(
                        "window aggregate {:?} does not support column {:?} with type {input_type}",
                        aggregate.function, aggregate.column
                    ))
                })?;
            Ok(CompiledAggregate {
                input_index,
                input_type,
                output_type,
            })
        })
        .collect()
}

fn compile_geometry(geometry: WindowGeometry) -> CompiledWindowGeometry {
    let (size_micros, slide_micros) = match geometry {
        WindowGeometry::Tumbling { size_micros } => (size_micros, size_micros),
        WindowGeometry::Hopping {
            size_micros,
            slide_micros,
        } => (size_micros, slide_micros),
    };
    CompiledWindowGeometry {
        size_micros,
        slide_micros,
        overlap: size_micros / slide_micros,
    }
}

fn state_schema_fingerprint(spec: &WindowSpec, compiled: &CompiledWindowSpec) -> String {
    state_schema_fingerprint_for_version(spec, compiled, WINDOW_SEGMENT_LAYOUT_VERSION)
}

fn state_schema_fingerprint_for_version(
    spec: &WindowSpec,
    compiled: &CompiledWindowSpec,
    version: u32,
) -> String {
    let schema = Schema::new(state_fields_for_version(spec, compiled, version));
    let mut dictionary_tracker = DictionaryTracker::new(true);
    let encoded = IpcSchemaEncoder::new()
        .with_dictionary_tracker(&mut dictionary_tracker)
        .schema_to_fb(&schema);
    hex::encode(Sha256::digest(encoded.finished_data()))
}

fn state_schema(
    spec: &WindowSpec,
    compiled: &CompiledWindowSpec,
    pipeline_fingerprint: &str,
    operator_id: &str,
) -> Schema {
    state_schema_for_version(
        spec,
        compiled,
        pipeline_fingerprint,
        operator_id,
        WINDOW_SEGMENT_LAYOUT_VERSION,
    )
}

fn state_schema_for_version(
    spec: &WindowSpec,
    compiled: &CompiledWindowSpec,
    pipeline_fingerprint: &str,
    operator_id: &str,
    version: u32,
) -> Schema {
    let schema_fingerprint = if version == WINDOW_SEGMENT_LAYOUT_VERSION {
        compiled.state_schema_fingerprint.clone()
    } else {
        state_schema_fingerprint_for_version(spec, compiled, version)
    };
    Schema::new_with_metadata(
        state_fields_for_version(spec, compiled, version),
        HashMap::from([
            ("calc_flow.state_layout_version".into(), version.to_string()),
            (
                "calc_flow.pipeline_fingerprint".into(),
                pipeline_fingerprint.into(),
            ),
            ("calc_flow.operator_id".into(), operator_id.into()),
            (
                "calc_flow.operator_configuration_hash".into(),
                compiled.configuration_hash.clone(),
            ),
            (
                "calc_flow.state_schema_fingerprint".into(),
                schema_fingerprint,
            ),
            ("calc_flow.group_key_encoding".into(), "g1".into()),
        ]),
    )
}

fn state_fields_for_version(
    spec: &WindowSpec,
    compiled: &CompiledWindowSpec,
    version: u32,
) -> Vec<Field> {
    let utc_timestamp = DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC")));
    let mut fields = vec![
        Field::new("_operation", DataType::UInt8, false),
        Field::new("window_start", utc_timestamp.clone(), false),
        Field::new("window_end", utc_timestamp, false),
        Field::new("_stable_group_key", DataType::LargeBinary, false),
    ];
    fields.extend(
        spec.group_by
            .iter()
            .zip(&compiled.group_columns)
            .map(|(name, column)| Field::new(name, column.data_type.clone(), true)),
    );
    for (ordinal, (aggregate, compiled_aggregate)) in
        spec.aggregates.iter().zip(&compiled.aggregates).enumerate()
    {
        let value_name = format!("_agg_{ordinal:04}_value");
        match aggregate.function {
            AggregateFunction::Count => {
                fields.push(Field::new(value_name, DataType::UInt64, true));
            }
            AggregateFunction::Sum => {
                fields.push(Field::new(
                    value_name,
                    compiled_aggregate.output_type.clone(),
                    true,
                ));
                if version >= WINDOW_SEGMENT_LAYOUT_VERSION
                    && compiled_aggregate.output_type == DataType::Float64
                {
                    fields.push(Field::new(
                        format!("_agg_{ordinal:04}_correction"),
                        DataType::Float64,
                        true,
                    ));
                }
            }
            AggregateFunction::Min | AggregateFunction::Max => {
                fields.push(Field::new(
                    value_name,
                    compiled_aggregate.input_type.clone(),
                    true,
                ));
            }
            AggregateFunction::Avg => {
                let state_type = match compiled_aggregate.input_type {
                    DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::UInt8
                    | DataType::UInt16
                    | DataType::UInt32
                    | DataType::UInt64 => DataType::FixedSizeBinary(16),
                    DataType::Float32 | DataType::Float64 => DataType::Float64,
                    _ => unreachable!("average input matrix validated at construction"),
                };
                fields.push(Field::new(value_name, state_type, true));
                fields.push(Field::new(
                    format!("_agg_{ordinal:04}_count"),
                    DataType::UInt64,
                    true,
                ));
                if version >= WINDOW_SEGMENT_LAYOUT_VERSION
                    && matches!(
                        compiled_aggregate.input_type,
                        DataType::Float32 | DataType::Float64
                    )
                {
                    fields.push(Field::new(
                        format!("_agg_{ordinal:04}_correction"),
                        DataType::Float64,
                        true,
                    ));
                }
            }
        }
    }
    fields
}

fn encode_state_segment(
    operations: &[StateOperationRow],
    spec: &WindowSpec,
    compiled: &CompiledWindowSpec,
    pipeline_fingerprint: &str,
    operator_id: &str,
) -> Result<Vec<u8>> {
    validate_state_operations(operations)?;
    let schema = state_schema(spec, compiled, pipeline_fingerprint, operator_id);
    let mut arrays = state_key_arrays(operations);
    append_group_state_arrays(&mut arrays, operations, compiled, operator_id)?;
    append_aggregate_state_arrays(&mut arrays, operations, spec, compiled, operator_id)?;
    write_state_ipc(&schema, arrays)
}

fn validate_state_operations(operations: &[StateOperationRow]) -> Result<()> {
    if operations.is_empty() {
        return Err(internal_error(
            "cannot encode an empty window state segment",
        ));
    }
    if operations.windows(2).any(|pair| pair[0].key >= pair[1].key) {
        return Err(internal_error(
            "window state operations are not in strict key order",
        ));
    }
    Ok(())
}

fn state_key_arrays(operations: &[StateOperationRow]) -> Vec<ArrayRef> {
    vec![
        Arc::new(UInt8Array::from(
            operations
                .iter()
                .map(|row| u8::from(row.tombstone))
                .collect::<Vec<_>>(),
        )),
        Arc::new(
            TimestampMicrosecondArray::from(
                operations
                    .iter()
                    .map(|row| row.key.start.as_micros())
                    .collect::<Vec<_>>(),
            )
            .with_timezone("UTC"),
        ),
        Arc::new(
            TimestampMicrosecondArray::from(
                operations
                    .iter()
                    .map(|row| row.key.end.as_micros())
                    .collect::<Vec<_>>(),
            )
            .with_timezone("UTC"),
        ),
        Arc::new(LargeBinaryArray::from_iter_values(
            operations.iter().map(|row| &*row.key.stable_group_key),
        )),
    ]
}

fn append_group_state_arrays(
    arrays: &mut Vec<ArrayRef>,
    operations: &[StateOperationRow],
    compiled: &CompiledWindowSpec,
    operator_id: &str,
) -> Result<()> {
    for (ordinal, group) in compiled.group_columns.iter().enumerate() {
        let values = operations
            .iter()
            .map(|row| row.entry.group_values[ordinal].clone())
            .collect::<Vec<_>>();
        arrays.push(scalar_array(&group.data_type, &values, operator_id)?);
    }
    Ok(())
}

fn append_aggregate_state_arrays(
    arrays: &mut Vec<ArrayRef>,
    operations: &[StateOperationRow],
    spec: &WindowSpec,
    compiled: &CompiledWindowSpec,
    operator_id: &str,
) -> Result<()> {
    for (ordinal, (aggregate, compiled_aggregate)) in
        spec.aggregates.iter().zip(&compiled.aggregates).enumerate()
    {
        append_accumulator_state_array(
            arrays,
            operations,
            ordinal,
            aggregate.function,
            compiled_aggregate,
            operator_id,
        )?;
    }
    Ok(())
}

fn write_state_ipc(schema: &Schema, arrays: Vec<ArrayRef>) -> Result<Vec<u8>> {
    let record = RecordBatch::try_new(Arc::new(schema.clone()), arrays)
        .map_err(|error| state_format(format!("window state batch is invalid: {error}")))?;
    let mut bytes = Vec::new();
    {
        let mut writer = FileWriter::try_new(&mut bytes, schema)
            .map_err(|error| state_format(format!("window state IPC header failed: {error}")))?;
        writer
            .write(&record)
            .map_err(|error| state_format(format!("window state IPC write failed: {error}")))?;
        writer
            .finish()
            .map_err(|error| state_format(format!("window state IPC finish failed: {error}")))?;
    }
    Ok(bytes)
}

fn append_accumulator_state_array(
    arrays: &mut Vec<ArrayRef>,
    operations: &[StateOperationRow],
    ordinal: usize,
    function: AggregateFunction,
    compiled: &CompiledAggregate,
    operator_id: &str,
) -> Result<()> {
    match function {
        AggregateFunction::Count
        | AggregateFunction::Sum
        | AggregateFunction::Min
        | AggregateFunction::Max => {
            let state_type = match function {
                AggregateFunction::Count => &DataType::UInt64,
                AggregateFunction::Sum => &compiled.output_type,
                AggregateFunction::Min | AggregateFunction::Max => &compiled.input_type,
                AggregateFunction::Avg => unreachable!(),
            };
            let values = operations
                .iter()
                .map(|row| {
                    if row.tombstone {
                        Ok(None)
                    } else {
                        accumulator_state_scalar(&row.entry.aggregates[ordinal])
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            arrays.push(scalar_array(state_type, &values, operator_id)?);
            if function == AggregateFunction::Sum && compiled.output_type == DataType::Float64 {
                arrays.push(float_correction_state_array(
                    operations,
                    ordinal,
                    operator_id,
                )?);
            }
        }
        AggregateFunction::Avg => append_average_state_arrays(
            arrays,
            operations,
            ordinal,
            &compiled.input_type,
            operator_id,
        )?,
    }
    Ok(())
}

fn append_average_state_arrays(
    arrays: &mut Vec<ArrayRef>,
    operations: &[StateOperationRow],
    ordinal: usize,
    input_type: &DataType,
    operator_id: &str,
) -> Result<()> {
    match input_type {
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
            arrays.push(average_state_array(
                operations,
                ordinal,
                AverageStateKind::Signed,
            )?);
        }
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
            arrays.push(average_state_array(
                operations,
                ordinal,
                AverageStateKind::Unsigned,
            )?);
        }
        DataType::Float32 | DataType::Float64 => {
            arrays.push(float_average_state_array(operations, ordinal, operator_id)?);
        }
        _ => unreachable!("average input matrix validated at construction"),
    }
    arrays.push(average_count_array(operations, ordinal)?);
    if matches!(input_type, DataType::Float32 | DataType::Float64) {
        arrays.push(float_correction_state_array(
            operations,
            ordinal,
            operator_id,
        )?);
    }
    Ok(())
}

/// Which fixed-width average family a state column carries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AverageStateKind {
    Signed,
    Unsigned,
}

impl AverageStateKind {
    fn label(self) -> &'static str {
        match self {
            Self::Signed => "signed",
            Self::Unsigned => "unsigned",
        }
    }
}

fn average_state_array(
    operations: &[StateOperationRow],
    ordinal: usize,
    kind: AverageStateKind,
) -> Result<ArrayRef> {
    let values = operations
        .iter()
        .map(
            |row| match (&row.entry.aggregates[ordinal], row.tombstone) {
                (_, true) => Ok(None),
                (AccumulatorValue::SignedAverage { sum, .. }, false)
                    if kind == AverageStateKind::Signed =>
                {
                    Ok(Some(sum.to_be_bytes()))
                }
                (AccumulatorValue::UnsignedAverage { sum, .. }, false)
                    if kind == AverageStateKind::Unsigned =>
                {
                    Ok(Some(sum.to_be_bytes()))
                }
                _ => Err(internal_error(format!(
                    "{} average state type mismatch",
                    kind.label()
                ))),
            },
        )
        .collect::<Result<Vec<_>>>()?;
    fixed_average_state_array(values, kind.label())
}

fn fixed_average_state_array(values: Vec<Option<[u8; 16]>>, label: &str) -> Result<ArrayRef> {
    FixedSizeBinaryArray::try_from_sparse_iter_with_size(values.into_iter(), 16)
        .map(|array| Arc::new(array) as ArrayRef)
        .map_err(|error| state_format(format!("{label} average state array failed: {error}")))
}

fn float_average_state_array(
    operations: &[StateOperationRow],
    ordinal: usize,
    operator_id: &str,
) -> Result<ArrayRef> {
    let values = operations
        .iter()
        .map(
            |row| match (&row.entry.aggregates[ordinal], row.tombstone) {
                (_, true) => Ok(None),
                (AccumulatorValue::FloatAverage { sum, .. }, false) => {
                    Ok(Some(ScalarValue::Float64(sum.sum.to_bits())))
                }
                _ => Err(internal_error("float average state type mismatch")),
            },
        )
        .collect::<Result<Vec<_>>>()?;
    scalar_array(&DataType::Float64, &values, operator_id)
}

fn float_correction_state_array(
    operations: &[StateOperationRow],
    ordinal: usize,
    operator_id: &str,
) -> Result<ArrayRef> {
    let values = operations
        .iter()
        .map(|row| {
            if row.tombstone {
                return Ok(None);
            }
            match &row.entry.aggregates[ordinal] {
                AccumulatorValue::FloatSum(Some(sum))
                | AccumulatorValue::FloatAverage { sum, .. } => {
                    Ok(Some(ScalarValue::Float64(sum.correction.to_bits())))
                }
                AccumulatorValue::FloatSum(None) => Ok(None),
                _ => Err(internal_error("float correction state type mismatch")),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    scalar_array(&DataType::Float64, &values, operator_id)
}

fn accumulator_state_scalar(accumulator: &AccumulatorValue) -> Result<Option<ScalarValue>> {
    match accumulator {
        AccumulatorValue::Count(value) => Ok(Some(ScalarValue::Unsigned(*value))),
        AccumulatorValue::SignedSum(value) => value
            .map(|value| {
                i64::try_from(value)
                    .map(ScalarValue::Signed)
                    .map_err(|_| internal_error("signed sum state escaped Int64"))
            })
            .transpose(),
        AccumulatorValue::UnsignedSum(value) => value
            .map(|value| {
                u64::try_from(value)
                    .map(ScalarValue::Unsigned)
                    .map_err(|_| internal_error("unsigned sum state escaped UInt64"))
            })
            .transpose(),
        AccumulatorValue::FloatSum(value) => {
            Ok(value.map(|value| ScalarValue::Float64(value.sum.to_bits())))
        }
        AccumulatorValue::Min(value) | AccumulatorValue::Max(value) => Ok(value.clone()),
        AccumulatorValue::SignedAverage { .. }
        | AccumulatorValue::UnsignedAverage { .. }
        | AccumulatorValue::FloatAverage { .. } => Err(internal_error(
            "average state requires two physical columns",
        )),
    }
}

fn average_count_array(operations: &[StateOperationRow], ordinal: usize) -> Result<ArrayRef> {
    let values = operations
        .iter()
        .map(|row| {
            if row.tombstone {
                return Ok(None);
            }
            match &row.entry.aggregates[ordinal] {
                AccumulatorValue::SignedAverage { count, .. }
                | AccumulatorValue::UnsignedAverage { count, .. }
                | AccumulatorValue::FloatAverage { count, .. } => Ok(Some(*count)),
                _ => Err(internal_error("average count state type mismatch")),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Arc::new(UInt64Array::from(values)))
}

fn output_schema(
    input_schema: &Schema,
    spec: &WindowSpec,
    compiled: &CompiledWindowSpec,
) -> SchemaRef {
    let utc_timestamp = DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC")));
    let mut fields = vec![
        Field::new("window_start", utc_timestamp.clone(), false),
        Field::new("window_end", utc_timestamp, false),
    ];
    fields.extend(
        compiled
            .group_columns
            .iter()
            .map(|column| input_schema.field(column.index).clone()),
    );
    fields.extend(
        spec.aggregates
            .iter()
            .zip(&compiled.aggregates)
            .map(|(aggregate, compiled)| {
                Field::new(
                    &aggregate.output,
                    compiled.output_type.clone(),
                    aggregate.function != AggregateFunction::Count,
                )
            }),
    );
    Arc::new(Schema::new(fields))
}

fn exact_field_index(schema: &Schema, column: &str) -> Result<usize> {
    let matches = schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, field)| field.name() == column)
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    match matches.as_slice() {
        [index] => Ok(*index),
        [] => Err(compile_error(format!(
            "window column {column:?} does not exist in the input schema"
        ))),
        _ => Err(compile_error(format!(
            "window column {column:?} is ambiguous in the input schema"
        ))),
    }
}

fn validate_event_time_type(data_type: &DataType, column: &str) -> Result<()> {
    let DataType::Timestamp(_, timezone) = data_type else {
        return Err(compile_error(format!(
            "window event-time column {column:?} must be an Arrow timestamp, found {data_type}"
        )));
    };
    if timezone
        .as_deref()
        .is_some_and(|timezone| timezone != "UTC")
    {
        return Err(compile_error(format!(
            "window event-time column {column:?} must be timezone-naive or UTC"
        )));
    }
    Ok(())
}

fn supports_group_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Date32
            | DataType::Date64
    ) || matches!(
        data_type,
        DataType::Timestamp(TimeUnit::Microsecond, timezone)
            if timezone.as_deref().is_none_or(|timezone| timezone == "UTC")
    )
}

fn aggregate_output_type(function: AggregateFunction, input: &DataType) -> Option<DataType> {
    match function {
        AggregateFunction::Count => Some(DataType::UInt64),
        AggregateFunction::Sum => numeric_output_type(input),
        AggregateFunction::Avg if is_numeric(input) => Some(DataType::Float64),
        AggregateFunction::Min | AggregateFunction::Max if supports_ordered_aggregate(input) => {
            Some(input.clone())
        }
        AggregateFunction::Avg | AggregateFunction::Min | AggregateFunction::Max => None,
    }
}

fn numeric_output_type(input: &DataType) -> Option<DataType> {
    match input {
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
            Some(DataType::Int64)
        }
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
            Some(DataType::UInt64)
        }
        DataType::Float32 | DataType::Float64 => Some(DataType::Float64),
        _ => None,
    }
}

fn is_numeric(input: &DataType) -> bool {
    numeric_output_type(input).is_some()
}

fn supports_ordered_aggregate(input: &DataType) -> bool {
    is_numeric(input)
        || matches!(
            input,
            DataType::Boolean
                | DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Date32
                | DataType::Date64
        )
        || matches!(
            input,
            DataType::Timestamp(TimeUnit::Microsecond, timezone)
                if timezone.as_deref().is_none_or(|timezone| timezone == "UTC")
        )
}

fn configuration(spec: &WindowSpec) -> Result<JsonMap> {
    let geometry = serde_json::to_value(spec.geometry).map_err(|error| format_error(&error))?;
    let aggregates =
        serde_json::to_value(&spec.aggregates).map_err(|error| format_error(&error))?;
    Ok(JsonMap::from([
        ("kind".into(), json!("window_aggregate")),
        (
            "state_layout_version".into(),
            json!(WINDOW_STATE_LAYOUT_VERSION),
        ),
        ("event_time_column".into(), json!(spec.event_time_column)),
        ("geometry".into(), geometry),
        ("group_by".into(), json!(spec.group_by)),
        ("aggregates".into(), aggregates),
        ("group_key_encoding".into(), json!("g1")),
        ("max_group_key_bytes".into(), json!(MAX_GROUP_KEY_BYTES)),
        ("null_event_time_policy".into(), json!("drop")),
    ]))
}

fn validate_geometry(geometry: WindowGeometry) -> Result<()> {
    let (size, slide) = match geometry {
        WindowGeometry::Tumbling { size_micros } => (size_micros, size_micros),
        WindowGeometry::Hopping {
            size_micros,
            slide_micros,
        } => (size_micros, slide_micros),
    };
    if size == 0 {
        return Err(invalid_argument(
            "window.geometry.size",
            "must be greater than zero",
        ));
    }
    if slide == 0 {
        return Err(invalid_argument(
            "window.geometry.slide",
            "must be greater than zero",
        ));
    }
    if size % slide != 0 {
        return Err(invalid_argument(
            "window.geometry",
            "size must be an exact multiple of slide",
        ));
    }
    if size / slide > MAX_WINDOW_OVERLAP {
        return Err(invalid_argument(
            "window.geometry",
            "window overlap exceeds MAX_WINDOW_OVERLAP",
        ));
    }
    Ok(())
}

fn exact_duration_micros(duration: Duration, field: &str) -> Result<u64> {
    let nanos = duration.as_nanos();
    if nanos == 0 {
        return Err(invalid_argument(field, "must be greater than zero"));
    }
    if !nanos.is_multiple_of(1_000) {
        return Err(invalid_argument(
            field,
            "must be an exact multiple of one microsecond",
        ));
    }
    u64::try_from(nanos / 1_000)
        .map_err(|_| invalid_argument(field, "exceeds the serialized microsecond range"))
}

fn is_reserved_output(value: &str) -> bool {
    matches!(value, "window_start" | "window_end")
}

fn invalid_argument(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}

fn format_error(error: &serde_json::Error) -> CalcFlowError {
    CalcFlowError::Format {
        message: error.to_string(),
    }
}

fn deserialize_required_option<'de, D, T>(
    deserializer: D,
) -> std::result::Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BatchMetadata, StateBudget};

    const HIGH_CARDINALITY_ROWS: usize = 400_000;
    const LEGACY_PROJECT_JSON_LIMIT: usize = 10 * 1024 * 1024;

    /// The pre-iterator eager assignment semantics the lazy iterator must match.
    fn eager_window_assignments(
        event_time: EventTime,
        geometry: CompiledWindowGeometry,
    ) -> std::result::Result<Vec<(EventTime, EventTime)>, String> {
        let time = i128::from(event_time.as_micros());
        let slide = i128::from(geometry.slide_micros);
        let latest_start = time.div_euclid(slide) * slide;
        (0..geometry.overlap)
            .rev()
            .map(|offset| {
                window_assignment(
                    latest_start,
                    slide,
                    i128::from(geometry.size_micros),
                    offset,
                )
            })
            .collect()
    }

    #[test]
    fn window_assignment_iterator_matches_eager_assignments_at_boundaries() {
        let geometries = [
            (1, 1),
            (100, 100),
            (100, 10),
            (1_024, 1),
            (1 << 62, 1 << 52),
            (1 << 63, 1 << 63),
            (1 << 63, 1 << 54),
            (u64::MAX, u64::MAX),
        ];
        let times = [
            i64::MIN,
            i64::MIN + 1,
            i64::MIN + 99,
            -101,
            -100,
            -1,
            0,
            1,
            99,
            100,
            i64::MAX - 1_023,
            i64::MAX - 1,
            i64::MAX,
        ];
        for (size_micros, slide_micros) in geometries {
            let geometry = CompiledWindowGeometry {
                size_micros,
                slide_micros,
                overlap: size_micros / slide_micros,
            };
            for time in times {
                let event_time = EventTime::from_micros(time);
                let lazy =
                    window_assignments(event_time, geometry).map(Iterator::collect::<Vec<_>>);
                assert_eq!(
                    lazy,
                    eager_window_assignments(event_time, geometry),
                    "size={size_micros} slide={slide_micros} time={time}"
                );
            }
        }
    }

    /// The slide-interval cache must reproduce the eager assignment path
    /// exactly, across repeats, interval crossings in both directions, and
    /// the i64 extremes.
    #[test]
    fn cached_latest_window_start_matches_eager_assignments() {
        let geometries = [
            (1, 1),
            (100, 100),
            (100, 10),
            (1_024, 1),
            (1 << 62, 1 << 52),
            (1 << 63, 1 << 63),
            (1 << 63, 1 << 54),
            (u64::MAX, u64::MAX),
        ];
        let times = [
            0_i64,
            0,
            1,
            99,
            100,
            100,
            101,
            99,
            0,
            -1,
            -100,
            -101,
            -100,
            -1,
            0,
            1,
            99,
            100,
            i64::MIN,
            i64::MIN + 1,
            i64::MIN + 99,
            i64::MAX - 1_023,
            i64::MAX - 1,
            i64::MAX,
            7,
            7,
        ];
        for (size_micros, slide_micros) in geometries {
            let geometry = CompiledWindowGeometry {
                size_micros,
                slide_micros,
                overlap: size_micros / slide_micros,
            };
            let mut cache = None;
            for time in times {
                let event_time = EventTime::from_micros(time);
                let latest = latest_window_start(event_time, geometry, &mut cache);
                let cached =
                    assignments_from_latest(latest, geometry).map(Iterator::collect::<Vec<_>>);
                assert_eq!(
                    cached,
                    eager_window_assignments(event_time, geometry),
                    "size={size_micros} slide={slide_micros} time={time}"
                );
            }
        }
    }

    fn budget_test_batch(times: &[i64]) -> Batch {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("amount", DataType::Int64, false),
        ]));
        let record = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(TimestampMicrosecondArray::from(times.to_vec())) as ArrayRef,
                Arc::new(Int64Array::from(vec![1; times.len()])) as ArrayRef,
            ],
        )
        .unwrap();
        Batch::table(vec![record], BatchMetadata::default()).unwrap()
    }

    fn budget_test_string_batch(value: &str) -> Batch {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("value", DataType::Utf8, false),
        ]));
        let record = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![0])) as ArrayRef,
                Arc::new(StringArray::from(vec![value])) as ArrayRef,
            ],
        )
        .unwrap();
        Batch::table(vec![record], BatchMetadata::default()).unwrap()
    }

    fn budget_test_job() -> crate::StreamJobContext {
        crate::StreamJobContext::new(
            1,
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        )
    }

    #[tokio::test]
    async fn test_window_encoding_requires_an_open_job_morsel_pool() {
        let mut operator = checkpoint_segment_operator();
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", budget_test_batch(&[0, 1]), &context, &mut output)
            .await
            .unwrap();
        job.managed_morsel_owner().close_and_drain().await.unwrap();

        let result = operator.prepare_checkpoint_async(&context).await;
        assert!(matches!(result, Err(CalcFlowError::Cancelled { .. })));
    }

    struct RejectOutput;

    #[async_trait]
    impl StreamCollector for RejectOutput {
        async fn emit(&mut self, _port: &str, _batch: Batch) -> Result<()> {
            Err(operator_error("window", "output rejected"))
        }
    }

    #[tokio::test]
    async fn test_checkpoint_disabled_window_releases_only_accepted_output() {
        let mut operator = checkpoint_segment_operator();
        operator
            .set_state_budget(StateBudget::new(1, 1_048_576).unwrap())
            .unwrap();
        let job = budget_test_job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", budget_test_batch(&[0, 1]), &context, &mut output)
            .await
            .unwrap();
        assert_eq!(operator.state.accumulators.len(), 1);
        assert!(operator.state.accumulator_bytes > 0);
        assert!(operator.state.prepared_segments.is_empty());
        let before_bytes = operator.state.accumulator_bytes;
        let error = operator
            .on_watermark(
                EventTime::from_micros(60_000_000),
                &context,
                &mut RejectOutput,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("output rejected"));
        assert_eq!(operator.state.accumulators.len(), 1);
        assert_eq!(operator.state.accumulator_bytes, before_bytes);
        assert!(operator.state.last_input_watermark.is_none());
        operator
            .on_watermark(EventTime::from_micros(60_000_000), &context, &mut output)
            .await
            .unwrap();
        let emitted = output.drain("output");
        assert_eq!(emitted[0].as_data().unwrap().num_rows(), 1);
        assert!(operator.state.accumulators.is_empty());
        assert_eq!(operator.state.accumulator_bytes, 0);
        assert!(operator.state.prepared_segments.is_empty());
        operator
            .process_data(
                "input",
                budget_test_batch(&[60_000_000]),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        operator.on_end(&context, &mut output).await.unwrap();
        assert_eq!(output.drain("output")[0].as_data().unwrap().num_rows(), 1);
        assert!(operator.state.accumulators.is_empty());
        assert_eq!(operator.state.accumulator_bytes, 0);
        assert!(operator.state.prepared_segments.is_empty());
    }

    #[tokio::test]
    async fn window_state_row_budget_rejects_whole_batch_before_installing_it() {
        let mut operator = checkpoint_segment_operator();
        operator
            .set_state_budget(StateBudget::new(1, 1_048_576).unwrap())
            .unwrap();
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());

        let error = operator
            .process_data(
                "input",
                budget_test_batch(&[0, 60_000_000]),
                &context,
                &mut output,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("window state budget exceeded"));
        assert!(operator.state.accumulators.is_empty());

        operator
            .process_data("input", budget_test_batch(&[0]), &context, &mut output)
            .await
            .unwrap();
        assert_eq!(operator.state.accumulators.len(), 1);
        let previous_budget = operator.state_budget;
        assert!(
            operator
                .set_state_budget(StateBudget::new(1, 1).unwrap())
                .is_err()
        );
        assert_eq!(operator.state_budget, previous_budget);
    }

    #[tokio::test]
    async fn window_state_byte_budget_rejects_one_group() {
        let mut operator = checkpoint_segment_operator();
        operator
            .set_state_budget(StateBudget::new(10, 1).unwrap())
            .unwrap();
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());

        let error = operator
            .process_data("input", budget_test_batch(&[0]), &context, &mut output)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("window state budget exceeded"));
        assert!(operator.state.accumulators.is_empty());
    }

    #[tokio::test]
    async fn window_state_budget_tracks_min_string_growth_without_changing_live_state() {
        let schema = budget_test_string_batch("z")
            .table_payload()
            .unwrap()
            .batches()[0]
            .schema();
        let spec = WindowSpec::tumbling("event_time", Duration::from_mins(1))
            .unwrap()
            .aggregate(AggregateFunction::Min, "value", "minimum")
            .unwrap();
        let mut operator = WindowAggregateOperator::new("window", schema, spec).unwrap();
        operator
            .set_state_budget(StateBudget::new(1, 250).unwrap())
            .unwrap();
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data(
                "input",
                budget_test_string_batch("z"),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        let previous_bytes = operator.state.accumulator_bytes;

        let error = operator
            .process_data(
                "input",
                budget_test_string_batch(&"a".repeat(200)),
                &context,
                &mut output,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("window state budget exceeded"));
        assert_eq!(operator.state.accumulator_bytes, previous_bytes);
        let entry = operator.state.accumulators.values().next().unwrap();
        assert!(matches!(
            &entry.aggregates[0],
            AccumulatorValue::Min(Some(ScalarValue::String(value))) if value == "z"
        ));

        operator
            .process_data(
                "input",
                budget_test_string_batch("y"),
                &context,
                &mut output,
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn hopping_window_budget_rejects_mid_row_without_partial_state() {
        let schema = budget_test_batch(&[15]).table_payload().unwrap().batches()[0].schema();
        let spec = WindowSpec::hopping(
            "event_time",
            Duration::from_micros(60),
            Duration::from_micros(10),
        )
        .unwrap()
        .aggregate(AggregateFunction::Count, "amount", "count_amount")
        .unwrap();
        let mut operator = WindowAggregateOperator::new("window", schema, spec).unwrap();
        operator
            .set_state_budget(StateBudget::new(1, 1_048_576).unwrap())
            .unwrap();
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());

        let error = operator
            .process_data("input", budget_test_batch(&[15]), &context, &mut output)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("window state budget exceeded"));
        assert!(operator.state.accumulators.is_empty());
        assert_eq!(operator.state.accumulator_bytes, 0);
    }

    thread_local! {
        pub(super) static CLOSE_MARK_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[tokio::test]
    async fn partial_same_epoch_close_keeps_only_tail_and_restores_it() {
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut operator = checkpoint_segment_operator();
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let times = (0..1025).map(|n| n * 60_000_000_i64).collect::<Vec<_>>();
        operator
            .process_data("input", budget_test_batch(&times), &context, &mut output)
            .await
            .unwrap();
        let watermark = EventTime::from_micros(times[1024]);
        operator
            .on_watermark(watermark, &context, &mut RejectOutput)
            .await
            .unwrap_err();
        assert_eq!(operator.state.checkpoint_marks.len(), 1025);
        CLOSE_MARK_PROBES.set(0);
        operator
            .on_watermark(watermark, &context, &mut output)
            .await
            .unwrap();
        assert_eq!(operator.state.checkpoint_marks.len(), 1);
        let snapshot = operator.checkpoint(crate::Epoch::INITIAL).unwrap();
        let mut restored = checkpoint_segment_operator();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.state.accumulators.len(), 1);
        assert_eq!(
            restored
                .state
                .accumulators
                .first_key_value()
                .unwrap()
                .0
                .start,
            watermark
        );
        assert_eq!(CLOSE_MARK_PROBES.get(), 0);
    }

    #[tokio::test]
    async fn complete_same_epoch_close_skips_per_key_mark_probes() {
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut operator = checkpoint_segment_operator();
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let batch = budget_test_batch(&[0, 60_000_000, 120_000_000]);
        operator
            .process_data("input", batch, &context, &mut output)
            .await
            .unwrap();
        assert_eq!(operator.state.checkpoint_marks.len(), 3);
        operator
            .on_end(&context, &mut RejectOutput)
            .await
            .unwrap_err();
        assert_eq!(operator.state.checkpoint_marks.len(), 3);
        CLOSE_MARK_PROBES.set(0);
        operator.on_end(&context, &mut output).await.unwrap();
        assert_eq!(output.drain("output")[0].as_data().unwrap().num_rows(), 3);
        assert!(operator.state.checkpoint_marks.is_empty());
        assert_eq!(CLOSE_MARK_PROBES.get(), 0);
        assert!(
            operator
                .checkpoint(crate::Epoch::INITIAL)
                .unwrap()
                .segments
                .is_empty()
        );
    }

    #[tokio::test]
    async fn partial_close_preserves_new_marks_when_counts_match() {
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut operator = checkpoint_segment_operator();
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", budget_test_batch(&[0]), &context, &mut output)
            .await
            .unwrap();
        operator.checkpoint(crate::Epoch::INITIAL).unwrap();
        operator
            .process_data(
                "input",
                budget_test_batch(&[60_000_000]),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        assert_eq!(operator.state.checkpoint_marks.len(), 1);
        operator
            .on_watermark(EventTime::from_micros(60_000_000), &context, &mut output)
            .await
            .unwrap();
        assert_eq!(operator.state.checkpoint_marks.len(), 2);
        let snapshot = operator.checkpoint(crate::Epoch::new(2).unwrap()).unwrap();
        let mut restored = checkpoint_segment_operator();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.state.accumulators.len(), 1);
        let (key, _) = restored.state.accumulators.first_key_value().unwrap();
        assert_eq!(key.start, EventTime::from_micros(60_000_000));
    }

    #[tokio::test]
    async fn large_partial_close_keeps_the_persisted_update_tombstone() {
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut operator = checkpoint_segment_operator();
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", budget_test_batch(&[0]), &context, &mut output)
            .await
            .unwrap();
        operator.checkpoint(crate::Epoch::INITIAL).unwrap();

        // All live keys have marks, but the first key predates this epoch.
        let times = (0..=256).map(|n| n * 60_000_000_i64).collect::<Vec<_>>();
        operator
            .process_data("input", budget_test_batch(&times), &context, &mut output)
            .await
            .unwrap();
        assert_eq!(operator.state.checkpoint_marks.len(), times.len());
        let watermark = EventTime::from_micros(times[256]);
        operator
            .on_watermark(watermark, &context, &mut output)
            .await
            .unwrap();
        assert_eq!(operator.state.checkpoint_marks.len(), 2);
        let snapshot = operator.checkpoint(crate::Epoch::new(2).unwrap()).unwrap();
        let mut restored = checkpoint_segment_operator();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.state.accumulators.len(), 1);
        assert_eq!(
            restored
                .state
                .accumulators
                .first_key_value()
                .unwrap()
                .0
                .start,
            watermark
        );
    }

    #[tokio::test]
    async fn complete_close_keeps_tombstone_for_a_persisted_update() {
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut operator = checkpoint_segment_operator();
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", budget_test_batch(&[0]), &context, &mut output)
            .await
            .unwrap();
        operator.checkpoint(crate::Epoch::INITIAL).unwrap();
        operator
            .process_data("input", budget_test_batch(&[1]), &context, &mut output)
            .await
            .unwrap();
        assert_eq!(operator.state.checkpoint_marks.len(), 1);
        operator.on_end(&context, &mut output).await.unwrap();
        let snapshot = operator.checkpoint(crate::Epoch::new(2).unwrap()).unwrap();
        let mut restored = checkpoint_segment_operator();
        restored.restore(&snapshot).unwrap();
        assert!(restored.state.accumulators.is_empty());
    }

    #[tokio::test]
    async fn checkpointing_window_releases_only_accepted_output() {
        let mut operator = checkpoint_segment_operator();
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", budget_test_batch(&[0, 1]), &context, &mut output)
            .await
            .unwrap();
        let before_bytes = operator.state.accumulator_bytes;
        let error = operator
            .on_watermark(
                EventTime::from_micros(60_000_000),
                &context,
                &mut RejectOutput,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("output rejected"));
        assert_eq!(operator.state.accumulators.len(), 1);
        assert_eq!(operator.state.accumulator_bytes, before_bytes);
        assert!(operator.state.last_input_watermark.is_none());
        assert!(operator.state.prepared_segments.is_empty());

        operator
            .on_watermark(EventTime::from_micros(60_000_000), &context, &mut output)
            .await
            .unwrap();
        assert_eq!(output.drain("output")[0].as_data().unwrap().num_rows(), 1);
        assert!(operator.state.accumulators.is_empty());
        assert_eq!(operator.state.accumulator_bytes, 0);
        // The window opened and closed inside one epoch, so its upsert and
        // tombstone cancel out: the checkpoint carries no segments at all.
        assert!(operator.state.prepared_segments.is_empty());
        let snapshot = operator.checkpoint(crate::Epoch::INITIAL).unwrap();
        assert!(snapshot.segments.is_empty());
    }

    /// Rejection of the first chunk leaves the entire window state, including
    /// its output sequence and pending checkpoint operations, unchanged.
    #[tokio::test]
    async fn rejected_prefix_close_preserves_state_identically() {
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let batches = [
            budget_test_batch(&[0, 1, 60_000_000]),
            budget_test_batch(&[120_000_000, 2]),
        ];

        let mut pristine = checkpoint_segment_operator();
        let mut ignored = crate::EdgeCollector::new(pristine.output_ports().to_vec());
        for batch in batches.iter().cloned() {
            pristine
                .process_data("input", batch, &context, &mut ignored)
                .await
                .unwrap();
        }
        let before = pristine.checkpoint(crate::Epoch::INITIAL).unwrap();

        let mut operator = checkpoint_segment_operator();
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        for batch in batches {
            operator
                .process_data("input", batch, &context, &mut output)
                .await
                .unwrap();
        }
        let error = operator
            .on_watermark(
                EventTime::from_micros(180_000_000),
                &context,
                &mut RejectOutput,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("output rejected"));
        let after = operator.checkpoint(crate::Epoch::INITIAL).unwrap();
        assert_eq!(before.inline_metadata, after.inline_metadata);
        assert_eq!(before.segments, after.segments);

        operator
            .on_watermark(EventTime::from_micros(180_000_000), &context, &mut output)
            .await
            .unwrap();
        let emitted = output.drain("output");
        assert_eq!(emitted.len(), 1);
        let record = emitted[0].as_data().unwrap();
        assert_eq!(record.table_payload().unwrap().batches()[0].num_rows(), 3);
        assert!(operator.state.accumulators.is_empty());
        assert_eq!(operator.state.accumulator_bytes, 0);
    }

    /// A chunking failure happens before any emission, so the closed prefix
    /// must be merged back: accumulators, budget charge, watermark, and
    /// pending checkpoint marks stay retryable.
    #[tokio::test]
    async fn failed_output_chunking_restores_the_closed_prefix() {
        let mut operator = checkpoint_segment_operator();
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let tiny = StreamOperatorContext::new(&job, "window", None)
            .with_output_budget(crate::EdgeBudget::new(1, 8).unwrap());
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", budget_test_batch(&[0, 1]), &context, &mut output)
            .await
            .unwrap();
        let before_bytes = operator.state.accumulator_bytes;

        let error = operator
            .on_watermark(EventTime::from_micros(60_000_000), &tiny, &mut output)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("byte budget"), "{error}");
        assert_eq!(operator.state.accumulators.len(), 1);
        assert_eq!(operator.state.accumulator_bytes, before_bytes);
        assert!(operator.state.last_input_watermark.is_none());
        assert!(operator.state.prepared_segments.is_empty());
        assert!(
            operator
                .state
                .checkpoint_marks
                .values()
                .all(|mark| mark.closed_group_values.is_none()),
            "a failed close must not mark tombstones"
        );

        operator
            .on_watermark(EventTime::from_micros(60_000_000), &context, &mut output)
            .await
            .unwrap();
        assert_eq!(output.drain("output")[0].as_data().unwrap().num_rows(), 1);
        assert!(operator.state.accumulators.is_empty());
        assert_eq!(operator.state.accumulator_bytes, 0);
    }

    /// Bulk append and per-key insert must merge a batch into live state
    /// identically, with batch values replacing the live ones they share.
    #[test]
    fn merging_batch_accumulators_matches_per_key_insert() {
        let key = |start: i64| WindowKey {
            start: EventTime::from_micros(start),
            end: EventTime::from_micros(start + 10),
            stable_group_key: Arc::from([]),
        };
        let entry = |total: i64| AccumulatorRow {
            group_values: Arc::from([]),
            aggregates: vec![AccumulatorValue::SignedSum(Some(i128::from(total)))],
        };
        let summary = |accumulators: &BTreeMap<WindowKey, AccumulatorRow>| {
            accumulators
                .iter()
                .map(|(key, entry)| {
                    let total = finalize_accumulator(&entry.aggregates[0]).unwrap();
                    (key.start, format!("{total:?}"))
                })
                .collect::<Vec<_>>()
        };
        // Empty live state and a large batch append; small batches insert.
        for (live, batch) in [(0, 5), (64, 40), (64, 1), (3, 64)] {
            let state = (0..live)
                .map(|start| (key(start * 10), entry(start)))
                .collect::<BTreeMap<_, _>>();
            let update = (0..batch)
                .map(|start| (key(start * 5), entry(-start)))
                .collect::<BTreeMap<_, _>>();
            let mut expected = state.clone();
            expected.extend(update.clone());
            let mut merged = state;
            merge_accumulators(&mut merged, update);
            assert_eq!(
                summary(&merged),
                summary(&expected),
                "live={live} batch={batch}"
            );
        }
    }

    /// A persisted window that closes and is then re-opened inside the same
    /// epoch, by a row whose context watermark lags the last close, is live
    /// again: the next checkpoint owes its latest value, not the tombstone.
    #[tokio::test]
    async fn reopened_persisted_window_survives_the_next_checkpoint() {
        let mut operator = checkpoint_segment_operator();
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", budget_test_batch(&[0]), &context, &mut output)
            .await
            .unwrap();
        operator.checkpoint(crate::Epoch::INITIAL).unwrap();
        operator
            .on_watermark(EventTime::from_micros(60_000_000), &context, &mut output)
            .await
            .unwrap();
        assert_eq!(output.drain("output").len(), 1);
        operator
            .process_data("input", budget_test_batch(&[1, 2]), &context, &mut output)
            .await
            .unwrap();
        let snapshot = operator.checkpoint(crate::Epoch::new(2).unwrap()).unwrap();

        let mut restored = checkpoint_segment_operator();
        restored.restore(&snapshot).unwrap();
        let live = |operator: &WindowAggregateOperator| {
            operator
                .state
                .accumulators
                .iter()
                .map(|(key, entry)| {
                    let finals = entry
                        .aggregates
                        .iter()
                        .map(|value| finalize_accumulator(value).unwrap())
                        .collect::<Vec<_>>();
                    (key.clone(), format!("{finals:?}"))
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(live(&restored), live(&operator));
        assert_eq!(restored.state.accumulators.len(), 1);
        assert_eq!(
            restored.state.accumulator_bytes,
            operator.state.accumulator_bytes
        );
    }

    #[tokio::test]
    async fn window_state_budget_releases_closed_groups_when_emitted() {
        let mut operator = checkpoint_segment_operator();
        operator
            .set_state_budget(StateBudget::new(1, 1_048_576).unwrap())
            .unwrap();
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", budget_test_batch(&[0]), &context, &mut output)
            .await
            .unwrap();

        operator
            .on_watermark(EventTime::from_micros(60_000_000), &context, &mut output)
            .await
            .unwrap();
        assert!(operator.state.accumulators.is_empty());
        assert_eq!(operator.state.accumulator_bytes, 0);

        operator
            .process_data(
                "input",
                budget_test_batch(&[60_000_000]),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        assert_eq!(operator.state.accumulators.len(), 1);
        let open_bytes = operator.state.accumulator_bytes;
        operator.checkpoint(crate::Epoch::INITIAL).unwrap();
        assert_eq!(operator.state.accumulators.len(), 1);
        assert_eq!(operator.state.accumulator_bytes, open_bytes);
    }

    #[tokio::test]
    async fn window_state_budget_rejects_restore_without_replacing_live_state() {
        let mut source = checkpoint_segment_operator();
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = crate::EdgeCollector::new(source.output_ports().to_vec());
        source
            .process_data(
                "input",
                budget_test_batch(&[0, 60_000_000]),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        let snapshot = source.checkpoint(crate::Epoch::INITIAL).unwrap();

        let mut restored = checkpoint_segment_operator();
        restored
            .set_state_budget(StateBudget::new(1, 1_048_576).unwrap())
            .unwrap();
        let error = restored.restore(&snapshot).unwrap_err();
        assert!(error.to_string().contains("window state budget exceeded"));
        assert!(restored.state.accumulators.is_empty());
    }

    #[tokio::test]
    async fn restored_window_state_budget_applies_to_next_batch() {
        let mut source = checkpoint_segment_operator();
        let job = budget_test_job();
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = crate::EdgeCollector::new(source.output_ports().to_vec());
        source
            .process_data("input", budget_test_batch(&[0]), &context, &mut output)
            .await
            .unwrap();
        let snapshot = source.checkpoint(crate::Epoch::INITIAL).unwrap();

        let mut restored = checkpoint_segment_operator();
        restored
            .set_state_budget(StateBudget::new(1, 1_048_576).unwrap())
            .unwrap();
        restored.restore(&snapshot).unwrap();
        let previous_bytes = restored.state.accumulator_bytes;
        let mut output = crate::EdgeCollector::new(restored.output_ports().to_vec());
        let error = restored
            .process_data(
                "input",
                budget_test_batch(&[60_000_000]),
                &context,
                &mut output,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("window state budget exceeded"));
        assert_eq!(restored.state.accumulators.len(), 1);
        assert_eq!(restored.state.accumulator_bytes, previous_bytes);
    }

    #[test]
    fn float_sum_and_average_recover_low_order_terms() {
        let mut sum = AccumulatorValue::FloatSum(None);
        let mut average = AccumulatorValue::FloatAverage {
            sum: CompensatedSum::new(0.0),
            count: 0,
        };
        for value in [1.0e16, 1.0, -1.0e16] {
            let scalar = ScalarValue::Float64(f64::to_bits(value));
            update_accumulator(&mut sum, AggregateFunction::Sum, scalar.clone()).unwrap();
            update_accumulator(&mut average, AggregateFunction::Avg, scalar).unwrap();
        }
        let sum = finalize_accumulator(&sum).unwrap().unwrap();
        let average = finalize_accumulator(&average).unwrap().unwrap();
        assert_eq!(float_value(&sum).unwrap().to_bits(), 1.0_f64.to_bits());
        assert_eq!(
            float_value(&average).unwrap().to_bits(),
            (1.0_f64 / 3.0).to_bits()
        );
    }

    #[test]
    fn float_compensation_survives_checkpoint_segment_restore() {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("amount", DataType::Float64, false),
        ]));
        let spec = WindowSpec::tumbling("event_time", Duration::from_mins(1))
            .unwrap()
            .aggregate(AggregateFunction::Sum, "amount", "total")
            .unwrap()
            .aggregate(AggregateFunction::Avg, "amount", "mean")
            .unwrap();
        let mut source =
            WindowAggregateOperator::new("window", Arc::clone(&schema), spec.clone()).unwrap();
        let mut sum = AccumulatorValue::FloatSum(None);
        let mut average = AccumulatorValue::FloatAverage {
            sum: CompensatedSum::new(0.0),
            count: 0,
        };
        for value in [1.0e16, 1.0] {
            let scalar = ScalarValue::Float64(f64::to_bits(value));
            update_accumulator(&mut sum, AggregateFunction::Sum, scalar.clone()).unwrap();
            update_accumulator(&mut average, AggregateFunction::Avg, scalar).unwrap();
        }
        let operations = vec![StateOperationRow {
            key: WindowKey {
                start: EventTime::from_micros(0),
                end: EventTime::from_micros(60_000_000),
                stable_group_key: Arc::from([]),
            },
            entry: AccumulatorRow {
                group_values: Arc::from([]),
                aggregates: vec![sum, average],
            },
            tombstone: false,
        }];
        let fingerprint = "a".repeat(64);
        let bytes =
            encode_state_segment(&operations, &spec, &source.compiled, &fingerprint, "window")
                .unwrap();
        source.state.pipeline_fingerprint = Some(fingerprint);
        source.state.operator_id = Some("window".into());
        source
            .state
            .accumulators
            .insert(operations[0].key.clone(), operations[0].entry.clone());
        source.state.prepared_segments.push(PreparedStateSegment {
            kind: SegmentKind::Delta,
            bytes,
        });
        let snapshot = source.checkpoint(crate::Epoch::INITIAL).unwrap();
        let mut restored = WindowAggregateOperator::new("window", schema, spec).unwrap();
        restored.restore(&snapshot).unwrap();
        let mut decoded = restored
            .state
            .accumulators
            .values()
            .next()
            .unwrap()
            .aggregates
            .clone();
        for (function, accumulator) in [AggregateFunction::Sum, AggregateFunction::Avg]
            .into_iter()
            .zip(&mut decoded)
        {
            update_accumulator(
                accumulator,
                function,
                ScalarValue::Float64((-1.0e16_f64).to_bits()),
            )
            .unwrap();
        }
        let sum = finalize_accumulator(&decoded[0]).unwrap().unwrap();
        let average = finalize_accumulator(&decoded[1]).unwrap().unwrap();
        assert_eq!(float_value(&sum).unwrap().to_bits(), 1.0_f64.to_bits());
        assert_eq!(
            float_value(&average).unwrap().to_bits(),
            (1.0_f64 / 3.0).to_bits()
        );
    }

    #[test]
    fn legacy_float_snapshot_is_rewritten_as_compensated_base() {
        let (mut operator, spec) = legacy_float_window_operator();
        operator.state.operator_id = Some("window".into());
        let fingerprint = "a".repeat(64);
        let legacy_schema = state_schema_for_version(
            &spec,
            &operator.compiled,
            &fingerprint,
            "window",
            WINDOW_STATE_LAYOUT_VERSION,
        );
        let operations = vec![StateOperationRow {
            key: WindowKey {
                start: EventTime::from_micros(0),
                end: EventTime::from_micros(60_000_000),
                stable_group_key: Arc::from([]),
            },
            entry: AccumulatorRow {
                group_values: Arc::from([]),
                aggregates: vec![AccumulatorValue::FloatSum(Some(CompensatedSum::new(5.0)))],
            },
            tombstone: false,
        }];
        let mut arrays = state_key_arrays(&operations);
        arrays.push(
            scalar_array(
                &DataType::Float64,
                &[Some(ScalarValue::Float64(5.0_f64.to_bits()))],
                "window",
            )
            .unwrap(),
        );
        let segment = crate::StateSegment::new(write_state_ipc(&legacy_schema, arrays).unwrap());
        let segment_id = "delta-00000000000000000001-00000000";
        let mut descriptor = operator
            .snapshot_segment_descriptor(
                crate::Epoch::INITIAL,
                segment_id,
                SegmentKind::Delta,
                &segment,
            )
            .unwrap();
        descriptor.state_layout_version = WINDOW_STATE_LAYOUT_VERSION;
        descriptor.schema_fingerprint = state_schema_fingerprint_for_version(
            &spec,
            &operator.compiled,
            WINDOW_STATE_LAYOUT_VERSION,
        );
        let metadata = WindowSnapshotMetadata {
            state_layout_version: WINDOW_STATE_LAYOUT_VERSION,
            configuration_hash: operator.compiled.configuration_hash.clone(),
            state_schema_fingerprint: descriptor.schema_fingerprint.clone(),
            epoch: crate::Epoch::INITIAL,
            pipeline_fingerprint: Some(fingerprint),
            operator_id: Some("window".into()),
            last_input_watermark: None,
            next_output_sequence: 0,
            ended: false,
            metrics: LateMetricDelta::default(),
            segment_inventory: vec![descriptor],
        };
        let Value::Object(inline_metadata) = serde_json::to_value(metadata).unwrap() else {
            panic!("snapshot metadata must be an object");
        };
        let mut malformed_metadata = inline_metadata.clone();
        malformed_metadata.insert("state_layout_version".into(), serde_json::json!(2));
        malformed_metadata.insert(
            "state_schema_fingerprint".into(),
            serde_json::json!(operator.compiled.state_schema_fingerprint.clone()),
        );
        assert!(
            operator
                .restore(&crate::OperatorStateSnapshot {
                    inline_metadata: malformed_metadata.into_iter().collect(),
                    segments: BTreeMap::from([(segment_id.into(), segment.clone())]),
                })
                .is_err(),
            "a version 2 header cannot retain version 1 segments"
        );
        operator
            .restore(&crate::OperatorStateSnapshot {
                inline_metadata: inline_metadata.into_iter().collect(),
                segments: BTreeMap::from([(segment_id.into(), segment)]),
            })
            .unwrap();
        assert!(operator.state.replace_retained_on_checkpoint);
        let upgraded = operator.checkpoint(crate::Epoch::new(2).unwrap()).unwrap();
        let inventory = upgraded.inline_metadata["segment_inventory"]
            .as_array()
            .unwrap();
        assert_eq!(inventory.len(), 1);
        assert_eq!(inventory[0]["state_layout_version"], 2);
        assert_eq!(inventory[0]["kind"], "base");
        assert!(!upgraded.segments.contains_key(segment_id));
    }

    fn legacy_float_window_operator() -> (WindowAggregateOperator, WindowSpec) {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("amount", DataType::Float64, false),
        ]));
        let spec = WindowSpec::tumbling("event_time", Duration::from_mins(1))
            .unwrap()
            .aggregate(AggregateFunction::Sum, "amount", "total")
            .unwrap();
        (
            WindowAggregateOperator::new("window", schema, spec.clone()).unwrap(),
            spec,
        )
    }

    fn output_record(rows: usize) -> RecordBatch {
        RecordBatch::try_from_iter(vec![(
            "value",
            Arc::new(Int64Array::from(
                (0..rows)
                    .map(|value| i64::try_from(value).unwrap())
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
        )])
        .unwrap()
    }

    fn checkpoint_segment_operator() -> WindowAggregateOperator {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("amount", DataType::Int64, false),
        ]));
        let spec = WindowSpec::tumbling("event_time", Duration::from_mins(1))
            .unwrap()
            .aggregate(AggregateFunction::Sum, "amount", "total")
            .unwrap();
        WindowAggregateOperator::new("window", schema, spec).unwrap()
    }

    #[test]
    fn checkpoint_segment_bytes_round_trip_is_stable_across_decode_reencode() {
        // Build a compiled spec over a tumbling sum window and hand-construct
        // the state rows the codec carries; the operator stream path is not
        // needed to guard the encoding itself.
        let input_schema = Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("amount", DataType::Int64, false),
        ]);
        let spec = WindowSpec::tumbling("event_time", Duration::from_mins(1))
            .unwrap()
            .aggregate(AggregateFunction::Sum, "amount", "total")
            .unwrap();
        let compiled = compile_spec(&input_schema, &spec, &JsonMap::new()).unwrap();

        let operations = vec![
            StateOperationRow {
                key: WindowKey {
                    start: EventTime::from_micros(0),
                    end: EventTime::from_micros(60_000_000),
                    stable_group_key: Arc::from([]),
                },
                entry: AccumulatorRow {
                    group_values: Arc::from([]),
                    aggregates: vec![AccumulatorValue::SignedSum(Some(150))],
                },
                tombstone: false,
            },
            StateOperationRow {
                key: WindowKey {
                    start: EventTime::from_micros(60_000_000),
                    end: EventTime::from_micros(120_000_000),
                    stable_group_key: Arc::from([]),
                },
                entry: AccumulatorRow {
                    group_values: Arc::from([]),
                    aggregates: vec![AccumulatorValue::SignedSum(Some(42))],
                },
                tombstone: false,
            },
        ];

        let first_bytes =
            encode_state_segment(&operations, &spec, &compiled, &"a".repeat(64), "window").unwrap();
        assert!(!first_bytes.is_empty());

        // Decoding must restore the exact rows in order.
        let expected_schema = state_schema(&spec, &compiled, &"a".repeat(64), "window");
        let restored = decode_state_segment(
            &first_bytes,
            &spec,
            &compiled,
            &expected_schema,
            "window",
            WINDOW_SEGMENT_LAYOUT_VERSION,
        )
        .unwrap();
        assert_eq!(restored.len(), operations.len());
        for ((key, row), original) in restored.iter().zip(&operations) {
            assert_eq!(*key, original.key);
            let entry = row.as_ref().expect("every live row carries an entry");
            match (&entry.aggregates[..], &original.entry.aggregates[..]) {
                ([AccumulatorValue::SignedSum(left)], [AccumulatorValue::SignedSum(right)]) => {
                    assert_eq!(left, right);
                }
                _ => panic!("restored aggregate shape must match the encoded shape"),
            }
        }

        // Re-encoding the same rows must reproduce identical bytes. This is
        // the guard the planned codec consolidation must hold for every
        // checkpoint ever written.
        let second_bytes =
            encode_state_segment(&operations, &spec, &compiled, &"a".repeat(64), "window").unwrap();
        assert_eq!(
            first_bytes, second_bytes,
            "window checkpoint segment encoding must be deterministic byte-for-byte"
        );

        // A single-bit flip in the payload must not decode to the same rows.
        let mut corrupted = first_bytes.clone();
        let flip_at = corrupted.len() - 6;
        corrupted[flip_at] ^= 0x01;
        let decoded = decode_state_segment(
            &corrupted,
            &spec,
            &compiled,
            &expected_schema,
            "window",
            WINDOW_SEGMENT_LAYOUT_VERSION,
        );
        if let Ok(rows) = decoded {
            let same = rows.len() == operations.len()
                && rows.iter().zip(&operations).all(|((k, r), o)| {
                    let aggregates_match = matches!(
                        (r.as_ref().map(|e| &e.aggregates[..]), &o.entry.aggregates[..]),
                        (
                            Some([AccumulatorValue::SignedSum(left)]),
                            [AccumulatorValue::SignedSum(right)],
                        ) if left == right
                    );
                    *k == o.key && aggregates_match
                });
            assert!(
                !same,
                "a bit-flipped segment must not silently decode to the original rows"
            );
        }
    }

    #[test]
    fn checkpoint_segment_assembly_rejects_duplicate_and_missing_retained_data() {
        let mut operator = checkpoint_segment_operator();
        operator.state.operator_id = Some("window".into());
        let segment_id = "delta-00000000000000000001-00000000";
        let segment = crate::StateSegment::new(vec![1, 2, 3]);
        operator
            .state
            .retained_segments
            .insert(segment_id.into(), segment.clone());
        let duplicate = operator
            .next_snapshot_segments(
                &StateInventory::default(),
                BTreeMap::from([(segment_id.into(), segment.clone())]),
            )
            .unwrap_err();
        assert!(matches!(
            duplicate,
            CalcFlowError::CheckpointMismatch { message }
                if message == "window checkpoint produced a duplicate segment ID"
        ));

        operator.state.retained_segments.clear();
        let descriptor = operator
            .snapshot_segment_descriptor(
                crate::Epoch::INITIAL,
                segment_id,
                SegmentKind::Delta,
                &segment,
            )
            .unwrap();
        let inventory = StateInventory::new(vec![descriptor]).unwrap();
        let missing = operator
            .next_snapshot_segments(&inventory, BTreeMap::new())
            .unwrap_err();
        assert!(matches!(
            missing,
            CalcFlowError::CheckpointMismatch { message }
                if message == "window checkpoint segment data does not match its inventory"
        ));
    }

    #[test]
    fn replacement_checkpoint_without_prepared_segments_discards_old_inventory() {
        let mut operator = checkpoint_segment_operator();
        operator.state.operator_id = Some("window".into());
        let segment_id = "delta-00000000000000000001-00000000";
        let segment = crate::StateSegment::new(vec![1, 2, 3]);
        let descriptor = operator
            .snapshot_segment_descriptor(
                crate::Epoch::INITIAL,
                segment_id,
                SegmentKind::Delta,
                &segment,
            )
            .unwrap();
        operator.state.retained_inventory = StateInventory::new(vec![descriptor]).unwrap();
        operator
            .state
            .retained_segments
            .insert(segment_id.into(), segment);
        operator.state.replace_retained_on_checkpoint = true;

        let snapshot = operator.checkpoint(crate::Epoch::INITIAL).unwrap();
        let metadata = parse_snapshot_metadata(&snapshot).unwrap();

        assert!(metadata.segment_inventory.is_empty());
        assert!(snapshot.segments.is_empty());
        assert!(operator.state.retained_inventory.segments().is_empty());
        assert!(operator.state.retained_segments.is_empty());
    }

    #[test]
    fn output_chunking_preserves_rows_and_uses_consecutive_sequences() {
        let record = output_record(5);
        let chunks = chunk_output_record(
            &record,
            "window",
            7,
            crate::EdgeBudget {
                max_rows: 2,
                max_bytes: usize::MAX,
            },
        )
        .unwrap();

        assert_eq!(chunks.len(), 3);
        assert_eq!(
            chunks.iter().map(Batch::num_rows).collect::<Vec<_>>(),
            [2, 2, 1]
        );
        assert_eq!(
            chunks
                .iter()
                .map(|batch| batch.metadata().sequence())
                .collect::<Vec<_>>(),
            [7, 8, 9]
        );
    }

    #[test]
    fn one_oversized_output_row_fails_before_returning_any_chunk() {
        let record = output_record(1);
        let bytes = Batch::table(vec![record.clone()], BatchMetadata::default())
            .unwrap()
            .estimated_bytes()
            .unwrap();
        let error = chunk_output_record(
            &record,
            "window",
            0,
            crate::EdgeBudget {
                max_rows: 1,
                max_bytes: bytes - 1,
            },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { field, .. } if field == "message.bytes"
        ));
    }

    #[test]
    fn date32_group_encoding_uses_one_signed_big_endian_payload() {
        let mut encoded = Vec::new();
        encode_group_scalar(
            &mut encoded,
            &DataType::Date32,
            Some(&ScalarValue::Date32(1)),
        )
        .unwrap();
        assert_eq!(encoded, [0x01, 0x80, 0x00, 0x00, 0x01]);
    }

    #[test]
    fn count_and_average_counts_reject_uint64_overflow() {
        let mut count = AccumulatorValue::Count(u64::MAX);
        assert_eq!(
            update_accumulator(
                &mut count,
                AggregateFunction::Count,
                ScalarValue::Unsigned(0),
            ),
            Err("count overflowed UInt64".into())
        );
        assert!(matches!(count, AccumulatorValue::Count(u64::MAX)));

        let mut average = AccumulatorValue::SignedAverage {
            sum: 7,
            count: u64::MAX,
        };
        assert_eq!(
            update_accumulator(&mut average, AggregateFunction::Avg, ScalarValue::Signed(1),),
            Err("average count overflowed UInt64".into())
        );
    }

    #[tokio::test]
    #[ignore = "M7 high-cardinality state soak; set CALC_FLOW_M7_WINDOW_STATE_SOAK=1"]
    async fn high_cardinality_window_state_exceeds_legacy_json_limit_and_restores() {
        if std::env::var("CALC_FLOW_M7_WINDOW_STATE_SOAK").as_deref() != Ok("1") {
            return;
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("account", DataType::Int64, false),
            Field::new("amount", DataType::Int64, false),
        ]));
        let input = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![
                    0;
                    HIGH_CARDINALITY_ROWS
                ])) as ArrayRef,
                Arc::new(Int64Array::from_iter_values(
                    0..i64::try_from(HIGH_CARDINALITY_ROWS).unwrap(),
                )),
                Arc::new(Int64Array::from(vec![1; HIGH_CARDINALITY_ROWS])),
            ],
        )
        .unwrap();
        let spec = WindowSpec::tumbling("event_time", Duration::from_mins(1))
            .unwrap()
            .group_by(["account"])
            .unwrap()
            .aggregate(AggregateFunction::Sum, "amount", "total")
            .unwrap();
        let mut source =
            WindowAggregateOperator::new("window", Arc::clone(&schema), spec.clone()).unwrap();
        let job = crate::StreamJobContext::new(
            1,
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut collector = crate::EdgeCollector::new(source.output_ports().to_vec());
        source
            .process_data(
                "input",
                Batch::table(vec![input], BatchMetadata::default()).unwrap(),
                &context,
                &mut collector,
            )
            .await
            .unwrap();

        let snapshot = source.checkpoint(crate::Epoch::INITIAL).unwrap();
        let segment_bytes = snapshot
            .segments
            .values()
            .map(|segment| segment.bytes().len())
            .sum::<usize>();
        assert!(
            segment_bytes > LEGACY_PROJECT_JSON_LIMIT,
            "high-cardinality state encoded only {segment_bytes} bytes"
        );
        let mut restored = WindowAggregateOperator::new("window", schema, spec).unwrap();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.state.accumulators.len(), HIGH_CARDINALITY_ROWS);
    }

    #[tokio::test]
    async fn p9_s31_checkpoint_preserves_active_periodic_slab() {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("price", DataType::Float64, false),
        ]));
        let spec = WindowSpec::tumbling("event_time", Duration::from_secs(10))
            .unwrap()
            .group_by(["symbol"])
            .unwrap()
            .aggregate(AggregateFunction::Sum, "price", "total")
            .unwrap();
        let rows = 2_048usize;
        let width = 16usize;
        let times: Vec<i64> = (0..rows)
            .map(|r| i64::try_from(r / width).unwrap() * 1_000_000)
            .collect();
        let symbols: Vec<String> = (0..rows).map(|r| format!("S{:02}", r % width)).collect();
        let prices: Vec<f64> = (0..rows)
            .map(|r| f64::from(u32::try_from(r % 100).unwrap()) + 1.0)
            .collect();
        let record = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")) as ArrayRef,
                Arc::new(StringArray::from(symbols)) as ArrayRef,
                Arc::new(Float64Array::from(prices)) as ArrayRef,
            ],
        )
        .unwrap();
        let mut op =
            WindowAggregateOperator::new("window", Arc::clone(&schema), spec.clone()).unwrap();
        let job = crate::StreamJobContext::new(
            1,
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        )
        .with_checkpointing(true);
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut collector = crate::EdgeCollector::new(op.output_ports().to_vec());
        op.process_data(
            "input",
            Batch::table(vec![record], BatchMetadata::default()).unwrap(),
            &context,
            &mut collector,
        )
        .await
        .unwrap();
        assert!(
            op.state.periodic_slab.is_some(),
            "periodic batch should activate periodic_slab"
        );
        op.prepare_checkpoint_async(&context).await.unwrap();
        let snapshot = op.checkpoint(crate::Epoch::INITIAL).unwrap();
        assert!(
            op.state.periodic_slab.is_some(),
            "checkpoint must keep PeriodicSlab active instead of permanently materializing to BTreeMap"
        );
        let mut restored = WindowAggregateOperator::new("window", schema, spec).unwrap();
        restored.restore(&snapshot).unwrap();
        let mut restored_out = crate::EdgeCollector::new(restored.output_ports().to_vec());
        let mut live_out = crate::EdgeCollector::new(op.output_ports().to_vec());
        let wm = EventTime::from_micros(200_000_000);
        op.on_watermark(wm, &context, &mut live_out).await.unwrap();
        restored
            .on_watermark(wm, &context, &mut restored_out)
            .await
            .unwrap();
        assert_eq!(
            live_out.drain("output").len(),
            restored_out.drain("output").len()
        );
    }
}
