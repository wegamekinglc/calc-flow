//! Native cross-section operator: complete-group rank, percentile, z-score,
//! demean, winsorize, top/bottom selection, and mean-fill over exact-time or
//! fixed-bucket groups (SCE-00 D6, API note `symbolic-computation-engine`
//! section 3.2). One micro-batch is never
//! evidence of completeness: groups accumulate across envelopes and close
//! only by the watermark rules of D7 (or end-of-input), then emit once in
//! canonical order. The same calculation kernel serves the batch and stream
//! lifecycles; open groups are checkpointed at the aligned epoch cut.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    io::Cursor,
    mem::size_of,
    sync::Arc,
};

use async_trait::async_trait;
use datafusion::arrow::{
    array::{ArrayRef, StringArray, UInt8Array, new_null_array},
    datatypes::{DataType, Field, Metadata, Schema, SchemaRef, TimeUnit},
    ipc::{
        convert::IpcSchemaEncoder,
        reader::FileReader,
        writer::{DictionaryTracker, FileWriter},
    },
    record_batch::RecordBatch,
};
use datafusion::common::ScalarValue;
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    Batch, BatchKind, BatchMetadata, CalcFlowError, Epoch, EventTime, JsonMap, Port, Result,
    StateHandle, TableBatch, canonical_json,
    state::{SegmentDescriptor, SegmentKind, StateInventory},
};

use super::checkpoint::{checkpoint_mismatch, compile_error, internal_error, state_format};
use super::{
    BatchOperator, BatchOperatorContext, LateMetricDelta, LatePolicySpec, OperatorMetadata,
    StateBudget, StreamCollector, StreamOperator, StreamOperatorContext, accumulate_late_metrics,
    expression::required_input,
    late_output::{LateRowTally, record_late_row, reject_batch_mode},
    validate_operator_name,
};

mod columnar;
mod late;
mod order;
pub(crate) mod sync;

use order::ValueOrder;

#[cfg(test)]
thread_local! {
    static SCALAR_PREPARATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static GROUP_FINALITY_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Semantic configuration version of the first cross-section release.
pub const CROSS_SECTION_CONFIGURATION_VERSION: u32 = 1;
/// Durable state-layout version of the first cross-section release.
pub const CROSS_SECTION_STATE_LAYOUT_VERSION: u32 = 1;

/// Sort direction of an order-statistic output (SCE-00 D6).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SortDirection {
    /// Smallest measured value first.
    Ascending,
    /// Largest measured value first.
    Descending,
}

/// Rank tie method of an order-statistic output (SCE-00 D6).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RankTieMethod {
    /// Mean of the tied class's one-based position range.
    Average,
    /// First one-based position of the tied class.
    Min,
    /// Last one-based position of the tied class.
    Max,
}

/// Null placement of an order-statistic output (SCE-00 D6). Excluded nulls
/// produce null; included nulls form one tied class at the requested end of
/// the final sort order.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NullPlacement {
    /// Null rows produce null and leave the ordering.
    Exclude,
    /// Null rows form the first tied class of the final sort order.
    First,
    /// Null rows form the last tied class of the final sort order.
    Last,
}

/// Frozen null/NaN policy for cross-section values (SCE-00 D3, contract
/// section 5.2; D6).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CrossSectionValuePolicy {
    /// NaN is excluded from every sample and preserved at its own row;
    /// infinity stays numeric; null handling comes only from
    /// [`NullPlacement`] or row preservation.
    NanExcludePreserveV1,
}

/// Group membership rule of one cross-section operator (SCE-00 D6).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CrossSectionGroupingSpec {
    /// One group per exact event-time value and partition key.
    ExactTime,
    /// One group per fixed UTC bucket `[start, start + width)` and partition
    /// key; the origin is Unix epoch zero and negative timestamps floor
    /// toward negative infinity.
    FixedBucket {
        /// Positive bucket width in exact microseconds.
        #[schemars(range(min = 1))]
        width_micros: u64,
    },
}

/// One declared cross-section output and its output column name. Ordering
/// fields are valid only on the order-statistic primitives; the strict
/// variant shapes reject them everywhere else (SCE-00 D6).
///
/// # Examples
///
/// ```
/// use calc_flow::CrossSectionOutputSpec;
///
/// let output = CrossSectionOutputSpec::TopQuantile {
///     primitive_version: 1,
///     input: "price".into(),
///     output: "top_quartile".into(),
///     fraction: 0.25,
///     min_samples: 1,
/// };
/// assert!(matches!(output, CrossSectionOutputSpec::TopQuantile { .. }));
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CrossSectionOutputSpec {
    /// One-based rank over the complete group sample, returned as `float64`.
    Rank {
        /// Primitive version; must equal `1`.
        primitive_version: u32,
        /// Input column name.
        input: String,
        /// Output column name.
        output: String,
        /// Sort direction of the measured value.
        direction: SortDirection,
        /// Rank tie method.
        tie_method: RankTieMethod,
        /// Null placement.
        null_placement: NullPlacement,
        /// Minimum valid samples for a non-null result.
        #[schemars(range(min = 1))]
        min_samples: u64,
    },
    /// `(rank - 1) / (ordered_count - 1)` after the selected tie method; one
    /// ordered value is exactly `0.5`.
    Percentile {
        /// Primitive version; must equal `1`.
        primitive_version: u32,
        /// Input column name.
        input: String,
        /// Output column name.
        output: String,
        /// Sort direction of the measured value.
        direction: SortDirection,
        /// Rank tie method.
        tie_method: RankTieMethod,
        /// Null placement.
        null_placement: NullPlacement,
        /// Minimum valid samples for a non-null result.
        #[schemars(range(min = 1))]
        min_samples: u64,
    },
    /// Measured value minus the arithmetic mean of the valid sample.
    Demean {
        /// Primitive version; must equal `1`.
        primitive_version: u32,
        /// Input column name.
        input: String,
        /// Output column name.
        output: String,
        /// Minimum valid samples for a non-null result.
        #[schemars(range(min = 1))]
        min_samples: u64,
    },
    /// Complete-group arithmetic mean, repeated for every row in the group.
    Mean {
        /// Primitive version; must equal `1`.
        primitive_version: u32,
        /// Numeric input column name.
        input: String,
        /// Output column name.
        output: String,
        /// Minimum valid samples for a non-null result.
        #[schemars(range(min = 1))]
        min_samples: u64,
    },
    /// Pairwise-valid ordinary least-squares residual from an intercept model.
    Residual {
        /// Primitive version; must equal `1`.
        primitive_version: u32,
        /// Dependent numeric input column name.
        input: String,
        /// Independent numeric input column name.
        independent: String,
        /// Output column name.
        output: String,
        /// Minimum pairwise-valid samples for a non-null result.
        #[schemars(range(min = 1))]
        min_samples: u64,
    },
    /// `(value - mean) / stddev` with the selected degrees of freedom; null
    /// when the divisor is not positive or the standard deviation is zero.
    Zscore {
        /// Primitive version; must equal `1`.
        primitive_version: u32,
        /// Input column name.
        input: String,
        /// Output column name.
        output: String,
        /// Minimum valid samples for a non-null result.
        #[schemars(range(min = 1))]
        min_samples: u64,
        /// Degrees-of-freedom adjustment; must be `0` or `1`.
        #[schemars(range(min = 0, max = 1))]
        ddof: u8,
    },
    /// Input value clamped to the Hyndman-Fan type-7 quantiles selected by
    /// `lower` and `upper`; the output preserves the input floating type.
    Winsorize {
        /// Primitive version; must equal `1`.
        primitive_version: u32,
        /// Input floating column name.
        input: String,
        /// Output column name.
        output: String,
        /// Minimum valid samples for a non-null result.
        #[schemars(range(min = 1))]
        min_samples: u64,
        /// Inclusive lower quantile probability.
        #[schemars(range(min = 0.0, max = 1.0))]
        lower: f64,
        /// Inclusive upper quantile probability.
        #[schemars(range(min = 0.0, max = 1.0))]
        upper: f64,
    },
    /// Boolean mask selecting the largest `count` valid values. Null and NaN
    /// rows produce null; boundary ties are either all included or broken by
    /// canonical row identity.
    Top {
        /// Primitive version; must equal `1`.
        primitive_version: u32,
        /// Input numeric column name.
        input: String,
        /// Output boolean column name.
        output: String,
        /// Positive number of ordered values to select.
        #[schemars(range(min = 1))]
        count: u64,
        /// Whether every value tied with the boundary is selected.
        include_ties: bool,
        /// Minimum valid samples for a non-null selection result.
        #[schemars(range(min = 1))]
        min_samples: u64,
    },
    /// Boolean mask selecting the smallest `count` valid values. Null and NaN
    /// rows produce null; boundary ties are either all included or broken by
    /// canonical row identity.
    Bottom {
        /// Primitive version; must equal `1`.
        primitive_version: u32,
        /// Input numeric column name.
        input: String,
        /// Output boolean column name.
        output: String,
        /// Positive number of ordered values to select.
        #[schemars(range(min = 1))]
        count: u64,
        /// Whether every value tied with the boundary is selected.
        include_ties: bool,
        /// Minimum valid samples for a non-null selection result.
        #[schemars(range(min = 1))]
        min_samples: u64,
    },
    /// Select values whose average descending rank divided by the valid
    /// group size is at most `fraction`.
    TopQuantile {
        /// Primitive version; must equal `1`.
        primitive_version: u32,
        /// Input numeric column name.
        input: String,
        /// Output boolean column name.
        output: String,
        /// Inclusive fraction of the valid group in `[0, 1]`.
        #[schemars(range(min = 0.0, max = 1.0))]
        fraction: f64,
        /// Minimum valid samples for a non-null result.
        #[schemars(range(min = 1))]
        min_samples: u64,
    },
    /// Select values whose average ascending rank divided by the valid
    /// group size is at most `fraction`.
    BottomQuantile {
        /// Primitive version; must equal `1`.
        primitive_version: u32,
        /// Input numeric column name.
        input: String,
        /// Output boolean column name.
        output: String,
        /// Inclusive fraction of the valid group in `[0, 1]`.
        #[schemars(range(min = 0.0, max = 1.0))]
        fraction: f64,
        /// Minimum valid samples for a non-null result.
        #[schemars(range(min = 1))]
        min_samples: u64,
    },
    /// Floating input with null rows replaced by the complete group's mean;
    /// valid and NaN rows are preserved.
    MeanFill {
        /// Primitive version; must equal `1`.
        primitive_version: u32,
        /// Input floating column name.
        input: String,
        /// Output column name.
        output: String,
        /// Minimum valid samples required before nulls are filled.
        #[schemars(range(min = 1))]
        min_samples: u64,
    },
}

impl CrossSectionOutputSpec {
    fn primitive_version(&self) -> u32 {
        match self {
            Self::Rank {
                primitive_version, ..
            }
            | Self::Percentile {
                primitive_version, ..
            }
            | Self::Demean {
                primitive_version, ..
            }
            | Self::Mean {
                primitive_version, ..
            }
            | Self::Residual {
                primitive_version, ..
            }
            | Self::Zscore {
                primitive_version, ..
            }
            | Self::Winsorize {
                primitive_version, ..
            }
            | Self::Top {
                primitive_version, ..
            }
            | Self::Bottom {
                primitive_version, ..
            }
            | Self::TopQuantile {
                primitive_version, ..
            }
            | Self::BottomQuantile {
                primitive_version, ..
            }
            | Self::MeanFill {
                primitive_version, ..
            } => *primitive_version,
        }
    }

    fn input(&self) -> &str {
        match self {
            Self::Rank { input, .. }
            | Self::Percentile { input, .. }
            | Self::Demean { input, .. }
            | Self::Mean { input, .. }
            | Self::Residual { input, .. }
            | Self::Zscore { input, .. }
            | Self::Winsorize { input, .. }
            | Self::Top { input, .. }
            | Self::Bottom { input, .. }
            | Self::TopQuantile { input, .. }
            | Self::BottomQuantile { input, .. }
            | Self::MeanFill { input, .. } => input,
        }
    }

    fn output(&self) -> &str {
        match self {
            Self::Rank { output, .. }
            | Self::Percentile { output, .. }
            | Self::Demean { output, .. }
            | Self::Mean { output, .. }
            | Self::Residual { output, .. }
            | Self::Zscore { output, .. }
            | Self::Winsorize { output, .. }
            | Self::Top { output, .. }
            | Self::Bottom { output, .. }
            | Self::TopQuantile { output, .. }
            | Self::BottomQuantile { output, .. }
            | Self::MeanFill { output, .. } => output,
        }
    }

    fn min_samples(&self) -> u64 {
        match self {
            Self::Rank { min_samples, .. }
            | Self::Percentile { min_samples, .. }
            | Self::Demean { min_samples, .. }
            | Self::Mean { min_samples, .. }
            | Self::Residual { min_samples, .. }
            | Self::Zscore { min_samples, .. }
            | Self::Winsorize { min_samples, .. }
            | Self::Top { min_samples, .. }
            | Self::Bottom { min_samples, .. }
            | Self::TopQuantile { min_samples, .. }
            | Self::BottomQuantile { min_samples, .. }
            | Self::MeanFill { min_samples, .. } => *min_samples,
        }
    }

    fn ddof(&self) -> Option<u8> {
        match self {
            Self::Zscore { ddof, .. } => Some(*ddof),
            _ => None,
        }
    }

    fn count(&self) -> Option<u64> {
        match self {
            Self::Top { count, .. } | Self::Bottom { count, .. } => Some(*count),
            _ => None,
        }
    }

    fn independent(&self) -> Option<&str> {
        match self {
            Self::Residual { independent, .. } => Some(independent),
            _ => None,
        }
    }
}

/// Data-only declaration of one native cross-section operation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CrossSectionSpec {
    /// Semantic configuration version; must equal
    /// [`CROSS_SECTION_CONFIGURATION_VERSION`].
    pub configuration_version: u32,
    /// Durable state-layout version; must equal
    /// [`CROSS_SECTION_STATE_LAYOUT_VERSION`].
    pub state_layout_version: u32,
    /// Non-null UTC `timestamp[us]` event-time column.
    pub event_time: String,
    /// Ordered non-empty entity key used for row identity.
    pub entity_by: Vec<String>,
    /// Ordered group partition key; empty means one global group per
    /// grouping coordinate.
    #[serde(default)]
    pub partition_by: Vec<String>,
    /// Ordered non-empty sequence key; floating columns are forbidden.
    pub sequence_by: Vec<String>,
    /// Exact-time or fixed-bucket grouping.
    pub grouping: CrossSectionGroupingSpec,
    /// Cross-section outputs in semantic declaration order.
    pub outputs: Vec<CrossSectionOutputSpec>,
    /// Allowed lateness in exact microseconds (SCE-00 D7).
    pub allowed_lateness_micros: u64,
    /// Late-row policy.
    pub late_policy: LatePolicySpec,
    /// Frozen null/NaN value policy.
    pub value_policy: CrossSectionValuePolicy,
}

impl CrossSectionSpec {
    /// Validates the declaration against an exact Arrow input schema and
    /// returns the derived output schema: input fields followed by the
    /// declared outputs in order (SCE-00 D6).
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for invalid declaration
    /// fields and [`CalcFlowError::Compile`] for missing, ambiguous, or
    /// unsupported input columns.
    pub fn validate(&self, input_schema: &Schema) -> Result<SchemaRef> {
        validate_arguments(self)?;
        let compiled = compile_spec(self, input_schema)?;
        Ok(Arc::new(output_schema(input_schema, &compiled.outputs)))
    }
}

/// Native complete-group cross-section operator.
pub struct CrossSectionOperator {
    name: String,
    spec: CrossSectionSpec,
    state_budget: StateBudget,
    input_ports: [Port; 1],
    output_ports: Vec<Port>,
    compiled: CompiledCrossSectionSpec,
    state: CrossSectionStreamState,
}

impl CrossSectionOperator {
    /// Compiles one cross-section declaration against an exact Arrow input
    /// schema.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for invalid declaration
    /// fields and [`CalcFlowError::Compile`] for missing, ambiguous, or
    /// unsupported input columns.
    pub fn new(name: &str, input_schema: SchemaRef, spec: CrossSectionSpec) -> Result<Self> {
        validate_operator_name(name)?;
        validate_arguments(&spec)?;
        let configuration = configuration(&spec)?;
        let compiled = compile_spec_full(&spec, &input_schema, &configuration)?;
        let output_schema = Arc::new(output_schema(&input_schema, &compiled.outputs));
        let output_ports =
            super::late_output::output_ports(spec.late_policy, &input_schema, output_schema)?;
        Ok(Self {
            name: name.into(),
            spec,
            state_budget: StateBudget::default(),
            input_ports: [Port::with_schema_ref(
                "input",
                BatchKind::Table,
                true,
                Some(input_schema),
            )?],
            output_ports,
            compiled,
            state: CrossSectionStreamState::default(),
        })
    }

    /// Returns the validated cross-section declaration.
    pub const fn spec(&self) -> &CrossSectionSpec {
        &self.spec
    }

    /// Sets the maximum number of open rows and their logical byte charge.
    /// The default uses the JSON counter range without a smaller implicit
    /// row or byte limit. The budget is runtime
    /// tuning; changing it does not change the project fingerprint.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] if existing open state
    /// exceeds the new budget.
    ///
    /// # Examples
    ///
    /// ```
    /// use calc_flow::{CrossSectionOperator, StateBudget};
    /// fn configure(operator: &mut CrossSectionOperator) -> calc_flow::Result<()> {
    ///     operator.set_state_budget(StateBudget::new(10_000, 64 << 20)?)
    /// }
    /// ```
    pub fn set_state_budget(&mut self, budget: StateBudget) -> Result<()> {
        if !budget.allows(self.state.charge.rows, self.state.charge.bytes) {
            return Err(invalid_argument(
                "cross_section.state_budget",
                "existing open state exceeds the requested budget",
            ));
        }
        self.state_budget = budget;
        Ok(())
    }
}

impl std::fmt::Debug for CrossSectionOperator {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CrossSectionOperator")
            .field("name", &self.name)
            .field("spec", &self.spec)
            .field("state_budget", &self.state_budget)
            .field("input_ports", &self.input_ports)
            .field("output_ports", &self.output_ports)
            .finish_non_exhaustive()
    }
}

impl OperatorMetadata for CrossSectionOperator {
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
        configuration(&self.spec).expect("validated cross-section configuration stays serializable")
    }
}

impl CrossSectionOperator {
    fn try_columnar_batch_records(
        &self,
        batches: &[RecordBatch],
    ) -> Result<Option<Vec<RecordBatch>>> {
        if !self.supports_columnar_input() {
            return Ok(None);
        }
        let Some(record) = columnar::ordered_record_batch(batches, &self.compiled) else {
            return Ok(None);
        };
        if let Some(partition) = self.single_utf8_partition_column() {
            return columnar::build_partitioned_batch(
                record,
                partition,
                &self.compiled,
                self.output_schema(),
                &self.name,
            )
            .map(Some);
        }
        columnar::build_records_batch(&record, &self.compiled, self.output_schema(), &self.name)
            .map(Some)
    }

    fn batch_records_fallback(&self, table: &TableBatch) -> Result<Vec<RecordBatch>> {
        let rows = read_rows(table, &self.compiled, &self.name)?;
        let groups = self.assemble(rows, &self.name)?;
        build_grouped_record(&groups, &self.compiled, self.output_schema(), &self.name)
            .map(|r| vec![r])
    }

    fn batch_records(
        &self,
        inputs: &BTreeMap<String, Batch>,
        context: &BatchOperatorContext<'_>,
    ) -> Result<Vec<RecordBatch>> {
        let input = required_input(inputs, "input", &self.name, None)?;
        self.input_ports[0].validate(input, &format!("{}.input", self.name))?;
        context.run.check_cancelled()?;
        let table = input.table_payload()?;
        if let Some(records) = self.try_columnar_batch_records(table.batches())? {
            return Ok(records);
        }
        self.batch_records_fallback(table)
    }

    #[cfg(test)]
    fn batch_record(
        &self,
        inputs: &BTreeMap<String, Batch>,
        context: &BatchOperatorContext<'_>,
    ) -> Result<RecordBatch> {
        let records = self.batch_records(inputs, context)?;
        if records.len() == 1 {
            return Ok(records.into_iter().next().expect("single record"));
        }
        datafusion::arrow::compute::concat_batches(self.output_schema(), &records)
            .map_err(|error| operator_error(&self.name, &error.to_string()))
    }

    fn output_schema(&self) -> &SchemaRef {
        self.output_ports[0]
            .schema()
            .expect("cross-section output always has an exact schema")
    }
}

#[async_trait]
impl BatchOperator for CrossSectionOperator {
    /// Evaluates every group as complete at end-of-input without late-row
    /// classification (SCE-00 D7): one canonical-order output over all
    /// groups ordered by finality coordinate then group key.
    async fn process(
        &mut self,
        inputs: &BTreeMap<String, Batch>,
        context: &BatchOperatorContext<'_>,
    ) -> Result<BTreeMap<String, Batch>> {
        reject_batch_mode(self.spec.late_policy, &self.name)?;
        let records = self.batch_records(inputs, context)?;
        let metadata = BatchMetadata::new(&self.name, 0, BTreeMap::new())?;
        let batch = Batch::table(records, metadata)?;
        Ok(BTreeMap::from([("output".into(), batch)]))
    }
}

#[derive(Clone)]
struct PendingColumnarChunk {
    record: RecordBatch,
    charge: StateCharge,
}

/// Live stream state owned by one cross-section operator task. Mutation is
/// confined to this value; input batches stay read-only.
#[derive(Default)]
struct CrossSectionStreamState {
    groups: Groups,
    charge: StateCharge,
    /// Ordered proven canonical batches awaiting a complete-group watermark.
    /// Adjacent chunks have strictly increasing timestamps so no group spans
    /// two chunks.
    pending_columnar: VecDeque<PendingColumnarChunk>,
    /// Duplicate evidence for every open identity: one row identity maps to
    /// its owning open group (SCE-00 D11).
    identity_groups: BTreeMap<RowIdentity, GroupKey>,
    last_input_watermark: Option<EventTime>,
    next_output_sequence: u64,
    next_late_output_sequence: u64,
    late_output_failed: bool,
    ended: bool,
    metrics: LateMetricDelta,
    pipeline_fingerprint: Option<String>,
    operator_id: Option<String>,
    last_checkpoint_epoch: Option<Epoch>,
}

#[derive(Clone, Copy, Default)]
struct StateCharge {
    rows: u64,
    bytes: u64,
}

impl StateCharge {
    fn checked_add(self, other: Self, node_id: &str) -> Result<Self> {
        let rows = self
            .rows
            .checked_add(other.rows)
            .ok_or_else(|| operator_error(node_id, "cross-section state row charge overflowed"))?;
        let bytes = self
            .bytes
            .checked_add(other.bytes)
            .ok_or_else(|| operator_error(node_id, "cross-section state byte charge overflowed"))?;
        Ok(Self { rows, bytes })
    }

    fn checked_sub(self, other: Self) -> Result<Self> {
        let rows = self
            .rows
            .checked_sub(other.rows)
            .ok_or_else(|| internal_error("cross-section state row charge underflowed"))?;
        let bytes = self
            .bytes
            .checked_sub(other.bytes)
            .ok_or_else(|| internal_error("cross-section state byte charge underflowed"))?;
        Ok(Self { rows, bytes })
    }
}

fn charged_row(group: &GroupKey, row: &BufferedRow, node_id: &str) -> Result<StateCharge> {
    // Charge cloned keys and map entries as well as the materialized values.
    // The fixed overhead is a stable logical allowance for map/vector nodes.
    let key_bytes = row
        .identity
        .entity
        .iter()
        .filter_map(Option::as_ref)
        .chain(row.identity.sequence.iter())
        .chain(group.partition.iter().filter_map(Option::as_ref))
        .filter_map(|key| match key {
            KeyValue::String(value) => Some(value.len()),
            _ => None,
        })
        .try_fold(0_usize, usize::checked_add)
        .ok_or_else(|| operator_error(node_id, "cross-section state byte charge overflowed"))?;
    let value_bytes = row
        .values
        .iter()
        .map(ScalarValue::size)
        .try_fold(0_usize, usize::checked_add)
        .ok_or_else(|| operator_error(node_id, "cross-section state byte charge overflowed"))?;
    let bytes = 256_usize
        .checked_add(key_bytes.saturating_mul(2))
        .and_then(|bytes| bytes.checked_add(value_bytes))
        .ok_or_else(|| operator_error(node_id, "cross-section state byte charge overflowed"))?;
    Ok(StateCharge {
        rows: 1,
        bytes: u64::try_from(bytes)
            .map_err(|_| operator_error(node_id, "cross-section state byte charge overflowed"))?,
    })
}

fn charged_accepted(rows: &AcceptedRows, node_id: &str) -> Result<StateCharge> {
    rows.iter()
        .try_fold(StateCharge::default(), |charge, (group, _, row)| {
            charge.checked_add(charged_row(group, row, node_id)?, node_id)
        })
}

fn charged_groups(groups: &Groups, node_id: &str) -> Result<StateCharge> {
    groups
        .iter()
        .try_fold(StateCharge::default(), |charge, (group, rows)| {
            rows.values().try_fold(charge, |charge, row| {
                charge.checked_add(charged_row(group, row, node_id)?, node_id)
            })
        })
}

fn charge_overflow(node_id: &str) -> CalcFlowError {
    operator_error(node_id, "cross-section state byte charge overflowed")
}

fn per_row_columnar_charge(schema: &Schema, node_id: &str) -> Result<u64> {
    let fields = u64::try_from(schema.fields().len()).map_err(|_| charge_overflow(node_id))?;
    let scalar_size =
        u64::try_from(size_of::<ScalarValue>()).map_err(|_| charge_overflow(node_id))?;
    let timezone_bytes = schema
        .fields()
        .iter()
        .filter_map(|field| match field.data_type() {
            DataType::Timestamp(_, Some(timezone)) => Some(timezone.len()),
            _ => None,
        })
        .try_fold(0_usize, usize::checked_add)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| charge_overflow(node_id))?;
    let field_bytes = fields
        .checked_mul(scalar_size)
        .ok_or_else(|| charge_overflow(node_id))?;
    256_u64
        .checked_add(field_bytes)
        .and_then(|bytes| bytes.checked_add(timezone_bytes))
        .ok_or_else(|| charge_overflow(node_id))
}

fn doubled_string_width(array: &StringArray, label: &str, node_id: &str) -> Result<u64> {
    let width = super::row_cost::variable_offsets(array)
        .unwrap_or_else(|| panic!("UTF-8 {label} column has offsets"))
        .total_width();
    u64::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(2))
        .ok_or_else(|| charge_overflow(node_id))
}

fn key_string_columnar_bytes(
    record: &RecordBatch,
    compiled: &CompiledCrossSectionSpec,
    node_id: &str,
) -> Result<u64> {
    let entity = record
        .column(compiled.entity_columns[0].index)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("columnar input has a validated UTF-8 entity column");
    let mut total = doubled_string_width(entity, "entity", node_id)?;
    if let [partition] = compiled.partition_columns.as_slice()
        && let Some(part_arr) = record
            .column(partition.index)
            .as_any()
            .downcast_ref::<StringArray>()
    {
        let part_bytes = doubled_string_width(part_arr, "partition", node_id)?;
        total = total
            .checked_add(part_bytes)
            .ok_or_else(|| charge_overflow(node_id))?;
    }
    Ok(total)
}

fn combine_columnar_charge(
    rows: u64,
    per_row: u64,
    payload_bytes: usize,
    key_string_bytes: u64,
    node_id: &str,
) -> Result<StateCharge> {
    let payload_u64 = u64::try_from(payload_bytes).map_err(|_| charge_overflow(node_id))?;
    let bytes = rows
        .checked_mul(per_row)
        .and_then(|bytes| bytes.checked_add(payload_u64))
        .and_then(|bytes| bytes.checked_add(key_string_bytes))
        .ok_or_else(|| charge_overflow(node_id))?;
    Ok(StateCharge { rows, bytes })
}

fn bounded_pending_columnar_charge(
    record: &RecordBatch,
    compiled: &CompiledCrossSectionSpec,
    node_id: &str,
) -> Result<Option<StateCharge>> {
    let schema = record.schema_ref();
    if !columnar::supports_payload(schema) {
        return Ok(None);
    }
    let Some(payload_bytes) = super::row_cost::RowCosts::try_total(record)? else {
        return Ok(None);
    };
    let rows = u64::try_from(record.num_rows())
        .map_err(|_| operator_error(node_id, "cross-section state row charge overflowed"))?;
    let per_row = per_row_columnar_charge(schema, node_id)?;
    let key_string_bytes = key_string_columnar_bytes(record, compiled, node_id)?;
    combine_columnar_charge(rows, per_row, payload_bytes, key_string_bytes, node_id).map(Some)
}

/// Bounded inline manifest contribution of one cross-section checkpoint
/// (SCE-00 D11); retained rows never appear inline, only in segments.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CrossSectionSnapshotMetadata {
    state_layout_version: u32,
    configuration_hash: String,
    state_schema_fingerprint: String,
    epoch: Epoch,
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
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "super::late_output::deserialize_snapshot"
    )]
    late_output: Option<super::late_output::LateOutputSnapshot>,
}

impl CrossSectionOperator {
    fn validate_stream_data(
        &self,
        ingress: &str,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        if ingress != "input" {
            return Err(operator_error(
                context.operator_id(),
                &format!("unknown ingress {ingress:?}; expected \"input\""),
            ));
        }
        self.input_ports[0].validate(batch, &format!("{}.input", self.name))?;
        self.observe_context(context)?;
        if self.state.ended {
            return Err(operator_error(
                context.operator_id(),
                "received data after end-of-input",
            ));
        }
        Ok(())
    }

    fn prepare_stream_data(
        &self,
        ingress: &str,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<(AcceptedRows, LateMetricDelta, LateMetricDelta)> {
        self.validate_stream_data(ingress, batch, context)?;
        let watermark = context.input_watermark();
        let rows = read_rows(batch.table_payload()?, &self.compiled, &self.name)?;
        let (accepted, metrics) = self.classify_envelope(rows, watermark, context.operator_id())?;
        let next_metrics = accumulate_late_metrics(self.state.metrics, metrics)?;
        Ok((accepted, metrics, next_metrics))
    }

    fn pending_columnar_charge(
        &self,
        incoming: &RecordBatch,
        operator_id: &str,
    ) -> Result<Option<StateCharge>> {
        if columnar::last_time(incoming, &self.compiled)
            .checked_add_unsigned(self.spec.allowed_lateness_micros)
            .is_none()
        {
            return Ok(None);
        }
        bounded_pending_columnar_charge(incoming, &self.compiled, operator_id)
    }

    async fn prepare_columnar_incoming(
        &self,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Option<(RecordBatch, StateCharge)>> {
        let effective_watermark = context
            .input_watermark()
            .and_then(|wm| self.effective_columnar_watermark(wm));
        let Some(incoming) = columnar::ordered_record_async(
            batch.table_payload()?.batches(),
            &self.compiled,
            effective_watermark,
            context,
        )
        .await?
        else {
            return Ok(None);
        };
        let Some(incoming_charge) =
            self.pending_columnar_charge(&incoming, context.operator_id())?
        else {
            return Ok(None);
        };
        Ok(Some((incoming, incoming_charge)))
    }

    async fn try_buffer_columnar(
        &mut self,
        ingress: &str,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<bool> {
        if !self.supports_columnar_input() || !self.state.groups.is_empty() {
            return Ok(false);
        }
        self.validate_stream_data(ingress, batch, context)?;
        let Some((incoming, incoming_charge)) =
            self.prepare_columnar_incoming(batch, context).await?
        else {
            return Ok(false);
        };
        self.append_pending_columnar(incoming, incoming_charge, context)
    }

    fn append_pending_columnar(
        &mut self,
        incoming: RecordBatch,
        incoming_charge: StateCharge,
        context: &StreamOperatorContext<'_>,
    ) -> Result<bool> {
        let Some(back) = self.state.pending_columnar.back() else {
            return self.push_pending_columnar(incoming, incoming_charge, context);
        };
        let back_last = columnar::last_time(&back.record, &self.compiled);
        let in_first = columnar::first_time(&incoming, &self.compiled);
        match back_last.cmp(&in_first) {
            Ordering::Less => self.push_pending_columnar(incoming, incoming_charge, context),
            Ordering::Equal => self.join_pending_columnar_boundary(&incoming, context),
            Ordering::Greater => Ok(false),
        }
    }

    fn push_pending_columnar(
        &mut self,
        incoming: RecordBatch,
        incoming_charge: StateCharge,
        context: &StreamOperatorContext<'_>,
    ) -> Result<bool> {
        let Ok(charge) = self
            .state
            .charge
            .checked_add(incoming_charge, context.operator_id())
        else {
            return Ok(false);
        };
        if !self.state_budget.allows(charge.rows, charge.bytes) {
            return Ok(false);
        }
        context.record_window_metrics(0, None, 0)?;
        self.state.pending_columnar.push_back(PendingColumnarChunk {
            record: incoming,
            charge: incoming_charge,
        });
        self.state.charge = charge;
        self.install_context_identity(context);
        Ok(true)
    }

    fn split_back_tail(&self) -> (Option<RecordBatch>, RecordBatch, StateCharge) {
        let back = self
            .state
            .pending_columnar
            .back()
            .expect("boundary join requires a pending chunk");
        let tail_start = columnar::last_group_start(&back.record, &self.compiled);
        if tail_start == 0 {
            return (None, back.record.clone(), back.charge);
        }
        let head = back.record.slice(0, tail_start);
        let tail = back
            .record
            .slice(tail_start, back.record.num_rows() - tail_start);
        (Some(head), tail, back.charge)
    }

    fn charge_pending_chunk(
        &self,
        record: RecordBatch,
        node_id: &str,
    ) -> Result<Option<PendingColumnarChunk>> {
        Ok(
            bounded_pending_columnar_charge(&record, &self.compiled, node_id)?
                .map(|charge| PendingColumnarChunk { record, charge }),
        )
    }

    fn prepare_boundary_chunks(
        &self,
        incoming: &RecordBatch,
        head: Option<RecordBatch>,
        tail: &RecordBatch,
        node_id: &str,
    ) -> Result<Option<(Option<PendingColumnarChunk>, PendingColumnarChunk)>> {
        let Some(joined) = columnar::join_advancing(tail, incoming, &self.compiled) else {
            return Ok(None);
        };
        let Some(joined_chunk) = self.charge_pending_chunk(joined, node_id)? else {
            return Ok(None);
        };
        let head_chunk = match head {
            Some(record) => match self.charge_pending_chunk(record, node_id)? {
                Some(chunk) => Some(chunk),
                None => return Ok(None),
            },
            None => None,
        };
        Ok(Some((head_chunk, joined_chunk)))
    }

    fn join_pending_columnar_boundary(
        &mut self,
        incoming: &RecordBatch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<bool> {
        let node_id = context.operator_id();
        let (head, tail, replaced) = self.split_back_tail();
        let Some((head_chunk, joined_chunk)) =
            self.prepare_boundary_chunks(incoming, head, &tail, node_id)?
        else {
            return Ok(false);
        };
        let Some(next_charge) = self.boundary_replacement_charge(
            replaced,
            head_chunk.as_ref().map(|chunk| chunk.charge),
            joined_chunk.charge,
            node_id,
        )?
        else {
            return Ok(false);
        };
        context.record_window_metrics(0, None, 0)?;
        self.state.pending_columnar.pop_back();
        if let Some(head_chunk) = head_chunk {
            self.state.pending_columnar.push_back(head_chunk);
        }
        self.state.pending_columnar.push_back(joined_chunk);
        self.state.charge = next_charge;
        self.install_context_identity(context);
        Ok(true)
    }

    fn boundary_replacement_charge(
        &self,
        replaced: StateCharge,
        head: Option<StateCharge>,
        joined: StateCharge,
        node_id: &str,
    ) -> Result<Option<StateCharge>> {
        let base = self.state.charge.checked_sub(replaced)?;
        let Ok(with_head) = head.map_or(Ok(base), |charge| base.checked_add(charge, node_id))
        else {
            return Ok(None);
        };
        let Ok(total) = with_head.checked_add(joined, node_id) else {
            return Ok(None);
        };
        Ok(self
            .state_budget
            .allows(total.rows, total.bytes)
            .then_some(total))
    }

    fn single_utf8_partition_column(&self) -> Option<usize> {
        let [partition] = self.compiled.partition_columns.as_slice() else {
            return None;
        };
        let schema = self.input_ports[0].schema()?;
        (schema.field(partition.index).data_type() == &DataType::Utf8).then_some(partition.index)
    }

    fn effective_columnar_watermark(&self, watermark: EventTime) -> Option<EventTime> {
        watermark
            .as_micros()
            .checked_sub_unsigned(self.spec.allowed_lateness_micros)
            .map(EventTime::from_micros)
    }

    fn supports_columnar_input(&self) -> bool {
        (self.spec.partition_by.is_empty() || self.single_utf8_partition_column().is_some())
            && self.supports_flat_input()
    }

    fn supports_flat_input(&self) -> bool {
        if !matches!(self.spec.grouping, CrossSectionGroupingSpec::ExactTime)
            || self.compiled.entity_columns.len() != 1
            || self.compiled.sequence_columns.len() != 1
        {
            return false;
        }
        let schema = self.input_ports[0]
            .schema()
            .expect("cross-section input has an exact schema");
        schema
            .field(self.compiled.entity_columns[0].index)
            .data_type()
            == &DataType::Utf8
            && schema
                .field(self.compiled.sequence_columns[0].index)
                .data_type()
                == &DataType::UInt64
            && columnar::supports_payload(schema)
            && self.compiled.outputs.iter().all(|output| {
                matches!(
                    schema.field(output.input_index).data_type(),
                    DataType::Float64 | DataType::Float32 | DataType::Int64
                ) && output.independent_index.is_none_or(|index| {
                    matches!(
                        schema.field(index).data_type(),
                        DataType::Float64 | DataType::Float32 | DataType::Int64 | DataType::UInt64
                    )
                })
            })
    }

    fn read_pending_columnar_rows(&self, node_id: &str) -> Result<AcceptedRows> {
        let total_rows: usize = self
            .state
            .pending_columnar
            .iter()
            .map(|chunk| chunk.record.num_rows())
            .sum();
        let mut accepted = Vec::with_capacity(total_rows);
        for chunk in &self.state.pending_columnar {
            for index in 0..chunk.record.num_rows() {
                let row = read_row(&chunk.record, index, &self.compiled, node_id)?;
                let group = self.compiled.group_key(&row, node_id)?;
                accepted.push((group, row.identity.clone(), row));
            }
        }
        Ok(accepted)
    }

    fn materialize_pending_columnar(&mut self, node_id: &str) -> Result<()> {
        if self.state.pending_columnar.is_empty() {
            return Ok(());
        }
        let accepted = self.read_pending_columnar_rows(node_id)?;
        let charge = charged_accepted(&accepted, node_id)?;
        self.check_state_budget(charge, node_id)?;
        let pending_charge = std::mem::take(&mut self.state.charge);
        if let Err(error) = self.install_accepted_rows(accepted, node_id) {
            self.state.charge = pending_charge;
            return Err(error);
        }
        self.state.pending_columnar.clear();
        Ok(())
    }

    fn install_stream_data(
        &mut self,
        accepted: AcceptedRows,
        metrics: LateMetricDelta,
        next_metrics: LateMetricDelta,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        self.validate_state_admission(&accepted, context.operator_id())?;
        self.install_accepted_rows(accepted, context.operator_id())?;
        context.record_window_metrics(metrics.late_rows, metrics.max_lateness_micros, 0)?;
        self.state.metrics = next_metrics;
        self.install_context_identity(context);
        Ok(())
    }

    fn check_state_budget(&self, charge: StateCharge, node_id: &str) -> Result<()> {
        if self.state_budget.allows(charge.rows, charge.bytes) {
            Ok(())
        } else {
            Err(operator_error(
                node_id,
                "cross-section open state budget exceeded",
            ))
        }
    }

    fn validate_state_admission(&self, accepted: &AcceptedRows, node_id: &str) -> Result<()> {
        let incoming = charged_accepted(accepted, node_id)?;
        let prospective = self.state.charge.checked_add(incoming, node_id)?;
        self.check_state_budget(prospective, node_id)
    }

    fn install_accepted_rows(&mut self, accepted: AcceptedRows, node_id: &str) -> Result<()> {
        let incoming = charged_accepted(&accepted, node_id)?;
        self.state.charge = self.state.charge.checked_add(incoming, node_id)?;
        for (group, identity, row) in accepted {
            self.state
                .groups
                .entry(group.clone())
                .or_default()
                .insert(identity.clone(), row);
            self.state.identity_groups.insert(identity, group);
        }
        Ok(())
    }
    async fn try_emit_pending_watermark(
        &mut self,
        watermark: EventTime,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<bool> {
        if self.state.pending_columnar.is_empty() {
            return Ok(false);
        }
        if self
            .emit_columnar_prefix(watermark, context, output)
            .await?
        {
            self.install_context_identity(context);
            self.state.last_input_watermark = Some(watermark);
            return Ok(true);
        }
        self.materialize_pending_columnar(context.operator_id())?;
        Ok(false)
    }

    fn decode_and_charge_snapshot(
        &self,
        metadata: &CrossSectionSnapshotMetadata,
        snapshot: &crate::OperatorStateSnapshot,
    ) -> Result<DecodedCrossSectionState> {
        let (groups, identity_groups) = self.decode_state(metadata, snapshot)?;
        let charge = charged_groups(&groups, &self.name)
            .map_err(|error| checkpoint_mismatch(error.to_string()))?;
        self.check_state_budget(charge, &self.name)
            .map_err(|error| checkpoint_mismatch(error.to_string()))?;
        Ok((groups, identity_groups, charge))
    }
}

type DecodedCrossSectionState = (
    BTreeMap<GroupKey, BTreeMap<RowIdentity, BufferedRow>>,
    BTreeMap<RowIdentity, GroupKey>,
    StateCharge,
);

#[async_trait]
impl StreamOperator for CrossSectionOperator {
    /// Classifies and buffers one input envelope atomically (SCE-00 D7): the
    /// aggregate input watermark is sampled once, every row of the envelope
    /// is classified against its own group's closing coordinate, and no row
    /// changes state, metrics, or output before the complete envelope is
    /// validated.
    async fn process_data(
        &mut self,
        ingress: &str,
        batch: Batch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        if matches!(self.spec.late_policy, LatePolicySpec::SideOutput { .. }) {
            self.validate_stream_data(ingress, &batch, context)?;
            let watermark = context.input_watermark();
            return self
                .process_late_data(&batch, watermark, context, output)
                .await;
        }
        if self.try_buffer_columnar(ingress, &batch, context).await? {
            return Ok(());
        }
        let pending = self.state.pending_columnar.clone();
        let pending_charge = self.state.charge;
        self.materialize_pending_columnar(context.operator_id())?;
        let result = self.prepare_stream_data(ingress, &batch, context).and_then(
            |(accepted, metrics, next_metrics)| {
                self.install_stream_data(accepted, metrics, next_metrics, context)
            },
        );
        if result.is_err() && !pending.is_empty() {
            self.state.groups.clear();
            self.state.identity_groups.clear();
            self.state.charge = pending_charge;
            self.state.pending_columnar = pending;
        }
        result
    }

    /// Emits every newly closed group once in canonical order before the
    /// runtime forwards the watermark (SCE-00 D7 final-only output).
    async fn on_watermark(
        &mut self,
        watermark: EventTime,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        // Cancellation is checked before any state mutation so a cancelled
        // emission leaves the buffered groups available for a retry.
        context.check_cancelled()?;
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
        if self
            .try_emit_pending_watermark(watermark, context, output)
            .await?
        {
            return Ok(());
        }
        let closing = self.take_closing_groups(watermark.as_micros(), context.operator_id())?;
        if let Err(error) = self.emit_groups(&closing, context, output).await {
            // Keep the state for checkpoint recovery. A collector may have
            // accepted earlier chunks, so the runtime must fail this job.
            self.restore_groups(closing);
            return Err(error);
        }
        self.install_context_identity(context);
        self.state.last_input_watermark = Some(watermark);
        Ok(())
    }

    /// Flushes every open group once in canonical order; no sentinel
    /// watermark is synthesized and the flush releases all group state
    /// (SCE-00 D7).
    async fn on_end(
        &mut self,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        context.check_cancelled()?;
        self.observe_context(context)?;
        if self.state.ended {
            return Ok(());
        }
        if !self.state.pending_columnar.is_empty() {
            let records: Vec<RecordBatch> = self
                .state
                .pending_columnar
                .iter()
                .map(|chunk| chunk.record.clone())
                .collect();
            for record in &records {
                self.emit_columnar(record, context, output).await?;
            }
            self.state.pending_columnar.clear();
            self.state.charge = StateCharge::default();
            self.install_context_identity(context);
            self.state.ended = true;
            return Ok(());
        }
        let groups = std::mem::take(&mut self.state.groups);
        let identity_groups = std::mem::take(&mut self.state.identity_groups);
        let charge = std::mem::take(&mut self.state.charge);
        if let Err(error) = self.emit_groups(&groups, context, output).await {
            // Preserve the open groups even if the collector accepted a prefix.
            self.state.groups = groups;
            self.state.identity_groups = identity_groups;
            self.state.charge = charge;
            return Err(error);
        }
        self.install_context_identity(context);
        self.state.ended = true;
        Ok(())
    }

    /// Captures the finality frontier and every open group's complete
    /// accepted rows (SCE-00 D11) as one immutable base segment plus bounded
    /// inline metadata.
    fn checkpoint(&mut self, epoch: Epoch) -> Result<crate::OperatorStateSnapshot> {
        if self
            .state
            .last_checkpoint_epoch
            .is_some_and(|previous| epoch <= previous)
        {
            return Err(checkpoint_mismatch(
                "cross-section checkpoint epoch did not advance strictly",
            ));
        }
        let node_id = self.name.clone();
        self.materialize_pending_columnar(&node_id)?;
        let encoded = self.encode_state(epoch)?;
        let (descriptor, segments) = match encoded {
            Some(prepared) => {
                // One shared allocation and one digest serve both the
                // snapshot and the manifest descriptor.
                let (segment_id, bytes) = prepared;
                let segment = crate::StateSegment::new(bytes);
                let descriptor = self.snapshot_segment_descriptor(epoch, &segment_id, &segment)?;
                let mut segments = BTreeMap::new();
                segments.insert(segment_id, segment);
                (Some(descriptor), segments)
            }
            None => (None, BTreeMap::new()),
        };
        let inventory = StateInventory::new(descriptor.into_iter().collect())
            .map_err(|error| checkpoint_mismatch(error.to_string()))?;
        let metadata = CrossSectionSnapshotMetadata {
            state_layout_version: CROSS_SECTION_STATE_LAYOUT_VERSION,
            configuration_hash: self.compiled.configuration_hash.clone(),
            state_schema_fingerprint: self.compiled.state_schema_fingerprint.clone(),
            epoch,
            pipeline_fingerprint: self.state.pipeline_fingerprint.clone(),
            operator_id: self.state.operator_id.clone(),
            last_input_watermark: self.state.last_input_watermark,
            next_output_sequence: self.state.next_output_sequence,
            ended: self.state.ended,
            metrics: self.state.metrics,
            segment_inventory: inventory.segments().to_vec(),
            late_output: super::late_output::LateOutputSnapshot::new(
                self.spec.late_policy,
                self.state.next_late_output_sequence,
            ),
        };
        let Value::Object(inline_metadata) =
            serde_json::to_value(metadata).map_err(|error| format_error(&error))?
        else {
            return Err(internal_error(
                "cross-section snapshot metadata did not serialize as an object",
            ));
        };
        self.state.last_checkpoint_epoch = Some(epoch);
        Ok(crate::OperatorStateSnapshot {
            inline_metadata: inline_metadata.into_iter().collect(),
            segments,
        })
    }

    /// Replaces the complete live state from one validated snapshot; a
    /// failed restore leaves the current state untouched (SCE-00 D11).
    fn restore(&mut self, snapshot: &crate::OperatorStateSnapshot) -> Result<()> {
        if snapshot.inline_metadata.is_empty() && snapshot.segments.is_empty() {
            return StreamOperator::reset(self);
        }
        let metadata = parse_snapshot_metadata(snapshot)?;
        validate_snapshot_metadata(&metadata, &self.compiled, snapshot)?;
        let next_late_output_sequence = super::late_output::LateOutputSnapshot::restore_sequence(
            self.spec.late_policy,
            metadata.late_output.as_ref(),
        )?;
        let (groups, identity_groups, charge) =
            self.decode_and_charge_snapshot(&metadata, snapshot)?;
        self.state = CrossSectionStreamState {
            groups,
            charge,
            identity_groups,
            pending_columnar: VecDeque::new(),
            last_input_watermark: metadata.last_input_watermark,
            next_output_sequence: metadata.next_output_sequence,
            next_late_output_sequence,
            late_output_failed: false,
            ended: metadata.ended,
            metrics: metadata.metrics,
            pipeline_fingerprint: metadata.pipeline_fingerprint,
            operator_id: metadata.operator_id,
            last_checkpoint_epoch: Some(metadata.epoch),
        };
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.state = CrossSectionStreamState::default();
        Ok(())
    }
}

impl CrossSectionOperator {
    fn observe_context(&self, context: &StreamOperatorContext<'_>) -> Result<()> {
        super::late_output::ensure_can_continue(
            self.state.late_output_failed,
            context.operator_id(),
        )?;
        if self
            .state
            .pipeline_fingerprint
            .as_deref()
            .is_some_and(|value| value != context.job().fingerprint())
        {
            return Err(operator_error(
                context.operator_id(),
                "cross-section state was used with a different pipeline fingerprint",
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
                "cross-section state was used with a different operator ID",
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

    /// Groups accepted rows for the batch lifecycle and rejects duplicate
    /// identities before any output is produced (SCE-00 D4). The identity is
    /// unique per logical input, so duplicates are rejected across partition
    /// groups, not only within one group.
    fn assemble(&self, rows: Vec<BufferedRow>, node_id: &str) -> Result<Groups> {
        let mut groups = Groups::new();
        let mut identities = BTreeSet::new();
        let mut bucket_cache = None;
        for row in rows {
            let event_time = row.identity.event_time;
            if !identities.insert(row.identity.clone()) {
                return Err(operator_error(
                    node_id,
                    &format!("duplicate row identity at event_time_micros={event_time}"),
                ));
            }
            let group = self
                .compiled
                .group_key_cached(&row, &mut bucket_cache, node_id)?;
            groups
                .entry(group)
                .or_default()
                .insert(row.identity.clone(), row);
        }
        Ok(groups)
    }

    /// Classifies one envelope into accepted group rows and the late-metric
    /// delta without touching live state (SCE-00 D7 envelope transaction).
    // Envelope classification keeps late checks, duplicate detection, and
    // grouping in one transactional pass with stable per-check errors.
    // #lizard forgives
    fn classify_envelope(
        &self,
        rows: Vec<BufferedRow>,
        watermark: Option<EventTime>,
        node_id: &str,
    ) -> Result<(AcceptedRows, LateMetricDelta)> {
        let mut accepted: AcceptedRows = Vec::with_capacity(rows.len());
        let mut metrics = LateRowTally::default();
        // Staged identities are unique per logical input (SCE-00 D4): a
        // duplicate is rejected across partition groups, not only within one.
        let mut staged: BTreeSet<RowIdentity> = BTreeSet::new();
        let mut bucket_cache = None;
        for (row_index, row) in rows.into_iter().enumerate() {
            let event_time = row.identity.event_time;
            let group = self
                .compiled
                .group_key_cached(&row, &mut bucket_cache, node_id)?;
            if self.is_late(&group, watermark, row_index, event_time, node_id)? {
                record_late_row(&mut metrics, watermark, event_time, node_id)?;
                continue;
            }
            let duplicate = self.state.identity_groups.contains_key(&row.identity)
                || staged.contains(&row.identity);
            if duplicate {
                return Err(operator_error(
                    node_id,
                    &format!("duplicate row identity at event_time_micros={event_time}"),
                ));
            }
            staged.insert(row.identity.clone());
            accepted.push((group, row.identity.clone(), row));
        }
        Ok((accepted, metrics.into_delta()))
    }

    fn is_late(
        &self,
        group: &GroupKey,
        watermark: Option<EventTime>,
        row_index: usize,
        event_time: i64,
        node_id: &str,
    ) -> Result<bool> {
        let Some(watermark) = watermark else {
            return Ok(false);
        };
        let closing = self.compiled.group_closing(group, node_id)?;
        if closing > watermark.as_micros() {
            return Ok(false);
        }
        match self.spec.late_policy {
            LatePolicySpec::Error { .. } => Err(operator_error(
                node_id,
                &format!(
                    "{node_id}: late_row: envelope rejected at row_index={row_index}; event_time_micros={event_time}, closed_at_watermark_micros={}",
                    watermark.as_micros()
                ),
            )),
            LatePolicySpec::Drop { .. } | LatePolicySpec::SideOutput { .. } => Ok(true),
        }
    }

    /// Removes and returns every group whose finality coordinate closes at
    /// or before `watermark` (SCE-00 D7; equality closes).
    fn take_closing_groups(&mut self, watermark: i64, node_id: &str) -> Result<Groups> {
        let mut groups = self.state.groups.keys();
        let Some(first) = groups.next() else {
            return Ok(Groups::new());
        };
        let mut closing_keys = Vec::new();
        let first_closes = self.compiled.group_closing(first, node_id)? <= watermark;
        // Finality increases with group base. Only stop at the first open
        // group when the tail is representable. Otherwise keep scanning in
        // order so the first overflow remains transactional and deterministic.
        let valid_tail = groups
            .clone()
            .next_back()
            .is_none_or(|last| self.compiled.group_closing(last, node_id).is_ok());
        if first_closes {
            closing_keys.push(first.clone());
        } else if valid_tail {
            return Ok(Groups::new());
        }
        for group in groups {
            if self.compiled.group_closing(group, node_id)? <= watermark {
                closing_keys.push(group.clone());
            } else if valid_tail {
                break;
            }
        }
        self.remove_closing_groups(closing_keys, node_id)
    }

    fn remove_closing_groups(
        &mut self,
        closing_keys: Vec<GroupKey>,
        node_id: &str,
    ) -> Result<Groups> {
        let closing_charge =
            closing_keys
                .iter()
                .try_fold(StateCharge::default(), |charge, key| {
                    self.state.groups[key]
                        .values()
                        .try_fold(charge, |charge, row| {
                            charge.checked_add(charged_row(key, row, node_id)?, node_id)
                        })
                })?;
        let remaining_charge = self.state.charge.checked_sub(closing_charge)?;
        let mut closing = Groups::new();
        for key in closing_keys {
            let rows = self
                .state
                .groups
                .remove(&key)
                .expect("closing group was present a moment ago");
            for identity in rows.keys() {
                self.state.identity_groups.remove(identity);
            }
            closing.insert(key, rows);
        }
        self.state.charge = remaining_charge;
        Ok(closing)
    }

    fn restore_groups(&mut self, groups: Groups) {
        let restored = charged_groups(&groups, &self.name)
            .expect("closing groups had valid state charges before emission");
        self.state.charge = self
            .state
            .charge
            .checked_add(restored, &self.name)
            .expect("restored closing group charge fits the previous total");
        for (key, rows) in groups {
            for identity in rows.keys() {
                self.state
                    .identity_groups
                    .insert(identity.clone(), key.clone());
            }
            self.state.groups.insert(key, rows);
        }
    }

    // Final emission keeps compute, record building, chunking, and sequence
    // accounting in one ordered pass so a partial failure leaves consistent
    // in-memory state.
    // #lizard forgives
    async fn emit_groups(
        &mut self,
        groups: &Groups,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        if groups.is_empty() {
            return Ok(());
        }
        let record = build_grouped_record(
            groups,
            &self.compiled,
            self.output_schema(),
            context.operator_id(),
        )?;
        self.emit_record(record, context, output).await
    }

    fn plan_closed_columnar_prefix(
        &self,
        watermark: EventTime,
        node_id: &str,
    ) -> Result<(Vec<RecordBatch>, usize, Option<PendingColumnarChunk>)> {
        let Some(effective_watermark) = self.effective_columnar_watermark(watermark) else {
            return Ok((Vec::new(), 0, None));
        };
        let mut to_emit = Vec::new();
        let mut full_closed = 0_usize;
        let mut partial_tail = None;
        for chunk in &self.state.pending_columnar {
            let closed = columnar::closed_rows(&chunk.record, &self.compiled, effective_watermark);
            if closed == 0 {
                break;
            }
            if closed == chunk.record.num_rows() {
                to_emit.push(chunk.record.clone());
                full_closed += 1;
            } else {
                let tail = columnar::compact_tail(&chunk.record, closed, node_id)?;
                let charge = bounded_pending_columnar_charge(&tail, &self.compiled, node_id)?
                    .expect("a compacted columnar tail has bounded state");
                to_emit.push(chunk.record.slice(0, closed));
                partial_tail = Some(PendingColumnarChunk {
                    record: tail,
                    charge,
                });
                break;
            }
        }
        Ok((to_emit, full_closed, partial_tail))
    }

    fn commit_closed_columnar_prefix(
        &mut self,
        full_closed: usize,
        partial_tail: Option<PendingColumnarChunk>,
        node_id: &str,
    ) -> Result<()> {
        for _ in 0..full_closed {
            let popped = self
                .state
                .pending_columnar
                .pop_front()
                .expect("planned closed chunk exists");
            self.state.charge = self.state.charge.checked_sub(popped.charge)?;
        }
        if let Some(tail) = partial_tail {
            let front = self
                .state
                .pending_columnar
                .front_mut()
                .expect("planned partial chunk exists");
            let base = self.state.charge.checked_sub(front.charge)?;
            self.state.charge = base.checked_add(tail.charge, node_id)?;
            *front = tail;
        }
        if self.state.pending_columnar.is_empty() {
            self.state.charge = StateCharge::default();
        }
        Ok(())
    }

    async fn emit_columnar_prefix(
        &mut self,
        watermark: EventTime,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<bool> {
        let node_id = context.operator_id();
        let (to_emit, full_closed, partial_tail) =
            self.plan_closed_columnar_prefix(watermark, node_id)?;
        if to_emit.is_empty() {
            return Ok(true);
        }
        for record in &to_emit {
            self.emit_columnar(record, context, output).await?;
        }
        self.commit_closed_columnar_prefix(full_closed, partial_tail, node_id)?;
        Ok(true)
    }

    async fn emit_columnar(
        &mut self,
        input: &RecordBatch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let records = if let Some(partition) = self.single_utf8_partition_column() {
            columnar::build_partitioned_records_async(
                input,
                partition,
                &self.compiled,
                self.output_schema(),
                context,
            )
            .await?
        } else {
            columnar::build_records_async(input, &self.compiled, self.output_schema(), context)
                .await?
        };
        if records.len() == 1 {
            let record = records.into_iter().next().expect("single record");
            return self.emit_record(record, context, output).await;
        }
        self.emit_sliced_records(records, context, output).await
    }

    async fn emit_sliced_records(
        &mut self,
        records: Vec<RecordBatch>,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let id = context.operator_id();
        let budget = context.output_budget();
        let total_rows: usize = records.iter().map(RecordBatch::num_rows).sum();
        if total_rows <= budget.max_rows {
            let next_sequence = self
                .state
                .next_output_sequence
                .checked_add(1)
                .ok_or_else(|| operator_error(id, "output sequence overflowed before emission"))?;
            let metadata =
                BatchMetadata::new(id, self.state.next_output_sequence, BTreeMap::new())?;
            let combined = Batch::table(records.clone(), metadata)?;
            if combined.estimated_bytes()? <= budget.max_bytes {
                output.emit("output", combined).await?;
                self.state.next_output_sequence = next_sequence;
                return Ok(());
            }
        }
        for record in records {
            self.emit_record(record, context, output).await?;
        }
        Ok(())
    }

    async fn emit_record(
        &mut self,
        record: RecordBatch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let batches = chunk_output_record(
            &record,
            context.operator_id(),
            self.state.next_output_sequence,
            context.output_budget(),
        )?;
        let chunk_count = u64::try_from(batches.len()).map_err(|_| {
            operator_error(
                context.operator_id(),
                "output chunk count does not fit the sequence range",
            )
        })?;
        for batch in batches {
            output.emit("output", batch).await?;
        }
        self.state.next_output_sequence = self
            .state
            .next_output_sequence
            .checked_add(chunk_count)
            .ok_or_else(|| operator_error(context.operator_id(), "output sequence overflowed"))?;
        Ok(())
    }
}

impl CrossSectionOperator {
    fn encode_state(&self, epoch: Epoch) -> Result<Option<(String, Vec<u8>)>> {
        let row_count: usize = self.state.groups.values().map(BTreeMap::len).sum();
        if row_count == 0 {
            return Ok(None);
        }
        let pipeline_fingerprint = self.state.pipeline_fingerprint.clone().ok_or_else(|| {
            internal_error("cross-section state is missing its pipeline fingerprint")
        })?;
        let operator_id = self.state.operator_id.clone().ok_or_else(|| {
            internal_error("cross-section state is missing its operator identity")
        })?;
        let segment_id = format!("base-{:020}-00000000", epoch.as_u64());
        let bytes = encode_state_segment(
            &self.state.groups,
            self.input_ports[0]
                .schema()
                .expect("cross-section input always has an exact schema"),
            &self.compiled,
            &pipeline_fingerprint,
            &operator_id,
        )?;
        Ok(Some((segment_id, bytes)))
    }

    fn snapshot_segment_descriptor(
        &self,
        epoch: Epoch,
        segment_id: &str,
        segment: &crate::StateSegment,
    ) -> Result<SegmentDescriptor> {
        let operator_id = self.state.operator_id.as_deref().ok_or_else(|| {
            checkpoint_mismatch("cross-section segment is missing its operator identity")
        })?;
        let relative_path = format!(
            "committed/{operator_id}/{:020}-{segment_id}.arrow",
            epoch.as_u64()
        );
        let byte_len = u64::try_from(segment.bytes().len())
            .map_err(|_| internal_error("cross-section segment length does not fit u64"))?;
        Ok(SegmentDescriptor {
            kind: SegmentKind::Base,
            state_layout_version: CROSS_SECTION_STATE_LAYOUT_VERSION,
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

    fn decode_state(
        &self,
        metadata: &CrossSectionSnapshotMetadata,
        snapshot: &crate::OperatorStateSnapshot,
    ) -> Result<(Groups, BTreeMap<RowIdentity, GroupKey>)> {
        let segments = snapshot_segments(snapshot, &metadata.segment_inventory)?;
        let Some(bytes) = segments.into_iter().next() else {
            return Ok((Groups::new(), BTreeMap::new()));
        };
        let input_schema = self.input_ports[0]
            .schema()
            .expect("cross-section input always has an exact schema");
        let groups = decode_state_segment(&bytes, input_schema.as_ref(), &self.compiled)?;
        let mut identity_groups = BTreeMap::new();
        for (group, rows) in &groups {
            for identity in rows.keys() {
                identity_groups.insert(identity.clone(), group.clone());
            }
        }
        Ok((groups, identity_groups))
    }
}

/// Every open group keyed for deterministic iteration; the map order is the
/// group output order (finality coordinate then group key, SCE-00 D4).
type Groups = BTreeMap<GroupKey, BTreeMap<RowIdentity, BufferedRow>>;

/// One envelope's validated group/identity/row triples staged for install.
type AcceptedRows = Vec<(GroupKey, RowIdentity, BufferedRow)>;

/// Group membership key: exact event time or bucket start plus the ordered
/// partition key. Ordering by `base` equals ordering by the finality
/// coordinate because one operator uses one grouping mode and lateness.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct GroupKey {
    base: i64,
    partition: Vec<Option<KeyValue>>,
}

/// Serialized state-row ordering key: group key then row identity.
fn state_fields(input_schema: &Schema) -> Vec<Field> {
    let mut fields = vec![Field::new("_state_kind", DataType::UInt8, false)];
    fields.extend(
        input_schema
            .fields()
            .iter()
            .map(|field| Field::new(field.name(), field.data_type().clone(), true)),
    );
    fields
}

fn state_schema_fingerprint(input_schema: &Schema) -> String {
    let schema = Schema::new(state_fields(input_schema));
    let mut dictionary_tracker = DictionaryTracker::new(true);
    let encoded = IpcSchemaEncoder::new()
        .with_dictionary_tracker(&mut dictionary_tracker)
        .schema_to_fb(&schema);
    hex::encode(Sha256::digest(encoded.finished_data()))
}

fn state_schema(
    input_schema: &Schema,
    compiled: &CompiledCrossSectionSpec,
    pipeline_fingerprint: &str,
    operator_id: &str,
) -> Schema {
    Schema::new_with_metadata(
        state_fields(input_schema),
        HashMap::from([
            (
                "calc_flow.state_layout_version".into(),
                CROSS_SECTION_STATE_LAYOUT_VERSION.to_string(),
            ),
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
                compiled.state_schema_fingerprint.clone(),
            ),
        ]),
    )
}

// State serialization writes deterministic group rows column by column with
// checked conversions for every value class.
fn state_column_values(groups: &Groups, width: usize) -> (Vec<u8>, Vec<Vec<ScalarValue>>) {
    let row_count: usize = groups.values().map(BTreeMap::len).sum();
    let mut kinds = Vec::with_capacity(row_count);
    let mut columns = vec![Vec::with_capacity(row_count); width];
    for rows in groups.values() {
        for row in rows.values() {
            kinds.push(0_u8);
            for (index, column) in columns.iter_mut().enumerate() {
                column.push(row.values[index].clone());
            }
        }
    }
    (kinds, columns)
}

fn state_arrays(kinds: Vec<u8>, columns: Vec<Vec<ScalarValue>>) -> Result<Vec<ArrayRef>> {
    let mut arrays: Vec<ArrayRef> = vec![Arc::new(UInt8Array::from(kinds))];
    for column in columns {
        arrays.push(
            ScalarValue::iter_to_array(column).map_err(|error| {
                state_format(format!("cross-section state array failed: {error}"))
            })?,
        );
    }
    Ok(arrays)
}

fn write_state_record(record: &RecordBatch, schema: &Schema) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let mut writer = FileWriter::try_new(&mut bytes, schema)
        .map_err(|error| state_format(format!("cross-section state IPC header failed: {error}")))?;
    writer
        .write(record)
        .map_err(|error| state_format(format!("cross-section state IPC write failed: {error}")))?;
    writer
        .finish()
        .map_err(|error| state_format(format!("cross-section state IPC finish failed: {error}")))?;
    drop(writer);
    Ok(bytes)
}

fn encode_state_segment(
    groups: &Groups,
    input_schema: &Schema,
    compiled: &CompiledCrossSectionSpec,
    pipeline_fingerprint: &str,
    operator_id: &str,
) -> Result<Vec<u8>> {
    let width = input_schema.fields().len();
    let (kinds, columns) = state_column_values(groups, width);
    let schema = state_schema(input_schema, compiled, pipeline_fingerprint, operator_id);
    let arrays = state_arrays(kinds, columns)?;
    let record = RecordBatch::try_new(Arc::new(schema.clone()), arrays)
        .map_err(|error| state_format(format!("cross-section state batch is invalid: {error}")))?;
    write_state_record(&record, &schema)
}

// State decode intentionally validates header metadata, shape, deterministic
// order, and per-row invariants before any state is installed.
// #lizard forgives
fn decode_state_segment(
    bytes: &[u8],
    input_schema: &Schema,
    compiled: &CompiledCrossSectionSpec,
) -> Result<Groups> {
    let reader = FileReader::try_new(Cursor::new(bytes), None)
        .map_err(|error| state_format(format!("cross-section state IPC open failed: {error}")))?;
    validate_segment_schema_metadata(reader.schema().metadata(), compiled)?;
    let batches = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|error| state_format(format!("cross-section state IPC read failed: {error}")))?;
    let [record] = batches.try_into().map_err(|_| {
        state_format("cross-section state segment must contain exactly one record batch".to_owned())
    })?;
    let width = input_schema.fields().len();
    if record.num_columns() != width + 1 {
        return Err(state_format(
            "cross-section state segment column count does not match the state schema".to_owned(),
        ));
    }
    let kinds = record
        .column(0)
        .as_any()
        .downcast_ref::<UInt8Array>()
        .ok_or_else(|| {
            state_format("cross-section state kind column has the wrong type".to_owned())
        })?;
    let mut groups = Groups::new();
    let mut previous: Option<(GroupKey, RowIdentity)> = None;
    for row_index in 0..record.num_rows() {
        let values = (1..record.num_columns())
            .map(|index| {
                ScalarValue::try_from_array(record.column(index), row_index).map_err(|error| {
                    state_format(format!(
                        "cross-section state row could not be read: {error}"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if kinds.value(row_index) != 0 {
            return Err(state_format(
                "cross-section state segment contains an unknown row kind".to_owned(),
            ));
        }
        let row = buffered_row_from_values(values, compiled)?;
        let group = compiled.group_key(&row, "cross_section")?;
        let ordering_key = (group.clone(), row.identity.clone());
        if previous
            .as_ref()
            .is_some_and(|prior| prior >= &ordering_key)
        {
            return Err(state_format(
                "cross-section state segment rows are not in deterministic key order".to_owned(),
            ));
        }
        if groups
            .entry(group)
            .or_default()
            .insert(row.identity.clone(), row)
            .is_some()
        {
            return Err(state_format(
                "cross-section state segment contains a duplicate buffered identity".to_owned(),
            ));
        }
        previous = Some(ordering_key);
    }
    Ok(groups)
}

fn validate_segment_schema_metadata(
    metadata: &Metadata,
    compiled: &CompiledCrossSectionSpec,
) -> Result<()> {
    let expected = [
        (
            "calc_flow.state_layout_version",
            CROSS_SECTION_STATE_LAYOUT_VERSION.to_string(),
        ),
        (
            "calc_flow.operator_configuration_hash",
            compiled.configuration_hash.clone(),
        ),
        (
            "calc_flow.state_schema_fingerprint",
            compiled.state_schema_fingerprint.clone(),
        ),
    ];
    for (key, value) in expected {
        if metadata.get(key).map(String::as_str) != Some(value.as_str()) {
            return Err(checkpoint_mismatch(format!(
                "cross-section state segment metadata {key} does not match the snapshot"
            )));
        }
    }
    for key in ["calc_flow.pipeline_fingerprint", "calc_flow.operator_id"] {
        if !metadata.contains_key(key) {
            return Err(checkpoint_mismatch(format!(
                "cross-section state segment metadata {key} is missing"
            )));
        }
    }
    Ok(())
}

fn buffered_row_from_values(
    values: Vec<ScalarValue>,
    compiled: &CompiledCrossSectionSpec,
) -> Result<BufferedRow> {
    let event_time = match &values[compiled.event_time_index] {
        ScalarValue::TimestampMicrosecond(Some(value), _) => *value,
        _ => {
            return Err(state_format(
                "cross-section state row has a null or non-timestamp event time".to_owned(),
            ));
        }
    };
    let entity = compiled
        .entity_columns
        .iter()
        .map(|column| KeyValue::from_nullable_scalar(&values[column.index], "cross_section"))
        .collect::<Result<Vec<_>>>()?;
    let sequence = compiled
        .sequence_columns
        .iter()
        .map(|column| KeyValue::from_required_scalar(&values[column.index], "cross_section"))
        .collect::<Result<Vec<_>>>()?;
    Ok(BufferedRow::new(entity, sequence, event_time, values))
}

fn parse_snapshot_metadata(
    snapshot: &crate::OperatorStateSnapshot,
) -> Result<CrossSectionSnapshotMetadata> {
    serde_json::from_value::<CrossSectionSnapshotMetadata>(Value::Object(
        snapshot.inline_metadata.clone().into_iter().collect(),
    ))
    .map_err(|error| format_error(&error))
}

fn validate_snapshot_metadata(
    metadata: &CrossSectionSnapshotMetadata,
    compiled: &CompiledCrossSectionSpec,
    snapshot: &crate::OperatorStateSnapshot,
) -> Result<StateInventory> {
    if metadata.state_layout_version != CROSS_SECTION_STATE_LAYOUT_VERSION {
        return Err(checkpoint_mismatch(format!(
            "cross-section state layout version {} does not match expected {}",
            metadata.state_layout_version, CROSS_SECTION_STATE_LAYOUT_VERSION
        )));
    }
    if metadata.configuration_hash != compiled.configuration_hash {
        return Err(checkpoint_mismatch(
            "cross-section operator configuration hash does not match the compiled operator",
        ));
    }
    if metadata.state_schema_fingerprint != compiled.state_schema_fingerprint {
        return Err(checkpoint_mismatch(
            "cross-section state schema fingerprint does not match the compiled operator",
        ));
    }
    super::checkpoint::validate_inventory(
        &super::checkpoint::SnapshotContract {
            name: "cross-section",
            state_layout_version: metadata.state_layout_version,
            schema_fingerprint: &metadata.state_schema_fingerprint,
            epoch: metadata.epoch,
            pipeline_fingerprint: metadata.pipeline_fingerprint.as_deref(),
            operator_id: metadata.operator_id.as_deref(),
            segment_inventory: metadata.segment_inventory.clone(),
        },
        snapshot,
    )
}

fn snapshot_segments(
    snapshot: &crate::OperatorStateSnapshot,
    inventory: &[SegmentDescriptor],
) -> Result<Vec<Arc<Vec<u8>>>> {
    inventory
        .iter()
        .map(|descriptor| {
            let segment_id = descriptor.handle.segment_id();
            let segment = snapshot.segments.get(segment_id).ok_or_else(|| {
                checkpoint_mismatch(format!(
                    "cross-section snapshot is missing segment {segment_id:?}"
                ))
            })?;
            // A fresh session revalidates every referenced segment byte
            // against the manifest handle before any state is installed.
            let bytes = segment.bytes();
            if u64::try_from(bytes.len()).ok() != Some(descriptor.handle.byte_len()) {
                return Err(checkpoint_mismatch(
                    "cross-section snapshot segment byte length does not match its handle",
                ));
            }
            if hex::encode(Sha256::digest(bytes)) != descriptor.handle.sha256() {
                return Err(checkpoint_mismatch(
                    "cross-section snapshot segment checksum does not match its handle",
                ));
            }
            Ok(segment.bytes_arc())
        })
        .collect()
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

/// Splits one cross-section output record into edge-budget-sized messages
/// via the shared operator chunker.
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
        super::output_chunk::OutputChunkErrors::CROSS_SECTION,
    )
}

/// Reads every input row with its canonical identity; null event-time or
/// sequence values are malformed runtime data (SCE-00 D4/D12).
fn read_rows(
    table: &TableBatch,
    compiled: &CompiledCrossSectionSpec,
    node_id: &str,
) -> Result<Vec<BufferedRow>> {
    let mut rows = Vec::with_capacity(table.batches().iter().map(RecordBatch::num_rows).sum());
    for record in table.batches() {
        for row_index in 0..record.num_rows() {
            rows.push(read_row(record, row_index, compiled, node_id)?);
        }
    }
    Ok(rows)
}

fn read_row(
    record: &RecordBatch,
    row_index: usize,
    compiled: &CompiledCrossSectionSpec,
    node_id: &str,
) -> Result<BufferedRow> {
    let mut values = Vec::with_capacity(record.num_columns());
    for column in record.columns() {
        values.push(
            ScalarValue::try_from_array(column, row_index).map_err(|error| {
                operator_error(
                    node_id,
                    &format!("cross-section input row could not be read: {error}"),
                )
            })?,
        );
    }
    let event_time = match &values[compiled.event_time_index] {
        ScalarValue::TimestampMicrosecond(Some(value), _) => *value,
        _ => {
            return Err(operator_error(
                node_id,
                "cross-section event-time value is null or not a microsecond timestamp",
            ));
        }
    };
    let entity = compiled
        .entity_columns
        .iter()
        .map(|column| KeyValue::from_nullable_scalar(&values[column.index], node_id))
        .collect::<Result<Vec<_>>>()?;
    let sequence = compiled
        .sequence_columns
        .iter()
        .map(|column| KeyValue::from_required_scalar(&values[column.index], node_id))
        .collect::<Result<Vec<_>>>()?;
    Ok(BufferedRow::new(entity, sequence, event_time, values))
}

/// Builds one output record over every group in canonical order: group order
/// by finality coordinate then group key, rows within one group by
/// `(event_time, entity..., sequence...)` (SCE-00 D4/D6).
// Record building keeps input-column reconstruction and derived-column
// alignment in one ordered pass.
// #lizard forgives
fn build_grouped_record(
    groups: &Groups,
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
    node_id: &str,
) -> Result<RecordBatch> {
    let input_width = compiled.input_width;
    let mut columns: Vec<Vec<ScalarValue>> = vec![Vec::new(); input_width];
    let mut derived: Vec<Vec<ScalarValue>> = vec![Vec::new(); compiled.outputs.len()];
    for rows in groups.values() {
        let group_outputs = compute_group(rows, compiled);
        for row in rows.values() {
            for (index, column) in columns.iter_mut().enumerate() {
                column.push(row.values[index].clone());
            }
        }
        for (ordinal, values) in group_outputs.into_iter().enumerate() {
            derived[ordinal].extend(values);
        }
    }
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(input_width + derived.len());
    for (index, column) in columns.into_iter().enumerate() {
        if column.is_empty() {
            arrays.push(new_null_array(output_schema.field(index).data_type(), 0));
        } else {
            arrays.push(ScalarValue::iter_to_array(column).map_err(|error| {
                operator_error(
                    node_id,
                    &format!("cross-section output row encoding failed: {error}"),
                )
            })?);
        }
    }
    for (ordinal, column) in derived.into_iter().enumerate() {
        if column.is_empty() {
            arrays.push(new_null_array(
                output_schema.field(input_width + ordinal).data_type(),
                0,
            ));
        } else {
            arrays.push(ScalarValue::iter_to_array(column).map_err(|error| {
                operator_error(
                    node_id,
                    &format!("cross-section derived column encoding failed: {error}"),
                )
            })?);
        }
    }
    RecordBatch::try_new(Arc::clone(output_schema), arrays).map_err(|error| {
        operator_error(
            node_id,
            &format!("cross-section output record is invalid: {error}"),
        )
    })
}

#[derive(Clone)]
struct CompiledCrossSectionSpec {
    input_width: usize,
    event_time_index: usize,
    entity_columns: Vec<CompiledKeyColumn>,
    partition_columns: Vec<CompiledKeyColumn>,
    sequence_columns: Vec<CompiledKeyColumn>,
    grouping: CrossSectionGroupingSpec,
    allowed_lateness_micros: u64,
    outputs: Vec<CompiledCrossSectionOutput>,
    preparation: BTreeMap<usize, Preparation>,
    configuration_hash: String,
    state_schema_fingerprint: String,
}

#[derive(Clone, Copy)]
struct CompiledKeyColumn {
    index: usize,
}

#[derive(Clone)]
struct CompiledCrossSectionOutput {
    input_index: usize,
    independent_index: Option<usize>,
    name: String,
    data_type: DataType,
    evaluation: CompiledEvaluation,
}

#[derive(Clone)]
enum CompiledEvaluation {
    Rank {
        direction: SortDirection,
        tie_method: RankTieMethod,
        null_placement: NullPlacement,
        min_samples: u64,
    },
    Percentile {
        direction: SortDirection,
        tie_method: RankTieMethod,
        null_placement: NullPlacement,
        min_samples: u64,
    },
    Moment {
        min_samples: u64,
        ddof: u8,
    },
    Mean {
        min_samples: u64,
    },
    Residual {
        min_samples: u64,
    },
    ZScore {
        min_samples: u64,
        ddof: u8,
    },
    Winsorize {
        min_samples: u64,
        lower: f64,
        upper: f64,
    },
    TopSelection {
        count: u64,
        include_ties: bool,
        min_samples: u64,
    },
    BottomSelection {
        count: u64,
        include_ties: bool,
        min_samples: u64,
    },
    FractionSelection {
        fraction: f64,
        top: bool,
        min_samples: u64,
    },
    MeanFill {
        min_samples: u64,
    },
}

impl CompiledEvaluation {
    fn requires_order(&self) -> bool {
        matches!(
            self,
            Self::Rank { .. }
                | Self::Percentile { .. }
                | Self::Winsorize { .. }
                | Self::TopSelection { .. }
                | Self::BottomSelection { .. }
                | Self::FractionSelection { .. }
        )
    }
}

impl CompiledCrossSectionSpec {
    /// Computes the group membership key of one row: the exact event time or
    /// the containing bucket start plus the partition key (SCE-00 D6).
    fn group_key(&self, row: &BufferedRow, node_id: &str) -> Result<GroupKey> {
        let base = self.group_base(row.identity.event_time, node_id)?;
        let partition = self
            .partition_columns
            .iter()
            .map(|column| KeyValue::from_nullable_scalar(&row.values[column.index], node_id))
            .collect::<Result<Vec<_>>>()?;
        Ok(GroupKey { base, partition })
    }

    /// [`Self::group_key`] with a cache over consecutive rows: rows landing in
    /// the previous row's bucket skip the division entirely.
    fn group_key_cached(
        &self,
        row: &BufferedRow,
        bucket_cache: &mut Option<(i64, i64)>,
        node_id: &str,
    ) -> Result<GroupKey> {
        let base = self.group_base_cached(row.identity.event_time, bucket_cache, node_id)?;
        let partition = self
            .partition_columns
            .iter()
            .map(|column| KeyValue::from_nullable_scalar(&row.values[column.index], node_id))
            .collect::<Result<Vec<_>>>()?;
        Ok(GroupKey { base, partition })
    }

    fn group_base(&self, event_time: i64, node_id: &str) -> Result<i64> {
        let base = match self.grouping {
            CrossSectionGroupingSpec::ExactTime => event_time,
            CrossSectionGroupingSpec::FixedBucket { width_micros } => {
                let width = bucket_width(width_micros, node_id)?;
                event_time
                    .div_euclid(width)
                    .checked_mul(width)
                    .ok_or_else(|| {
                        operator_error(node_id, "bucket start overflowed the event-time range")
                    })?
            }
        };
        Ok(base)
    }

    /// [`Self::group_base`] reusing the cached bucket interval
    /// `[base, base + width)` while consecutive rows land inside it.
    fn group_base_cached(
        &self,
        event_time: i64,
        cache: &mut Option<(i64, i64)>,
        node_id: &str,
    ) -> Result<i64> {
        if let Some((base, next)) = cache
            && event_time >= *base
            && event_time < *next
        {
            return Ok(*base);
        }
        let base = self.group_base(event_time, node_id)?;
        if let CrossSectionGroupingSpec::FixedBucket { width_micros } = self.grouping {
            let width = bucket_width(width_micros, node_id)?;
            if let Some(next) = base.checked_add(width) {
                *cache = Some((base, next));
            }
        }
        Ok(base)
    }

    /// Finality coordinate of one group: `t + L` for exact groups and
    /// `bucket_end + L` for bucketed groups; equality closes (SCE-00 D7).
    fn group_closing(&self, group: &GroupKey, node_id: &str) -> Result<i64> {
        #[cfg(test)]
        GROUP_FINALITY_PROBES.set(GROUP_FINALITY_PROBES.get() + 1);

        let end = match self.grouping {
            CrossSectionGroupingSpec::ExactTime => group.base,
            CrossSectionGroupingSpec::FixedBucket { width_micros } => group
                .base
                .checked_add(bucket_width(width_micros, node_id)?)
                .ok_or_else(|| {
                    operator_error(node_id, "bucket end overflowed the event-time range")
                })?,
        };
        let lateness = i64::try_from(self.allowed_lateness_micros).map_err(|_| {
            operator_error(
                node_id,
                "allowed lateness exceeds the representable event-time range",
            )
        })?;
        end.checked_add(lateness).ok_or_else(|| {
            operator_error(
                node_id,
                "finality coordinate overflowed the event-time range",
            )
        })
    }
}

fn bucket_width(width_micros: u64, node_id: &str) -> Result<i64> {
    let width = i64::try_from(width_micros).map_err(|_| {
        operator_error(
            node_id,
            "bucket width exceeds the representable event-time range",
        )
    })?;
    if width <= 0 {
        return Err(operator_error(
            node_id,
            "bucket width must be a positive number of microseconds",
        ));
    }
    Ok(width)
}

/// One entity, partition, or sequence key component in the Arrow total
/// order (null before non-null); floats compare with the IEEE total order
/// (SCE-00 D4).
#[derive(Clone, Debug)]
enum KeyValue {
    Boolean(bool),
    Signed(i64),
    Unsigned(u64),
    Float32(f32),
    Float64(f64),
    String(String),
    Date32(i32),
    Date64(i64),
    Timestamp(i64),
}

impl KeyValue {
    fn from_nullable_scalar(scalar: &ScalarValue, node_id: &str) -> Result<Option<Self>> {
        if scalar.is_null() {
            return Ok(None);
        }
        Self::from_required_scalar(scalar, node_id).map(Some)
    }

    fn from_required_scalar(scalar: &ScalarValue, node_id: &str) -> Result<Self> {
        let value = match scalar {
            ScalarValue::Boolean(value) => value.map(Self::Boolean),
            ScalarValue::Int8(value) => value.map(|value| Self::Signed(i64::from(value))),
            ScalarValue::Int16(value) => value.map(|value| Self::Signed(i64::from(value))),
            ScalarValue::Int32(value) => value.map(|value| Self::Signed(i64::from(value))),
            ScalarValue::Int64(value) => value.map(Self::Signed),
            ScalarValue::UInt8(value) => value.map(|value| Self::Unsigned(u64::from(value))),
            ScalarValue::UInt16(value) => value.map(|value| Self::Unsigned(u64::from(value))),
            ScalarValue::UInt32(value) => value.map(|value| Self::Unsigned(u64::from(value))),
            ScalarValue::UInt64(value) => value.map(Self::Unsigned),
            ScalarValue::Float32(value) => value.map(Self::Float32),
            ScalarValue::Float64(value) => value.map(Self::Float64),
            ScalarValue::Utf8(value) | ScalarValue::LargeUtf8(value) => {
                value.clone().map(Self::String)
            }
            ScalarValue::Date32(value) => value.map(Self::Date32),
            ScalarValue::Date64(value) => value.map(Self::Date64),
            ScalarValue::TimestampMicrosecond(value, _) => value.map(Self::Timestamp),
            other => {
                return Err(operator_error(
                    node_id,
                    &format!(
                        "cross-section key column has unsupported value type {}",
                        other.data_type()
                    ),
                ));
            }
        };
        value.ok_or_else(|| operator_error(node_id, "cross-section sequence key value is null"))
    }
}

impl PartialEq for KeyValue {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for KeyValue {}

impl PartialOrd for KeyValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for KeyValue {
    fn cmp(&self, other: &Self) -> Ordering {
        fn rank(value: &KeyValue) -> u8 {
            match value {
                KeyValue::Boolean(_) => 0,
                KeyValue::Signed(_) => 1,
                KeyValue::Unsigned(_) => 2,
                KeyValue::Float32(_) => 3,
                KeyValue::Float64(_) => 4,
                KeyValue::String(_) => 5,
                KeyValue::Date32(_) => 6,
                KeyValue::Date64(_) => 7,
                KeyValue::Timestamp(_) => 8,
            }
        }
        match (self, other) {
            (Self::Boolean(left), Self::Boolean(right)) => left.cmp(right),
            (Self::Unsigned(left), Self::Unsigned(right)) => left.cmp(right),
            (Self::Float32(left), Self::Float32(right)) => left.total_cmp(right),
            (Self::Float64(left), Self::Float64(right)) => left.total_cmp(right),
            (Self::String(left), Self::String(right)) => left.cmp(right),
            (Self::Date32(left), Self::Date32(right)) => i64::from(*left).cmp(&i64::from(*right)),
            (Self::Signed(left), Self::Signed(right))
            | (Self::Date64(left), Self::Date64(right))
            | (Self::Timestamp(left), Self::Timestamp(right)) => left.cmp(right),
            _ => rank(self).cmp(&rank(other)),
        }
    }
}

/// Canonical row identity `(event_time, entity_key..., sequence_key...)`
/// (SCE-00 D4).
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct RowIdentity {
    event_time: i64,
    entity: Vec<Option<KeyValue>>,
    sequence: Vec<KeyValue>,
}

/// One accepted input row retained for final-order emission.
#[derive(Clone, Debug)]
struct BufferedRow {
    identity: RowIdentity,
    values: Vec<ScalarValue>,
}

impl BufferedRow {
    fn new(
        entity: Vec<Option<KeyValue>>,
        sequence: Vec<KeyValue>,
        event_time: i64,
        values: Vec<ScalarValue>,
    ) -> Self {
        Self {
            identity: RowIdentity {
                event_time,
                entity,
                sequence,
            },
            values,
        }
    }
}

/// One measured value's classification for the transform kernels (SCE-00 D3,
/// contract section 5.2; D6): null and NaN are excluded from samples but
/// stay observable at their own rows.
#[derive(Clone, Copy, Debug)]
enum Sample {
    Valid(f64),
    Null,
    Nan(f64),
}

#[allow(
    clippy::cast_precision_loss,
    reason = "the frozen cross-section sample type is float64"
)]
fn classify_sample(value: &ScalarValue) -> Sample {
    if value.is_null() {
        return Sample::Null;
    }
    let sample = match value {
        ScalarValue::Float32(Some(sample)) => f64::from(*sample),
        ScalarValue::Float64(Some(sample)) => *sample,
        ScalarValue::Int8(Some(sample)) => f64::from(*sample),
        ScalarValue::Int16(Some(sample)) => f64::from(*sample),
        ScalarValue::Int32(Some(sample)) => f64::from(*sample),
        ScalarValue::Int64(Some(sample)) => *sample as f64,
        ScalarValue::UInt8(Some(sample)) => f64::from(*sample),
        ScalarValue::UInt16(Some(sample)) => f64::from(*sample),
        ScalarValue::UInt32(Some(sample)) => f64::from(*sample),
        ScalarValue::UInt64(Some(sample)) => *sample as f64,
        _ => return Sample::Null,
    };
    if sample.is_nan() {
        Sample::Nan(sample)
    } else {
        Sample::Valid(sample)
    }
}

#[derive(Clone, Copy, Default)]
struct Preparation {
    order: bool,
    statistics: bool,
}

enum GroupColumn {
    Float(Vec<Option<f64>>),
    Boolean(Vec<Option<bool>>),
    Mean(Option<f64>, usize),
}

impl GroupColumn {
    fn into_scalars(
        self,
        output: &CompiledCrossSectionOutput,
        rows: &BTreeMap<RowIdentity, BufferedRow>,
    ) -> Vec<ScalarValue> {
        match self {
            Self::Mean(value, len) => vec![ScalarValue::Float64(value); len],
            Self::Boolean(values) => values.into_iter().map(ScalarValue::Boolean).collect(),
            Self::Float(values) if output.data_type == DataType::Float32 => {
                values
                    .into_iter()
                    .zip(rows.values())
                    .map(|(value, row)| {
                        let original = &row.values[output.input_index];
                        // Preserve Float32 NaN payloads through fill and winsorization.
                        if matches!(original, ScalarValue::Float32(Some(v)) if v.is_nan()) {
                            original.clone()
                        } else {
                            float_scalar_like(original, value)
                        }
                    })
                    .collect()
            }
            Self::Float(values) => values.into_iter().map(ScalarValue::Float64).collect(),
        }
    }
}

/// Computes every declared output for one complete group and returns one
/// aligned column per output in declaration order (SCE-00 D6). Rows arrive
/// and return in the group's canonical order; the measured-value sort never
/// reorders output rows. Compatible outputs over one input column reuse the
/// same classified sample and ascending sort pass.
fn compute_group(
    rows: &BTreeMap<RowIdentity, BufferedRow>,
    compiled: &CompiledCrossSectionSpec,
) -> Vec<Vec<ScalarValue>> {
    compute_group_outputs(
        compiled,
        |index, ordered| {
            let values = rows
                .values()
                .map(|row| &row.values[index])
                .collect::<Vec<_>>();
            PreparedCrossSectionColumn::from_values(&values, ordered)
        },
        |dependent, independent, min_samples| {
            let pairs = rows
                .values()
                .map(|row| {
                    match (
                        classify_sample(&row.values[independent]),
                        classify_sample(&row.values[dependent]),
                    ) {
                        (Sample::Valid(x), Sample::Valid(y)) => Some((x, y)),
                        _ => None,
                    }
                })
                .collect();
            regression_residual_pairs(pairs, min_samples)
        },
    )
    .into_iter()
    .zip(&compiled.outputs)
    .map(|(column, output)| column.into_scalars(output, rows))
    .collect()
}

fn compute_group_outputs(
    compiled: &CompiledCrossSectionSpec,
    prepare: impl Fn(usize, Preparation) -> PreparedCrossSectionColumn,
    residual: impl Fn(usize, usize, u64) -> Vec<Option<f64>>,
) -> Vec<GroupColumn> {
    let mut columns = Vec::with_capacity(compiled.outputs.len());
    let mut prepared = BTreeMap::new();
    for output in &compiled.outputs {
        if let CompiledEvaluation::Residual { min_samples } = output.evaluation {
            let independent_index = output
                .independent_index
                .expect("compiled regression has an independent column");
            columns.push(GroupColumn::Float(residual(
                output.input_index,
                independent_index,
                min_samples,
            )));
            continue;
        }
        let prepared = prepared.entry(output.input_index).or_insert_with(|| {
            prepare(
                output.input_index,
                compiled.preparation[&output.input_index],
            )
        });
        columns.push(prepared.evaluate(&output.evaluation));
    }
    columns
}

impl PreparedCrossSectionColumn {
    fn evaluate(&self, evaluation: &CompiledEvaluation) -> GroupColumn {
        match evaluation {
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
                let percentile = matches!(evaluation, CompiledEvaluation::Percentile { .. });
                GroupColumn::Float(self.order.ranks(
                    &self.samples,
                    *direction,
                    *tie_method,
                    *null_placement,
                    *min_samples,
                    percentile,
                ))
            }
            CompiledEvaluation::Moment { min_samples, ddof }
            | CompiledEvaluation::ZScore { min_samples, ddof } => {
                let zscore = matches!(evaluation, CompiledEvaluation::ZScore { .. });
                GroupColumn::Float(statistic_column_with_accumulator(
                    &self.samples,
                    self.accumulator,
                    *min_samples,
                    *ddof,
                    zscore,
                ))
            }
            CompiledEvaluation::Mean { min_samples } => {
                let mean = (self.accumulator.count >= *min_samples)
                    .then(|| self.accumulator.classified_mean());
                GroupColumn::Mean(mean, self.samples.len())
            }
            CompiledEvaluation::Winsorize {
                min_samples,
                lower,
                upper,
            } => GroupColumn::Float(winsorize_column(self, *min_samples, *lower, *upper)),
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
                let top = matches!(evaluation, CompiledEvaluation::TopSelection { .. });
                GroupColumn::Boolean(self.order.selection(
                    self.samples.len(),
                    *count,
                    *include_ties,
                    *min_samples,
                    top,
                ))
            }
            CompiledEvaluation::MeanFill { min_samples } => {
                GroupColumn::Float(mean_fill_column(self, *min_samples))
            }
            CompiledEvaluation::FractionSelection {
                fraction,
                top,
                min_samples,
            } => GroupColumn::Boolean(self.order.fraction(
                self.samples.len(),
                *fraction,
                *min_samples,
                *top,
            )),
            CompiledEvaluation::Residual { .. } => {
                unreachable!("handled before sample preparation")
            }
        }
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "regression means and residuals use the declared Float64 domain"
)]
fn regression_residual_pairs(pairs: Vec<Option<(f64, f64)>>, min_samples: u64) -> Vec<Option<f64>> {
    let (mean_x, mean_y, count) =
        pairs
            .iter()
            .flatten()
            .fold((0.0, 0.0, 0_u64), |(mean_x, mean_y, count), &(x, y)| {
                let next_count = count + 1;
                (
                    regression_running_mean(mean_x, x, next_count),
                    regression_running_mean(mean_y, y, next_count),
                    next_count,
                )
            });
    if count < min_samples {
        return vec![None; pairs.len()];
    }
    let (squared_deviation, cross_deviation, x_spread, y_spread) = pairs.iter().flatten().fold(
        (0.0, 0.0, 0.0_f64, 0.0_f64),
        |(squared, cross, x_spread, y_spread), &(x, y)| {
            let centered_x = x - mean_x;
            let centered_y = y - mean_y;
            (
                squared + centered_x * centered_x,
                cross + centered_x * centered_y,
                x_spread.max(centered_x.abs()),
                y_spread.max(centered_y.abs()),
            )
        },
    );
    let cross_scale = x_spread * y_spread;
    if squared_deviation < f64::MIN_POSITIVE
        || !squared_deviation.is_finite()
        || !cross_deviation.is_finite()
        || (x_spread > 0.0 && y_spread > 0.0 && cross_scale < f64::MIN_POSITIVE)
    {
        return scaled_regression_residual_column(&pairs);
    }
    let slope = cross_deviation / squared_deviation;
    if !slope.is_finite() {
        return scaled_regression_residual_column(&pairs);
    }
    pairs
        .into_iter()
        .map(|pair| pair.map(|(x, y)| y - mean_y - slope * (x - mean_x)))
        .collect()
}

#[allow(
    clippy::cast_precision_loss,
    reason = "regression means use the declared Float64 domain"
)]
fn regression_running_mean(mean: f64, value: f64, count: u64) -> f64 {
    if count == 1 {
        return value;
    }
    let difference = value - mean;
    if difference.is_finite() {
        mean + difference / count as f64
    } else {
        let weight = 1.0 / count as f64;
        weighted_average(mean, value, weight)
    }
}

// Opposite finite extremes can have an unrepresentable difference.
fn weighted_average(left: f64, right: f64, weight: f64) -> f64 {
    left * (1.0 - weight) + right * weight
}

#[allow(
    clippy::cast_precision_loss,
    reason = "normalized regression values use the declared Float64 domain"
)]
fn scaled_regression_residual_column(pairs: &[Option<(f64, f64)>]) -> Vec<Option<f64>> {
    let x_scale = pairs
        .iter()
        .flatten()
        .map(|(x, _)| x.abs())
        .fold(0.0_f64, f64::max);
    if x_scale == 0.0 {
        return vec![None; pairs.len()];
    }
    let y_scale = pairs
        .iter()
        .flatten()
        .map(|(_, y)| y.abs())
        .fold(0.0_f64, f64::max);
    let y_scale = if y_scale == 0.0 { 1.0 } else { y_scale };
    let normalized = pairs
        .iter()
        .map(|pair| pair.map(|(x, y)| (x / x_scale, y / y_scale)))
        .collect::<Vec<_>>();
    let (mean_x, mean_y, _) = normalized.iter().flatten().fold(
        (0.0, 0.0, 0_usize),
        |(mean_x, mean_y, count), &(x, y)| {
            let next_count = count + 1;
            (
                mean_x + (x - mean_x) / next_count as f64,
                mean_y + (y - mean_y) / next_count as f64,
                next_count,
            )
        },
    );
    let (squared, cross) =
        normalized
            .iter()
            .flatten()
            .fold((0.0, 0.0), |(squared, cross), &(x, y)| {
                let centered_x = x - mean_x;
                (
                    squared + centered_x * centered_x,
                    cross + centered_x * (y - mean_y),
                )
            });
    if squared == 0.0 {
        return vec![None; pairs.len()];
    }
    let slope = cross / squared;
    normalized
        .into_iter()
        .map(|pair| pair.map(|(x, y)| ((y - mean_y) - slope * (x - mean_x)) * y_scale))
        .collect()
}

struct PreparedCrossSectionColumn {
    samples: Vec<Sample>,
    order: ValueOrder,
    accumulator: StatisticAccumulator,
}

impl PreparedCrossSectionColumn {
    fn from_values(values: &[&ScalarValue], needs: Preparation) -> Self {
        #[cfg(test)]
        SCALAR_PREPARATIONS.set(SCALAR_PREPARATIONS.get() + 1);
        let samples = values
            .iter()
            .map(|v| classify_sample(v))
            .collect::<Vec<_>>();
        let order = if needs.order {
            // Ranking must compare integer keys without a lossy Float64 conversion.
            let keys = values
                .iter()
                .zip(&samples)
                .map(|(value, sample)| {
                    matches!(sample, Sample::Valid(_)).then(|| {
                        KeyValue::from_required_scalar(value, "cross_section order statistic")
                            .expect("validated numeric order key")
                    })
                })
                .collect::<Vec<_>>();
            ValueOrder::new(&samples, |a, b| keys[a].cmp(&keys[b]))
        } else {
            ValueOrder::default()
        };
        Self::new(samples, order, needs)
    }

    fn new(samples: Vec<Sample>, order: ValueOrder, needs: Preparation) -> Self {
        let accumulator = if needs.statistics {
            accumulate_statistics(&samples)
        } else {
            StatisticAccumulator::default()
        };
        Self {
            samples,
            order,
            accumulator,
        }
    }
}

#[cfg(test)]
fn order_statistic_column(
    values: &[ScalarValue],
    direction: SortDirection,
    tie_method: RankTieMethod,
    null_placement: NullPlacement,
    min_samples: u64,
    percentile: bool,
) -> Vec<Option<f64>> {
    let prepared = PreparedCrossSectionColumn::from_values(
        &values.iter().collect::<Vec<_>>(),
        Preparation {
            order: true,
            statistics: false,
        },
    );
    prepared.order.ranks(
        &prepared.samples,
        direction,
        tie_method,
        null_placement,
        min_samples,
        percentile,
    )
}

#[cfg(test)]
fn type_seven_quantile(sorted: &[f64], probability: f64) -> f64 {
    indexed_quantile(sorted.len(), |index| sorted[index], probability)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "the validated probability bounds the integral quantile indices to this slice"
)]
fn indexed_quantile(len: usize, value: impl Fn(usize) -> f64, probability: f64) -> f64 {
    let scaled = probability * (len - 1) as f64;
    let lower_index = scaled.floor() as usize;
    let upper_index = scaled.ceil() as usize;
    interpolate_quantile(
        value(lower_index),
        value(upper_index),
        scaled,
        lower_index,
        upper_index,
    )
}

#[allow(
    clippy::cast_precision_loss,
    reason = "the position is already in the Float64 quantile domain"
)]
fn interpolate_quantile(
    lower: f64,
    upper: f64,
    scaled: f64,
    lower_index: usize,
    upper_index: usize,
) -> f64 {
    if lower_index == upper_index || lower.to_bits() == upper.to_bits() {
        return lower;
    }
    let fraction = scaled - lower_index as f64;
    match (lower, upper) {
        (value, _) if value == f64::NEG_INFINITY && upper == f64::INFINITY => f64::NAN,
        (value, _) if value == f64::NEG_INFINITY => f64::NEG_INFINITY,
        (_, value) if value == f64::INFINITY => f64::INFINITY,
        _ => {
            let delta = upper - lower;
            if delta.is_finite() {
                lower + fraction * delta
            } else {
                weighted_average(lower, upper, fraction)
            }
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "float32 cross-section inputs intentionally preserve their physical type"
)]
fn float_scalar_like(value: &ScalarValue, replacement: Option<f64>) -> ScalarValue {
    match value {
        ScalarValue::Float32(_) => ScalarValue::Float32(replacement.map(|value| value as f32)),
        ScalarValue::Float64(_) => ScalarValue::Float64(replacement),
        _ => unreachable!("compiled winsorize inputs are floating"),
    }
}

fn winsorize_column(
    prepared: &PreparedCrossSectionColumn,
    min_samples: u64,
    lower_probability: f64,
    upper_probability: f64,
) -> Vec<Option<f64>> {
    let indices = &prepared.order;
    let value = |i: usize| match prepared.samples[indices.row(i)] {
        Sample::Valid(v) => v,
        _ => unreachable!("only valid samples are sorted"),
    };
    let bounds = (indices.len() as u64 >= min_samples).then(|| {
        (
            indexed_quantile(indices.len(), value, lower_probability),
            indexed_quantile(indices.len(), value, upper_probability),
        )
    });
    prepared
        .samples
        .iter()
        .map(|sample| match *sample {
            Sample::Null => None,
            Sample::Nan(v) => Some(v),
            Sample::Valid(v) => bounds.map(|(lower, upper)| winsorized_value(v, lower, upper)),
        })
        .collect()
}

fn winsorized_value(value: f64, lower: f64, upper: f64) -> f64 {
    if lower.is_nan() || upper.is_nan() {
        f64::NAN
    } else if value < lower {
        lower
    } else if value > upper {
        upper
    } else {
        value
    }
}

fn mean_fill_column(prepared: &PreparedCrossSectionColumn, min_samples: u64) -> Vec<Option<f64>> {
    let fill =
        (prepared.accumulator.count >= min_samples).then(|| prepared.accumulator.classified_mean());
    prepared
        .samples
        .iter()
        .map(|sample| match *sample {
            Sample::Null => fill,
            Sample::Nan(v) | Sample::Valid(v) => Some(v),
        })
        .collect()
}

/// Applies the min-samples gate and the percentile transform to one rank
/// (SCE-00 D3, contract section 5.2; D6): an unmet sample count nulls the
/// whole statistic, and a single ordered value is exactly one half.
#[allow(clippy::cast_precision_loss, reason = "percentiles are float64")]
fn apply_statistic(
    rank: f64,
    valid_count: usize,
    min_samples: u64,
    ordered_count: usize,
    percentile: bool,
) -> Option<f64> {
    if (valid_count as u64) < min_samples {
        return None;
    }
    if !percentile {
        return Some(rank);
    }
    if ordered_count == 1 {
        return Some(0.5);
    }
    Some((rank - 1.0) / (ordered_count as f64 - 1.0))
}

/// One pass of West-style mean/M2 accumulation over the valid sample in
/// canonical row order; this is the deterministic shared algorithm of the
/// batch and stream lifecycles.
#[derive(Clone, Copy, Debug, Default)]
struct StatisticAccumulator {
    count: u64,
    mean: f64,
    m2: f64,
    pos_inf: u64,
    neg_inf: u64,
}

impl StatisticAccumulator {
    #[allow(
        clippy::cast_precision_loss,
        reason = "the frozen statistic output type is float64"
    )]
    fn add<const VARIANCE: bool>(&mut self, value: f64) {
        self.count += 1;
        if value.is_infinite() {
            if value > 0.0 {
                self.pos_inf += 1;
            } else {
                self.neg_inf += 1;
            }
        }
        let count = self.count as f64;
        let delta = value - self.mean;
        if delta.is_finite() {
            self.mean += delta / count;
        } else {
            let weight = 1.0 / count;
            self.mean = weighted_average(self.mean, value, weight);
        }
        if VARIANCE {
            self.m2 += delta * (value - self.mean);
        }
    }

    /// Classifies the sample mean from the infinity counts: both signs is
    /// the undefined `inf - inf` (NaN), one sign is that infinity, and no
    /// infinity keeps the West readout (SCE-00 D3, contract section 5.2).
    fn classified_mean(&self) -> f64 {
        match (self.pos_inf > 0, self.neg_inf > 0) {
            (true, true) => f64::NAN,
            (true, false) => f64::INFINITY,
            (false, true) => f64::NEG_INFINITY,
            (false, false) => self.mean,
        }
    }

    /// Classifies the sum of squared deviations: any infinity makes every
    /// deviation an `inf - inf` form, so the variance is NaN, never a
    /// silent zero (SCE-00 D3, contract section 5.2).
    fn classified_m2(&self) -> f64 {
        if self.pos_inf > 0 || self.neg_inf > 0 {
            f64::NAN
        } else {
            self.m2
        }
    }
}

fn accumulate_statistics(samples: &[Sample]) -> StatisticAccumulator {
    let mut accumulator = StatisticAccumulator::default();
    for sample in samples {
        if let Sample::Valid(value) = sample {
            accumulator.add::<true>(*value);
        }
    }
    accumulator
}

#[cfg(test)]
fn statistic_column(
    samples: &[Sample],
    min_samples: u64,
    ddof: u8,
    zscore: bool,
) -> Vec<Option<f64>> {
    let accumulator = accumulate_statistics(samples);
    statistic_column_with_accumulator(samples, accumulator, min_samples, ddof, zscore)
}

/// Compute the group constants once. Null and NaN rows keep their own
/// classification even when the group fails the minimum or divisor gate.
fn statistic_column_with_accumulator(
    samples: &[Sample],
    accumulator: StatisticAccumulator,
    min_samples: u64,
    ddof: u8,
    zscore: bool,
) -> Vec<Option<f64>> {
    let transform = statistic_transform(accumulator, min_samples, ddof, zscore);
    samples
        .iter()
        .map(|sample| match *sample {
            Sample::Null => None,
            Sample::Nan(_) => Some(f64::NAN),
            Sample::Valid(value) => transform(value),
        })
        .collect()
}

#[allow(
    clippy::cast_precision_loss,
    reason = "the frozen z-score output type is float64"
)]
fn statistic_transform(
    accumulator: StatisticAccumulator,
    min_samples: u64,
    ddof: u8,
    zscore: bool,
) -> impl Fn(f64) -> Option<f64> {
    let mean = accumulator.classified_mean();
    let divisor = accumulator.count.saturating_sub(u64::from(ddof));
    let stddev = if zscore && divisor > 0 {
        (accumulator.classified_m2() / divisor as f64).sqrt()
    } else {
        0.0
    };
    move |value| {
        if accumulator.count < min_samples {
            None
        } else if !zscore {
            Some(value - mean)
        } else if stddev == 0.0 {
            None
        } else if stddev.is_nan() {
            Some(f64::NAN)
        } else {
            Some((value - mean) / stddev)
        }
    }
}

fn validate_versions(spec: &CrossSectionSpec) -> Result<()> {
    if spec.configuration_version != CROSS_SECTION_CONFIGURATION_VERSION {
        return Err(invalid_argument(
            "cross_section.configuration_version",
            "unsupported cross-section configuration version",
        ));
    }
    if spec.state_layout_version != CROSS_SECTION_STATE_LAYOUT_VERSION {
        return Err(invalid_argument(
            "cross_section.state_layout_version",
            "unsupported cross-section state layout version",
        ));
    }
    Ok(())
}

fn validate_grouping(grouping: CrossSectionGroupingSpec) -> Result<()> {
    if let CrossSectionGroupingSpec::FixedBucket { width_micros } = grouping
        && width_micros == 0
    {
        return Err(invalid_argument(
            "cross_section.grouping.width_micros",
            "must be greater than zero",
        ));
    }
    Ok(())
}

fn validate_key_declarations(spec: &CrossSectionSpec) -> Result<()> {
    if spec.entity_by.is_empty() {
        return Err(invalid_argument(
            "cross_section.entity_by",
            "must not be empty",
        ));
    }
    if spec.sequence_by.is_empty() {
        return Err(invalid_argument(
            "cross_section.sequence_by",
            "must not be empty",
        ));
    }
    validate_key_names("cross_section.entity_by", &spec.entity_by)?;
    validate_key_names("cross_section.partition_by", &spec.partition_by)?;
    validate_key_names("cross_section.sequence_by", &spec.sequence_by)
}

fn validate_arguments(spec: &CrossSectionSpec) -> Result<()> {
    validate_versions(spec)?;
    validate_grouping(spec.grouping)?;
    validate_key_declarations(spec)?;
    validate_outputs(&spec.outputs)?;
    super::late_output::validate_policy(spec.late_policy, "cross_section")
}

fn validate_key_names(field: &str, columns: &[String]) -> Result<()> {
    for (index, column) in columns.iter().enumerate() {
        let indexed = format!("{field}[{index}]");
        if column.is_empty() {
            return Err(invalid_argument(&indexed, "must not be empty"));
        }
        if columns[..index].contains(column) {
            return Err(invalid_argument(
                &indexed,
                "duplicates an earlier key column",
            ));
        }
    }
    Ok(())
}

fn validate_output_version_and_counts(output: &CrossSectionOutputSpec, base: &str) -> Result<()> {
    if output.primitive_version() != 1 {
        return Err(invalid_argument(
            &format!("{base}.primitive_version"),
            "unsupported cross-section primitive version",
        ));
    }
    if output.min_samples() == 0 {
        return Err(invalid_argument(
            &format!("{base}.min_samples"),
            "must be greater than zero",
        ));
    }
    if let Some(ddof) = output.ddof()
        && ddof > 1
    {
        return Err(invalid_argument(&format!("{base}.ddof"), "must be 0 or 1"));
    }
    if output.count() == Some(0) {
        return Err(invalid_argument(
            &format!("{base}.count"),
            "must be greater than zero",
        ));
    }
    if let CrossSectionOutputSpec::Winsorize { lower, upper, .. } = output {
        if !lower.is_finite() {
            return Err(invalid_argument(&format!("{base}.lower"), "must be finite"));
        }
        if !upper.is_finite() {
            return Err(invalid_argument(&format!("{base}.upper"), "must be finite"));
        }
        if !(0.0..=1.0).contains(lower) || lower > upper {
            return Err(invalid_argument(
                &format!("{base}.lower"),
                "bounds must satisfy 0 <= lower <= upper <= 1",
            ));
        }
        if !(0.0..=1.0).contains(upper) {
            return Err(invalid_argument(
                &format!("{base}.upper"),
                "bounds must satisfy 0 <= lower <= upper <= 1",
            ));
        }
    }
    if let CrossSectionOutputSpec::TopQuantile { fraction, .. }
    | CrossSectionOutputSpec::BottomQuantile { fraction, .. } = output
        && (!fraction.is_finite() || !(0.0..=1.0).contains(fraction))
    {
        return Err(invalid_argument(
            &format!("{base}.fraction"),
            "must be finite and between 0 and 1",
        ));
    }
    Ok(())
}

fn validate_output_names(
    output: &CrossSectionOutputSpec,
    earlier: &[CrossSectionOutputSpec],
    base: &str,
) -> Result<()> {
    if output.input().is_empty() {
        return Err(invalid_argument(
            &format!("{base}.input"),
            "must not be empty",
        ));
    }
    if output.independent().is_some_and(str::is_empty) {
        return Err(invalid_argument(
            &format!("{base}.independent"),
            "must not be empty",
        ));
    }
    if output.output().is_empty() {
        return Err(invalid_argument(
            &format!("{base}.output"),
            "must not be empty",
        ));
    }
    if earlier
        .iter()
        .any(|candidate| candidate.output() == output.output())
    {
        return Err(invalid_argument(
            &format!("{base}.output"),
            "duplicates an earlier cross-section output",
        ));
    }
    Ok(())
}

fn validate_outputs(outputs: &[CrossSectionOutputSpec]) -> Result<()> {
    if outputs.is_empty() {
        return Err(invalid_argument(
            "cross_section.outputs",
            "must not be empty",
        ));
    }
    for (index, output) in outputs.iter().enumerate() {
        let base = format!("cross_section.outputs[{index}]");
        validate_output_version_and_counts(output, &base)?;
        validate_output_names(output, &outputs[..index], &base)?;
    }
    Ok(())
}

fn compile_spec(
    spec: &CrossSectionSpec,
    input_schema: &Schema,
) -> Result<CompiledCrossSectionSpec> {
    compile_spec_against_schema(spec, input_schema, String::new())
}

fn compile_spec_full(
    spec: &CrossSectionSpec,
    input_schema: &Schema,
    configuration: &JsonMap,
) -> Result<CompiledCrossSectionSpec> {
    let canonical = canonical_json(&Value::Object(configuration.clone().into_iter().collect()))?;
    let configuration_hash = hex::encode(Sha256::digest(canonical.as_bytes()));
    compile_spec_against_schema(spec, input_schema, configuration_hash)
}

fn compile_spec_against_schema(
    spec: &CrossSectionSpec,
    input_schema: &Schema,
    configuration_hash: String,
) -> Result<CompiledCrossSectionSpec> {
    super::late_output::validate_input(spec.late_policy, input_schema, "cross_section")?;
    let event_time_index = exact_field_index(input_schema, &spec.event_time)?;
    validate_event_time(input_schema, event_time_index, &spec.event_time)?;
    let entity_columns = spec
        .entity_by
        .iter()
        .map(|column| compile_key_column(input_schema, column, KeyRole::Entity))
        .collect::<Result<Vec<_>>>()?;
    let partition_columns = spec
        .partition_by
        .iter()
        .map(|column| compile_key_column(input_schema, column, KeyRole::Partition))
        .collect::<Result<Vec<_>>>()?;
    let sequence_columns = spec
        .sequence_by
        .iter()
        .map(|column| compile_key_column(input_schema, column, KeyRole::Sequence))
        .collect::<Result<Vec<_>>>()?;
    let outputs = spec
        .outputs
        .iter()
        .enumerate()
        .map(|(ordinal, output)| compile_output(input_schema, output, ordinal))
        .collect::<Result<Vec<_>>>()?;
    let mut preparation = BTreeMap::<usize, Preparation>::new();
    for output in &outputs {
        let needs = preparation.entry(output.input_index).or_default();
        needs.order |= output.evaluation.requires_order();
        needs.statistics |= matches!(
            output.evaluation,
            CompiledEvaluation::Mean { .. }
                | CompiledEvaluation::Moment { .. }
                | CompiledEvaluation::ZScore { .. }
                | CompiledEvaluation::MeanFill { .. }
        );
    }
    Ok(CompiledCrossSectionSpec {
        input_width: input_schema.fields().len(),
        event_time_index,
        entity_columns,
        partition_columns,
        sequence_columns,
        grouping: spec.grouping,
        allowed_lateness_micros: spec.allowed_lateness_micros,
        outputs,
        preparation,
        configuration_hash,
        state_schema_fingerprint: state_schema_fingerprint(input_schema),
    })
}

#[derive(Clone, Copy)]
enum KeyRole {
    Entity,
    Partition,
    Sequence,
}

fn compile_key_column(
    input_schema: &Schema,
    column: &str,
    role: KeyRole,
) -> Result<CompiledKeyColumn> {
    let index = exact_field_index(input_schema, column)?;
    let field = input_schema.field(index);
    let data_type = field.data_type().clone();
    match role {
        KeyRole::Entity | KeyRole::Partition => {
            if !supports_total_order(&data_type) {
                return Err(compile_error(format!(
                    "cross-section key column {column:?} has unsupported type {data_type}"
                )));
            }
        }
        KeyRole::Sequence => {
            if field.is_nullable() {
                return Err(compile_error(format!(
                    "cross-section sequence column {column:?} must be non-nullable"
                )));
            }
            if matches!(data_type, DataType::Float32 | DataType::Float64) {
                return Err(compile_error(format!(
                    "cross-section sequence column {column:?} must not use a floating type"
                )));
            }
            if !supports_total_order(&data_type) {
                return Err(compile_error(format!(
                    "cross-section sequence column {column:?} has unsupported type {data_type}"
                )));
            }
        }
    }
    Ok(CompiledKeyColumn { index })
}

fn compile_output(
    input_schema: &Schema,
    output: &CrossSectionOutputSpec,
    ordinal: usize,
) -> Result<CompiledCrossSectionOutput> {
    if input_schema
        .fields()
        .iter()
        .any(|field| field.name() == output.output())
    {
        return Err(invalid_argument(
            &format!("cross_section.outputs[{ordinal}].output"),
            "collides with an input field name",
        ));
    }
    let input_index = exact_field_index(input_schema, output.input())?;
    let input_type = input_schema.field(input_index).data_type().clone();
    validate_output_input_type(output, &input_type)?;
    let independent_index = output
        .independent()
        .map(|name| {
            let index = exact_field_index(input_schema, name)?;
            if !is_numeric(input_schema.field(index).data_type()) {
                return Err(compile_error(format!(
                    "cross-section residual independent column {name:?} must be numeric"
                )));
            }
            Ok(index)
        })
        .transpose()?;
    Ok(CompiledCrossSectionOutput {
        input_index,
        independent_index,
        name: output.output().to_owned(),
        data_type: output_data_type(output, input_type),
        evaluation: compile_evaluation(output),
    })
}

fn validate_output_input_type(
    output: &CrossSectionOutputSpec,
    input_type: &DataType,
) -> Result<()> {
    if matches!(
        output,
        CrossSectionOutputSpec::Winsorize { .. } | CrossSectionOutputSpec::MeanFill { .. }
    ) && !matches!(input_type, DataType::Float32 | DataType::Float64)
    {
        return Err(compile_error(format!(
            "cross-section {} does not support column {:?} with type {}; expected float32 or float64",
            output_kind(output),
            output.input(),
            input_type
        )));
    }
    if !is_numeric(input_type) {
        return Err(compile_error(format!(
            "cross-section {} does not support column {:?} with type {}",
            output_kind(output),
            output.input(),
            input_type
        )));
    }
    Ok(())
}

fn compile_evaluation(output: &CrossSectionOutputSpec) -> CompiledEvaluation {
    match output {
        CrossSectionOutputSpec::Rank {
            direction,
            tie_method,
            null_placement,
            min_samples,
            ..
        } => CompiledEvaluation::Rank {
            direction: *direction,
            tie_method: *tie_method,
            null_placement: *null_placement,
            min_samples: *min_samples,
        },
        CrossSectionOutputSpec::Percentile {
            direction,
            tie_method,
            null_placement,
            min_samples,
            ..
        } => CompiledEvaluation::Percentile {
            direction: *direction,
            tie_method: *tie_method,
            null_placement: *null_placement,
            min_samples: *min_samples,
        },
        CrossSectionOutputSpec::Demean { min_samples, .. } => CompiledEvaluation::Moment {
            min_samples: *min_samples,
            ddof: 0,
        },
        CrossSectionOutputSpec::Mean { min_samples, .. } => CompiledEvaluation::Mean {
            min_samples: *min_samples,
        },
        CrossSectionOutputSpec::Residual { min_samples, .. } => CompiledEvaluation::Residual {
            min_samples: *min_samples,
        },
        CrossSectionOutputSpec::Zscore {
            min_samples, ddof, ..
        } => CompiledEvaluation::ZScore {
            min_samples: *min_samples,
            ddof: *ddof,
        },
        CrossSectionOutputSpec::Winsorize {
            min_samples,
            lower,
            upper,
            ..
        } => CompiledEvaluation::Winsorize {
            min_samples: *min_samples,
            lower: *lower,
            upper: *upper,
        },
        CrossSectionOutputSpec::Top {
            count,
            include_ties,
            min_samples,
            ..
        } => CompiledEvaluation::TopSelection {
            count: *count,
            include_ties: *include_ties,
            min_samples: *min_samples,
        },
        CrossSectionOutputSpec::Bottom {
            count,
            include_ties,
            min_samples,
            ..
        } => CompiledEvaluation::BottomSelection {
            count: *count,
            include_ties: *include_ties,
            min_samples: *min_samples,
        },
        CrossSectionOutputSpec::TopQuantile {
            fraction,
            min_samples,
            ..
        } => CompiledEvaluation::FractionSelection {
            fraction: *fraction,
            top: true,
            min_samples: *min_samples,
        },
        CrossSectionOutputSpec::BottomQuantile {
            fraction,
            min_samples,
            ..
        } => CompiledEvaluation::FractionSelection {
            fraction: *fraction,
            top: false,
            min_samples: *min_samples,
        },
        CrossSectionOutputSpec::MeanFill { min_samples, .. } => CompiledEvaluation::MeanFill {
            min_samples: *min_samples,
        },
    }
}

fn output_data_type(output: &CrossSectionOutputSpec, input_type: DataType) -> DataType {
    match output {
        CrossSectionOutputSpec::Winsorize { .. } | CrossSectionOutputSpec::MeanFill { .. } => {
            input_type
        }
        CrossSectionOutputSpec::Top { .. }
        | CrossSectionOutputSpec::Bottom { .. }
        | CrossSectionOutputSpec::TopQuantile { .. }
        | CrossSectionOutputSpec::BottomQuantile { .. } => DataType::Boolean,
        CrossSectionOutputSpec::Rank { .. }
        | CrossSectionOutputSpec::Percentile { .. }
        | CrossSectionOutputSpec::Demean { .. }
        | CrossSectionOutputSpec::Mean { .. }
        | CrossSectionOutputSpec::Residual { .. }
        | CrossSectionOutputSpec::Zscore { .. } => DataType::Float64,
    }
}

fn output_kind(output: &CrossSectionOutputSpec) -> &'static str {
    match output {
        CrossSectionOutputSpec::Rank { .. } => "rank",
        CrossSectionOutputSpec::Percentile { .. } => "percentile",
        CrossSectionOutputSpec::Demean { .. } => "demean",
        CrossSectionOutputSpec::Mean { .. } => "mean",
        CrossSectionOutputSpec::Residual { .. } => "residual",
        CrossSectionOutputSpec::Zscore { .. } => "zscore",
        CrossSectionOutputSpec::Winsorize { .. } => "winsorize",
        CrossSectionOutputSpec::Top { .. } => "top",
        CrossSectionOutputSpec::Bottom { .. } => "bottom",
        CrossSectionOutputSpec::TopQuantile { .. } => "top_quantile",
        CrossSectionOutputSpec::BottomQuantile { .. } => "bottom_quantile",
        CrossSectionOutputSpec::MeanFill { .. } => "mean_fill",
    }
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
            "cross-section column {column:?} does not exist in the input schema"
        ))),
        _ => Err(compile_error(format!(
            "cross-section column {column:?} is ambiguous in the input schema"
        ))),
    }
}

fn validate_event_time(schema: &Schema, index: usize, column: &str) -> Result<()> {
    let field = schema.field(index);
    if field.is_nullable() {
        return Err(compile_error(format!(
            "cross-section event-time column {column:?} must be non-nullable"
        )));
    }
    if !matches!(
        field.data_type(),
        DataType::Timestamp(TimeUnit::Microsecond, Some(timezone)) if timezone.as_ref() == "UTC"
    ) {
        return Err(compile_error(format!(
            "cross-section event-time column {column:?} must be a non-null UTC timestamp[us], found {}",
            field.data_type()
        )));
    }
    Ok(())
}

fn supports_total_order(data_type: &DataType) -> bool {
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

fn is_numeric(data_type: &DataType) -> bool {
    matches!(
        data_type,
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
    )
}

fn output_schema(input_schema: &Schema, outputs: &[CompiledCrossSectionOutput]) -> Schema {
    let mut fields = input_schema.fields().to_vec();
    fields.extend(
        outputs
            .iter()
            .map(|output| Field::new(&output.name, output.data_type.clone(), true).into()),
    );
    Schema::new(fields)
}

fn configuration(spec: &CrossSectionSpec) -> Result<JsonMap> {
    let spec_json = serde_json::to_value(spec).map_err(|error| format_error(&error))?;
    Ok(JsonMap::from([
        ("kind".into(), json!("cross_section")),
        ("spec".into(), spec_json),
    ]))
}

fn invalid_argument(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}

fn operator_error(node_id: &str, message: &str) -> CalcFlowError {
    CalcFlowError::Operator {
        node_id: node_id.into(),
        message: message.into(),
    }
}

fn format_error(error: &serde_json::Error) -> CalcFlowError {
    CalcFlowError::Format {
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::{Array, Float64Array, TimestampMicrosecondArray, UInt64Array};

    mod frontier;
    mod late;
    mod optimized;

    #[test]
    fn finite_extremes_keep_means_and_type_seven_quantiles_in_range() {
        let values = [-1e308, 1e308];
        for pair in [values, [values[1], values[0]]] {
            let mut accumulator = StatisticAccumulator::default();
            for value in pair {
                accumulator.add::<true>(value);
            }
            assert_eq!(accumulator.classified_mean().to_bits(), 0.0_f64.to_bits());
            assert_eq!(
                accumulator.classified_m2().to_bits(),
                f64::INFINITY.to_bits()
            );
        }
        assert_eq!(
            type_seven_quantile(&values, 0.25).to_bits(),
            (-5e307_f64).to_bits()
        );
        assert_eq!(
            type_seven_quantile(&values, 0.75).to_bits(),
            5e307_f64.to_bits()
        );
    }

    fn mean_input_record() -> RecordBatch {
        let rows = [
            (1, "A", 1, 1.0),
            (1, "B", 2, 3.0),
            (2, "A", 3, 4.0),
            (2, "B", 4, 6.0),
        ];
        let columns = vec![
            ScalarValue::iter_to_array(rows.iter().map(|(time, ..)| {
                ScalarValue::TimestampMicrosecond(Some(*time), Some(Arc::from("UTC")))
            }))
            .unwrap(),
            ScalarValue::iter_to_array(
                rows.iter()
                    .map(|(_, symbol, ..)| ScalarValue::Utf8(Some((*symbol).into()))),
            )
            .unwrap(),
            ScalarValue::iter_to_array(rows.iter().map(|_| ScalarValue::Utf8(None))).unwrap(),
            ScalarValue::iter_to_array(
                rows.iter()
                    .map(|(_, _, sequence, _)| ScalarValue::UInt64(Some(*sequence))),
            )
            .unwrap(),
            ScalarValue::iter_to_array(
                rows.iter()
                    .map(|(_, _, _, value)| ScalarValue::Float64(Some(*value))),
            )
            .unwrap(),
        ];
        RecordBatch::try_new(Arc::new(input_schema()), columns).unwrap()
    }

    fn mean_operator() -> CrossSectionOperator {
        CrossSectionOperator::new("features", Arc::new(input_schema()), valid_mean_spec()).unwrap()
    }

    fn mean_job() -> crate::StreamJobContext {
        crate::StreamJobContext::new(
            1,
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        )
    }

    fn mean_batch(record: RecordBatch) -> Batch {
        Batch::table(vec![record], BatchMetadata::default()).unwrap()
    }

    fn assert_mean_output(output: &mut crate::EdgeCollector, expected: &[f64]) {
        let emitted = output.drain("output");
        assert_eq!(emitted.len(), 1);
        let record = &emitted[0]
            .as_data()
            .unwrap()
            .table_payload()
            .unwrap()
            .batches()[0];
        let means = record
            .column(5)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!(means.values().as_ref(), expected);
    }

    fn assert_mean_outputs(output: &mut crate::EdgeCollector, expected: &[f64]) {
        let mut actual = Vec::new();
        for msg in output.drain("output") {
            for record in msg.as_data().unwrap().table_payload().unwrap().batches() {
                let means = record
                    .column(5)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap();
                actual.extend_from_slice(means.values());
            }
        }
        assert_eq!(actual, expected);
    }

    struct RejectOutput;

    #[async_trait]
    impl StreamCollector for RejectOutput {
        async fn emit(&mut self, _port: &str, _batch: Batch) -> Result<()> {
            Err(operator_error("sink", "injected output failure"))
        }
    }

    #[tokio::test]
    async fn failed_watermark_emit_restores_budget_charge() {
        let mut operator =
            CrossSectionOperator::new("features", Arc::new(input_schema()), valid_spec()).unwrap();
        operator
            .set_state_budget(StateBudget::new(1, 1_048_576).unwrap())
            .unwrap();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let record = mean_input_record();
        operator
            .process_data(
                "input",
                mean_batch(record.slice(0, 1)),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        let error = operator
            .on_watermark(EventTime::from_micros(1), &context, &mut RejectOutput)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("injected output failure"));
        let error = operator
            .process_data(
                "input",
                mean_batch(record.slice(2, 1)),
                &context,
                &mut output,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("state budget"), "{error}");
        assert!(
            operator
                .set_state_budget(StateBudget::new(1, 128).unwrap())
                .is_err()
        );
        operator
            .on_watermark(EventTime::from_micros(1), &context, &mut output)
            .await
            .unwrap();
        operator
            .process_data(
                "input",
                mean_batch(record.slice(2, 1)),
                &context,
                &mut output,
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn closing_groups_survive_a_failed_watermark_emit() {
        let mut operator =
            CrossSectionOperator::new("features", Arc::new(input_schema()), valid_spec()).unwrap();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let record = mean_input_record();
        let unordered = Batch::table(
            vec![record.slice(2, 2), record.slice(0, 2)],
            BatchMetadata::default(),
        )
        .unwrap();
        operator
            .process_data("input", unordered, &context, &mut output)
            .await
            .unwrap();
        assert_eq!(operator.state.groups.len(), 2);

        let error = operator
            .on_watermark(EventTime::from_micros(2), &context, &mut RejectOutput)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("injected output failure"));
        assert_eq!(operator.state.groups.len(), 2);
        assert_eq!(operator.state.identity_groups.len(), 4);
        assert!(operator.state.last_input_watermark.is_none());

        operator
            .on_watermark(EventTime::from_micros(2), &context, &mut output)
            .await
            .unwrap();
        assert_eq!(output.drain("output").len(), 1);
        assert!(operator.state.groups.is_empty());
    }

    #[tokio::test]
    async fn open_groups_survive_a_failed_end_emit() {
        let mut operator =
            CrossSectionOperator::new("features", Arc::new(input_schema()), valid_spec()).unwrap();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let record = mean_input_record();
        let unordered = Batch::table(
            vec![record.slice(2, 2), record.slice(0, 2)],
            BatchMetadata::default(),
        )
        .unwrap();
        operator
            .process_data("input", unordered, &context, &mut output)
            .await
            .unwrap();

        let error = operator
            .on_end(&context, &mut RejectOutput)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("injected output failure"));
        assert_eq!(operator.state.groups.len(), 2);
        assert_eq!(operator.state.identity_groups.len(), 4);
        assert!(!operator.state.ended);

        operator.on_end(&context, &mut output).await.unwrap();
        assert_eq!(output.drain("output").len(), 1);
        assert!(operator.state.groups.is_empty());
    }

    #[tokio::test]
    async fn complete_sorted_mean_group_uses_columnar_input() {
        let mut operator = mean_operator();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let input = mean_input_record();
        operator
            .process_data("input", mean_batch(input.clone()), &context, &mut output)
            .await
            .unwrap();
        assert!(!operator.state.pending_columnar.is_empty());
        assert!(operator.state.groups.is_empty());
        operator
            .on_watermark(EventTime::from_micros(2), &context, &mut output)
            .await
            .unwrap();
        let emitted = output.drain("output");
        assert_eq!(emitted.len(), 1);
        let record = &emitted[0]
            .as_data()
            .unwrap()
            .table_payload()
            .unwrap()
            .batches()[0];
        assert_eq!(
            record.column(5).as_ref(),
            &Float64Array::from(vec![2.0, 2.0, 5.0, 5.0])
        );
        assert!(Arc::ptr_eq(record.column(1), input.column(1)));
        assert!(operator.state.pending_columnar.is_empty());
    }

    #[tokio::test]
    async fn test_columnar_rank_batch_reuses_canonical_input_columns() {
        let record = mean_input_record();
        let mut operator = rank_operator();
        let run =
            crate::RunContext::new(BTreeMap::new(), None, crate::CancellationToken::new()).unwrap();
        let result = BatchOperator::process(
            &mut operator,
            &BTreeMap::from([("input".into(), mean_batch(record.clone()))]),
            &BatchOperatorContext { run: &run },
        )
        .await
        .unwrap();
        let emitted = &result["output"].table_payload().unwrap().batches()[0];
        assert_eq!(
            emitted.column(5).as_ref(),
            &Float64Array::from(vec![1.0, 2.0, 1.0, 2.0])
        );
        assert!(Arc::ptr_eq(emitted.column(1), record.column(1)));
    }

    #[test]
    fn industry_reordering_preserves_nulls_and_rejects_cross_group_duplicates() {
        let original = mean_input_record();
        let mut cols = original.columns().to_vec();
        cols[2] = Arc::new(StringArray::from(vec![
            Some("X"),
            None,
            Some("Y"),
            Some("Y"),
        ]));
        cols[4] = Arc::new(Float64Array::from(vec![
            Some(f64::NAN),
            None,
            Some(3.0),
            Some(3.0),
        ]));
        let input = RecordBatch::try_new(original.schema(), cols).unwrap();
        let op = CrossSectionOperator::new("features", input.schema(), valid_spec()).unwrap();
        let pieces = vec![input.slice(0, 1), input.slice(1, 3)];

        let batch = Batch::table(pieces, BatchMetadata::default()).unwrap();
        let rows = read_rows(batch.table_payload().unwrap(), &op.compiled, "features").unwrap();
        let expected = build_grouped_record(
            &op.assemble(rows, "features").unwrap(),
            &op.compiled,
            op.output_schema(),
            "features",
        )
        .unwrap();
        let run =
            crate::RunContext::new(BTreeMap::new(), None, crate::CancellationToken::new()).unwrap();
        let execute = |batch| {
            op.batch_record(
                &BTreeMap::from([("input".into(), batch)]),
                &BatchOperatorContext { run: &run },
            )
        };
        assert_eq!(execute(batch).unwrap(), expected);
        let duplicate = Batch::table(
            vec![input.slice(0, 1), original.slice(0, 1)],
            BatchMetadata::default(),
        )
        .unwrap();
        assert!(
            execute(duplicate)
                .unwrap_err()
                .to_string()
                .contains("duplicate row identity")
        );
    }

    #[tokio::test]
    async fn grouped_rank_preserves_canonical_input_buffers() {
        let record = mean_input_record();
        let mut operator =
            CrossSectionOperator::new("features", Arc::new(input_schema()), valid_spec()).unwrap();
        let run =
            crate::RunContext::new(BTreeMap::new(), None, crate::CancellationToken::new()).unwrap();
        let result = BatchOperator::process(
            &mut operator,
            &BTreeMap::from([("input".into(), mean_batch(record.clone()))]),
            &BatchOperatorContext { run: &run },
        )
        .await
        .unwrap();
        let emitted = &result["output"].table_payload().unwrap().batches()[0];
        assert_eq!(
            emitted.column(5).as_ref(),
            &Float64Array::from(vec![1.0, 2.0, 1.0, 2.0])
        );
        assert!(Arc::ptr_eq(emitted.column(1), record.column(1)));
    }

    #[tokio::test]
    async fn test_columnar_rank_stream_retains_the_open_group_across_sorted_envelopes() {
        let mut operator = rank_operator();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let record = mean_input_record();
        operator
            .process_data("input", mean_batch(record.clone()), &context, &mut output)
            .await
            .unwrap();
        assert!(!operator.state.pending_columnar.is_empty());
        operator
            .on_watermark(EventTime::from_micros(1), &context, &mut output)
            .await
            .unwrap();
        assert_mean_output(&mut output, &[1.0, 2.0]);
        let tail = &operator.state.pending_columnar.front().unwrap().record;
        assert_eq!(tail.num_rows(), 2);
        let entities = tail
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(entities.value_data(), b"AB");

        let next = RecordBatch::try_new(
            record.schema(),
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![2, 3]).with_timezone("UTC")),
                Arc::new(StringArray::from(vec!["C", "A"])),
                Arc::new(StringArray::from(vec![None::<&str>; 2])),
                Arc::new(UInt64Array::from(vec![5, 6])),
                Arc::new(Float64Array::from(vec![5.0, 7.0])),
            ],
        )
        .unwrap();
        let after_one =
            StreamOperatorContext::new(&job, "features", Some(EventTime::from_micros(1)));
        operator
            .process_data("input", mean_batch(next), &after_one, &mut output)
            .await
            .unwrap();
        assert!(operator.state.groups.is_empty());
        assert!(!operator.state.pending_columnar.is_empty());
        operator
            .on_watermark(EventTime::from_micros(2), &after_one, &mut output)
            .await
            .unwrap();
        assert_mean_output(&mut output, &[1.0, 3.0, 2.0]);
        operator.on_end(&after_one, &mut output).await.unwrap();
        assert_mean_output(&mut output, &[1.0]);
    }

    #[test]
    fn columnar_bound_covers_nullable_flat_payloads() {
        use datafusion::arrow::array::{BinaryArray, LargeBinaryArray, LargeStringArray};

        let input = mean_input_record();
        let mut fields = input.schema().fields().to_vec();
        let mut columns = input.columns().to_vec();
        fields.push(Arc::new(Field::new("text", DataType::Utf8, true)));
        columns.push(Arc::new(StringArray::from(vec![
            Some("one"),
            None,
            Some("中文"),
            Some(""),
        ])));
        fields.push(Arc::new(Field::new(
            "large_text",
            DataType::LargeUtf8,
            true,
        )));
        columns.push(Arc::new(LargeStringArray::from(vec![
            None,
            Some("wide"),
            Some(""),
            Some("last"),
        ])));
        fields.push(Arc::new(Field::new("binary", DataType::Binary, true)));
        columns.push(Arc::new(BinaryArray::from(vec![
            Some(b"a".as_slice()),
            None,
            Some(b"xyz".as_slice()),
            Some(b"".as_slice()),
        ])));
        fields.push(Arc::new(Field::new(
            "large_binary",
            DataType::LargeBinary,
            true,
        )));
        columns.push(Arc::new(LargeBinaryArray::from(vec![
            None,
            Some(b"bytes".as_slice()),
            Some(b"".as_slice()),
            Some(b"tail".as_slice()),
        ])));
        let schema = Arc::new(Schema::new(fields));
        let record = RecordBatch::try_new(schema.clone(), columns).unwrap();
        let operator = CrossSectionOperator::new("features", schema, valid_mean_spec()).unwrap();
        let bound = bounded_pending_columnar_charge(&record, &operator.compiled, "features")
            .unwrap()
            .unwrap();
        let accepted = (0..record.num_rows())
            .map(|index| {
                let row = read_row(&record, index, &operator.compiled, "features")?;
                let group = operator.compiled.group_key(&row, "features")?;
                Ok((group, row.identity.clone(), row))
            })
            .collect::<Result<AcceptedRows>>()
            .unwrap();
        let exact = charged_accepted(&accepted, "features").unwrap();
        assert_eq!(bound.rows, exact.rows);
        assert!(bound.bytes >= exact.bytes);
    }

    #[tokio::test]
    async fn columnar_bound_over_budget_uses_exact_row_admission() {
        let record = mean_input_record();
        let mut operator = mean_operator();
        let accepted = (0..record.num_rows())
            .map(|index| {
                let row = read_row(&record, index, &operator.compiled, "features")?;
                let group = operator.compiled.group_key(&row, "features")?;
                Ok((group, row.identity.clone(), row))
            })
            .collect::<Result<AcceptedRows>>()
            .unwrap();
        let exact = charged_accepted(&accepted, "features").unwrap();
        let bound = bounded_pending_columnar_charge(&record, &operator.compiled, "features")
            .unwrap()
            .unwrap();
        assert!(bound.bytes > exact.bytes);
        operator
            .set_state_budget(StateBudget::new(10, exact.bytes).unwrap())
            .unwrap();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", mean_batch(record), &context, &mut output)
            .await
            .unwrap();
        assert!(operator.state.pending_columnar.is_empty());
        assert!(!operator.state.groups.is_empty());
    }

    #[tokio::test]
    async fn columnar_mean_admission_covers_checkpoint_materialization_of_wide_rows() {
        use datafusion::arrow::array::NullArray;

        let input = mean_input_record();
        let mut fields = input.schema().fields().to_vec();
        let mut columns = input.columns().to_vec();
        for index in 0..200 {
            fields.push(Arc::new(Field::new(
                format!("null_{index}"),
                DataType::Null,
                true,
            )));
            columns.push(Arc::new(NullArray::new(input.num_rows())));
        }
        let schema = Arc::new(Schema::new(fields));
        let record = RecordBatch::try_new(schema.clone(), columns).unwrap();
        let mut operator =
            CrossSectionOperator::new("features", schema, valid_mean_spec()).unwrap();
        let previous_estimate =
            u64::try_from(record.get_array_memory_size()).unwrap() * 4 + 1_024 * 4;
        let accepted = (0..record.num_rows())
            .map(|index| {
                let row = read_row(&record, index, &operator.compiled, "features")?;
                let group = operator.compiled.group_key(&row, "features")?;
                Ok((group, row.identity.clone(), row))
            })
            .collect::<Result<AcceptedRows>>()
            .unwrap();
        let materialized = charged_accepted(&accepted, "features").unwrap().bytes;
        let bounded = bounded_pending_columnar_charge(&record, &operator.compiled, "features")
            .unwrap()
            .unwrap();
        assert!(materialized > previous_estimate);
        assert!(bounded.bytes >= materialized);
        operator
            .set_state_budget(
                StateBudget::new(10, previous_estimate.midpoint(materialized)).unwrap(),
            )
            .unwrap();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let error = operator
            .process_data("input", mean_batch(record), &context, &mut output)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("state budget"), "{error}");
        assert!(operator.state.pending_columnar.is_empty());
    }

    #[tokio::test]
    async fn columnar_mean_respects_open_state_budget_before_buffering() {
        let mut operator =
            CrossSectionOperator::new("features", Arc::new(input_schema()), valid_mean_spec())
                .unwrap();
        operator
            .set_state_budget(StateBudget::new(2, 1_048_576).unwrap())
            .unwrap();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let error = operator
            .process_data(
                "input",
                mean_batch(mean_input_record()),
                &context,
                &mut output,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("state budget"), "{error}");
        assert!(operator.state.pending_columnar.is_empty());
        assert!(operator.state.groups.is_empty());
    }

    #[tokio::test]
    async fn columnar_mean_accepts_split_arrow_batches() {
        let record = mean_input_record();
        let mut operator = mean_operator();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let batch = Batch::table(
            vec![record.slice(0, 1), record.slice(1, 3)],
            BatchMetadata::default(),
        )
        .unwrap();
        operator
            .process_data("input", batch, &context, &mut output)
            .await
            .unwrap();
        assert!(!operator.state.pending_columnar.is_empty());
        operator
            .on_watermark(EventTime::from_micros(2), &context, &mut output)
            .await
            .unwrap();
        assert_mean_output(&mut output, &[2.0, 2.0, 5.0, 5.0]);
    }

    #[tokio::test]
    async fn columnar_mean_preserves_null_nan_and_infinity_policy() {
        let input = mean_input_record();
        let mut columns = input.columns().to_vec();
        columns[4] = Arc::new(Float64Array::from(vec![
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            None,
            Some(f64::NAN),
        ]));
        let record = RecordBatch::try_new(input.schema(), columns).unwrap();
        let mut operator = mean_operator();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", mean_batch(record), &context, &mut output)
            .await
            .unwrap();
        assert!(!operator.state.pending_columnar.is_empty());
        operator
            .on_watermark(EventTime::from_micros(2), &context, &mut output)
            .await
            .unwrap();
        let emitted = output.drain("output");
        let record = &emitted[0]
            .as_data()
            .unwrap()
            .table_payload()
            .unwrap()
            .batches()[0];
        let values = record
            .column(5)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert!(values.value(0).is_nan() && values.value(1).is_nan());
        assert!(values.is_null(2) && values.is_null(3));
    }

    #[tokio::test]
    async fn columnar_mean_partial_watermark_restores_open_group() {
        let mut operator = mean_operator();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data(
                "input",
                mean_batch(mean_input_record()),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        operator
            .on_watermark(EventTime::from_micros(1), &context, &mut output)
            .await
            .unwrap();
        assert_eq!(
            operator
                .state
                .pending_columnar
                .front()
                .unwrap()
                .record
                .num_rows(),
            2
        );
        assert!(operator.state.groups.is_empty());
        assert_mean_output(&mut output, &[2.0, 2.0]);
        let snapshot = StreamOperator::checkpoint(&mut operator, Epoch::new(1).unwrap()).unwrap();
        let mut restored = mean_operator();
        StreamOperator::restore(&mut restored, &snapshot).unwrap();
        restored
            .on_watermark(EventTime::from_micros(2), &context, &mut output)
            .await
            .unwrap();
        assert_mean_output(&mut output, &[5.0, 5.0]);
    }

    #[tokio::test]
    async fn columnar_mean_checkpoint_materializes_pending_batch() {
        let mut operator = mean_operator();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data(
                "input",
                mean_batch(mean_input_record()),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        assert!(!operator.state.pending_columnar.is_empty());
        let snapshot = StreamOperator::checkpoint(&mut operator, Epoch::new(1).unwrap()).unwrap();
        assert!(operator.state.pending_columnar.is_empty());
        let mut restored = mean_operator();
        StreamOperator::restore(&mut restored, &snapshot).unwrap();
        restored
            .on_watermark(EventTime::from_micros(2), &context, &mut output)
            .await
            .unwrap();
        assert_mean_output(&mut output, &[2.0, 2.0, 5.0, 5.0]);
    }

    #[tokio::test]
    async fn columnar_mean_duplicate_batch_keeps_pending_state() {
        let mut operator = mean_operator();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data(
                "input",
                mean_batch(mean_input_record()),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        assert!(
            operator
                .process_data(
                    "input",
                    mean_batch(mean_input_record()),
                    &context,
                    &mut output
                )
                .await
                .unwrap_err()
                .to_string()
                .contains("duplicate row identity")
        );
        assert!(!operator.state.pending_columnar.is_empty());
        assert!(operator.state.groups.is_empty());
        operator
            .on_watermark(EventTime::from_micros(2), &context, &mut output)
            .await
            .unwrap();
        assert_mean_output(&mut output, &[2.0, 2.0, 5.0, 5.0]);
    }

    #[tokio::test]
    async fn streaming_mean_reorders_ties_across_arrow_batches() {
        let mut operator = mean_operator();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let canonical = mean_input_record();
        let shuffled = datafusion::arrow::compute::take_record_batch(
            &canonical,
            &UInt64Array::from(vec![1, 0, 3, 2]),
        )
        .unwrap();
        let batch = Batch::table(
            vec![shuffled.slice(0, 1), shuffled.slice(1, 3)],
            BatchMetadata::default(),
        )
        .unwrap();

        operator
            .process_data("input", batch, &context, &mut output)
            .await
            .unwrap();
        assert_eq!(
            operator
                .state
                .pending_columnar
                .front()
                .map(|chunk| &chunk.record),
            Some(&canonical)
        );
        assert!(operator.state.groups.is_empty());
        assert!(output.drain("output").is_empty());

        operator
            .on_watermark(EventTime::from_micros(1), &context, &mut output)
            .await
            .unwrap();
        assert_mean_output(&mut output, &[2.0, 2.0]);
        let snapshot = StreamOperator::checkpoint(&mut operator, Epoch::new(1).unwrap()).unwrap();
        let mut restored = mean_operator();
        StreamOperator::restore(&mut restored, &snapshot).unwrap();
        restored.on_end(&context, &mut output).await.unwrap();
        assert_mean_output(&mut output, &[5.0, 5.0]);
    }

    #[tokio::test]
    async fn streaming_mean_reorders_the_shared_group_only_after_validating_duplicates() {
        let mut operator = mean_operator();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let record = mean_input_record();
        let prefix = datafusion::arrow::compute::take_record_batch(
            &record,
            &UInt64Array::from(vec![0, 1, 3]),
        )
        .unwrap();
        operator
            .process_data("input", mean_batch(prefix), &context, &mut output)
            .await
            .unwrap();
        let watermark = EventTime::from_micros(1);
        operator
            .on_watermark(watermark, &context, &mut output)
            .await
            .unwrap();
        assert_mean_output(&mut output, &[2.0, 2.0]);

        let next = RecordBatch::try_new(
            record.schema(),
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![2, 2, 3]).with_timezone("UTC")),
                Arc::new(StringArray::from(vec!["B", "A", "A"])),
                Arc::new(StringArray::from(vec![None::<&str>; 3])),
                Arc::new(UInt64Array::from(vec![4, 3, 5])),
                Arc::new(Float64Array::from(vec![6.0, 4.0, 7.0])),
            ],
        )
        .unwrap();
        let after_one = StreamOperatorContext::new(&job, "features", Some(watermark));
        let error = operator
            .process_data("input", mean_batch(next.clone()), &after_one, &mut output)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("duplicate row identity"),
            "{error}"
        );
        assert_eq!(
            operator
                .state
                .pending_columnar
                .front()
                .map(|chunk| &chunk.record),
            Some(&record.slice(3, 1))
        );
        assert!(operator.state.groups.is_empty());

        operator
            .process_data(
                "input",
                mean_batch(next.slice(1, 2)),
                &after_one,
                &mut output,
            )
            .await
            .unwrap();
        let pending = &operator.state.pending_columnar.back().unwrap().record;
        assert_eq!(
            pending.column(3).as_ref(),
            &UInt64Array::from(vec![3, 4, 5])
        );
        operator
            .on_watermark(EventTime::from_micros(2), &after_one, &mut output)
            .await
            .unwrap();
        assert_mean_output(&mut output, &[5.0, 5.0]);
        operator.on_end(&after_one, &mut output).await.unwrap();
        assert_mean_output(&mut output, &[7.0]);
    }

    #[tokio::test]
    async fn timestamp_regression_uses_general_grouping() {
        let input = mean_input_record();
        let shuffled = datafusion::arrow::compute::take_record_batch(
            &input,
            &UInt64Array::from(vec![2, 0, 1, 3]),
        )
        .unwrap();
        let mut operator = mean_operator();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", mean_batch(shuffled), &context, &mut output)
            .await
            .unwrap();
        assert!(operator.state.pending_columnar.is_empty());
        operator
            .on_watermark(EventTime::from_micros(2), &context, &mut output)
            .await
            .unwrap();
        assert_mean_output(&mut output, &[2.0, 2.0, 5.0, 5.0]);
    }

    #[tokio::test]
    async fn pending_columnar_deque_buffers_joins_drains_and_rolls_back() {
        let make = |times: Vec<i64>, entities: Vec<&str>, seqs: Vec<u64>, vals: Vec<f64>| {
            let n = times.len();
            RecordBatch::try_new(
                Arc::new(input_schema()),
                vec![
                    Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")),
                    Arc::new(StringArray::from(entities)),
                    Arc::new(StringArray::from(vec![None::<&str>; n])),
                    Arc::new(UInt64Array::from(seqs)),
                    Arc::new(Float64Array::from(vals)),
                ],
            )
            .unwrap()
        };
        let mut op = mean_operator();
        let job = mean_job();
        let ctx = StreamOperatorContext::new(&job, "features", None);
        let mut out = crate::EdgeCollector::new(op.output_ports().to_vec());

        // Batch 1: ts=1,2; Batch 2: ts=3,4 -> O(1) push_back without copy.
        let b1 = make(
            vec![1, 1, 2],
            vec!["A", "B", "A"],
            vec![1, 2, 3],
            vec![1.0, 3.0, 4.0],
        );
        let b2 = make(vec![3, 4], vec!["A", "A"], vec![4, 5], vec![10.0, 20.0]);
        op.process_data("input", mean_batch(b1.clone()), &ctx, &mut out)
            .await
            .unwrap();
        op.process_data("input", mean_batch(b2.clone()), &ctx, &mut out)
            .await
            .unwrap();
        assert_eq!(op.state.pending_columnar.len(), 2);
        assert!(Arc::ptr_eq(
            op.state.pending_columnar[0].record.column(1),
            b1.column(1)
        ));
        assert!(Arc::ptr_eq(
            op.state.pending_columnar[1].record.column(1),
            b2.column(1)
        ));

        // Batch 3 shares boundary ts=4 with back chunk [3,4] -> boundary-only split+join!
        let b3 = make(vec![4, 5], vec!["B", "A"], vec![6, 7], vec![30.0, 40.0]);
        op.process_data("input", mean_batch(b3), &ctx, &mut out)
            .await
            .unwrap();
        assert_eq!(op.state.pending_columnar.len(), 3);
        assert!(op.state.groups.is_empty());

        // Failed watermark emit preserves all queued chunks and state charge.
        let charge_before = op.state.charge;
        assert!(
            op.on_watermark(EventTime::from_micros(3), &ctx, &mut RejectOutput)
                .await
                .is_err()
        );
        assert_eq!(op.state.pending_columnar.len(), 3);
        assert_eq!(op.state.charge.rows, charge_before.rows);
        assert_eq!(op.state.charge.bytes, charge_before.bytes);

        // Watermark at 3 drains chunk 0 (ts=1,2) and chunk 1 (ts=3), leaving chunk 2 (ts=4,5).
        op.on_watermark(EventTime::from_micros(3), &ctx, &mut out)
            .await
            .unwrap();
        assert_eq!(op.state.pending_columnar.len(), 1);
        assert_mean_outputs(&mut out, &[2.0, 2.0, 4.0, 10.0]);

        // Checkpoint & restore of remaining pending chunk (ts=4,5) matches exact output.
        let snap = StreamOperator::checkpoint(&mut op, Epoch::new(1).unwrap()).unwrap();
        assert!(op.state.pending_columnar.is_empty());
        let mut restored = mean_operator();
        StreamOperator::restore(&mut restored, &snap).unwrap();
        let after_three =
            StreamOperatorContext::new(&job, "features", Some(EventTime::from_micros(3)));
        restored.on_end(&after_three, &mut out).await.unwrap();
        assert_mean_output(&mut out, &[25.0, 25.0, 40.0]);
    }

    #[tokio::test]
    async fn test_side_output_direct_execution_completes_both_ports() {
        let mut spec = valid_spec();
        spec.late_policy = LatePolicySpec::SideOutput {
            metrics_version: 1,
            schema_version: 1,
        };
        let input = Arc::new(input_schema());
        let mut operator = CrossSectionOperator::new("features", input.clone(), spec).unwrap();
        let batch = Batch::table(
            vec![RecordBatch::new_empty(input)],
            BatchMetadata::default(),
        )
        .unwrap();
        let job = crate::StreamJobContext::new(
            1,
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", batch, &context, &mut output)
            .await
            .unwrap();
        operator
            .on_watermark(EventTime::from_micros(1), &context, &mut output)
            .await
            .unwrap();
        operator.on_end(&context, &mut output).await.unwrap();
        assert!(output.drain("output").is_empty());
        assert!(output.drain("late").is_empty());
        assert!(operator.state.ended);
        assert_eq!(
            operator.state.last_input_watermark,
            Some(EventTime::from_micros(1))
        );
    }

    use super::*;

    fn input_schema() -> Schema {
        Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
                false,
            ),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("industry", DataType::Utf8, true),
            Field::new("sequence", DataType::UInt64, false),
            Field::new("value", DataType::Float64, true),
        ])
    }

    fn rank_output(input: &str, output: &str) -> CrossSectionOutputSpec {
        CrossSectionOutputSpec::Rank {
            primitive_version: 1,
            input: input.into(),
            output: output.into(),
            direction: SortDirection::Ascending,
            tie_method: RankTieMethod::Average,
            null_placement: NullPlacement::Exclude,
            min_samples: 1,
        }
    }

    fn rank_operator() -> CrossSectionOperator {
        let mut spec = valid_spec();
        spec.partition_by.clear();
        CrossSectionOperator::new("features", Arc::new(input_schema()), spec).unwrap()
    }

    fn valid_spec() -> CrossSectionSpec {
        CrossSectionSpec {
            configuration_version: CROSS_SECTION_CONFIGURATION_VERSION,
            state_layout_version: CROSS_SECTION_STATE_LAYOUT_VERSION,
            event_time: "ts".into(),
            entity_by: vec!["symbol".into()],
            partition_by: vec!["industry".into()],
            sequence_by: vec!["sequence".into()],
            grouping: CrossSectionGroupingSpec::ExactTime,
            outputs: vec![rank_output("value", "rank")],
            allowed_lateness_micros: 0,
            late_policy: LatePolicySpec::Drop { metrics_version: 1 },
            value_policy: CrossSectionValuePolicy::NanExcludePreserveV1,
        }
    }

    fn valid_mean_spec() -> CrossSectionSpec {
        let mut spec = valid_spec();
        spec.partition_by.clear();
        spec.outputs = vec![CrossSectionOutputSpec::Mean {
            primitive_version: 1,
            input: "value".into(),
            output: "mean".into(),
            min_samples: 1,
        }];
        spec
    }

    fn compiled_spec() -> CompiledCrossSectionSpec {
        let spec = valid_spec();
        let schema = input_schema();
        let settings = configuration(&spec).unwrap();
        compile_spec_full(&spec, &schema, &settings).unwrap()
    }

    fn assert_invalid(spec: &CrossSectionSpec, expected_field: &str) {
        let error = validate_arguments(spec).unwrap_err();
        assert!(
            matches!(
                error,
                CalcFlowError::InvalidArgument { ref field, .. } if field == expected_field
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn declaration_validation_reports_each_stable_field() {
        let mut spec = valid_spec();
        spec.configuration_version = 2;
        assert_invalid(&spec, "cross_section.configuration_version");

        let mut spec = valid_spec();
        spec.state_layout_version = 2;
        assert_invalid(&spec, "cross_section.state_layout_version");

        let mut spec = valid_spec();
        spec.grouping = CrossSectionGroupingSpec::FixedBucket { width_micros: 0 };
        assert_invalid(&spec, "cross_section.grouping.width_micros");

        let mut spec = valid_spec();
        spec.entity_by.clear();
        assert_invalid(&spec, "cross_section.entity_by");

        let mut spec = valid_spec();
        spec.sequence_by.clear();
        assert_invalid(&spec, "cross_section.sequence_by");

        let mut spec = valid_spec();
        spec.entity_by = vec![String::new()];
        assert_invalid(&spec, "cross_section.entity_by[0]");

        let mut spec = valid_spec();
        spec.partition_by = vec!["industry".into(), "industry".into()];
        assert_invalid(&spec, "cross_section.partition_by[1]");

        let mut spec = valid_spec();
        spec.outputs.clear();
        assert_invalid(&spec, "cross_section.outputs");

        let mut spec = valid_spec();
        spec.late_policy = LatePolicySpec::Drop { metrics_version: 2 };
        assert_invalid(&spec, "cross_section.late_policy.metrics_version");
    }

    #[test]
    fn output_validation_reports_each_stable_field() {
        let mut spec = valid_spec();
        let CrossSectionOutputSpec::Rank {
            primitive_version, ..
        } = &mut spec.outputs[0]
        else {
            unreachable!();
        };
        *primitive_version = 2;
        assert_invalid(&spec, "cross_section.outputs[0].primitive_version");

        let mut spec = valid_spec();
        let CrossSectionOutputSpec::Rank { min_samples, .. } = &mut spec.outputs[0] else {
            unreachable!();
        };
        *min_samples = 0;
        assert_invalid(&spec, "cross_section.outputs[0].min_samples");

        let mut spec = valid_spec();
        spec.outputs = vec![CrossSectionOutputSpec::Zscore {
            primitive_version: 1,
            input: "value".into(),
            output: "zscore".into(),
            min_samples: 1,
            ddof: 2,
        }];
        assert_invalid(&spec, "cross_section.outputs[0].ddof");

        let mut spec = valid_spec();
        spec.outputs = vec![rank_output("", "rank")];
        assert_invalid(&spec, "cross_section.outputs[0].input");

        let mut spec = valid_spec();
        spec.outputs = vec![rank_output("value", "")];
        assert_invalid(&spec, "cross_section.outputs[0].output");

        let mut spec = valid_spec();
        spec.outputs = vec![rank_output("value", "rank"), rank_output("value", "rank")];
        assert_invalid(&spec, "cross_section.outputs[1].output");
    }

    #[test]
    fn schema_compilation_rejects_unsupported_columns() {
        let schema = input_schema();
        assert!(valid_spec().validate(&schema).is_ok());
        assert!(exact_field_index(&schema, "missing").is_err());

        let ambiguous = Schema::new(vec![
            Field::new("duplicate", DataType::Int64, false),
            Field::new("duplicate", DataType::Int64, false),
        ]);
        assert!(exact_field_index(&ambiguous, "duplicate").is_err());

        let nullable_event_time = Schema::new(vec![Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
            true,
        )]);
        assert!(validate_event_time(&nullable_event_time, 0, "ts").is_err());
        let wrong_event_time = Schema::new(vec![Field::new("ts", DataType::Int64, false)]);
        assert!(validate_event_time(&wrong_event_time, 0, "ts").is_err());

        let unsupported = Schema::new(vec![Field::new("key", DataType::Binary, false)]);
        assert!(compile_key_column(&unsupported, "key", KeyRole::Entity).is_err());
        assert!(compile_key_column(&unsupported, "key", KeyRole::Sequence).is_err());
        let nullable_sequence = Schema::new(vec![Field::new("key", DataType::UInt64, true)]);
        assert!(compile_key_column(&nullable_sequence, "key", KeyRole::Sequence).is_err());
        let float_sequence = Schema::new(vec![Field::new("key", DataType::Float64, false)]);
        assert!(compile_key_column(&float_sequence, "key", KeyRole::Sequence).is_err());

        let non_numeric = Schema::new(vec![Field::new("label", DataType::Utf8, false)]);
        assert!(compile_output(&non_numeric, &rank_output("label", "rank"), 0).is_err());
        assert!(compile_output(&schema, &rank_output("value", "value"), 0).is_err());
    }

    #[test]
    fn type_tables_cover_every_supported_key_and_numeric_class() {
        for data_type in [
            DataType::Boolean,
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Float32,
            DataType::Float64,
            DataType::Utf8,
            DataType::LargeUtf8,
            DataType::Date32,
            DataType::Date64,
            DataType::Timestamp(TimeUnit::Microsecond, None),
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
        ] {
            assert!(supports_total_order(&data_type), "unsupported {data_type}");
        }
        assert!(!supports_total_order(&DataType::Binary));
        for data_type in [
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64,
            DataType::Float32,
            DataType::Float64,
        ] {
            assert!(is_numeric(&data_type), "non-numeric {data_type}");
        }
        assert!(!is_numeric(&DataType::Utf8));
    }

    fn assert_key(scalar: &ScalarValue, expected: &KeyValue) {
        let actual = KeyValue::from_required_scalar(scalar, "cross_section").unwrap();
        assert_eq!(&actual, expected);
    }

    #[test]
    fn key_values_cover_every_scalar_and_total_order_variant() {
        assert_eq!(
            KeyValue::from_nullable_scalar(&ScalarValue::Utf8(None), "cross_section").unwrap(),
            None
        );
        assert_key(&ScalarValue::Boolean(Some(true)), &KeyValue::Boolean(true));
        assert_key(&ScalarValue::Int8(Some(1)), &KeyValue::Signed(1));
        assert_key(&ScalarValue::Int16(Some(2)), &KeyValue::Signed(2));
        assert_key(&ScalarValue::Int32(Some(3)), &KeyValue::Signed(3));
        assert_key(&ScalarValue::Int64(Some(4)), &KeyValue::Signed(4));
        assert_key(&ScalarValue::UInt8(Some(5)), &KeyValue::Unsigned(5));
        assert_key(&ScalarValue::UInt16(Some(6)), &KeyValue::Unsigned(6));
        assert_key(&ScalarValue::UInt32(Some(7)), &KeyValue::Unsigned(7));
        assert_key(&ScalarValue::UInt64(Some(8)), &KeyValue::Unsigned(8));
        assert_key(&ScalarValue::Float32(Some(1.5)), &KeyValue::Float32(1.5));
        assert_key(&ScalarValue::Float64(Some(2.5)), &KeyValue::Float64(2.5));
        assert_key(
            &ScalarValue::Utf8(Some("a".into())),
            &KeyValue::String("a".into()),
        );
        assert_key(
            &ScalarValue::LargeUtf8(Some("b".into())),
            &KeyValue::String("b".into()),
        );
        assert_key(&ScalarValue::Date32(Some(9)), &KeyValue::Date32(9));
        assert_key(&ScalarValue::Date64(Some(10)), &KeyValue::Date64(10));
        assert_key(
            &ScalarValue::TimestampMicrosecond(Some(11), Some(Arc::from("UTC"))),
            &KeyValue::Timestamp(11),
        );
        assert!(
            KeyValue::from_required_scalar(&ScalarValue::Binary(Some(vec![1])), "cross_section")
                .is_err()
        );
        assert!(
            KeyValue::from_required_scalar(&ScalarValue::UInt64(None), "cross_section").is_err()
        );

        let pairs = [
            (KeyValue::Boolean(false), KeyValue::Boolean(true)),
            (KeyValue::Signed(1), KeyValue::Signed(2)),
            (KeyValue::Unsigned(1), KeyValue::Unsigned(2)),
            (KeyValue::Float32(1.0), KeyValue::Float32(2.0)),
            (KeyValue::Float64(1.0), KeyValue::Float64(2.0)),
            (KeyValue::String("a".into()), KeyValue::String("b".into())),
            (KeyValue::Date32(1), KeyValue::Date32(2)),
            (KeyValue::Date64(1), KeyValue::Date64(2)),
            (KeyValue::Timestamp(1), KeyValue::Timestamp(2)),
        ];
        for (left, right) in pairs {
            assert!(left < right);
            assert_eq!(left.partial_cmp(&right), Some(Ordering::Less));
        }
        assert!(KeyValue::Boolean(true) < KeyValue::Signed(0));
    }

    #[test]
    fn order_and_statistic_helpers_cover_edge_semantics() {
        assert!((type_seven_quantile(&[0.0, 10.0], 0.25) - 2.5).abs() < f64::EPSILON);
        assert_eq!(
            type_seven_quantile(&[1.0], 0.5).to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            type_seven_quantile(&[1.0, 1.0], 0.5).to_bits(),
            1.0_f64.to_bits()
        );
        assert!(type_seven_quantile(&[f64::NEG_INFINITY, f64::INFINITY], 0.5).is_nan());
        let negative = type_seven_quantile(&[f64::NEG_INFINITY, 0.0], 0.5);
        assert!(negative.is_infinite() && negative.is_sign_negative());
        let positive = type_seven_quantile(&[0.0, f64::INFINITY], 0.5);
        assert!(positive.is_infinite() && positive.is_sign_positive());

        let order_samples = [
            ScalarValue::Float64(Some(2.0)),
            ScalarValue::Float64(Some(2.0)),
            ScalarValue::Float64(Some(1.0)),
            ScalarValue::Float64(None),
            ScalarValue::Float64(Some(f64::NAN)),
        ];
        let ranks = order_statistic_column(
            &order_samples,
            SortDirection::Ascending,
            RankTieMethod::Average,
            NullPlacement::Exclude,
            1,
            false,
        );
        assert_eq!(&ranks[..4], &[Some(2.5), Some(2.5), Some(1.0), None]);
        assert!(ranks[4].unwrap().is_nan());
        assert_eq!(
            order_statistic_column(
                &[ScalarValue::Float64(Some(1.0))],
                SortDirection::Descending,
                RankTieMethod::Min,
                NullPlacement::First,
                1,
                true,
            ),
            vec![Some(0.5)]
        );
        assert_eq!(
            order_statistic_column(
                &[ScalarValue::Float64(None), ScalarValue::Float64(Some(1.0)),],
                SortDirection::Descending,
                RankTieMethod::Max,
                NullPlacement::Last,
                2,
                false,
            ),
            vec![None, None]
        );

        let samples = [
            Sample::Null,
            Sample::Nan(f64::NAN),
            Sample::Valid(1.0),
            Sample::Valid(3.0),
        ];
        let centered = statistic_column(&samples, 1, 0, false);
        assert_eq!(centered[0], None);
        assert!(centered[1].unwrap().is_nan());
        assert_eq!(&centered[2..], &[Some(-1.0), Some(1.0)]);
        assert_eq!(
            statistic_column(&[Sample::Valid(1.0)], 2, 0, false),
            vec![None]
        );
        assert_eq!(
            statistic_column(&[Sample::Valid(1.0)], 1, 1, true),
            vec![None]
        );
        assert_eq!(
            statistic_column(&[Sample::Valid(2.0), Sample::Valid(2.0)], 1, 0, true),
            vec![None, None]
        );
        let infinities = statistic_column(
            &[
                Sample::Valid(f64::INFINITY),
                Sample::Valid(f64::NEG_INFINITY),
            ],
            1,
            0,
            true,
        );
        assert!(infinities.iter().all(|value| value.unwrap().is_nan()));
        let negative = statistic_column(&[Sample::Valid(f64::NEG_INFINITY)], 1, 0, false);
        assert!(negative[0].unwrap().is_nan());
    }

    #[test]
    fn group_coordinates_reject_unrepresentable_ranges() {
        assert!(bucket_width(0, "cross_section").is_err());
        assert!(bucket_width(u64::MAX, "cross_section").is_err());

        let mut compiled = compiled_spec();
        compiled.grouping = CrossSectionGroupingSpec::FixedBucket {
            width_micros: u64::MAX,
        };
        let row = BufferedRow::new(
            vec![Some(KeyValue::String("a".into()))],
            vec![KeyValue::Unsigned(1)],
            0,
            vec![
                ScalarValue::TimestampMicrosecond(Some(0), Some(Arc::from("UTC"))),
                ScalarValue::Utf8(Some("a".into())),
                ScalarValue::Utf8(None),
                ScalarValue::UInt64(Some(1)),
                ScalarValue::Float64(Some(1.0)),
            ],
        );
        assert!(compiled.group_key(&row, "cross_section").is_err());

        compiled.grouping = CrossSectionGroupingSpec::ExactTime;
        compiled.allowed_lateness_micros = u64::MAX;
        let group = GroupKey {
            base: 0,
            partition: Vec::new(),
        };
        assert!(compiled.group_closing(&group, "cross_section").is_err());
        compiled.allowed_lateness_micros = 1;
        let group = GroupKey {
            base: i64::MAX,
            partition: Vec::new(),
        };
        assert!(compiled.group_closing(&group, "cross_section").is_err());
        compiled.grouping = CrossSectionGroupingSpec::FixedBucket { width_micros: 1 };
        compiled.allowed_lateness_micros = 0;
        assert!(compiled.group_closing(&group, "cross_section").is_err());
    }

    /// The bucket cache must reproduce the uncached division exactly, across
    /// repeats, bucket crossings in both directions, and the i64 extremes.
    #[test]
    fn cached_bucket_base_matches_the_uncached_division() {
        let mut compiled = compiled_spec();
        compiled.grouping = CrossSectionGroupingSpec::FixedBucket { width_micros: 10 };
        let mut cache = None;
        for time in [
            0_i64,
            0,
            5,
            9,
            10,
            10,
            19,
            20,
            15,
            9,
            -1,
            -10,
            -11,
            -1,
            0,
            7,
            i64::MIN + 5,
            i64::MAX - 5,
            42,
        ] {
            let eager = compiled.group_base(time, "cross_section");
            let cached = compiled.group_base_cached(time, &mut cache, "cross_section");
            match (eager, cached) {
                (Ok(left), Ok(right)) => assert_eq!(left, right, "time {time}"),
                (Err(_), Err(_)) => {}
                _ => panic!("cached bucket base diverged at time {time}"),
            }
        }
    }

    fn descriptor_fixture(
        compiled: &CompiledCrossSectionSpec,
        operator_id: &str,
        epoch: Epoch,
        bytes: Vec<u8>,
    ) -> (SegmentDescriptor, crate::StateSegment) {
        let segment = crate::StateSegment::new(bytes);
        let segment_id = format!("base-{:020}-00000000", epoch.as_u64());
        let relative_path = format!(
            "committed/{operator_id}/{:020}-{segment_id}.arrow",
            epoch.as_u64()
        );
        let handle = StateHandle::new(
            operator_id,
            epoch,
            &segment_id,
            &relative_path,
            u64::try_from(segment.bytes().len()).unwrap(),
            segment.sha256(),
        )
        .unwrap();
        (
            SegmentDescriptor {
                kind: SegmentKind::Base,
                state_layout_version: CROSS_SECTION_STATE_LAYOUT_VERSION,
                schema_fingerprint: compiled.state_schema_fingerprint.clone(),
                handle,
            },
            segment,
        )
    }

    fn snapshot_metadata(
        compiled: &CompiledCrossSectionSpec,
        descriptors: Vec<SegmentDescriptor>,
    ) -> CrossSectionSnapshotMetadata {
        CrossSectionSnapshotMetadata {
            late_output: None,
            state_layout_version: CROSS_SECTION_STATE_LAYOUT_VERSION,
            configuration_hash: compiled.configuration_hash.clone(),
            state_schema_fingerprint: compiled.state_schema_fingerprint.clone(),
            epoch: Epoch::INITIAL,
            pipeline_fingerprint: Some("a".repeat(64)),
            operator_id: Some("cross_section".into()),
            last_input_watermark: None,
            next_output_sequence: 0,
            ended: false,
            metrics: LateMetricDelta::default(),
            segment_inventory: descriptors,
        }
    }

    #[test]
    fn segment_schema_metadata_rejects_mismatch_and_missing_identity() {
        let compiled = compiled_spec();
        let schema = state_schema(&input_schema(), &compiled, &"a".repeat(64), "cross_section");
        assert!(validate_segment_schema_metadata(schema.metadata(), &compiled).is_ok());

        let mut metadata = schema.metadata().clone();
        metadata.insert("calc_flow.operator_configuration_hash", "b".repeat(64));
        assert!(validate_segment_schema_metadata(&metadata, &compiled).is_err());

        let mut metadata = schema.metadata().clone();
        metadata.remove("calc_flow.operator_id");
        assert!(validate_segment_schema_metadata(&metadata, &compiled).is_err());
    }

    #[test]
    fn snapshot_metadata_rejects_each_identity_and_inventory_mismatch() {
        let compiled = compiled_spec();
        let empty = crate::OperatorStateSnapshot::default();

        let mut metadata = snapshot_metadata(&compiled, Vec::new());
        metadata.state_layout_version = 2;
        assert!(validate_snapshot_metadata(&metadata, &compiled, &empty).is_err());
        let mut metadata = snapshot_metadata(&compiled, Vec::new());
        metadata.configuration_hash = "b".repeat(64);
        assert!(validate_snapshot_metadata(&metadata, &compiled, &empty).is_err());
        let mut metadata = snapshot_metadata(&compiled, Vec::new());
        metadata.state_schema_fingerprint = "b".repeat(64);
        assert!(validate_snapshot_metadata(&metadata, &compiled, &empty).is_err());
        let mut metadata = snapshot_metadata(&compiled, Vec::new());
        metadata.pipeline_fingerprint = Some("not-a-digest".into());
        assert!(validate_snapshot_metadata(&metadata, &compiled, &empty).is_err());
        let mut metadata = snapshot_metadata(&compiled, Vec::new());
        metadata.operator_id = Some(String::new());
        assert!(validate_snapshot_metadata(&metadata, &compiled, &empty).is_err());

        let (descriptor, segment) =
            descriptor_fixture(&compiled, "cross_section", Epoch::INITIAL, vec![1, 2, 3]);
        let segment_id = descriptor.handle.segment_id().to_owned();
        let snapshot = crate::OperatorStateSnapshot {
            inline_metadata: JsonMap::new(),
            segments: BTreeMap::from([(segment_id, segment)]),
        };
        let metadata = snapshot_metadata(&compiled, vec![descriptor.clone()]);
        assert!(validate_snapshot_metadata(&metadata, &compiled, &snapshot).is_ok());

        let mut wrong_layout = descriptor.clone();
        wrong_layout.state_layout_version = 2;
        let metadata = snapshot_metadata(&compiled, vec![wrong_layout]);
        assert!(validate_snapshot_metadata(&metadata, &compiled, &snapshot).is_err());

        let (future, _) = descriptor_fixture(
            &compiled,
            "cross_section",
            Epoch::new(2).unwrap(),
            vec![1, 2, 3],
        );
        let metadata = snapshot_metadata(&compiled, vec![future]);
        assert!(validate_snapshot_metadata(&metadata, &compiled, &snapshot).is_err());

        let (other, _) = descriptor_fixture(&compiled, "other", Epoch::INITIAL, vec![1, 2, 3]);
        let metadata = snapshot_metadata(&compiled, vec![other]);
        assert!(validate_snapshot_metadata(&metadata, &compiled, &snapshot).is_err());

        let metadata = snapshot_metadata(&compiled, vec![descriptor.clone()]);
        assert!(validate_snapshot_metadata(&metadata, &compiled, &empty).is_err());
        let mut metadata = snapshot_metadata(&compiled, vec![descriptor]);
        metadata.pipeline_fingerprint = None;
        assert!(validate_snapshot_metadata(&metadata, &compiled, &snapshot).is_err());
    }

    #[test]
    fn snapshot_segments_revalidate_presence_length_and_checksum() {
        let compiled = compiled_spec();
        let (descriptor, segment) =
            descriptor_fixture(&compiled, "cross_section", Epoch::INITIAL, vec![1, 2, 3]);
        let segment_id = descriptor.handle.segment_id().to_owned();
        assert!(
            snapshot_segments(
                &crate::OperatorStateSnapshot::default(),
                std::slice::from_ref(&descriptor)
            )
            .is_err()
        );

        let short = crate::OperatorStateSnapshot {
            inline_metadata: JsonMap::new(),
            segments: BTreeMap::from([(segment_id.clone(), crate::StateSegment::new(vec![1]))]),
        };
        assert!(snapshot_segments(&short, std::slice::from_ref(&descriptor)).is_err());
        let corrupt = crate::OperatorStateSnapshot {
            inline_metadata: JsonMap::new(),
            segments: BTreeMap::from([(
                segment_id.clone(),
                crate::StateSegment::new(vec![3, 2, 1]),
            )]),
        };
        assert!(snapshot_segments(&corrupt, std::slice::from_ref(&descriptor)).is_err());
        let valid = crate::OperatorStateSnapshot {
            inline_metadata: JsonMap::new(),
            segments: BTreeMap::from([(segment_id, segment)]),
        };
        assert_eq!(
            snapshot_segments(&valid, &[descriptor]).unwrap()[0].as_slice(),
            &[1, 2, 3]
        );
    }

    #[test]
    fn late_metrics_and_chunking_cover_failure_boundaries() {
        let mut metrics = LateRowTally::default();
        record_late_row(&mut metrics, None, 10, "cross_section").unwrap();
        record_late_row(
            &mut metrics,
            Some(EventTime::from_micros(20)),
            10,
            "cross_section",
        )
        .unwrap();
        assert_eq!(metrics.late_rows, 1);
        assert_eq!(metrics.max_lateness_micros, Some(10));
        metrics.late_rows = u64::MAX;
        assert!(
            record_late_row(
                &mut metrics,
                Some(EventTime::from_micros(20)),
                10,
                "cross_section",
            )
            .is_err()
        );
        let mut metrics = LateRowTally::default();
        assert!(
            record_late_row(
                &mut metrics,
                Some(EventTime::from_micros(10)),
                20,
                "cross_section",
            )
            .is_err()
        );

        let record = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "value",
                DataType::Int64,
                false,
            )])),
            vec![Arc::new(datafusion::arrow::array::Int64Array::from(vec![
                1_i64,
            ]))],
        )
        .unwrap();
        assert!(
            chunk_output_record(
                &record,
                "cross_section",
                0,
                crate::EdgeBudget::new(1, 1).unwrap(),
            )
            .is_err()
        );
        assert!(
            chunk_output_record(
                &record,
                "cross_section",
                u64::MAX,
                crate::EdgeBudget::new(1, crate::EdgeBudget::MAX_BYTES).unwrap(),
            )
            .is_err()
        );
        let empty = record.slice(0, 0);
        assert!(
            chunk_output_record(&empty, "cross_section", 0, crate::EdgeBudget::default(),)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn metadata_accessors_and_empty_group_record_are_observable() {
        let spec = valid_spec();
        let operator =
            CrossSectionOperator::new("cross_section", Arc::new(input_schema()), spec).unwrap();
        assert_eq!(operator.name(), "cross_section");
        assert_eq!(operator.spec(), &valid_spec());
        assert!(format!("{operator:?}").contains("cross_section"));
        let record = build_grouped_record(
            &Groups::new(),
            &operator.compiled,
            operator.output_ports()[0].schema().unwrap(),
            operator.name(),
        )
        .unwrap();
        assert_eq!(record.num_rows(), 0);

        for output in [
            rank_output("value", "rank"),
            CrossSectionOutputSpec::Percentile {
                primitive_version: 1,
                input: "value".into(),
                output: "percentile".into(),
                direction: SortDirection::Ascending,
                tie_method: RankTieMethod::Average,
                null_placement: NullPlacement::Exclude,
                min_samples: 1,
            },
            CrossSectionOutputSpec::Demean {
                primitive_version: 1,
                input: "value".into(),
                output: "demean".into(),
                min_samples: 1,
            },
            CrossSectionOutputSpec::Zscore {
                primitive_version: 1,
                input: "value".into(),
                output: "zscore".into(),
                min_samples: 1,
                ddof: 0,
            },
        ] {
            assert!(!output_kind(&output).is_empty());
        }
        assert!(matches!(
            internal_error("test"),
            CalcFlowError::Internal { .. }
        ));
        assert!(matches!(state_format("test"), CalcFlowError::Format { .. }));
        assert!(matches!(
            compile_error("test"),
            CalcFlowError::Compile { .. }
        ));
    }

    #[tokio::test]
    async fn p9_s32_cross_section_columnar_admits_partition_by_float32_int64_and_lateness() {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("industry", DataType::Utf8, false),
            Field::new("sequence", DataType::UInt64, false),
            Field::new("f32_val", DataType::Float32, false),
            Field::new("i64_val", DataType::Int64, false),
        ]));
        let mut spec = valid_spec();
        spec.partition_by = vec!["industry".into()];
        spec.allowed_lateness_micros = 500;
        spec.outputs = vec![
            CrossSectionOutputSpec::Mean {
                primitive_version: 1,
                input: "f32_val".into(),
                output: "m32".into(),
                min_samples: 1,
            },
            CrossSectionOutputSpec::Mean {
                primitive_version: 1,
                input: "i64_val".into(),
                output: "m64".into(),
                min_samples: 1,
            },
        ];
        let mut op = CrossSectionOperator::new("cs_wide", Arc::clone(&schema), spec).unwrap();
        assert!(
            op.supports_columnar_input(),
            "columnar cross-section must admit single-Utf8 partition_by, Float32/Int64 values, and allowed_lateness > 0"
        );
        let rec = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(
                    TimestampMicrosecondArray::from(vec![1000, 1000, 1000, 1000, 2000, 2000])
                        .with_timezone("UTC"),
                ),
                Arc::new(StringArray::from(vec!["A", "B", "C", "D", "A", "B"])),
                Arc::new(StringArray::from(vec!["T", "F", "T", "F", "T", "F"])),
                Arc::new(UInt64Array::from(vec![1, 2, 3, 4, 5, 6])),
                Arc::new(datafusion::arrow::array::Float32Array::from(vec![
                    10.0, 20.0, 30.0, 40.0, 50.0, 60.0,
                ])),
                Arc::new(datafusion::arrow::array::Int64Array::from(vec![
                    100, 200, 300, 400, 500, 600,
                ])),
            ],
        )
        .unwrap();
        let batch = Batch::table(vec![rec], BatchMetadata::default()).unwrap();
        let job = mean_job();
        let ctx = StreamOperatorContext::new(&job, "cs_wide", None);
        let mut collector = crate::EdgeCollector::new(op.output_ports().to_vec());
        op.process_data("input", batch, &ctx, &mut collector)
            .await
            .unwrap();
        assert!(
            !op.state.pending_columnar.is_empty(),
            "ordered partitioned/lateness batch must stay in pending_columnar"
        );
        // Watermark at 1400 (< 1000 + 500) must NOT close t=1000 yet.
        op.on_watermark(EventTime::from_micros(1400), &ctx, &mut collector)
            .await
            .unwrap();
        assert!(collector.drain("output").is_empty());
        // Watermark at 1500 (>= 1000 + 500) closes t=1000, leaving t=2000 open.
        op.on_watermark(EventTime::from_micros(1500), &ctx, &mut collector)
            .await
            .unwrap();
        let emitted = collector.drain("output");
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].as_data().unwrap().num_rows(), 4);
    }

    fn make_partitioned_f32_fixture(rows: usize) -> (SchemaRef, CrossSectionSpec, Batch) {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("industry", DataType::Utf8, false),
            Field::new("sequence", DataType::UInt64, false),
            Field::new("f32_val", DataType::Float32, true),
            Field::new("i64_val", DataType::Int64, true),
        ]));
        let mut spec = valid_spec();
        spec.partition_by = vec!["industry".into()];
        spec.allowed_lateness_micros = 500;
        spec.outputs = vec![
            CrossSectionOutputSpec::Winsorize {
                primitive_version: 1,
                input: "f32_val".into(),
                output: "win32".into(),
                min_samples: 1,
                lower: 0.25,
                upper: 0.75,
            },
            CrossSectionOutputSpec::MeanFill {
                primitive_version: 1,
                input: "f32_val".into(),
                output: "fill32".into(),
                min_samples: 1,
            },
            CrossSectionOutputSpec::Mean {
                primitive_version: 1,
                input: "i64_val".into(),
                output: "mean64".into(),
                min_samples: 1,
            },
        ];
        let rec = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(
                    TimestampMicrosecondArray::from_iter_values(
                        (0..rows).map(|i| i64::try_from(i / 60).unwrap() * 1_000 + 1_000),
                    )
                    .with_timezone("UTC"),
                ),
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|i| format!("S{:03}", i % 60)),
                )),
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|i| format!("IND_{}", (i * 3) % 4)),
                )),
                Arc::new(UInt64Array::from_iter_values(
                    (0..rows).map(|i| u64::try_from(i).unwrap()),
                )),
                Arc::new(
                    (0..rows)
                        .map(|i| {
                            if i % 60 == 0 {
                                Some(f32::NAN)
                            } else if i % 19 == 0 {
                                None
                            } else {
                                Some(f32::from(u16::try_from(i % 60).unwrap()) * 1.5_f32)
                            }
                        })
                        .collect::<datafusion::arrow::array::Float32Array>(),
                ),
                Arc::new(
                    (0..rows)
                        .map(|i| (!i.is_multiple_of(17)).then(|| i64::try_from(i % 100).unwrap()))
                        .collect::<datafusion::arrow::array::Int64Array>(),
                ),
            ],
        )
        .unwrap();
        (
            schema,
            spec,
            Batch::table(vec![rec], BatchMetadata::default()).unwrap(),
        )
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn p9_s32_cross_section_parallel_partitioned_float32_winsorize_and_sync() {
        use crate::CancellationToken;
        use crate::runtime::streaming::morsel_pool::JobMorselOwner;
        let rows = 12_000_usize;
        let (schema, spec, batch) = make_partitioned_f32_fixture(rows);

        // 1. Batch parallel partitioned path preserves Float32 schema & NaN payloads.
        let batch_op =
            CrossSectionOperator::new("cs_par_b", Arc::clone(&schema), spec.clone()).unwrap();
        let run = crate::RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
        let out_b = batch_op
            .batch_records(
                &BTreeMap::from([("input".into(), batch.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .unwrap();
        assert_eq!(out_b.iter().map(RecordBatch::num_rows).sum::<usize>(), rows);
        assert_eq!(out_b[0].schema().field(6).data_type(), &DataType::Float32);
        assert_eq!(out_b[0].schema().field(7).data_type(), &DataType::Float32);

        // 2. Async stream partitioned parallel path via morsel_pool.
        let owner = JobMorselOwner::new(91, 2, Arc::default());
        owner.set_worker_limit_for_test(2);
        let job = crate::runtime::streaming::StreamJobContext::new(
            91,
            "cs",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        )
        .with_morsel_owner(owner.clone());
        let ctx = StreamOperatorContext::new(&job, "cs_par_s", None)
            .with_task_id(Some(crate::runtime::streaming::TaskId::new(1)));
        let mut stream_op =
            CrossSectionOperator::new("cs_par_s", Arc::clone(&schema), spec.clone()).unwrap();
        let mut collector = crate::EdgeCollector::new(stream_op.output_ports().to_vec());
        stream_op
            .process_data("input", batch, &ctx, &mut collector)
            .await
            .unwrap();
        stream_op
            .on_watermark(EventTime::from_micros(300_000), &ctx, &mut collector)
            .await
            .unwrap();
        let emitted: usize = collector
            .drain("output")
            .into_iter()
            .map(|m| m.as_data().unwrap().num_rows())
            .sum();
        assert_eq!(emitted, rows);
        owner.close_and_drain().await.unwrap();
    }
}
