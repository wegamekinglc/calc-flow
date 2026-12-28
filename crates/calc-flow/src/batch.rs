use std::{
    any::Any,
    collections::BTreeMap,
    fmt::Debug,
    sync::{Arc, OnceLock},
};

use datafusion::arrow::{
    array::Array,
    buffer::NullBuffer,
    datatypes::{DataType, Schema, SchemaRef},
    error::ArrowError,
    record_batch::{RecordBatch, RecordBatchOptions},
};
#[cfg(test)]
use datafusion::arrow::{buffer::Buffer, datatypes::Field};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{CalcFlowError, JsonMap, Result};

pub(crate) mod native_cell;
mod native_static;
pub(crate) use native_static::{NativeStaticOwned, NativeStaticValues};

#[cfg(test)]
#[path = "batch/arrow_run_end_validation_tests.rs"]
mod arrow_run_end_validation_tests;

/// Computing logical nulls for a sliced run array scans earlier runs. Leave
/// that work to the full-batch plan instead of repeating it for each chunk.
pub(crate) fn supports_chunked_nulls(data_type: &DataType) -> bool {
    !matches!(data_type, DataType::RunEndEncoded(..))
}

/// Arrow types whose physical validity bitmap can omit logical nulls.
pub(crate) fn has_indirect_validity(column: &dyn Array) -> bool {
    matches!(
        column.data_type(),
        DataType::Dictionary(..)
            | DataType::RunEndEncoded(..)
            | DataType::Union(..)
            | DataType::Null
    )
}

/// Bound logical bitmap materialization to the current execution chunk.
pub(crate) fn chunk_nulls(column: &dyn Array, start: usize, len: usize) -> Option<NullBuffer> {
    if has_indirect_validity(column) {
        column.slice(start, len).logical_nulls()
    } else {
        column.nulls().map(|bits| bits.slice(start, len))
    }
}

/// Adds `addend` to `total`, reporting overflow as a typed error (spec S10.2:
/// byte and row sums use checked arithmetic; overflow is a typed error).
pub(crate) fn checked_accumulate(
    total: usize,
    addend: usize,
    field: &'static str,
) -> Result<usize> {
    total
        .checked_add(addend)
        .ok_or_else(|| CalcFlowError::InvalidArgument {
            field: field.into(),
            message: "size sum overflowed usize".into(),
        })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BatchKind {
    Table,
    Array,
}

/// Envelope metadata; clones share the source and attributes because every
/// stream fanout branch carries a copy.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct BatchMetadata {
    #[serde(
        serialize_with = "serialize_shared",
        deserialize_with = "deserialize_source"
    )]
    source: Arc<str>,
    sequence: u64,
    #[serde(
        serialize_with = "serialize_shared",
        deserialize_with = "deserialize_attributes"
    )]
    attributes: Arc<JsonMap>,
}

// Serde's `rc` feature is not enabled; these keep the owned-value wire shape.
fn serialize_shared<T, S>(value: &Arc<T>, serializer: S) -> std::result::Result<S::Ok, S::Error>
where
    T: Serialize + ?Sized,
    S: serde::Serializer,
{
    T::serialize(value, serializer)
}

fn deserialize_source<'de, D>(deserializer: D) -> std::result::Result<Arc<str>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    String::deserialize(deserializer).map(Arc::from)
}

fn deserialize_attributes<'de, D>(deserializer: D) -> std::result::Result<Arc<JsonMap>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    JsonMap::deserialize(deserializer).map(Arc::new)
}

fn validate_metadata_source(source: &str) -> Result<()> {
    if source.contains('\0') {
        return Err(CalcFlowError::InvalidArgument {
            field: "metadata.source".into(),
            message: "must not contain NUL".into(),
        });
    }
    Ok(())
}

impl BatchMetadata {
    /// Creates metadata for a batch.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when `source` contains a NUL
    /// character.
    pub fn new(
        source: impl Into<String>,
        sequence: u64,
        attributes: BTreeMap<String, Value>,
    ) -> Result<Self> {
        let source = source.into();
        validate_metadata_source(&source)?;
        Ok(Self {
            source: source.into(),
            sequence,
            attributes: Arc::new(attributes),
        })
    }

    pub(crate) fn with_source_sequence(&self, source: &Arc<str>, sequence: u64) -> Result<Self> {
        validate_metadata_source(source)?;
        Ok(Self {
            source: Arc::clone(source),
            sequence,
            attributes: Arc::clone(&self.attributes),
        })
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    pub(crate) fn with_sequence(&self, sequence: u64) -> Self {
        Self {
            sequence,
            ..self.clone()
        }
    }

    pub fn attributes(&self) -> &JsonMap {
        &self.attributes
    }

    /// Returns metadata carrying a trusted active-entity count for batch SQL
    /// `auto` parallelism.
    ///
    /// The count is stored under
    /// [`crate::DATAFUSION_ACTIVE_ENTITIES_METADATA_KEY`]. The `DataFusion`
    /// planner reads it only for automatic partition policies and additionally
    /// requires the value to be positive and no larger than the input row
    /// count. This helper rejects zero and a conflicting existing value so a
    /// caller cannot silently override another binding's trusted statistics.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for a zero count or for a
    /// conflicting existing value under the same key.
    pub fn with_datafusion_active_entities(mut self, active_entities: usize) -> Result<Self> {
        let field = "metadata.attributes.calc_flow.datafusion.active_entities";
        if active_entities == 0 {
            return Err(CalcFlowError::InvalidArgument {
                field: field.into(),
                message: "must be positive".into(),
            });
        }
        let active_entities =
            u64::try_from(active_entities).map_err(|_| CalcFlowError::InvalidArgument {
                field: field.into(),
                message: "must fit in an unsigned 64-bit integer".into(),
            })?;
        let mut attributes = (*self.attributes).clone();
        if let Some(existing) = attributes.get(crate::DATAFUSION_ACTIVE_ENTITIES_METADATA_KEY) {
            if existing.as_u64() != Some(active_entities) {
                return Err(CalcFlowError::InvalidArgument {
                    field: field.into(),
                    message: "conflicts with the existing active-entity count".into(),
                });
            }
            return Ok(self);
        }
        attributes.insert(
            crate::DATAFUSION_ACTIVE_ENTITIES_METADATA_KEY.to_owned(),
            Value::from(active_entities),
        );
        self.attributes = Arc::new(attributes);
        Ok(self)
    }
}

/// A nonempty collection of immutable record batches with one schema.
#[derive(Clone)]
pub struct TableBatch(Arc<TableBatchData>);

struct TableBatchData {
    batches: Box<[RecordBatch]>,
    rows: usize,
    /// Immutable payloads are measured once; clones share the outcome.
    estimated_bytes_cache: OnceLock<std::result::Result<usize, String>>,
}

impl Debug for TableBatch {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TableBatch")
            .field("schema", self.schema())
            .field("batches", &self.batches())
            .field("rows", &self.0.rows)
            .finish_non_exhaustive()
    }
}

impl TableBatch {
    fn new(batches: Vec<RecordBatch>) -> Result<Self> {
        let (first, rest) = batches.split_first().ok_or_else(|| {
            CalcFlowError::InvalidArgument {
                field: "batches".into(),
                message: "must contain at least one RecordBatch; represent an empty table with one zero-row batch".into(),
            }
        })?;
        if rest
            .iter()
            .any(|batch| batch.schema_ref() != first.schema_ref())
        {
            return Err(CalcFlowError::InvalidArgument {
                field: "batches".into(),
                message: "schemas must match".into(),
            });
        }
        let rows = rest.iter().try_fold(first.num_rows(), |rows, batch| {
            checked_accumulate(rows, batch.num_rows(), "batches")
        })?;
        Ok(Self(Arc::new(TableBatchData {
            batches: batches.into_boxed_slice(),
            rows,
            estimated_bytes_cache: OnceLock::new(),
        })))
    }

    pub fn schema(&self) -> &SchemaRef {
        self.0.batches[0].schema_ref()
    }

    pub fn batches(&self) -> &[RecordBatch] {
        &self.0.batches
    }

    /// Estimates the in-memory cost of the visible Arrow slices in bytes.
    ///
    /// Each column of each record batch is charged its Arrow slice memory
    /// size, so sliced arrays sharing a larger backing allocation are charged
    /// only for their visible window. The estimate is a logical queue charge,
    /// not a process RSS measurement. Zero-row records have no logical charge,
    /// including the terminal offsets of empty variable-width columns.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when Arrow cannot measure a
    /// column or the summed size overflows `usize`.
    pub fn estimated_bytes(&self) -> Result<usize> {
        self.0
            .estimated_bytes_cache
            .get_or_init(|| self.measure_bytes())
            .clone()
            .map_err(|message| CalcFlowError::InvalidArgument {
                field: "batch".into(),
                message,
            })
    }

    fn measure_bytes(&self) -> std::result::Result<usize, String> {
        self.batches().iter().try_fold(0_usize, |total, batch| {
            let bytes = record_estimated_bytes(batch)?;
            total
                .checked_add(bytes)
                .ok_or_else(|| "size sum overflowed usize".to_owned())
        })
    }
}

/// Charges one Arrow record's visible columns with the same rules as a Batch.
pub(crate) fn record_estimated_bytes(record: &RecordBatch) -> std::result::Result<usize, String> {
    if record.num_rows() == 0 {
        return Ok(0);
    }
    record.columns().iter().try_fold(0_usize, |total, column| {
        let bytes = column_slice_bytes(column.as_ref())?;
        total
            .checked_add(bytes)
            .ok_or_else(|| "size sum overflowed usize".to_owned())
    })
}

/// Matches Arrow's visible slice charge without assembling `ArrayData` for primitive leaves.
fn column_slice_bytes(column: &dyn Array) -> std::result::Result<usize, String> {
    // ArrayData slices can retain an all-valid bitmap. Its exported presence
    // depends on the array implementation, so let Arrow charge this case.
    if let Some(width) = column.data_type().primitive_width()
        && column.nulls().is_none_or(|nulls| nulls.null_count() != 0)
    {
        let validity = if column.null_count() == 0 {
            0
        } else {
            column.len().div_ceil(8)
        };
        if let Some(bytes) = column
            .len()
            .checked_mul(width)
            .and_then(|values| values.checked_add(validity))
        {
            return Ok(bytes);
        }
    }
    column
        .to_data()
        .get_slice_memory_size()
        .map_err(|error| format!("Arrow slice memory could not be measured: {error}"))
}

/// A uniquely owned table envelope whose Arrow values have been released.
/// Record and column-vector allocations remain available to a later batch.
pub(crate) struct TableBatchShell {
    table: TableBatch,
    empty_schema: SchemaRef,
}

static EMPTY_TABLE_SCHEMA: OnceLock<SchemaRef> = OnceLock::new();

impl TableBatchShell {
    fn new(mut table: TableBatch) -> Option<Self> {
        let data = Arc::get_mut(&mut table.0)?;
        data.estimated_bytes_cache.take();
        let empty_schema = Arc::clone(EMPTY_TABLE_SCHEMA.get_or_init(|| Arc::new(Schema::empty())));
        let options = RecordBatchOptions::new().with_row_count(Some(0));
        for slot in &mut data.batches {
            let previous =
                std::mem::replace(slot, RecordBatch::new_empty(Arc::clone(&empty_schema)));
            let (_, mut columns, _) = previous.into_parts();
            columns.clear();
            *slot = RecordBatch::try_new_with_options(Arc::clone(&empty_schema), columns, &options)
                .expect("an empty table shell is valid");
        }
        data.rows = 0;
        Some(Self {
            table,
            empty_schema,
        })
    }

    pub(crate) fn matches(&self, input: &Batch) -> bool {
        input
            .table_payload()
            .is_ok_and(|table| table.batches().len() == self.table.batches().len())
    }

    /// Rebuilds a projected table without retaining or reusing Arrow buffers.
    pub(crate) fn project(
        mut self,
        input: &Batch,
        indices: &[usize],
        schema: &SchemaRef,
        metadata: BatchMetadata,
        source_cursor: Option<Arc<crate::Cursor>>,
    ) -> std::result::Result<Batch, ArrowError> {
        let input = input
            .table_payload()
            .expect("table shell input was validated");
        let data = Arc::get_mut(&mut self.table.0).expect("recycled table shell is unique");
        for (slot, input) in data.batches.iter_mut().zip(input.batches()) {
            let previous =
                std::mem::replace(slot, RecordBatch::new_empty(Arc::clone(&self.empty_schema)));
            let (_, mut columns, _) = previous.into_parts();
            columns.clear();
            columns.extend(indices.iter().map(|&index| input.column(index).clone()));
            *slot = RecordBatch::try_new(Arc::clone(schema), columns)?;
        }
        data.rows = input.0.rows;
        Ok(Batch {
            payload: BatchPayload::Table(self.table),
            metadata,
            source_cursor,
        })
    }
}

#[allow(clippy::len_without_is_empty)]
pub trait ExternalPayload: Any + Debug + Send + Sync {
    fn backend(&self) -> &str;
    fn len(&self) -> usize;
    /// Returns an exact or conservative estimate of the payload's visible
    /// in-memory cost in bytes.
    ///
    /// Implementations must never under-report the visible payload cost;
    /// there is no opt-out (spec S10.2). The estimate is a logical queue
    /// charge used for backpressure accounting, not a process RSS
    /// measurement, and shared payloads are charged per consumer.
    ///
    /// An opaque host object that exposes no byte size has no observable
    /// cost to under-report; its charge is defined by convention as a
    /// logical per-element estimate (the built-in hosts charge one `u64`
    /// per element). That convention prices queue occupancy for such hosts
    /// and is a documented charging rule, not a memory bound: it can sit
    /// below a large non-array host's true footprint.
    fn estimated_bytes(&self) -> usize;
    fn as_any(&self) -> &dyn Any;
}

#[derive(Clone, Debug)]
enum BatchPayload {
    Table(TableBatch),
    External(Arc<dyn ExternalPayload>),
}

/// The engine-owned immutable storage behind one latched static array
/// (SCE-11). Values are copied out of any host array at latch time, so the
/// payload can never alias caller-mutable memory.
#[derive(Debug)]
pub(crate) struct LatchedArrayPayload {
    backend: String,
    dtype: String,
    shape: Vec<u64>,
    nulls: Option<Vec<bool>>,
    values: LatchedArrayValues,
}

#[derive(Clone, Debug)]
enum LatchedArrayValues {
    Bool(Vec<bool>),
    Int(Vec<i64>),
    Uint(Vec<u64>),
    Float(Vec<f64>),
}

/// Engine-owned scalar values copied from one latched static array.
///
/// This enum is intentionally non-cloneable, non-debuggable, and open to
/// future value families. External consumers must keep a wildcard arm:
///
/// ```compile_fail
/// use calc_flow::StaticArrayValues;
///
/// fn exhaustive(values: &StaticArrayValues) {
///     match values {
///         StaticArrayValues::Bool(_) => {}
///         StaticArrayValues::Int(_) => {}
///         StaticArrayValues::Uint(_) => {}
///         StaticArrayValues::Float(_) => {}
///     }
/// }
/// ```
///
/// ```compile_fail
/// use calc_flow::StaticArrayValues;
///
/// let values = StaticArrayValues::Bool(vec![true]);
/// let _copy = values.clone();
/// ```
///
/// ```compile_fail
/// use calc_flow::StaticArrayValues;
///
/// let values = StaticArrayValues::Bool(vec![true]);
/// let _rendered = format!("{values:?}");
/// ```
#[non_exhaustive]
pub enum StaticArrayValues {
    /// Logical boolean values in compact non-null C order.
    Bool(Vec<bool>),
    /// Logical signed-integer values carried at `i64` width.
    Int(Vec<i64>),
    /// Logical unsigned-integer values carried at `u64` width.
    Uint(Vec<u64>),
    /// Logical `float32` or `float64` values carried at `f64` width.
    Float(Vec<f64>),
}

/// Host-neutral snapshot used to place a latched static array into a provider.
///
/// Snapshot fields stay private and accessors are read-only:
///
/// ```compile_fail
/// use calc_flow::{StaticArraySnapshot, StaticArrayValues};
///
/// let _snapshot = StaticArraySnapshot {
///     backend: "numpy".into(),
///     dtype: "float32".into(),
///     shape: vec![1],
///     nulls: None,
///     values: StaticArrayValues::Float(vec![1.0]),
/// };
/// ```
///
/// ```compile_fail
/// use calc_flow::Batch;
///
/// let batch = Batch::static_array_float("numpy", "float32", vec![1], None, vec![1.0])?;
/// let snapshot = batch.static_array_snapshot().expect("latched array");
/// snapshot.shape()[0] = 2;
/// # Ok::<(), calc_flow::CalcFlowError>(())
/// ```
///
/// ```compile_fail
/// use calc_flow::Batch;
///
/// let batch = Batch::static_array_float("numpy", "float32", vec![1], None, vec![1.0])?;
/// let snapshot = batch.static_array_snapshot().expect("latched array");
/// let _copy = snapshot.clone();
/// # Ok::<(), calc_flow::CalcFlowError>(())
/// ```
///
/// ```compile_fail
/// use calc_flow::Batch;
///
/// let batch = Batch::static_array_float("numpy", "float32", vec![1], None, vec![1.0])?;
/// let snapshot = batch.static_array_snapshot().expect("latched array");
/// let _rendered = format!("{snapshot:?}");
/// # Ok::<(), calc_flow::CalcFlowError>(())
/// ```
#[must_use = "the owned snapshot contains a complete static-array value copy"]
#[non_exhaustive]
pub struct StaticArraySnapshot {
    backend: String,
    dtype: String,
    shape: Vec<u64>,
    nulls: Option<Vec<bool>>,
    values: StaticArrayValues,
}

impl StaticArraySnapshot {
    /// Returns the declared Array API provider backend.
    #[must_use]
    pub fn backend(&self) -> &str {
        &self.backend
    }

    /// Returns the exact declared dtype spelling.
    #[must_use]
    pub fn dtype(&self) -> &str {
        &self.dtype
    }

    /// Returns the logical array dimensions in C order.
    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    /// Returns the optional logical C-order null bitmap.
    ///
    /// `None` means no bitmap was supplied. `Some` preserves all positions,
    /// including an all-false or zero-element bitmap.
    #[must_use]
    pub fn nulls(&self) -> Option<&[bool]> {
        self.nulls.as_deref()
    }

    /// Returns compact non-null scalar carriers in logical C order.
    #[must_use]
    pub fn values(&self) -> &StaticArrayValues {
        &self.values
    }
}

impl LatchedArrayPayload {
    pub(crate) fn backend(&self) -> &str {
        &self.backend
    }

    pub(crate) fn dtype(&self) -> &str {
        &self.dtype
    }

    pub(crate) fn shape(&self) -> &[u64] {
        &self.shape
    }

    /// Total logical element count including null positions.
    pub(crate) fn element_count(&self) -> usize {
        self.shape.iter().fold(1_usize, |total, dimension| {
            total.saturating_mul(usize::try_from(*dimension).unwrap_or(usize::MAX))
        })
    }

    pub(crate) fn is_null(&self, position: usize) -> bool {
        self.nulls.as_ref().is_some_and(|nulls| nulls[position])
    }

    /// Returns the canonical scalar bytes for the next non-null value.
    ///
    /// Constructors already reject values outside the declared dtype's
    /// range, so the narrowing casts here are lossless.
    pub(crate) fn cell(&self, value_index: usize) -> Option<Vec<u8>> {
        match &self.values {
            LatchedArrayValues::Bool(values) => {
                values.get(value_index).map(|value| vec![u8::from(*value)])
            }
            LatchedArrayValues::Int(values) => {
                values
                    .get(value_index)
                    .map(|value| match self.dtype.as_str() {
                        "int8" => i8::try_from(*value)
                            .expect("constructors validate the declared width")
                            .to_be_bytes()
                            .to_vec(),
                        "int16" => i16::try_from(*value)
                            .expect("constructors validate the declared width")
                            .to_be_bytes()
                            .to_vec(),
                        "int32" => i32::try_from(*value)
                            .expect("constructors validate the declared width")
                            .to_be_bytes()
                            .to_vec(),
                        _ => value.to_be_bytes().to_vec(),
                    })
            }
            LatchedArrayValues::Uint(values) => {
                values
                    .get(value_index)
                    .map(|value| match self.dtype.as_str() {
                        "uint8" => u8::try_from(*value)
                            .expect("constructors validate the declared width")
                            .to_be_bytes()
                            .to_vec(),
                        "uint16" => u16::try_from(*value)
                            .expect("constructors validate the declared width")
                            .to_be_bytes()
                            .to_vec(),
                        "uint32" => u32::try_from(*value)
                            .expect("constructors validate the declared width")
                            .to_be_bytes()
                            .to_vec(),
                        _ => value.to_be_bytes().to_vec(),
                    })
            }
            LatchedArrayValues::Float(values) => values.get(value_index).map(|value| {
                if self.dtype == "float32" {
                    native_cell::float32(*value).to_vec()
                } else {
                    native_cell::float64(*value).to_vec()
                }
            }),
        }
    }
}

impl ExternalPayload for LatchedArrayPayload {
    fn backend(&self) -> &str {
        &self.backend
    }

    fn len(&self) -> usize {
        self.element_count()
    }

    fn estimated_bytes(&self) -> usize {
        let per_element = match &self.values {
            LatchedArrayValues::Bool(values) => size_of::<bool>() * values.len(),
            LatchedArrayValues::Int(values) => size_of::<i64>() * values.len(),
            LatchedArrayValues::Uint(values) => size_of::<u64>() * values.len(),
            LatchedArrayValues::Float(values) => size_of::<f64>() * values.len(),
        };
        per_element
            + self.backend.len()
            + self.dtype.len()
            + self.shape.len().saturating_mul(size_of::<u64>())
            + self
                .nulls
                .as_ref()
                .map_or(0, |nulls| nulls.len().saturating_mul(size_of::<bool>()))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Family tag used to check that the value carrier matches the dtype
/// spelling supplied by the latch caller.
#[derive(Clone, Copy, PartialEq)]
enum LatchedValuesFamily {
    Bool,
    Int,
    Uint,
    Float,
}

fn latched_family(dtype: &str) -> Option<LatchedValuesFamily> {
    Some(match dtype {
        "bool" => LatchedValuesFamily::Bool,
        "int8" | "int16" | "int32" | "int64" => LatchedValuesFamily::Int,
        "uint8" | "uint16" | "uint32" | "uint64" => LatchedValuesFamily::Uint,
        "float32" | "float64" => LatchedValuesFamily::Float,
        _ => return None,
    })
}

fn validate_latched_descriptor(
    backend: &str,
    dtype: &str,
    family: LatchedValuesFamily,
) -> Result<()> {
    if backend.is_empty() {
        return Err(CalcFlowError::InvalidArgument {
            field: "static_inputs.backend".into(),
            message: "must not be empty".into(),
        });
    }
    if latched_family(dtype) != Some(family) {
        return Err(CalcFlowError::InvalidArgument {
            field: "static_inputs.dtype".into(),
            message: format!("dtype {dtype:?} does not match the supplied value family"),
        });
    }
    Ok(())
}

fn latched_element_count(shape: &[u64]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |element_count, dimension| {
        let dimension =
            usize::try_from(*dimension).map_err(|_| CalcFlowError::InvalidArgument {
                field: "static_inputs.shape".into(),
                message: "dimension exceeds the platform address range".into(),
            })?;
        element_count
            .checked_mul(dimension)
            .ok_or_else(|| CalcFlowError::InvalidArgument {
                field: "static_inputs.shape".into(),
                message: "element count overflowed usize".into(),
            })
    })
}

fn validate_latched_counts(
    nulls: Option<&[bool]>,
    value_count: usize,
    element_count: usize,
) -> Result<()> {
    if nulls.is_some_and(|nulls| nulls.len() != element_count) {
        return Err(CalcFlowError::InvalidArgument {
            field: "static_inputs.shape".into(),
            message: "null mask length must equal the element count".into(),
        });
    }
    let null_count = nulls.map_or(0, |nulls| nulls.iter().filter(|null| **null).count());
    if value_count != element_count - null_count {
        return Err(CalcFlowError::InvalidArgument {
            field: "static_inputs.shape".into(),
            message: "value count must equal the non-null element count".into(),
        });
    }
    Ok(())
}

fn validate_latched_shape(
    backend: &str,
    dtype: &str,
    family: LatchedValuesFamily,
    shape: &[u64],
    nulls: Option<&[bool]>,
    value_count: usize,
) -> Result<usize> {
    validate_latched_descriptor(backend, dtype, family)?;
    let element_count = latched_element_count(shape)?;
    validate_latched_counts(nulls, value_count, element_count)?;
    Ok(element_count)
}

fn validate_int_widths(dtype: &str, values: &[i64]) -> Result<()> {
    let out_of_range = |value: i64| match dtype {
        "int8" => !(i64::from(i8::MIN)..=i64::from(i8::MAX)).contains(&value),
        "int16" => !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&value),
        "int32" => !(i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&value),
        _ => false,
    };
    values
        .iter()
        .find(|value| out_of_range(**value))
        .map_or(Ok(()), |value| {
            Err(CalcFlowError::InvalidArgument {
                field: "static_inputs.dtype".into(),
                message: format!("value {value} does not fit the declared {dtype} width"),
            })
        })
}

fn validate_uint_widths(dtype: &str, values: &[u64]) -> Result<()> {
    let out_of_range = |value: u64| match dtype {
        "uint8" => value > u64::from(u8::MAX),
        "uint16" => value > u64::from(u16::MAX),
        "uint32" => value > u64::from(u32::MAX),
        _ => false,
    };
    values
        .iter()
        .find(|value| out_of_range(**value))
        .map_or(Ok(()), |value| {
            Err(CalcFlowError::InvalidArgument {
                field: "static_inputs.dtype".into(),
                message: format!("value {value} does not fit the declared {dtype} width"),
            })
        })
}

#[derive(Clone, Debug)]
pub struct Batch {
    payload: BatchPayload,
    metadata: BatchMetadata,
    source_cursor: Option<Arc<crate::Cursor>>,
}

impl Batch {
    pub(crate) fn source_cursor(&self) -> Option<Arc<crate::Cursor>> {
        self.source_cursor.clone()
    }

    pub(crate) fn with_source_cursor(&self, cursor: Option<Arc<crate::Cursor>>) -> Self {
        Self {
            payload: self.payload.clone(),
            metadata: self.metadata.clone(),
            source_cursor: cursor,
        }
    }

    /// Creates a table batch from one or more identically shaped Arrow batches.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when `batches` is empty or
    /// contains mismatched schemas.
    pub fn table(batches: Vec<RecordBatch>, metadata: BatchMetadata) -> Result<Self> {
        Ok(Self {
            payload: BatchPayload::Table(TableBatch::new(batches)?),
            metadata,
            source_cursor: None,
        })
    }

    /// Releases Arrow values while retaining uniquely owned table containers.
    pub(crate) fn recycle_table_shell(self) -> Option<TableBatchShell> {
        let BatchPayload::Table(table) = self.payload else {
            return None;
        };
        TableBatchShell::new(table)
    }

    /// Creates an array batch from an externally owned payload.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when the payload backend is
    /// empty.
    pub fn external(payload: Arc<dyn ExternalPayload>, metadata: BatchMetadata) -> Result<Self> {
        if payload.backend().is_empty() {
            return Err(CalcFlowError::InvalidArgument {
                field: "backend".into(),
                message: "must not be empty".into(),
            });
        }
        Ok(Self {
            payload: BatchPayload::External(payload),
            metadata,
            source_cursor: None,
        })
    }

    /// Latches a boolean static array into engine-owned immutable storage.
    ///
    /// The values are copied at construction, so the returned batch can never
    /// alias caller-mutable memory (SCE-11).
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when the backend is empty,
    /// the shape does not match the value and mask lengths, or the element
    /// count overflows.
    pub fn static_array_bool(
        backend: &str,
        shape: Vec<u64>,
        nulls: Option<Vec<bool>>,
        values: Vec<bool>,
    ) -> Result<Self> {
        validate_latched_shape(
            backend,
            "bool",
            LatchedValuesFamily::Bool,
            &shape,
            nulls.as_deref(),
            values.len(),
        )?;
        Ok(Self::latched(LatchedArrayPayload {
            backend: backend.into(),
            dtype: "bool".into(),
            shape,
            nulls,
            values: LatchedArrayValues::Bool(values),
        }))
    }

    /// Latches a signed-integer static array (`int8`–`int64`).
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for an empty backend, an
    /// unsupported dtype spelling, a width overflow, or a shape, mask, and
    /// value-length disagreement.
    pub fn static_array_int(
        backend: &str,
        dtype: &str,
        shape: Vec<u64>,
        nulls: Option<Vec<bool>>,
        values: Vec<i64>,
    ) -> Result<Self> {
        validate_latched_shape(
            backend,
            dtype,
            LatchedValuesFamily::Int,
            &shape,
            nulls.as_deref(),
            values.len(),
        )?;
        validate_int_widths(dtype, &values)?;
        Ok(Self::latched(LatchedArrayPayload {
            backend: backend.into(),
            dtype: dtype.into(),
            shape,
            nulls,
            values: LatchedArrayValues::Int(values),
        }))
    }

    /// Latches an unsigned-integer static array (`uint8`–`uint64`).
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for an empty backend, an
    /// unsupported dtype spelling, a width overflow, or a shape, mask, and
    /// value-length disagreement.
    pub fn static_array_uint(
        backend: &str,
        dtype: &str,
        shape: Vec<u64>,
        nulls: Option<Vec<bool>>,
        values: Vec<u64>,
    ) -> Result<Self> {
        validate_latched_shape(
            backend,
            dtype,
            LatchedValuesFamily::Uint,
            &shape,
            nulls.as_deref(),
            values.len(),
        )?;
        validate_uint_widths(dtype, &values)?;
        Ok(Self::latched(LatchedArrayPayload {
            backend: backend.into(),
            dtype: dtype.into(),
            shape,
            nulls,
            values: LatchedArrayValues::Uint(values),
        }))
    }

    /// Latches a floating-point static array (`float32`/`float64`).
    ///
    /// `float32` values are carried at `f64` width losslessly and re-derived
    /// for digesting; NaN payloads canonicalize per digest v1.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for an empty backend, an
    /// unsupported dtype spelling, or a shape, mask, and value-length
    /// disagreement.
    pub fn static_array_float(
        backend: &str,
        dtype: &str,
        shape: Vec<u64>,
        nulls: Option<Vec<bool>>,
        values: Vec<f64>,
    ) -> Result<Self> {
        validate_latched_shape(
            backend,
            dtype,
            LatchedValuesFamily::Float,
            &shape,
            nulls.as_deref(),
            values.len(),
        )?;
        Ok(Self::latched(LatchedArrayPayload {
            backend: backend.into(),
            dtype: dtype.into(),
            shape,
            nulls,
            values: LatchedArrayValues::Float(values),
        }))
    }

    fn latched(payload: LatchedArrayPayload) -> Self {
        Self {
            payload: BatchPayload::External(Arc::new(payload)),
            metadata: BatchMetadata::default(),
            source_cursor: None,
        }
    }

    pub fn kind(&self) -> BatchKind {
        match &self.payload {
            BatchPayload::Table(_) => BatchKind::Table,
            BatchPayload::External(_) => BatchKind::Array,
        }
    }

    pub fn num_rows(&self) -> usize {
        match &self.payload {
            BatchPayload::Table(table) => table.0.rows,
            BatchPayload::External(payload) => payload.len(),
        }
    }

    /// Estimates this batch's in-memory cost in bytes before it enters a
    /// stream queue.
    ///
    /// Table batches are charged the Arrow memory size of their visible
    /// slices; external batches are charged the payload-provided exact or
    /// conservative estimate (spec S10.2). The result is a logical queue
    /// charge, not a process RSS measurement.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when a table batch cannot
    /// be measured or the summed size overflows `usize`.
    pub fn estimated_bytes(&self) -> Result<usize> {
        match &self.payload {
            BatchPayload::Table(table) => table.estimated_bytes(),
            BatchPayload::External(payload) => Ok(payload.estimated_bytes()),
        }
    }

    pub fn metadata(&self) -> &BatchMetadata {
        &self.metadata
    }

    /// Returns this batch's Arrow table payload.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when this is an array batch.
    pub fn table_payload(&self) -> Result<&TableBatch> {
        match &self.payload {
            BatchPayload::Table(table) => Ok(table),
            BatchPayload::External(_) => Err(CalcFlowError::InvalidArgument {
                field: "batch".into(),
                message: "expected table batch".into(),
            }),
        }
    }

    /// Returns this batch's externally owned payload.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when this is a table batch.
    pub fn external_payload(&self) -> Result<&Arc<dyn ExternalPayload>> {
        match &self.payload {
            BatchPayload::External(payload) => Ok(payload),
            BatchPayload::Table(_) => Err(CalcFlowError::InvalidArgument {
                field: "batch".into(),
                message: "expected array batch".into(),
            }),
        }
    }

    /// Returns the engine-owned latched static array payload, when this batch
    /// carries one (SCE-11).
    #[must_use]
    pub(crate) fn latched_array_payload(&self) -> Option<&LatchedArrayPayload> {
        self.external_payload()
            .ok()?
            .as_any()
            .downcast_ref::<LatchedArrayPayload>()
    }

    /// Copies an engine-latched static array into an owned host-neutral snapshot.
    ///
    /// The returned descriptor, bitmap, and scalar carriers are detached from
    /// both this batch and caller-mutable host memory. The snapshot therefore
    /// remains readable after the batch is dropped. Compact values omit null
    /// positions while [`StaticArraySnapshot::nulls`] preserves the complete
    /// logical bitmap. Tables and general external array payloads return
    /// `None`.
    ///
    /// Each successful call allocates and copies `O(rank + bitmap length +
    /// non-null value count)` storage plus descriptor strings. Python static
    /// placement creates this snapshot once inside its blocking worker; the
    /// engine latch, snapshot, Python host list, `NumPy` storage, and a provider
    /// result may coexist transiently. The `static_placement_bytes` metric is
    /// the logical provider-transfer count, not this peak memory use.
    ///
    /// # Example
    ///
    /// ```
    /// use calc_flow::{Batch, StaticArrayValues};
    ///
    /// let weights = Batch::static_array_float(
    ///     "numpy",
    ///     "float32",
    ///     vec![2, 1],
    ///     None,
    ///     vec![0.25, 0.75],
    /// )?;
    /// let snapshot = weights.static_array_snapshot().expect("latched array");
    /// assert_eq!(snapshot.backend(), "numpy");
    /// assert_eq!(snapshot.dtype(), "float32");
    /// assert_eq!(snapshot.shape(), &[2, 1]);
    /// match snapshot.values() {
    ///     StaticArrayValues::Float(values) => assert_eq!(values, &[0.25, 0.75]),
    ///     _ => return Err("unsupported static-array value family".into()),
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn static_array_snapshot(&self) -> Option<StaticArraySnapshot> {
        let payload = self.latched_array_payload()?;
        let values = match &payload.values {
            LatchedArrayValues::Bool(values) => StaticArrayValues::Bool(values.clone()),
            LatchedArrayValues::Int(values) => StaticArrayValues::Int(values.clone()),
            LatchedArrayValues::Uint(values) => StaticArrayValues::Uint(values.clone()),
            LatchedArrayValues::Float(values) => StaticArrayValues::Float(values.clone()),
        };
        Some(StaticArraySnapshot {
            backend: payload.backend.clone(),
            dtype: payload.dtype.clone(),
            shape: payload.shape.clone(),
            nulls: payload.nulls.clone(),
            values,
        })
    }

    #[must_use]
    pub fn with_metadata(&self, metadata: BatchMetadata) -> Self {
        Self {
            payload: self.payload.clone(),
            metadata,
            source_cursor: self.source_cursor.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::DATAFUSION_ACTIVE_ENTITIES_METADATA_KEY;

    use super::BatchMetadata;

    #[test]
    fn metadata_with_active_entities_is_additive_and_conflict_checked() {
        let metadata = BatchMetadata::default()
            .with_datafusion_active_entities(4)
            .unwrap();
        assert_eq!(
            metadata.attributes()[DATAFUSION_ACTIVE_ENTITIES_METADATA_KEY].as_u64(),
            Some(4)
        );

        let repeated = metadata.clone().with_datafusion_active_entities(4).unwrap();
        assert_eq!(repeated, metadata);

        assert!(
            BatchMetadata::default()
                .with_datafusion_active_entities(0)
                .is_err()
        );
        assert!(metadata.with_datafusion_active_entities(8).is_err());
    }

    use super::*;

    #[test]
    fn checked_accumulate_sums_within_usize() {
        assert_eq!(checked_accumulate(2, 3, "batch").unwrap(), 5);
        assert_eq!(checked_accumulate(0, 0, "batch").unwrap(), 0);
    }

    #[test]
    fn checked_accumulate_rejects_usize_overflow_with_a_typed_error() {
        assert!(matches!(
            checked_accumulate(usize::MAX, 1, "batch"),
            Err(CalcFlowError::InvalidArgument { ref field, .. }) if field == "batch"
        ));
    }

    #[test]
    fn latched_signed_array_cells_preserve_each_declared_width() {
        let cases = [
            ("int8", i64::from(i8::MIN), i8::MIN.to_be_bytes().to_vec()),
            (
                "int16",
                i64::from(i16::MIN),
                i16::MIN.to_be_bytes().to_vec(),
            ),
            (
                "int32",
                i64::from(i32::MIN),
                i32::MIN.to_be_bytes().to_vec(),
            ),
            ("int64", i64::MIN, i64::MIN.to_be_bytes().to_vec()),
        ];

        for (dtype, value, expected) in cases {
            let batch =
                Batch::static_array_int("numpy", dtype, vec![1], None, vec![value]).unwrap();
            let payload = batch.latched_array_payload().unwrap();

            assert_eq!(payload.dtype(), dtype);
            assert_eq!(payload.cell(0).as_deref(), Some(expected.as_slice()));
            assert_eq!(payload.cell(1), None);
        }
    }

    #[test]
    fn latched_unsigned_array_cells_preserve_each_declared_width() {
        let cases = [
            ("uint8", u64::from(u8::MAX), u8::MAX.to_be_bytes().to_vec()),
            (
                "uint16",
                u64::from(u16::MAX),
                u16::MAX.to_be_bytes().to_vec(),
            ),
            (
                "uint32",
                u64::from(u32::MAX),
                u32::MAX.to_be_bytes().to_vec(),
            ),
            ("uint64", u64::MAX, u64::MAX.to_be_bytes().to_vec()),
        ];

        for (dtype, value, expected) in cases {
            let batch =
                Batch::static_array_uint("numpy", dtype, vec![1], None, vec![value]).unwrap();
            let payload = batch.latched_array_payload().unwrap();

            assert_eq!(payload.dtype(), dtype);
            assert_eq!(payload.cell(0).as_deref(), Some(expected.as_slice()));
            assert_eq!(payload.cell(1), None);
        }
    }

    #[test]
    fn latched_bool_and_float64_cells_preserve_canonical_values_and_nulls() {
        let boolean =
            Batch::static_array_bool("numpy", vec![2], Some(vec![false, true]), vec![true])
                .unwrap();
        let boolean_payload = boolean.latched_array_payload().unwrap();
        assert_eq!(boolean_payload.element_count(), 2);
        assert!(!boolean_payload.is_null(0));
        assert!(boolean_payload.is_null(1));
        assert_eq!(boolean_payload.cell(0), Some(vec![1]));

        let nan = f64::from_bits(0xfff8_0000_0000_0001);
        let float =
            Batch::static_array_float("numpy", "float64", vec![1], None, vec![nan]).unwrap();
        assert_eq!(
            float.latched_array_payload().unwrap().cell(0),
            Some(0x7ff8_0000_0000_0000u64.to_be_bytes().to_vec())
        );
    }

    #[test]
    fn static_array_snapshots_detach_all_owned_storage_and_reject_tables() {
        let batch = Batch::static_array_float(
            "numpy",
            "float64",
            vec![2],
            Some(vec![false, false]),
            vec![1.0, 2.0],
        )
        .unwrap();
        let payload = batch.latched_array_payload().unwrap();
        let snapshot = batch.static_array_snapshot().unwrap();

        assert_ne!(payload.backend.as_ptr(), snapshot.backend.as_ptr());
        assert_ne!(payload.dtype.as_ptr(), snapshot.dtype.as_ptr());
        assert_ne!(payload.shape.as_ptr(), snapshot.shape.as_ptr());
        assert_ne!(
            payload.nulls.as_ref().unwrap().as_ptr(),
            snapshot.nulls.as_ref().unwrap().as_ptr()
        );
        let LatchedArrayValues::Float(payload_values) = &payload.values else {
            panic!("expected float payload");
        };
        let StaticArrayValues::Float(snapshot_values) = &snapshot.values else {
            panic!("expected float snapshot");
        };
        assert_ne!(payload_values.as_ptr(), snapshot_values.as_ptr());

        let table = Batch::table(
            vec![RecordBatch::new_empty(Arc::new(Schema::empty()))],
            BatchMetadata::default(),
        )
        .unwrap();
        assert!(table.static_array_snapshot().is_none());
    }

    #[test]
    fn table_envelope_adopts_exact_record_storage_in_one_allocation() {
        let records = vec![RecordBatch::new_empty(Arc::new(Schema::empty()))];
        let original = records.as_ptr();
        let mut table = None;
        let measured = allocation_counter::measure(|| {
            table = Some(TableBatch::new(records).unwrap());
        });
        let table = table.unwrap();
        eprintln!("table envelope allocations: {measured:?}");
        assert_eq!(measured.count_total, 1);
        assert_eq!(table.batches().as_ptr(), original);
    }

    #[test]
    fn table_shell_recycling_requires_unique_ownership_and_reuses_storage() {
        use datafusion::arrow::array::{ArrayRef, Int64Array};

        let record = RecordBatch::try_from_iter(vec![(
            "value",
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
        )])
        .unwrap();
        let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();
        batch.estimated_bytes().unwrap();
        let batches = batch.table_payload().unwrap().batches().as_ptr();
        let columns = batch.table_payload().unwrap().batches()[0]
            .columns()
            .as_ptr();
        let unique = batch.clone();
        assert!(batch.recycle_table_shell().is_none());
        let shell = unique.recycle_table_shell().unwrap();
        assert!(shell.matches(&unique_source()));

        let source = unique_source();
        let projected = shell
            .project(
                &source,
                &[0],
                source.table_payload().unwrap().schema(),
                source.metadata().clone(),
                None,
            )
            .unwrap();
        let table = projected.table_payload().unwrap();
        assert_eq!(table.batches().as_ptr(), batches);
        assert_eq!(table.batches()[0].columns().as_ptr(), columns);
        assert!(table.0.estimated_bytes_cache.get().is_none());
        assert_eq!(projected.metadata(), source.metadata());
        assert_eq!(table.batches(), source.table_payload().unwrap().batches());
    }

    fn unique_source() -> Batch {
        use datafusion::arrow::array::{ArrayRef, Int64Array};

        let record = RecordBatch::try_from_iter(vec![(
            "value",
            Arc::new(Int64Array::from(vec![4, 5, 6])) as ArrayRef,
        )])
        .unwrap();
        Batch::table(vec![record], BatchMetadata::default()).unwrap()
    }
}
