//! Rolling checkpoint state serialization and typed restoration.

use std::{borrow::Cow, collections::BTreeSet};

use super::history::{PreparedHistoryUpdate, prepare_scalar_appends};
use super::{
    Arc, Array, ArrayRef, BTreeMap, Batch, BufferedRow, CalcFlowError, CompiledFrame,
    CompiledRollingSpec, CompiledWindowGroup, Cursor, DataType, DecodedRollingState, Deserialize,
    Deserializer, DictionaryTracker, Digest, EntityRollingState, EwmaAccumulator,
    ExtremaAccumulator, ExtremaKey, Field, FileReader, FileWriter, Float64Array, IpcSchemaEncoder,
    KeyValue, ROLLING_COLUMNAR_STATE_LAYOUT_VERSION, ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION,
    ROLLING_EWMA_STATE_LAYOUT_VERSION, ROLLING_INDICATOR_STATE_LAYOUT_VERSION,
    ROLLING_MACD_STATE_LAYOUT_VERSION, RecordBatch, Result, RollingHistories, RollingKernelPlan,
    RollingKernelState, RollingMetricsRecorder, RollingSnapshotMetadata, RollingStage, RollingWork,
    RollingWorkBatch, RowIdentity, ScalarValue, Schema, SchemaRef, SegmentDescriptor, Sha256,
    StateBudget, StateInventory, StateRowOrderKey, TableBatch, UInt8Array, UInt64Array, Value,
    WindowState, checkpoint_mismatch, ewma_entity_values, format_error, fresh_windows,
    history_event_time, internal_error, is_valid_sample, kernel, new_null_array, operator_error,
    state_format, state_v3,
};
use datafusion::arrow::datatypes::Metadata;
use kernel::{StreamKernelUpdate, TypedStreamTransition};

include!("state_codec/fresh_schema.rs");

pub(super) fn state_schema_prepared(
    input_schema: &Schema,
    compiled: &CompiledRollingSpec,
    pipeline_fingerprint: &str,
    operator_id: &str,
) -> FreshStateSchema {
    FreshStateSchema {
        schema: Arc::new(state_schema(
            input_schema,
            compiled,
            pipeline_fingerprint,
            operator_id,
        )),
    }
}

pub(super) fn layout_five_restore_error(error: CalcFlowError, node: &str) -> CalcFlowError {
    match error {
        CalcFlowError::Format { message } => {
            checkpoint_mismatch(format!("rolling operator {node:?} state.format: {message}"))
        }
        CalcFlowError::InvalidArgument { field, message } => {
            checkpoint_mismatch(format!("rolling operator {node:?} {field}: {message}"))
        }
        other => other,
    }
}

fn state_fields(input_schema: &Schema, state_layout_version: u32) -> Vec<Field> {
    if matches!(
        state_layout_version,
        ROLLING_COLUMNAR_STATE_LAYOUT_VERSION
            | ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION
            | ROLLING_INDICATOR_STATE_LAYOUT_VERSION
            | ROLLING_MACD_STATE_LAYOUT_VERSION
    ) {
        return state_v3::state_fields_for_layout(input_schema, state_layout_version);
    }
    let mut fields = vec![
        Field::new("_state_kind", DataType::UInt8, false),
        Field::new("_entity_position", DataType::UInt64, true),
    ];
    fields.extend(
        input_schema
            .fields()
            .iter()
            .map(|field| Field::new(field.name(), field.data_type().clone(), true)),
    );
    if state_layout_version == ROLLING_EWMA_STATE_LAYOUT_VERSION {
        fields.extend([
            Field::new("_ewma_group", DataType::UInt64, true),
            Field::new("_ewma_valid_count", DataType::UInt64, true),
            Field::new("_ewma_value", DataType::Float64, true),
        ]);
    }
    fields
}

pub(super) fn state_schema_fingerprint(input_schema: &Schema, state_layout_version: u32) -> String {
    let schema = Schema::new(state_fields(input_schema, state_layout_version));
    let mut dictionary_tracker = DictionaryTracker::new(true);
    let encoded = IpcSchemaEncoder::new()
        .with_dictionary_tracker(&mut dictionary_tracker)
        .schema_to_fb(&schema);
    hex::encode(Sha256::digest(encoded.finished_data()))
}

pub(super) fn state_schema(
    input_schema: &Schema,
    compiled: &CompiledRollingSpec,
    pipeline_fingerprint: &str,
    operator_id: &str,
) -> Schema {
    let mut metadata: BTreeMap<String, String> = BTreeMap::from([
        (
            "calc_flow.state_layout_version".into(),
            compiled.state_layout_version.to_string(),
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
    ]);
    if matches!(
        compiled.state_layout_version,
        ROLLING_COLUMNAR_STATE_LAYOUT_VERSION
            | ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION
            | ROLLING_INDICATOR_STATE_LAYOUT_VERSION
            | ROLLING_MACD_STATE_LAYOUT_VERSION
    ) {
        metadata.insert(
            "calc_flow.rolling_kernel_fingerprint".into(),
            compiled.kernel_plan.fingerprint().to_owned(),
        );
        metadata.insert(
            "calc_flow.numeric_contract".into(),
            RollingKernelPlan::numeric_contract().to_owned(),
        );
    }
    Schema::new_with_metadata(
        state_fields(input_schema, compiled.state_layout_version),
        metadata,
    )
}

// State serialization writes deterministic history and buffer rows column
// by column with checked conversions for every value class.
// #lizard forgives
pub(super) fn encode_state_segment(
    histories: &RollingHistories,
    buffer: &BTreeMap<RowIdentity, BufferedRow>,
    input_schema: &Schema,
    compiled: &CompiledRollingSpec,
    pipeline_fingerprint: &str,
    operator_id: &str,
) -> Result<Vec<u8>> {
    if matches!(
        compiled.state_layout_version,
        ROLLING_COLUMNAR_STATE_LAYOUT_VERSION
            | ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION
            | ROLLING_INDICATOR_STATE_LAYOUT_VERSION
            | ROLLING_MACD_STATE_LAYOUT_VERSION
    ) {
        return state_v3::encode(
            histories,
            buffer,
            input_schema,
            compiled,
            pipeline_fingerprint,
            operator_id,
        );
    }
    encode_state_segment_legacy(
        histories,
        buffer,
        input_schema,
        compiled,
        pipeline_fingerprint,
        operator_id,
    )
}

// Moved from rolling.rs; this codec must preserve legacy checkpoint bytes.
// #lizard forgives
pub(super) fn encode_state_segment_legacy(
    histories: &RollingHistories,
    buffer: &BTreeMap<RowIdentity, BufferedRow>,
    input_schema: &Schema,
    compiled: &CompiledRollingSpec,
    pipeline_fingerprint: &str,
    operator_id: &str,
) -> Result<Vec<u8>> {
    let width = input_schema.fields().len();
    let mut kinds = Vec::new();
    let mut positions: Vec<Option<u64>> = Vec::new();
    let mut columns: Vec<Vec<Option<ScalarValue>>> = vec![Vec::new(); width];
    let mut ewma_groups = Vec::new();
    let mut ewma_counts = Vec::new();
    let mut ewma_values = Vec::new();
    let mut push_row =
        |kind: u8, position: Option<u64>, values: &[ScalarValue], ewma: Option<(u64, u64, f64)>| {
            kinds.push(kind);
            positions.push(position);
            for (index, column) in columns.iter_mut().enumerate() {
                column.push(values.get(index).cloned());
            }
            if compiled.state_layout_version == ROLLING_EWMA_STATE_LAYOUT_VERSION {
                ewma_groups.push(ewma.map(|state| state.0));
                ewma_counts.push(ewma.map(|state| state.1));
                ewma_values.push(ewma.map(|state| state.2));
            }
        };
    for state in histories.by_entity.values() {
        for (position, values) in state.rows.iter().enumerate() {
            let position = u64::try_from(position)
                .map_err(|_| internal_error("rolling history position does not fit u64"))?;
            push_row(0, Some(position), values, None);
        }
    }
    for row in buffer.values() {
        push_row(1, None, &row.values, None);
    }
    if compiled.state_layout_version == ROLLING_EWMA_STATE_LAYOUT_VERSION {
        for (entity, state) in &histories.by_entity {
            let values = ewma_entity_values(entity, input_schema, compiled)?;
            for (group, window) in state.windows.iter().enumerate() {
                let WindowState::Ewma(accumulator) = window else {
                    continue;
                };
                if accumulator.valid_count == 0 {
                    continue;
                }
                let group = u64::try_from(group)
                    .map_err(|_| internal_error("rolling EWMA group does not fit u64"))?;
                push_row(
                    2,
                    None,
                    &values,
                    Some((group, accumulator.valid_count, accumulator.value)),
                );
            }
        }
    }
    let schema = state_schema(input_schema, compiled, pipeline_fingerprint, operator_id);
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(UInt8Array::from(kinds)),
        Arc::new(UInt64Array::from(positions)),
    ];
    for column in columns {
        arrays.push(
            ScalarValue::iter_to_array(
                column
                    .into_iter()
                    .map(|value| value.expect("rolling state rows carry full typed values")),
            )
            .map_err(|error| state_format(format!("rolling state array failed: {error}")))?,
        );
    }
    if compiled.state_layout_version == ROLLING_EWMA_STATE_LAYOUT_VERSION {
        arrays.extend([
            Arc::new(UInt64Array::from(ewma_groups)) as ArrayRef,
            Arc::new(UInt64Array::from(ewma_counts)) as ArrayRef,
            Arc::new(Float64Array::from(ewma_values)) as ArrayRef,
        ]);
    }
    let record = RecordBatch::try_new(Arc::new(schema.clone()), arrays)
        .map_err(|error| state_format(format!("rolling state batch is invalid: {error}")))?;
    let mut bytes = Vec::new();
    {
        let mut writer = FileWriter::try_new(&mut bytes, &schema)
            .map_err(|error| state_format(format!("rolling state IPC header failed: {error}")))?;
        writer
            .write(&record)
            .map_err(|error| state_format(format!("rolling state IPC write failed: {error}")))?;
        writer
            .finish()
            .map_err(|error| state_format(format!("rolling state IPC finish failed: {error}")))?;
    }
    Ok(bytes)
}

// State decode intentionally validates header metadata, shape, deterministic
// order, and per-row invariants before any state is installed.
// #lizard forgives
fn ewma_state_arrays(
    record: &RecordBatch,
    width: usize,
    enabled: bool,
) -> Result<(
    Option<&UInt64Array>,
    Option<&UInt64Array>,
    Option<&Float64Array>,
)> {
    if !enabled {
        return Ok((None, None, None));
    }
    let group = record
        .column(width + 2)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| state_format("rolling EWMA group column has the wrong type".to_owned()))?;
    let count = record
        .column(width + 3)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| state_format("rolling EWMA count column has the wrong type".to_owned()))?;
    let value = record
        .column(width + 4)
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| state_format("rolling EWMA value column has the wrong type".to_owned()))?;
    Ok((Some(group), Some(count), Some(value)))
}

pub(super) fn decode_state_segment(
    bytes: &[u8],
    input_schema: &Schema,
    compiled: &CompiledRollingSpec,
    metadata: &RollingSnapshotMetadata,
) -> Result<DecodedRollingState> {
    if matches!(
        metadata.state_layout_version,
        ROLLING_COLUMNAR_STATE_LAYOUT_VERSION
            | ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION
            | ROLLING_INDICATOR_STATE_LAYOUT_VERSION
            | ROLLING_MACD_STATE_LAYOUT_VERSION
    ) {
        return state_v3::decode(bytes, input_schema, compiled, metadata);
    }
    let mut legacy = compiled.clone();
    legacy.state_layout_version = metadata.state_layout_version;
    legacy
        .state_schema_fingerprint
        .clone_from(&metadata.state_schema_fingerprint);
    decode_state_segment_legacy(bytes, input_schema, &legacy, metadata)
}

// Moved from rolling.rs; legacy decoding retains format-specific validation.
// #lizard forgives
fn decode_state_segment_legacy(
    bytes: &[u8],
    input_schema: &Schema,
    compiled: &CompiledRollingSpec,
    metadata: &RollingSnapshotMetadata,
) -> Result<DecodedRollingState> {
    let reader = FileReader::try_new(Cursor::new(bytes), None)
        .map_err(|error| state_format(format!("rolling state IPC open failed: {error}")))?;
    validate_segment_schema_metadata(reader.schema().metadata(), metadata, compiled)?;
    let batches = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|error| state_format(format!("rolling state IPC read failed: {error}")))?;
    let [record] = batches.try_into().map_err(|_| {
        state_format("rolling state segment must contain exactly one record batch".to_owned())
    })?;
    let width = input_schema.fields().len();
    let exponential_width =
        usize::from(compiled.state_layout_version == ROLLING_EWMA_STATE_LAYOUT_VERSION) * 3;
    if record.num_columns() != width + 2 + exponential_width {
        return Err(state_format(
            "rolling state segment column count does not match the state schema".to_owned(),
        ));
    }
    let kinds = record
        .column(0)
        .as_any()
        .downcast_ref::<UInt8Array>()
        .ok_or_else(|| state_format("rolling state kind column has the wrong type".to_owned()))?;
    let positions = record
        .column(1)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| {
            state_format("rolling state position column has the wrong type".to_owned())
        })?;
    let (ewma_groups, ewma_counts, ewma_values) =
        ewma_state_arrays(&record, width, exponential_width > 0)?;
    let mut decoded = DecodedRollingState::default();
    let mut previous: Option<StateRowOrderKey> = None;
    for row_index in 0..record.num_rows() {
        let values = (2..width + 2)
            .map(|index| {
                ScalarValue::try_from_array(record.column(index), row_index).map_err(|error| {
                    state_format(format!("rolling state row could not be read: {error}"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let position = (!positions.is_null(row_index)).then(|| positions.value(row_index));
        let ewma = match (ewma_groups, ewma_counts, ewma_values) {
            (Some(groups), Some(counts), Some(values)) => match (
                (!groups.is_null(row_index)).then(|| groups.value(row_index)),
                (!counts.is_null(row_index)).then(|| counts.value(row_index)),
                (!values.is_null(row_index)).then(|| values.value(row_index)),
            ) {
                (Some(group), Some(count), Some(value)) => Some((group, count, value)),
                (None, None, None) => None,
                _ => {
                    return Err(state_format(
                        "rolling EWMA state columns are only partially populated".to_owned(),
                    ));
                }
            },
            (None, None, None) => None,
            _ => unreachable!("EWMA state arrays are discovered together"),
        };
        decode_state_row(
            kinds.value(row_index),
            position,
            values,
            ewma,
            &mut decoded,
            compiled,
            &mut previous,
        )?;
    }
    validate_decoded_state(&decoded, compiled)?;
    rebuild_windows(&mut decoded.histories, compiled, "rolling")?;
    Ok(decoded)
}

pub(super) fn validate_segment_schema_metadata(
    metadata: &Metadata,
    snapshot: &RollingSnapshotMetadata,
    _compiled: &CompiledRollingSpec,
) -> Result<()> {
    let mut expected = vec![
        (
            "calc_flow.state_layout_version",
            snapshot.state_layout_version.to_string(),
        ),
        (
            "calc_flow.pipeline_fingerprint",
            snapshot.pipeline_fingerprint.clone().unwrap_or_default(),
        ),
        (
            "calc_flow.operator_id",
            snapshot.operator_id.clone().unwrap_or_default(),
        ),
        (
            "calc_flow.operator_configuration_hash",
            snapshot.configuration_hash.clone(),
        ),
        (
            "calc_flow.state_schema_fingerprint",
            snapshot.state_schema_fingerprint.clone(),
        ),
    ];
    if matches!(
        snapshot.state_layout_version,
        ROLLING_COLUMNAR_STATE_LAYOUT_VERSION
            | ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION
            | ROLLING_INDICATOR_STATE_LAYOUT_VERSION
            | ROLLING_MACD_STATE_LAYOUT_VERSION
    ) {
        expected.extend([
            (
                "calc_flow.rolling_kernel_fingerprint",
                snapshot.kernel_fingerprint.clone().unwrap_or_default(),
            ),
            (
                "calc_flow.numeric_contract",
                "compensated-sliding-1".to_owned(),
            ),
        ]);
    }
    for (key, value) in expected {
        if metadata.get(key).map(String::as_str) != Some(value.as_str()) {
            return Err(checkpoint_mismatch(format!(
                "rolling state segment metadata {key} does not match the snapshot"
            )));
        }
    }
    Ok(())
}

// Moved from rolling.rs; row kinds retain their distinct recovery checks.
// #lizard forgives
fn decode_state_row(
    kind: u8,
    position: Option<u64>,
    values: Vec<ScalarValue>,
    ewma: Option<(u64, u64, f64)>,
    decoded: &mut DecodedRollingState,
    compiled: &CompiledRollingSpec,
    previous: &mut Option<StateRowOrderKey>,
) -> Result<()> {
    if kind == 2 {
        return decode_ewma_state_row(position, &values, ewma, decoded, compiled, previous);
    }
    if ewma.is_some() {
        return Err(state_format(
            "rolling history or buffer row carries EWMA state".to_owned(),
        ));
    }
    let row = buffered_row_from_values(values, compiled)?;
    let ordering_key = (
        kind,
        row.identity.entity.clone(),
        row.identity.clone(),
        position,
    );
    if let Some(prior) = previous.as_ref()
        && !state_rows_in_order(prior, &ordering_key)
    {
        return Err(state_format(
            "rolling state segment rows are not in deterministic key order".to_owned(),
        ));
    }
    match kind {
        0 => {
            let state = decoded
                .histories
                .by_entity
                .entry(row.identity.entity.clone())
                .or_default();
            let expected = u64::try_from(state.rows.len()).unwrap_or(u64::MAX);
            if position != Some(expected) {
                return Err(state_format(
                    "rolling state segment history positions are not contiguous".to_owned(),
                ));
            }
            state.rows.push_back(row.values);
        }
        1 => {
            if decoded.buffer.insert(row.identity.clone(), row).is_some() {
                return Err(state_format(
                    "rolling state segment contains a duplicate buffered identity".to_owned(),
                ));
            }
        }
        other => {
            return Err(state_format(format!(
                "rolling state segment contains unknown row kind {other}"
            )));
        }
    }
    *previous = Some(ordering_key);
    Ok(())
}

// Moved from rolling.rs; preserve the legacy EWMA state contract.
// #lizard forgives
pub(super) fn decode_ewma_state_row(
    position: Option<u64>,
    values: &[ScalarValue],
    ewma: Option<(u64, u64, f64)>,
    decoded: &mut DecodedRollingState,
    compiled: &CompiledRollingSpec,
    previous: &mut Option<StateRowOrderKey>,
) -> Result<()> {
    if compiled.state_layout_version != ROLLING_EWMA_STATE_LAYOUT_VERSION {
        return Err(state_format(
            "rolling layout v1 contains an EWMA state row".to_owned(),
        ));
    }
    if position.is_some() {
        return Err(state_format(
            "rolling EWMA state row carries a history position".to_owned(),
        ));
    }
    let (group, valid_count, value) = ewma.ok_or_else(|| {
        state_format("rolling EWMA state row is missing its accumulator".to_owned())
    })?;
    if valid_count == 0 {
        return Err(state_format(
            "rolling EWMA state row has a zero valid count".to_owned(),
        ));
    }
    let group_index = usize::try_from(group)
        .map_err(|_| state_format("rolling EWMA group does not fit usize".to_owned()))?;
    if !matches!(
        compiled.window_groups.get(group_index),
        Some(CompiledWindowGroup::Ewma { .. })
    ) {
        return Err(state_format(
            "rolling EWMA state row references a non-EWMA group".to_owned(),
        ));
    }
    let entity = ewma_entity_from_values(values, compiled)?;
    let ordering_key = (
        2,
        entity.clone(),
        RowIdentity {
            event_time: 0,
            entity: entity.clone(),
            sequence: Vec::new(),
        },
        Some(group),
    );
    if let Some(prior) = previous.as_ref()
        && !state_rows_in_order(prior, &ordering_key)
    {
        return Err(state_format(
            "rolling state segment rows are not in deterministic key order".to_owned(),
        ));
    }
    let state = decoded
        .histories
        .by_entity
        .entry(entity)
        .or_insert_with(|| EntityRollingState::fresh(compiled));
    if state.windows.is_empty() {
        state.windows = fresh_windows(compiled);
    }
    let WindowState::Ewma(accumulator) = &mut state.windows[group_index] else {
        unreachable!("validated EWMA group has EWMA state")
    };
    if accumulator.valid_count != 0 {
        return Err(state_format(
            "rolling state segment contains a duplicate EWMA accumulator".to_owned(),
        ));
    }
    *accumulator = EwmaAccumulator { valid_count, value };
    *previous = Some(ordering_key);
    Ok(())
}

pub(super) fn ewma_entity_from_values(
    values: &[ScalarValue],
    compiled: &CompiledRollingSpec,
) -> Result<Vec<Option<KeyValue>>> {
    for (index, value) in values.iter().enumerate() {
        if !compiled
            .partition_columns
            .iter()
            .any(|column| column.index == index)
            && !value.is_null()
        {
            return Err(state_format(
                "rolling EWMA state row populates a non-entity field".to_owned(),
            ));
        }
    }
    compiled
        .partition_columns
        .iter()
        .map(|column| {
            KeyValue::from_nullable_scalar(&values[column.index], "rolling EWMA", "rolling")
        })
        .collect()
}

fn state_rows_in_order(prior: &StateRowOrderKey, current: &StateRowOrderKey) -> bool {
    if prior.0 != current.0 {
        return prior.0 < current.0;
    }
    match prior.0 {
        0 => {
            if prior.1 != current.1 {
                return prior.1 < current.1;
            }
            match (prior.3, current.3) {
                (Some(left), Some(right)) => left < right,
                _ => false,
            }
        }
        1 => prior.2 < current.2,
        2 => {
            prior.1 < current.1
                || (prior.1 == current.1
                    && matches!((prior.3, current.3), (Some(left), Some(right)) if left < right))
        }
        _ => false,
    }
}

pub(super) fn buffered_row_from_values(
    values: Vec<ScalarValue>,
    compiled: &CompiledRollingSpec,
) -> Result<BufferedRow> {
    let event_time = match &values[compiled.event_time_index] {
        ScalarValue::TimestampMicrosecond(Some(value), _) => *value,
        _ => {
            return Err(state_format(
                "rolling state row has a null or non-timestamp event time".to_owned(),
            ));
        }
    };
    let entity = compiled
        .partition_columns
        .iter()
        .map(|column| KeyValue::from_nullable_scalar(&values[column.index], "rolling", "rolling"))
        .collect::<Result<Vec<_>>>()?;
    let sequence = compiled
        .sequence_columns
        .iter()
        .map(|column| KeyValue::from_required_scalar(&values[column.index], "rolling", "rolling"))
        .collect::<Result<Vec<_>>>()?;
    Ok(BufferedRow::new(entity, sequence, event_time, values))
}

pub(super) fn validate_decoded_state(
    decoded: &DecodedRollingState,
    compiled: &CompiledRollingSpec,
) -> Result<()> {
    validate_decoded_state_checked(decoded, compiled, &mut || Ok(()))
}
pub(super) fn validate_decoded_state_checked(
    decoded: &DecodedRollingState,
    compiled: &CompiledRollingSpec,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let max_retained = usize::try_from(compiled.max_row_retention)
        .map_err(|_| internal_error("rolling max retained rows does not fit usize"))?;
    for state in decoded.histories.by_entity.values() {
        check()?;
        validate_retained_history(state, compiled, max_retained, check)?;
    }
    Ok(())
}
fn validate_retained_history(
    state: &EntityRollingState,
    compiled: &CompiledRollingSpec,
    max_retained: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let bound = compiled
        .max_duration_micros
        .zip(
            state
                .rows
                .back()
                .map(|values| history_event_time(values, compiled)),
        )
        .map(|(micros, last)| i128::from(last) - i128::from(micros));
    for (index, values) in state.rows.iter().enumerate() {
        check()?;
        let needed_by_count = state.rows.len() - index <= max_retained;
        let needed_by_time =
            bound.is_some_and(|bound| i128::from(history_event_time(values, compiled)) > bound);
        if !needed_by_count && !needed_by_time {
            return Err(state_format(
                "rolling state segment retains more history than the declared frames",
            ));
        }
    }
    Ok(())
}

#[path = "state_codec/rebuild/control.rs"]
mod rebuild_control;
include!("state_codec/rebuild.rs");

pub(super) fn project_restore_columns<E>(
    items: impl Iterator<Item = Option<usize>>,
    check: &mut dyn FnMut() -> std::result::Result<(), E>,
) -> std::result::Result<BTreeSet<usize>, E> {
    rebuild_control::projection(items, check)
}

pub(super) fn parse_snapshot_metadata(
    snapshot: &crate::OperatorStateSnapshot,
) -> Result<RollingSnapshotMetadata> {
    serde_json::from_value::<RollingSnapshotMetadata>(Value::Object(
        snapshot.inline_metadata.clone().into_iter().collect(),
    ))
    .map_err(|error| {
        if error.to_string().contains("numerical_profile") {
            checkpoint_mismatch(
                "rolling numerical_profile is no longer supported; start a new lineage",
            )
        } else {
            format_error(&error)
        }
    })
}

pub(super) fn validate_snapshot_metadata(
    metadata: &RollingSnapshotMetadata,
    compiled: &CompiledRollingSpec,
    snapshot: &crate::OperatorStateSnapshot,
) -> Result<StateInventory> {
    validate_metadata_header(metadata, compiled)?;
    super::super::checkpoint::validate_inventory(
        &super::super::checkpoint::SnapshotContract {
            name: "rolling",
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

pub(super) fn validate_metadata_header(
    metadata: &RollingSnapshotMetadata,
    compiled: &CompiledRollingSpec,
) -> Result<()> {
    let expected_schema_fingerprint = expected_schema_fingerprint(metadata, compiled)?;
    if metadata.configuration_hash != compiled.configuration_hash {
        return Err(checkpoint_mismatch(
            "rolling operator configuration hash does not match the compiled operator",
        ));
    }
    if metadata.state_schema_fingerprint != *expected_schema_fingerprint {
        return Err(checkpoint_mismatch(
            "rolling state schema fingerprint does not match the compiled operator",
        ));
    }
    validate_kernel_fingerprint(metadata, compiled)
}

fn expected_schema_fingerprint<'a>(
    metadata: &RollingSnapshotMetadata,
    compiled: &'a CompiledRollingSpec,
) -> Result<&'a String> {
    if (compiled.kernel_plan.supports_slab()
        && metadata.state_layout_version == super::ROLLING_STATE_TABLE_LAYOUT_VERSION)
        || metadata.state_layout_version == compiled.state_layout_version
    {
        Ok(&compiled.state_schema_fingerprint)
    } else if metadata.state_layout_version == compiled.legacy_state_layout_version {
        Ok(&compiled.legacy_state_schema_fingerprint)
    } else {
        Err(checkpoint_mismatch(format!(
            "rolling state layout version {} does not match current {} or declared legacy {}; start a new lineage",
            metadata.state_layout_version,
            compiled.state_layout_version,
            compiled.legacy_state_layout_version
        )))
    }
}

fn validate_kernel_fingerprint(
    metadata: &RollingSnapshotMetadata,
    compiled: &CompiledRollingSpec,
) -> Result<()> {
    if matches!(
        metadata.state_layout_version,
        ROLLING_COLUMNAR_STATE_LAYOUT_VERSION
            | ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION
            | ROLLING_INDICATOR_STATE_LAYOUT_VERSION
            | ROLLING_MACD_STATE_LAYOUT_VERSION
            | super::ROLLING_STATE_TABLE_LAYOUT_VERSION
    ) && metadata.kernel_fingerprint.as_deref() != Some(compiled.kernel_plan.fingerprint())
    {
        return Err(checkpoint_mismatch(
            "rolling kernel fingerprint or numeric contract does not match the compiled operator",
        ));
    }
    Ok(())
}

pub(super) fn snapshot_segments(
    snapshot: &crate::OperatorStateSnapshot,
    inventory: &[SegmentDescriptor],
) -> Result<Vec<Arc<Vec<u8>>>> {
    inventory
        .iter()
        .map(|descriptor| {
            let segment_id = descriptor.handle.segment_id();
            let segment = snapshot.segments.get(segment_id).ok_or_else(|| {
                checkpoint_mismatch(format!(
                    "rolling snapshot is missing segment {segment_id:?}"
                ))
            })?;
            // A fresh session revalidates every referenced segment byte
            // against the manifest handle before any state is installed.
            let bytes = segment.bytes();
            if u64::try_from(bytes.len()).ok() != Some(descriptor.handle.byte_len()) {
                return Err(checkpoint_mismatch(
                    "rolling snapshot segment byte length does not match its handle",
                ));
            }
            if hex::encode(Sha256::digest(bytes)) != descriptor.handle.sha256() {
                return Err(checkpoint_mismatch(
                    "rolling snapshot segment checksum does not match its handle",
                ));
            }
            Ok(segment.bytes_arc())
        })
        .collect()
}

pub(super) fn deserialize_required_option<'de, D, T>(
    deserializer: D,
) -> std::result::Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

pub(super) fn closing_coordinate(
    event_time: i64,
    allowed_lateness_micros: u64,
    node_id: &str,
) -> Result<i64> {
    let lateness = i64::try_from(allowed_lateness_micros).map_err(|_| {
        operator_error(
            node_id,
            "allowed lateness exceeds the representable event-time range",
        )
    })?;
    event_time.checked_add(lateness).ok_or_else(|| {
        operator_error(
            node_id,
            "finality coordinate overflowed the event-time range",
        )
    })
}

/// Splits one rolling output record into edge-budget-sized messages via the
/// shared operator chunker.
pub(super) fn chunk_output_record(
    record: &RecordBatch,
    operator_id: &str,
    first_sequence: u64,
    budget: crate::EdgeBudget,
) -> Result<Vec<Batch>> {
    super::super::output_chunk::chunk_output_record(
        record,
        operator_id,
        first_sequence,
        budget,
        super::super::output_chunk::OutputChunkErrors::ROLLING,
    )
}

/// Reads every input row with its canonical identity; null event-time or
/// sequence values are malformed runtime data (SCE-00 D4/D12).
pub(super) fn read_buffered_rows(
    table: &TableBatch,
    compiled: &CompiledRollingSpec,
    node_id: &str,
) -> Result<Vec<BufferedRow>> {
    let mut rows = Vec::with_capacity(table.batches().iter().map(RecordBatch::num_rows).sum());
    for record in table.batches() {
        for row_index in 0..record.num_rows() {
            rows.push(read_buffered_row(record, row_index, compiled, node_id)?);
        }
    }
    Ok(rows)
}

pub(super) fn read_buffered_row(
    record: &RecordBatch,
    row_index: usize,
    compiled: &CompiledRollingSpec,
    node_id: &str,
) -> Result<BufferedRow> {
    let mut values = Vec::with_capacity(record.num_columns());
    for column in record.columns() {
        values.push(super::indicators::materialize::read_scalar(
            column.as_ref(),
            row_index,
            node_id,
            !compiled.indicator_groups.is_empty(),
        )?);
    }
    live_row_from_values(values, compiled, node_id, &mut || Ok(()))
}

pub(super) fn read_buffered_row_checked(
    record: &RecordBatch,
    row: usize,
    compiled: &CompiledRollingSpec,
    expected: &Schema,
    node: &str,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<BufferedRow> {
    let mut values = Vec::with_capacity(record.num_columns());
    for (index, column) in record.columns().iter().enumerate() {
        values.push(super::indicators::materialize::read_scalar_as(
            column.as_ref(),
            row,
            expected.field(index).data_type(),
            node,
            check,
        )?);
    }
    live_row_from_values(values, compiled, node, check)
}

fn live_row_from_values(
    values: Vec<ScalarValue>,
    compiled: &CompiledRollingSpec,
    node_id: &str,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<BufferedRow> {
    let event_time = match &values[compiled.event_time_index] {
        ScalarValue::TimestampMicrosecond(Some(value), _) => *value,
        _ => {
            return Err(operator_error(
                node_id,
                "rolling event-time value is null or not a microsecond timestamp",
            ));
        }
    };
    let entity = compiled
        .partition_columns
        .iter()
        .map(|column| {
            check()?;
            KeyValue::from_nullable_scalar(&values[column.index], node_id, "rolling")
        })
        .collect::<Result<Vec<_>>>()?;
    let sequence = compiled
        .sequence_columns
        .iter()
        .map(|column| {
            check()?;
            KeyValue::from_required_scalar(&values[column.index], node_id, "rolling")
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(BufferedRow::new(entity, sequence, event_time, values))
}

/// Sorts accepted rows into the canonical observable order and rejects
/// duplicate identities before any output is produced (SCE-00 D4).
pub(super) fn sort_and_validate(
    mut rows: Vec<BufferedRow>,
    node_id: &str,
) -> Result<Vec<BufferedRow>> {
    rows.sort_by(|left, right| left.identity.cmp(&right.identity));
    if let Some(duplicate) = rows
        .windows(2)
        .find(|pair| pair[0].identity == pair[1].identity)
    {
        return Err(operator_error(
            node_id,
            &format!(
                "duplicate row identity at event_time_micros={}",
                duplicate[0].identity.event_time
            ),
        ));
    }
    Ok(rows)
}

/// Builds one output record: canonical-order input columns followed by the
/// derived rolling outputs (SCE-00 D5).
pub(super) fn build_output_record(
    rows: &[BufferedRow],
    derived: Vec<ArrayRef>,
    output_schema: &SchemaRef,
    node_id: &str,
) -> Result<RecordBatch> {
    let input_width = rows.first().map_or_else(
        || output_schema.fields().len() - derived.len(),
        |row| row.values.len(),
    );
    let mut columns = Vec::with_capacity(input_width + derived.len());
    for index in 0..input_width {
        if rows.is_empty() {
            columns.push(new_null_array(output_schema.field(index).data_type(), 0));
            continue;
        }
        columns.push(
            ScalarValue::iter_to_array(rows.iter().map(|row| row.values[index].clone())).map_err(
                |error| {
                    operator_error(
                        node_id,
                        &format!("rolling output row encoding failed: {error}"),
                    )
                },
            )?,
        );
    }
    columns.extend(derived);
    RecordBatch::try_new(Arc::clone(output_schema), columns).map_err(|error| {
        operator_error(
            node_id,
            &format!("rolling output record is invalid: {error}"),
        )
    })
}

fn sort_and_gather_canonical(
    non_empty: &[RecordBatch],
    schema: &SchemaRef,
    plan: &RollingKernelPlan,
    node_id: &str,
    workers: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<RecordBatch> {
    let keys: Vec<crate::operator::order::parallel_sort::ResolvedKey> = plan
        .order_columns()
        .iter()
        .map(
            |&col_idx| crate::operator::order::parallel_sort::ResolvedKey {
                col_idx,
                descending: false,
                nulls_first: true,
            },
        )
        .collect();
    let locs = crate::operator::order::parallel_sort::sort_multi_batch_locs(
        non_empty, &keys, 0, None, workers, check,
    )?;
    let col_indices: Vec<usize> = (0..schema.fields().len()).collect();
    let sorted = crate::operator::order::gather::gather_batch_parallel(
        non_empty,
        &col_indices,
        schema,
        &locs,
        workers,
        check,
    )?;
    if !plan.check_canonical_order(&sorted, node_id)? {
        return Err(internal_error(
            "arrow-sorted rolling batch did not satisfy canonical order",
        ));
    }
    Ok(sorted)
}

fn validate_non_empty_batches(
    non_empty: &[RecordBatch],
    plan: &RollingKernelPlan,
    node_id: &str,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<()> {
    for batch in non_empty {
        check()?;
        plan.validate_required_values_batch(batch, node_id)?;
    }
    Ok(())
}

/// Canonicalizes a table batch directly on Arrow buffers without converting
/// rows to `ScalarValue`, sorting in parallel when input order is unproven and
/// rejecting duplicate canonical identities.
pub(super) fn canonicalize_table_arrow(
    table: &TableBatch,
    plan: &RollingKernelPlan,
    node_id: &str,
    workers: usize,
    check: &(dyn Fn() -> Result<()> + Sync),
) -> Result<(RecordBatch, bool)> {
    let non_empty: Vec<RecordBatch> = table
        .batches()
        .iter()
        .filter(|batch| batch.num_rows() > 0)
        .cloned()
        .collect();
    if non_empty.is_empty() {
        return Ok((RecordBatch::new_empty(Arc::clone(table.schema())), false));
    }
    validate_non_empty_batches(&non_empty, plan, node_id, check)?;
    if let [single] = non_empty.as_slice()
        && plan.check_canonical_order(single, node_id)?
    {
        return Ok((single.clone(), false));
    }
    let sorted =
        sort_and_gather_canonical(&non_empty, table.schema(), plan, node_id, workers, check)?;
    Ok((sorted, true))
}

fn map_typed_batch_error(error: CalcFlowError, node_id: &str) -> CalcFlowError {
    match error {
        CalcFlowError::InvalidArgument { field, message } => {
            operator_error(node_id, &format!("{field}: {message}"))
        }
        other => other,
    }
}

fn check_batch_budget(
    state: &RollingKernelState,
    budget: StateBudget,
    node_id: &str,
) -> Result<()> {
    let charge = RollingKernelPlan::execution_charge(state, node_id)?;
    if !budget.allows(charge.rows, charge.bytes) {
        let field = if charge.rows > budget.max_rows() {
            "max_rows"
        } else {
            "max_bytes"
        };
        return Err(operator_error(
            node_id,
            &format!("rolling.state_budget.{field} exceeded at a retained row prefix"),
        ));
    }
    Ok(())
}

fn try_sorted_periodic_fast_path(
    input: &RecordBatch,
    was_sorted: bool,
    compiled: &CompiledRollingSpec,
    output_schema: &SchemaRef,
    node_id: &str,
    budget: StateBudget,
) -> Result<Option<Vec<RecordBatch>>> {
    if !was_sorted || input.num_rows() == 0 || budget != StateBudget::default() {
        return Ok(None);
    }
    kernel::batch_periodic::build_periodic_batch_output_slices(
        std::slice::from_ref(input),
        &compiled.kernel_plan,
        output_schema,
        node_id,
        budget,
    )
}

fn fill_canonical_typed_record(
    input: &RecordBatch,
    compiled: &CompiledRollingSpec,
    output_schema: &SchemaRef,
    node_id: &str,
    budget: StateBudget,
    workers: usize,
) -> Result<RecordBatch> {
    let options = kernel::BatchFillOptions {
        workers,
        indicator_ordered_errors: false,
        cancel: None,
    };
    let execution = compiled
        .kernel_plan
        .open_and_fill_canonical(input, node_id, &options)
        .map_err(|error| map_typed_batch_error(error, node_id))?;
    check_batch_budget(&execution.state, budget, node_id)?;
    debug_assert_eq!(execution.metrics.input_rows, input.num_rows());
    debug_assert_eq!(execution.metrics.output_rows, input.num_rows());
    let mut columns = input.columns().to_vec();
    columns.extend(execution.columns);
    RecordBatch::try_new(Arc::clone(output_schema), columns).map_err(|error| {
        operator_error(
            node_id,
            &format!("typed rolling output record is invalid: {error}"),
        )
    })
}

fn validate_batch_indicators(
    table: &TableBatch,
    compiled: &CompiledRollingSpec,
    node_id: &str,
) -> Result<()> {
    if compiled.indicator_groups.is_empty() {
        return Ok(());
    }
    super::indicators::validate_batches_input_order(
        &compiled.indicator_groups,
        table.batches(),
        node_id,
        &mut || Ok(()),
    )
    .map_err(|error| map_typed_batch_error(error, node_id))
}

/// Builds a batch result directly from Arrow buffers when the immutable
/// kernel plan supports the semantic shape, sorting natively in parallel when
/// input order is unproven. `None` preserves the general row fallback.
pub(super) fn build_typed_batch_output(
    table: &TableBatch,
    compiled: &CompiledRollingSpec,
    output_schema: &SchemaRef,
    node_id: &str,
    budget: StateBudget,
) -> Result<Option<Vec<RecordBatch>>> {
    if compiled.kernel_plan.selection() != kernel::KernelSelection::OrderedPrimitive {
        return Ok(None);
    }
    validate_batch_indicators(table, compiled, node_id)?;
    let workers = kernel::batch_periodic::runtime_workers();
    let (input, was_sorted) =
        canonicalize_table_arrow(table, &compiled.kernel_plan, node_id, workers, &|| Ok(()))?;
    if let Some(batches) =
        try_sorted_periodic_fast_path(&input, was_sorted, compiled, output_schema, node_id, budget)?
    {
        return Ok(Some(batches));
    }
    let record =
        fill_canonical_typed_record(&input, compiled, output_schema, node_id, budget, workers)?;
    Ok(Some(vec![record]))
}

type TypedStreamOutput = (
    RecordBatch,
    Option<TypedStreamTransition>,
    PreparedHistoryUpdate,
);

// Bootstrap, transition, output slicing, and history replacement form one
// failure-atomic stream update; none of them may escape independently.
pub(super) fn build_typed_stream_output(
    rows: &[BufferedRow],
    retained: Option<&RollingHistories>,
    state: Option<&RollingKernelState>,
    compiled: &CompiledRollingSpec,
    output_schema: &SchemaRef,
    node_id: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<Option<TypedStreamOutput>> {
    if !compiled.kernel_plan.supports_typed_transition() {
        return Ok(None);
    }
    let input_schema = Arc::new(Schema::new(
        output_schema.fields()[..output_schema.fields().len() - compiled.outputs.len()].to_vec(),
    ));
    let empty = RollingHistories::default();
    let histories = retained.unwrap_or(&empty);
    let prior = typed_stream_prior(state, histories, compiled, &input_schema, node_id, observer)?;
    let input = {
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
        build_input_record(rows, input_schema, node_id)?
    };
    let mut update = prepare_typed_stream(compiled, &prior, &input, histories, node_id, observer)?;
    let columns = update.take_columns();
    let record = {
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::ArrowOutput));
        build_output_record(rows, columns, output_schema, node_id)?
    };
    let touched = if let Some(histories) = retained {
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::HistoryMaintenance));
        prepare_scalar_appends(rows, histories, compiled, &update, node_id, observer)?
    } else {
        PreparedHistoryUpdate::Append(Vec::new())
    };
    Ok(Some((
        record,
        Some(TypedStreamTransition::new(prior, update)),
        touched,
    )))
}

fn prepare_typed_stream(
    compiled: &CompiledRollingSpec,
    prior: &RollingKernelState,
    input: &RecordBatch,
    histories: &RollingHistories,
    node_id: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<StreamKernelUpdate> {
    let mut work = RollingWorkBatch::new(observer);
    work.add(RollingWork::NumericSerialCalls, 1);
    work.add(RollingWork::ParallelFallbackPreparedIneligible, 1);
    compiled
        .kernel_plan
        .prepare_stream_with_history(prior, input, Some(histories), node_id, observer)?
        .ok_or_else(|| {
            internal_error("typed rolling stream rows did not satisfy canonical ordering")
        })
}

/// Borrows the warm typed state or rebuilds it from retained history.
fn typed_stream_prior<'a>(
    state: Option<&'a RollingKernelState>,
    histories: &RollingHistories,
    compiled: &CompiledRollingSpec,
    input_schema: &SchemaRef,
    node_id: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<Cow<'a, RollingKernelState>> {
    if let Some(state) = state {
        return Ok(Cow::Borrowed(state));
    }
    let _stage = observer.map(|recorder| recorder.stage(RollingStage::StatePreparation));
    reconstruct_typed_state(histories, compiled, input_schema, node_id).map(Cow::Owned)
}

pub(super) fn reconstruct_typed_state(
    histories: &RollingHistories,
    compiled: &CompiledRollingSpec,
    input_schema: &SchemaRef,
    node_id: &str,
) -> Result<RollingKernelState> {
    let bootstrap = typed_bootstrap_rows(histories, compiled)?;
    let reconstructed = if bootstrap.is_empty() {
        RollingKernelState::default()
    } else {
        let schema = if compiled.state_layout_version >= ROLLING_COLUMNAR_STATE_LAYOUT_VERSION {
            Arc::new(state_v3::history_schema(input_schema, compiled))
        } else {
            Arc::clone(input_schema)
        };
        let input = build_input_record(&bootstrap, schema, node_id)?;
        compiled
            .kernel_plan
            .rebuild_history(&input, node_id)?
            .ok_or_else(|| internal_error("typed rolling restore history is not canonical"))?
    };
    seed_typed_restored_state(histories, compiled, input_schema, &reconstructed, node_id)
}

fn seed_typed_restored_state(
    histories: &RollingHistories,
    compiled: &CompiledRollingSpec,
    input_schema: &SchemaRef,
    state: &RollingKernelState,
    node_id: &str,
) -> Result<RollingKernelState> {
    if histories.by_entity.is_empty() {
        return Ok(state.clone());
    }
    let values = histories
        .by_entity
        .keys()
        .map(|entity| ewma_entity_values(entity, input_schema, compiled))
        .collect::<Result<Vec<_>>>()?;
    let seeds = histories
        .by_entity
        .values()
        .map(|entity| {
            let mut seeds = typed_recurrence_seeds(entity, compiled)?;
            seeds.resize(compiled.kernel_plan.typed_group_count(), None);
            Ok(seeds)
        })
        .collect::<Result<Vec<_>>>()?;
    let transition_counts = histories
        .by_entity
        .values()
        .map(|entity| entity.transition_count)
        .collect::<Vec<_>>();
    let nullable_schema = Arc::new(Schema::new(
        input_schema
            .fields()
            .iter()
            .map(|field| Field::new(field.name(), field.data_type().clone(), true))
            .collect::<Vec<_>>(),
    ));
    let entities = build_value_record(&values, nullable_schema, node_id)?;
    compiled
        .kernel_plan
        .seed_restored_state(state, &entities, &transition_counts, &seeds, node_id)
}

fn typed_recurrence_seeds(
    entity: &EntityRollingState,
    compiled: &CompiledRollingSpec,
) -> Result<Vec<Option<kernel::RecurrenceSeed>>> {
    compiled
        .window_groups
        .iter()
        .enumerate()
        .map(|(group_index, group)| {
            if matches!(group, CompiledWindowGroup::Cumulative { .. }) {
                return match entity.windows.get(group_index) {
                    Some(WindowState::Cumulative(state)) => {
                        Ok(Some(kernel::RecurrenceSeed::Cumulative(state.clone())))
                    }
                    _ => Err(internal_error(
                        "rolling cumulative checkpoint state mismatch",
                    )),
                };
            }
            if !matches!(group, CompiledWindowGroup::Ewma { .. }) {
                return Ok(None);
            }
            match entity.windows.get(group_index) {
                Some(WindowState::Ewma(state)) if state.valid_count > 0 => Ok(Some(
                    kernel::RecurrenceSeed::Ewma(state.valid_count, state.value),
                )),
                Some(WindowState::Ewma(_)) | None => Ok(None),
                _ => Err(internal_error("rolling EWMA checkpoint state mismatch")),
            }
        })
        .collect()
}

fn typed_bootstrap_rows(
    histories: &RollingHistories,
    compiled: &CompiledRollingSpec,
) -> Result<Vec<BufferedRow>> {
    let mut rows = histories
        .by_entity
        .values()
        .flat_map(|state| state.rows.iter())
        .map(|values| buffered_row_from_values(values.clone(), compiled))
        .collect::<Result<Vec<_>>>()?;
    rows.sort_by(|left, right| left.identity.cmp(&right.identity));
    Ok(rows)
}

fn build_input_record(
    rows: &[BufferedRow],
    schema: SchemaRef,
    node_id: &str,
) -> Result<RecordBatch> {
    let arrays = (0..schema.fields().len())
        .map(|index| {
            ScalarValue::iter_to_array(rows.iter().map(|row| row.values[index].clone())).map_err(
                |error| {
                    operator_error(
                        node_id,
                        &format!("typed rolling stream input encoding failed: {error}"),
                    )
                },
            )
        })
        .collect::<Result<Vec<_>>>()?;
    RecordBatch::try_new(schema, arrays).map_err(|error| {
        operator_error(
            node_id,
            &format!("typed rolling stream input batch is invalid: {error}"),
        )
    })
}

fn build_value_record(
    rows: &[Vec<ScalarValue>],
    schema: SchemaRef,
    node_id: &str,
) -> Result<RecordBatch> {
    let arrays = (0..schema.fields().len())
        .map(|index| {
            ScalarValue::iter_to_array(rows.iter().map(|row| row[index].clone())).map_err(|error| {
                operator_error(
                    node_id,
                    &format!("typed rolling restore entity encoding failed: {error}"),
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;
    RecordBatch::try_new(schema, arrays).map_err(|error| {
        operator_error(
            node_id,
            &format!("typed rolling restore entity batch is invalid: {error}"),
        )
    })
}

pub(super) fn recurrence_windows(
    compiled: &CompiledRollingSpec,
    seeds: impl Iterator<Item = (usize, kernel::RecurrenceSeed)>,
) -> Vec<WindowState> {
    let mut seeds = seeds.peekable();
    if seeds.peek().is_none() {
        return Vec::new();
    }
    let mut windows = fresh_windows(compiled);
    for (index, seed) in seeds {
        let Some(window) = windows.get_mut(index) else {
            break;
        };
        *window = match seed {
            kernel::RecurrenceSeed::Ewma(valid_count, value) => {
                WindowState::Ewma(EwmaAccumulator { valid_count, value })
            }
            kernel::RecurrenceSeed::Cumulative(summary) => WindowState::Cumulative(summary),
        };
    }
    windows
}
