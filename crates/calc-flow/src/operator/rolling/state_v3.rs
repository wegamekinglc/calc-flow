//! Columnar rolling checkpoint layouts v3 and v4.
//!
//! Entity keys are stored once in a deterministic dictionary. Retained
//! history stores only columns that a future rolling transition can read,
//! while unfinalized buffer rows retain every non-partition input column.
//! Layout v4 always persists entity transition counts, so a buffered entity
//! cannot hide a missing cumulative prefix behind an absent history entry.

use std::{
    collections::{BTreeMap, BTreeSet},
    io::Cursor,
    sync::Arc,
};

use datafusion::{
    arrow::{
        array::{Array, ArrayRef, BinaryArray, Float64Array, UInt8Array, UInt64Array},
        datatypes::{DataType, Field, Schema},
        ipc::{reader::FileReader, writer::FileWriter},
        record_batch::RecordBatch,
    },
    common::ScalarValue,
};

use super::{
    BufferedRow, CompiledEvaluation, CompiledRollingSpec, CompiledWindowGroup, DecodedRollingState,
    EntityRollingState, KeyValue, RollingHistories, RollingSnapshotMetadata, WindowState,
    buffered_row_from_values, ewma_entity_from_values, ewma_entity_values, internal_error,
    state_format, state_schema, typed_null, validate_segment_schema_metadata,
};
use crate::Result;

const KIND_ENTITY: u8 = 0;
const KIND_HISTORY: u8 = 1;
const KIND_BUFFER: u8 = 2;
const KIND_EWMA: u8 = 3;
const KIND_CUMULATIVE: u8 = 4;
const KIND_INDICATOR: u8 = 5;

pub(super) fn state_fields_for_layout(input_schema: &Schema, layout: u32) -> Vec<Field> {
    let mut fields = state_fields(input_schema);
    if layout >= super::ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION {
        fields.push(Field::new("_cumulative_summary", DataType::Binary, true));
    }
    if super::indicators::is_layout(layout) {
        fields.push(Field::new("_indicator_state", DataType::Binary, true));
    }
    fields
}

pub(super) fn state_fields(input_schema: &Schema) -> Vec<Field> {
    let mut fields = vec![
        Field::new("_state_kind", DataType::UInt8, false),
        Field::new("_entity_id", DataType::UInt64, false),
        Field::new("_entity_position", DataType::UInt64, true),
    ];
    fields.extend(
        input_schema
            .fields()
            .iter()
            .map(|field| Field::new(field.name(), field.data_type().clone(), true)),
    );
    fields.extend([
        Field::new("_group", DataType::UInt64, true),
        Field::new("_valid_count", DataType::UInt64, true),
        Field::new("_value", DataType::Float64, true),
    ]);
    fields
}

// The encoder keeps dictionary, history, buffer, and recurrence ordering in
// one transaction so partial state cannot escape.
// #lizard forgives
pub(super) fn encode(
    histories: &RollingHistories,
    buffer: &BTreeMap<super::RowIdentity, BufferedRow>,
    input_schema: &Schema,
    compiled: &CompiledRollingSpec,
    pipeline_fingerprint: &str,
    operator_id: &str,
) -> Result<Vec<u8>> {
    let entities = entity_dictionary(histories, buffer);
    let entity_ids = entities
        .iter()
        .enumerate()
        .map(|(index, entity)| {
            u64::try_from(index)
                .map(|index| (entity.clone(), index))
                .map_err(|_| internal_error("rolling entity ID does not fit u64"))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let projection = history_projection(compiled);
    let mut encoded = EncodedColumns::new(input_schema);

    for (entity, &entity_id) in &entity_ids {
        let transition_count = (compiled.state_layout_version
            >= super::ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION)
            .then(|| {
                histories
                    .by_entity
                    .get(entity)
                    .map_or(0, |state| state.transition_count)
            });
        encoded.push(
            KIND_ENTITY,
            entity_id,
            transition_count,
            ewma_entity_values(entity, input_schema, compiled)?,
            None,
        );
    }
    for (entity, state) in &histories.by_entity {
        let entity_id = entity_ids[entity];
        for (position, values) in state.rows.iter().enumerate() {
            let position = u64::try_from(position)
                .map_err(|_| internal_error("rolling history position does not fit u64"))?;
            encoded.push(
                KIND_HISTORY,
                entity_id,
                Some(position),
                projected_history(values, input_schema, compiled, &projection),
                None,
            );
        }
    }
    for row in buffer.values() {
        let entity_id = entity_ids[&row.identity.entity];
        encoded.push(
            KIND_BUFFER,
            entity_id,
            None,
            without_partition_values(&row.values, input_schema, compiled),
            None,
        );
    }
    for (entity, state) in &histories.by_entity {
        let entity_id = entity_ids[entity];
        for (group, window) in state.windows.iter().enumerate() {
            let WindowState::Ewma(accumulator) = window else {
                continue;
            };
            if accumulator.valid_count == 0 {
                continue;
            }
            let group = u64::try_from(group)
                .map_err(|_| internal_error("rolling EWMA group does not fit u64"))?;
            encoded.push(
                KIND_EWMA,
                entity_id,
                None,
                null_values(input_schema),
                Some((group, accumulator.valid_count, accumulator.value)),
            );
        }
    }

    encoded.push_cumulative(histories, &entity_ids, input_schema)?;
    encoded.push_indicators(histories, &entity_ids, input_schema, compiled)?;
    let schema = state_schema(input_schema, compiled, pipeline_fingerprint, operator_id);
    let record = encoded.finish(Arc::new(schema.clone()), compiled.state_layout_version)?;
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

// Header, shape, row, and reconstructed-state validation form one fail-closed
// transaction before any live operator state is installed.
// #lizard forgives
pub(super) fn decode(
    bytes: &[u8],
    input_schema: &Schema,
    compiled: &CompiledRollingSpec,
    metadata: &RollingSnapshotMetadata,
) -> Result<DecodedRollingState> {
    let reader = FileReader::try_new(Cursor::new(bytes), None)
        .map_err(|error| state_format(format!("rolling state IPC open failed: {error}")))?;
    validate_segment_schema_metadata(reader.schema().metadata(), metadata, compiled)?;
    let expected_schema = Schema::new(state_fields_for_layout(
        input_schema,
        compiled.state_layout_version,
    ));
    if reader.schema().fields() != expected_schema.fields() {
        return Err(state_format(
            "rolling columnar state fields do not match layout v3".to_owned(),
        ));
    }
    let batches = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|error| state_format(format!("rolling state IPC read failed: {error}")))?;
    let [record] = batches.try_into().map_err(|_| {
        state_format("rolling state segment must contain exactly one record batch".to_owned())
    })?;
    let width = input_schema.fields().len();
    if record.num_columns() != expected_schema.fields().len() {
        return Err(state_format(
            "rolling columnar state segment column count does not match layout v3".to_owned(),
        ));
    }
    if super::indicators::is_layout(compiled.state_layout_version) {
        return decode_record_checked(&record, input_schema, compiled, "rolling", &mut || Ok(()));
    }
    let arrays = StateArrays::new(&record, width)?;
    let projection = history_projection(compiled);
    let mut decoder = StateDecoder::new(input_schema, compiled, projection);
    for row_index in 0..record.num_rows() {
        decoder.decode_row(&record, &arrays, row_index, &mut || Ok(()))?;
    }
    decoder.finish()
}

pub(super) fn decode_record_checked(
    record: &RecordBatch,
    input_schema: &Schema,
    compiled: &CompiledRollingSpec,
    node: &str,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<DecodedRollingState> {
    check()?;
    validate_controlled_record(record, input_schema, compiled)?;
    let state = read_controlled_state(record, input_schema, compiled, node, check)?;
    check()?;
    Ok(state)
}
fn read_controlled_state(
    record: &RecordBatch,
    input_schema: &Schema,
    compiled: &CompiledRollingSpec,
    node: &str,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<DecodedRollingState> {
    let arrays = StateArrays::new(record, input_schema.fields().len())?;
    let projection = history_projection_checked(compiled, check)?;
    let mut decoder = StateDecoder::new(input_schema, compiled, projection);
    decoder.read_record(record, &arrays, node, check)?;
    decoder.finish_checked(node, check)
}

fn validate_controlled_record(
    record: &RecordBatch,
    input: &Schema,
    compiled: &CompiledRollingSpec,
) -> Result<()> {
    let columns = input.fields().len().checked_add(8);
    if !super::indicators::is_layout(compiled.state_layout_version)
        || columns != Some(record.num_columns())
    {
        return Err(state_format("invalid controlled layout5 record shape"));
    }
    Ok(())
}

fn entity_dictionary(
    histories: &RollingHistories,
    buffer: &BTreeMap<super::RowIdentity, BufferedRow>,
) -> BTreeSet<Vec<Option<KeyValue>>> {
    histories
        .by_entity
        .keys()
        .cloned()
        .chain(buffer.values().map(|row| row.identity.entity.clone()))
        .collect()
}

/// Retained history omits unused input fields. The decoder restores
/// partition values from the entity dictionary before the typed replay.
pub(super) fn history_schema(schema: &Schema, compiled: &CompiledRollingSpec) -> Schema {
    let mut retained = history_projection(compiled);
    retained.extend(compiled.partition_columns.iter().map(|column| column.index));
    let fields = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            if retained.contains(&index) || field.is_nullable() {
                Arc::clone(field)
            } else {
                Arc::new(field.as_ref().clone().with_nullable(true))
            }
        })
        .collect::<Vec<_>>();
    Schema::new_with_metadata(fields, schema.metadata().clone())
}

fn history_projection(compiled: &CompiledRollingSpec) -> BTreeSet<usize> {
    match super::state_codec::project_restore_columns(projection_columns(compiled), &mut || {
        Ok::<_, std::convert::Infallible>(())
    }) {
        Ok(projection) => projection,
        Err(never) => match never {},
    }
}
fn history_projection_checked(
    compiled: &CompiledRollingSpec,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<BTreeSet<usize>> {
    super::state_codec::project_restore_columns(projection_columns(compiled), check)
}
fn projection_columns(compiled: &CompiledRollingSpec) -> impl Iterator<Item = Option<usize>> + '_ {
    std::iter::once(Some(compiled.event_time_index))
        .chain(
            compiled
                .sequence_columns
                .iter()
                .map(|column| Some(column.index)),
        )
        .chain(compiled.outputs.iter().map(|output| {
            matches!(
                output.evaluation,
                CompiledEvaluation::Lag { .. }
                    | CompiledEvaluation::Delta { .. }
                    | CompiledEvaluation::Scan(_)
            )
            .then_some(output.input_index)
        }))
        .chain(compiled.window_groups.iter().flat_map(group_projection))
}
fn group_projection(group: &CompiledWindowGroup) -> [Option<usize>; 2] {
    match group {
        CompiledWindowGroup::Numeric { input_index, .. }
        | CompiledWindowGroup::Extrema { input_index, .. } => [Some(*input_index), None],
        CompiledWindowGroup::Pair {
            left_index,
            right_index,
            ..
        } => [Some(*left_index), Some(*right_index)],
        CompiledWindowGroup::Ewma { .. } | CompiledWindowGroup::Cumulative { .. } => [None, None],
    }
}

fn projected_history(
    values: &[ScalarValue],
    input_schema: &Schema,
    compiled: &CompiledRollingSpec,
    projection: &BTreeSet<usize>,
) -> Vec<ScalarValue> {
    input_schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            if projection.contains(&index)
                && !compiled
                    .partition_columns
                    .iter()
                    .any(|column| column.index == index)
            {
                values[index].clone()
            } else {
                typed_null(field.data_type())
            }
        })
        .collect()
}

fn without_partition_values(
    values: &[ScalarValue],
    input_schema: &Schema,
    compiled: &CompiledRollingSpec,
) -> Vec<ScalarValue> {
    input_schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| {
            if compiled
                .partition_columns
                .iter()
                .any(|column| column.index == index)
            {
                typed_null(field.data_type())
            } else {
                values[index].clone()
            }
        })
        .collect()
}

fn null_values(input_schema: &Schema) -> Vec<ScalarValue> {
    input_schema
        .fields()
        .iter()
        .map(|field| typed_null(field.data_type()))
        .collect()
}

struct EncodedColumns {
    kinds: Vec<u8>,
    entity_ids: Vec<u64>,
    positions: Vec<Option<u64>>,
    columns: Vec<Vec<ScalarValue>>,
    groups: Vec<Option<u64>>,
    counts: Vec<Option<u64>>,
    values: Vec<Option<f64>>,
    summaries: Vec<Option<Vec<u8>>>,
    indicators: Vec<Option<Vec<u8>>>,
}

impl EncodedColumns {
    fn new(input_schema: &Schema) -> Self {
        Self {
            kinds: Vec::new(),
            entity_ids: Vec::new(),
            positions: Vec::new(),
            columns: vec![Vec::new(); input_schema.fields().len()],
            groups: Vec::new(),
            counts: Vec::new(),
            values: Vec::new(),
            summaries: Vec::new(),
            indicators: Vec::new(),
        }
    }

    fn push(
        &mut self,
        kind: u8,
        entity_id: u64,
        position: Option<u64>,
        row: Vec<ScalarValue>,
        ewma: Option<(u64, u64, f64)>,
    ) {
        self.kinds.push(kind);
        self.entity_ids.push(entity_id);
        self.positions.push(position);
        for (column, value) in self.columns.iter_mut().zip(row) {
            column.push(value);
        }
        self.groups.push(ewma.map(|value| value.0));
        self.counts.push(ewma.map(|value| value.1));
        self.values.push(ewma.map(|value| value.2));
        self.summaries.push(None);
        self.indicators.push(None);
    }

    fn push_cumulative(
        &mut self,
        histories: &RollingHistories,
        entity_ids: &BTreeMap<Vec<Option<KeyValue>>, u64>,
        input_schema: &Schema,
    ) -> Result<()> {
        for (entity, state) in &histories.by_entity {
            for (group, window) in state.windows.iter().enumerate() {
                let WindowState::Cumulative(accumulator) = window else {
                    continue;
                };
                self.push(
                    KIND_CUMULATIVE,
                    entity_ids[entity],
                    Some(group as u64),
                    null_values(input_schema),
                    None,
                );
                *self
                    .summaries
                    .last_mut()
                    .ok_or_else(|| internal_error("missing summary row"))? =
                    Some(accumulator.encode()?);
            }
        }
        Ok(())
    }

    fn push_indicators(
        &mut self,
        histories: &RollingHistories,
        entities: &BTreeMap<Vec<Option<KeyValue>>, u64>,
        schema: &Schema,
        compiled: &CompiledRollingSpec,
    ) -> Result<()> {
        for (entity, state) in &histories.by_entity {
            for (index, group) in compiled.indicator_groups.iter().enumerate() {
                self.push(
                    KIND_INDICATOR,
                    entities[entity],
                    None,
                    null_values(schema),
                    None,
                );
                *self.groups.last_mut().expect("just pushed") = Some(index as u64);
                *self.indicators.last_mut().expect("just pushed") =
                    Some(group.encode(&state.indicators[index])?);
            }
        }
        Ok(())
    }

    fn finish(self, schema: Arc<Schema>, layout: u32) -> Result<RecordBatch> {
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(UInt8Array::from(self.kinds)),
            Arc::new(UInt64Array::from(self.entity_ids)),
            Arc::new(UInt64Array::from(self.positions)),
        ];
        for column in self.columns {
            arrays.push(
                ScalarValue::iter_to_array(column).map_err(|error| {
                    state_format(format!("rolling state array failed: {error}"))
                })?,
            );
        }
        arrays.extend([
            Arc::new(UInt64Array::from(self.groups)) as ArrayRef,
            Arc::new(UInt64Array::from(self.counts)) as ArrayRef,
            Arc::new(Float64Array::from(self.values)) as ArrayRef,
        ]);
        if layout >= super::ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION {
            arrays.push(Arc::new(
                self.summaries
                    .iter()
                    .map(|value| value.as_deref())
                    .collect::<BinaryArray>(),
            ));
        }
        if super::indicators::is_layout(layout) {
            arrays.push(Arc::new(
                self.indicators
                    .iter()
                    .map(|value| value.as_deref())
                    .collect::<BinaryArray>(),
            ));
        }
        RecordBatch::try_new(schema, arrays)
            .map_err(|error| state_format(format!("rolling state batch is invalid: {error}")))
    }
}

fn binary_payload(record: &RecordBatch, index: Option<usize>, row: usize) -> Result<Option<&[u8]>> {
    let Some(index) = index else {
        return Ok(None);
    };
    let values: &BinaryArray = required_array(record, index, "binary payload")?;
    Ok((!values.is_null(row)).then(|| values.value(row)))
}

struct StateArrays<'a> {
    kinds: &'a UInt8Array,
    entity_ids: &'a UInt64Array,
    positions: &'a UInt64Array,
    groups: &'a UInt64Array,
    counts: &'a UInt64Array,
    values: &'a Float64Array,
}

impl<'a> StateArrays<'a> {
    fn new(record: &'a RecordBatch, width: usize) -> Result<Self> {
        Ok(Self {
            kinds: required_array(record, 0, "kind")?,
            entity_ids: required_array(record, 1, "entity ID")?,
            positions: required_array(record, 2, "position")?,
            groups: required_array(record, width + 3, "group")?,
            counts: required_array(record, width + 4, "valid count")?,
            values: required_array(record, width + 5, "value")?,
        })
    }

    fn recurrence(&self, kind: u8, row: usize) -> Result<Option<(u64, u64, f64)>> {
        if kind != KIND_INDICATOR {
            return self.ewma(row);
        }
        if !self.counts.is_null(row) || !self.values.is_null(row) {
            return Err(state_format(
                "indicator row carries unrelated recurrence fields",
            ));
        }
        Ok(None)
    }

    fn ewma(&self, row_index: usize) -> Result<Option<(u64, u64, f64)>> {
        match (
            (!self.groups.is_null(row_index)).then(|| self.groups.value(row_index)),
            (!self.counts.is_null(row_index)).then(|| self.counts.value(row_index)),
            (!self.values.is_null(row_index)).then(|| self.values.value(row_index)),
        ) {
            (Some(group), Some(count), Some(value)) => Ok(Some((group, count, value))),
            (None, None, None) => Ok(None),
            _ => Err(state_format(
                "rolling EWMA state columns are only partially populated".to_owned(),
            )),
        }
    }
}

fn required_array<'a, T: 'static>(
    record: &'a RecordBatch,
    index: usize,
    name: &str,
) -> Result<&'a T> {
    record
        .column(index)
        .as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| state_format(format!("rolling state {name} column has the wrong type")))
}

type RowPayloads<'a> = (Option<&'a [u8]>, Option<&'a [u8]>);
#[derive(Clone, Copy)]
struct RowHeader {
    kind: u8,
    entity: u64,
    position: Option<u64>,
    ewma: Option<(u64, u64, f64)>,
}
fn reject_indicator(indicator: Option<&[u8]>) -> Result<()> {
    if indicator.is_some() {
        return Err(state_format(
            "non-indicator row carries an indicator payload",
        ));
    }
    Ok(())
}

struct StateDecoder<'a> {
    input_schema: &'a Schema,
    compiled: &'a CompiledRollingSpec,
    projection: BTreeSet<usize>,
    entities: Vec<(Vec<Option<KeyValue>>, Vec<ScalarValue>)>,
    transition_counts: Vec<u64>,
    used_entities: Vec<bool>,
    pending_entities: Vec<bool>,
    decoded: DecodedRollingState,
    last_kind: Option<u8>,
    last_history_entity: Option<u64>,
    last_buffer: Option<super::RowIdentity>,
    last_ewma: Option<(u64, u64)>,
    cumulative_groups: BTreeSet<(u64, u64)>,
    indicator_groups: BTreeSet<(u64, u64)>,
}

impl<'a> StateDecoder<'a> {
    fn new(
        input_schema: &'a Schema,
        compiled: &'a CompiledRollingSpec,
        projection: BTreeSet<usize>,
    ) -> Self {
        Self {
            input_schema,
            compiled,
            projection,
            entities: Vec::new(),
            transition_counts: Vec::new(),
            used_entities: Vec::new(),
            pending_entities: Vec::new(),
            decoded: DecodedRollingState::default(),
            last_kind: None,
            last_history_entity: None,
            last_buffer: None,
            last_ewma: None,
            cumulative_groups: BTreeSet::new(),
            indicator_groups: BTreeSet::new(),
        }
    }

    fn read_record(
        &mut self,
        record: &RecordBatch,
        arrays: &StateArrays<'_>,
        node: &str,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        for row in 0..record.num_rows() {
            check()?;
            self.decode_row(record, arrays, row, check)
                .map_err(|error| super::state_codec::layout_five_restore_error(error, node))?;
        }
        check()
    }
    fn decode_row(
        &mut self,
        record: &RecordBatch,
        arrays: &StateArrays<'_>,
        row: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let header = self.header(arrays, row)?;
        let values = self.read_values(record, row, check)?;
        let (summary, indicator) = self.payloads(record, row)?;
        match header.kind {
            KIND_INDICATOR => self.indicator_row(header, arrays, row, &values, summary, indicator),
            KIND_CUMULATIVE => self.cumulative_row(header, &values, summary, indicator),
            _ => self.ordinary_row(header, values, summary, indicator),
        }
    }
    fn header(&mut self, arrays: &StateArrays<'_>, row: usize) -> Result<RowHeader> {
        if arrays.kinds.is_null(row) || arrays.entity_ids.is_null(row) {
            return Err(state_format(
                "rolling state kind and entity ID must be non-null",
            ));
        }
        let kind = arrays.kinds.value(row);
        if self.last_kind.is_some_and(|previous| kind < previous) {
            return Err(state_format(
                "rolling columnar state rows are not ordered by kind",
            ));
        }
        self.last_kind = Some(kind);
        Ok(RowHeader {
            kind,
            entity: arrays.entity_ids.value(row),
            position: (!arrays.positions.is_null(row)).then(|| arrays.positions.value(row)),
            ewma: arrays.recurrence(kind, row)?,
        })
    }
    fn payloads<'b>(&self, record: &'b RecordBatch, row: usize) -> Result<RowPayloads<'b>> {
        let tail = self.input_schema.fields().len() + 6;
        let layout = self.compiled.state_layout_version;
        let summary = (layout >= super::ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION).then_some(tail);
        let indicator = (super::indicators::is_layout(layout)).then_some(tail + 1);
        Ok((
            binary_payload(record, summary, row)?,
            binary_payload(record, indicator, row)?,
        ))
    }
    fn indicator_row(
        &mut self,
        header: RowHeader,
        arrays: &StateArrays<'_>,
        row: usize,
        values: &[ScalarValue],
        summary: Option<&[u8]>,
        indicator: Option<&[u8]>,
    ) -> Result<()> {
        if header.position.is_some()
            || summary.is_some()
            || values.iter().any(|value| !value.is_null())
        {
            return Err(state_format(
                "indicator row carries unrelated input/summary fields",
            ));
        }
        let group = (!arrays.groups.is_null(row)).then(|| arrays.groups.value(row));
        self.decode_indicator(header.entity, group, indicator)
    }
    fn cumulative_row(
        &mut self,
        header: RowHeader,
        values: &[ScalarValue],
        summary: Option<&[u8]>,
        indicator: Option<&[u8]>,
    ) -> Result<()> {
        reject_indicator(indicator)?;
        if header.ewma.is_some() || values.iter().any(|value| !value.is_null()) {
            return Err(state_format("cumulative row contains unrelated values"));
        }
        self.decode_cumulative(header.entity, header.position, summary)
    }
    fn ordinary_row(
        &mut self,
        header: RowHeader,
        values: Vec<ScalarValue>,
        summary: Option<&[u8]>,
        indicator: Option<&[u8]>,
    ) -> Result<()> {
        reject_indicator(indicator)?;
        if summary.is_some() {
            return Err(state_format("non-cumulative row contains a summary"));
        }
        let RowHeader {
            kind,
            entity,
            position,
            ewma,
        } = header;
        match kind {
            KIND_ENTITY => self.decode_entity(entity, position, ewma, values),
            KIND_HISTORY => self.decode_history(entity, position, ewma, values),
            KIND_BUFFER => self.decode_buffer(entity, position, ewma, values),
            KIND_EWMA => self.decode_ewma(entity, position, ewma, &values),
            other => Err(state_format(format!(
                "rolling state segment contains unknown row kind {other}"
            ))),
        }
    }

    fn read_values(
        &self,
        record: &RecordBatch,
        row: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<ScalarValue>> {
        self.input_schema
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                check()?;
                if self.compiled.indicator_groups.is_empty() {
                    ScalarValue::try_from_array(record.column(index + 3), row).map_err(|error| {
                        state_format(format!("rolling state row could not be read: {error}"))
                    })
                } else {
                    super::indicators::materialize::read_scalar_as(
                        record.column(index + 3).as_ref(),
                        row,
                        field.data_type(),
                        "rolling checkpoint",
                        check,
                    )
                }
            })
            .collect()
    }

    fn decode_entity(
        &mut self,
        entity_id: u64,
        position: Option<u64>,
        ewma: Option<(u64, u64, f64)>,
        values: Vec<ScalarValue>,
    ) -> Result<()> {
        if ewma.is_some() {
            return Err(state_format(
                "rolling entity dictionary row carries state payload".to_owned(),
            ));
        }
        let transition_count = self.entity_transition_count(position)?;
        let entity = ewma_entity_from_values(&values, self.compiled)?;
        self.validate_entity_identity(entity_id, &entity)?;
        self.entities.push((entity, values));
        self.transition_counts.push(transition_count);
        self.used_entities.push(false);
        self.pending_entities.push(false);
        Ok(())
    }

    fn entity_transition_count(&self, position: Option<u64>) -> Result<u64> {
        if self.compiled.state_layout_version >= super::ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION {
            return position.ok_or_else(|| {
                state_format(
                    "layout_v4 rolling entity row is missing its transition count".to_owned(),
                )
            });
        }
        if position.is_some() {
            return Err(state_format(
                "rolling entity row carries an unexpected transition count".to_owned(),
            ));
        }
        Ok(0)
    }

    fn validate_entity_identity(&self, entity_id: u64, entity: &[Option<KeyValue>]) -> Result<()> {
        if usize::try_from(entity_id).ok() != Some(self.entities.len()) {
            return Err(state_format(
                "rolling entity dictionary IDs are not contiguous".to_owned(),
            ));
        }
        if self
            .entities
            .last()
            .is_some_and(|(previous, _)| previous.as_slice() >= entity)
        {
            return Err(state_format(
                "rolling entity dictionary is not in canonical key order".to_owned(),
            ));
        }
        Ok(())
    }

    // Projection, identity, ordering, and position are one row invariant.
    // #lizard forgives
    fn decode_history(
        &mut self,
        entity_id: u64,
        position: Option<u64>,
        ewma: Option<(u64, u64, f64)>,
        mut values: Vec<ScalarValue>,
    ) -> Result<()> {
        if ewma.is_some() {
            return Err(state_format(
                "rolling history row carries EWMA state".to_owned(),
            ));
        }
        let position = position.ok_or_else(|| {
            state_format("rolling history row is missing its position".to_owned())
        })?;
        self.validate_history_projection(&values)?;
        let (entity, dictionary_values) = self.entity(entity_id)?.clone();
        install_partition_values(&mut values, &dictionary_values, self.compiled);
        let row = buffered_row_from_values(values, self.compiled)?;
        if row.identity.entity != entity {
            return Err(state_format(
                "rolling history entity does not match its dictionary ID".to_owned(),
            ));
        }
        if self
            .last_history_entity
            .is_some_and(|previous| entity_id < previous)
        {
            return Err(state_format(
                "rolling history rows are not ordered by entity ID".to_owned(),
            ));
        }
        self.last_history_entity = Some(entity_id);
        let state = self.decoded.histories.by_entity.entry(entity).or_default();
        if u64::try_from(state.rows.len()).ok() != Some(position) {
            return Err(state_format(
                "rolling history positions are not contiguous".to_owned(),
            ));
        }
        state.rows.push_back(row.values);
        self.mark_used(entity_id)?;
        Ok(())
    }

    fn decode_buffer(
        &mut self,
        entity_id: u64,
        position: Option<u64>,
        ewma: Option<(u64, u64, f64)>,
        values: Vec<ScalarValue>,
    ) -> Result<()> {
        if position.is_some() || ewma.is_some() {
            return Err(state_format(
                "rolling buffer row carries history or EWMA state",
            ));
        }
        let row = self.buffer_row(entity_id, values)?;
        self.stage_buffer_row(entity_id, row)
    }

    fn buffer_row(&self, entity_id: u64, mut values: Vec<ScalarValue>) -> Result<BufferedRow> {
        self.validate_partition_nulls(&values)?;
        let (entity, dictionary_values) = self.entity(entity_id)?;
        install_partition_values(&mut values, dictionary_values, self.compiled);
        let row = buffered_row_from_values(values, self.compiled)?;
        if row.identity.entity != *entity {
            return Err(state_format(
                "rolling buffer entity does not match its dictionary ID",
            ));
        }
        Ok(row)
    }

    fn stage_buffer_row(&mut self, entity_id: u64, row: BufferedRow) -> Result<()> {
        if self
            .last_buffer
            .as_ref()
            .is_some_and(|previous| previous >= &row.identity)
        {
            return Err(state_format(
                "rolling buffer rows are not in canonical identity order",
            ));
        }
        self.validate_pending_row(&row.values)?;
        self.last_buffer = Some(row.identity.clone());
        if self
            .decoded
            .buffer
            .insert(row.identity.clone(), row)
            .is_some()
        {
            return Err(state_format(
                "rolling state segment contains a duplicate buffered identity",
            ));
        }
        self.mark_pending(entity_id)
    }

    fn mark_pending(&mut self, entity_id: u64) -> Result<()> {
        let index =
            usize::try_from(entity_id).map_err(|_| state_format("invalid pending entity ID"))?;
        *self
            .pending_entities
            .get_mut(index)
            .ok_or_else(|| state_format("unknown pending entity ID"))? = true;
        self.mark_used(entity_id)
    }

    // EWMA payload, ordering, group type, and uniqueness are one invariant.
    // #lizard forgives
    fn decode_ewma(
        &mut self,
        entity_id: u64,
        position: Option<u64>,
        ewma: Option<(u64, u64, f64)>,
        values: &[ScalarValue],
    ) -> Result<()> {
        if position.is_some() || values.iter().any(|value| !value.is_null()) {
            return Err(state_format(
                "rolling EWMA row carries history or input values".to_owned(),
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
        if self
            .last_ewma
            .is_some_and(|previous| previous >= (entity_id, group))
        {
            return Err(state_format(
                "rolling EWMA rows are not ordered by entity and group".to_owned(),
            ));
        }
        self.last_ewma = Some((entity_id, group));
        let group_index = usize::try_from(group)
            .map_err(|_| state_format("rolling EWMA group does not fit usize".to_owned()))?;
        if !matches!(
            self.compiled.window_groups.get(group_index),
            Some(CompiledWindowGroup::Ewma { .. })
        ) {
            return Err(state_format(
                "rolling EWMA row references a non-EWMA group".to_owned(),
            ));
        }
        let entity = self.entity(entity_id)?.0.clone();
        let state = self
            .decoded
            .histories
            .by_entity
            .entry(entity)
            .or_insert_with(|| EntityRollingState::fresh(self.compiled));
        if state.windows.is_empty() {
            state.windows = super::fresh_windows(self.compiled);
        }
        let WindowState::Ewma(accumulator) = &mut state.windows[group_index] else {
            return Err(internal_error("validated EWMA group has the wrong state"));
        };
        if accumulator.valid_count != 0 {
            return Err(state_format(
                "rolling state contains a duplicate EWMA accumulator".to_owned(),
            ));
        }
        *accumulator = super::EwmaAccumulator { valid_count, value };
        self.mark_used(entity_id)?;
        Ok(())
    }

    fn decode_cumulative(
        &mut self,
        entity_id: u64,
        group: Option<u64>,
        payload: Option<&[u8]>,
    ) -> Result<()> {
        let (group, payload) = self.cumulative_row_payload(entity_id, group, payload)?;
        let (group_index, accumulator) = self.decode_cumulative_summary(group, payload)?;
        let entity = self.entity(entity_id)?.0.clone();
        let state = self
            .decoded
            .histories
            .by_entity
            .entry(entity)
            .or_insert_with(|| EntityRollingState::fresh(self.compiled));
        if state.windows.is_empty() {
            state.windows = super::fresh_windows(self.compiled);
        }
        state.windows[group_index] = WindowState::Cumulative(accumulator);
        self.cumulative_groups.insert((entity_id, group));
        self.mark_used(entity_id)
    }

    fn cumulative_row_payload<'b>(
        &self,
        entity_id: u64,
        group: Option<u64>,
        payload: Option<&'b [u8]>,
    ) -> Result<(u64, &'b [u8])> {
        if self.compiled.state_layout_version < super::ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION {
            return Err(state_format("cumulative row requires layout 4".to_owned()));
        }
        let group = group.ok_or_else(|| state_format("missing cumulative group".to_owned()))?;
        let payload =
            payload.ok_or_else(|| state_format("missing cumulative summary".to_owned()))?;
        if self
            .cumulative_groups
            .last()
            .is_some_and(|previous| *previous >= (entity_id, group))
        {
            return Err(state_format(
                "cumulative rows are not ordered and unique".to_owned(),
            ));
        }
        Ok((group, payload))
    }

    fn decode_cumulative_summary(
        &self,
        group: u64,
        payload: &[u8],
    ) -> Result<(usize, super::CumulativeAccumulator)> {
        let group_index = usize::try_from(group)
            .map_err(|_| state_format("invalid cumulative group".to_owned()))?;
        let Some(CompiledWindowGroup::Cumulative {
            input_index,
            statistic,
        }) = self.compiled.window_groups.get(group_index)
        else {
            return Err(state_format(
                "cumulative row references a different group type".to_owned(),
            ));
        };
        let accumulator = super::CumulativeAccumulator::decode_for_layout(
            payload,
            *statistic,
            self.input_schema.field(*input_index).data_type(),
            self.compiled.state_layout_version,
        )?;
        Ok((group_index, accumulator))
    }

    fn decode_indicator(
        &mut self,
        entity_id: u64,
        group: Option<u64>,
        payload: Option<&[u8]>,
    ) -> Result<()> {
        let (group, index) = self.indicator_identity(entity_id, group)?;
        let payload = payload.ok_or_else(|| state_format("missing indicator payload"))?;
        let (entity, indicator) = self.indicator_payload(entity_id, index, payload)?;
        self.install_indicator(entity, index, indicator);
        self.indicator_groups.insert((entity_id, group));
        self.mark_used(entity_id)
    }

    fn indicator_identity(&self, entity_id: u64, group: Option<u64>) -> Result<(u64, usize)> {
        let group = group.ok_or_else(|| state_format("missing indicator group"))?;
        if self
            .indicator_groups
            .last()
            .is_some_and(|previous| *previous >= (entity_id, group))
        {
            return Err(state_format("indicator rows must be ordered and unique"));
        }
        let index = usize::try_from(group).map_err(|_| state_format("invalid indicator group"))?;
        Ok((group, index))
    }

    fn indicator_payload(
        &self,
        entity_id: u64,
        index: usize,
        payload: &[u8],
    ) -> Result<(Vec<Option<KeyValue>>, super::indicators::State)> {
        let declaration = self
            .compiled
            .indicator_groups
            .get(index)
            .ok_or_else(|| state_format("unknown indicator group"))?;
        let entity = self.entity(entity_id)?.0.clone();
        let entity_index =
            usize::try_from(entity_id).map_err(|_| state_format("invalid indicator entity ID"))?;
        let count = self.transition_counts[entity_index];
        if count == 0 {
            return Err(state_format(
                "buffer-only entity must not carry indicator state",
            ));
        }
        Ok((entity, declaration.decode(payload, count)?))
    }

    fn install_indicator(
        &mut self,
        entity: Vec<Option<KeyValue>>,
        index: usize,
        indicator: super::indicators::State,
    ) {
        let state = self
            .decoded
            .histories
            .by_entity
            .entry(entity)
            .or_insert_with(|| EntityRollingState::fresh(self.compiled));
        if state.indicators.is_empty() {
            state.indicators = self
                .compiled
                .indicator_groups
                .iter()
                .map(super::indicators::Group::fresh)
                .collect();
        }
        state.indicators[index] = indicator;
    }

    fn entity(&self, entity_id: u64) -> Result<&(Vec<Option<KeyValue>>, Vec<ScalarValue>)> {
        usize::try_from(entity_id)
            .ok()
            .and_then(|index| self.entities.get(index))
            .ok_or_else(|| {
                state_format("rolling state row references an unknown entity ID".to_owned())
            })
    }

    fn mark_used(&mut self, entity_id: u64) -> Result<()> {
        let index = usize::try_from(entity_id)
            .map_err(|_| state_format("rolling entity ID does not fit usize".to_owned()))?;
        let used = self.used_entities.get_mut(index).ok_or_else(|| {
            state_format("rolling state row references an unknown entity ID".to_owned())
        })?;
        *used = true;
        Ok(())
    }

    fn validate_partition_nulls(&self, values: &[ScalarValue]) -> Result<()> {
        if self
            .compiled
            .partition_columns
            .iter()
            .any(|column| !values[column.index].is_null())
        {
            return Err(state_format(
                "rolling state row repeats an entity dictionary value".to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_history_projection(&self, values: &[ScalarValue]) -> Result<()> {
        self.validate_partition_nulls(values)?;
        if values.iter().enumerate().any(|(index, value)| {
            !self.projection.contains(&index)
                && !self
                    .compiled
                    .partition_columns
                    .iter()
                    .any(|column| column.index == index)
                && !value.is_null()
        }) {
            return Err(state_format(
                "rolling history row populates an unprojected column".to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_pending_row(&self, values: &[ScalarValue]) -> Result<()> {
        if super::indicators::is_layout(self.compiled.state_layout_version) {
            super::indicators::validate_row(
                &self.compiled.indicator_groups,
                values,
                "rolling checkpoint",
                super::indicators::Coordinate::PendingRow(self.decoded.buffer.len()),
            )
            .map_err(|error| {
                state_format(format!(
                    "rolling pending state violates input-domain admission: {error}"
                ))
            })?;
        }
        Ok(())
    }

    fn validate_buffer_only_entities(&self, check: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        if !super::indicators::is_layout(self.compiled.state_layout_version) {
            return Ok(());
        }
        for (index, (entity, _)) in self.entities.iter().enumerate() {
            check()?;
            if self.transition_counts[index] == 0 {
                self.validate_zero_count_entity(index, entity)?;
            }
        }
        Ok(())
    }

    fn validate_zero_count_entity(&self, index: usize, entity: &[Option<KeyValue>]) -> Result<()> {
        if !self.pending_entities[index] || self.decoded.histories.by_entity.contains_key(entity) {
            return Err(state_format(
                "layout5 zero-count entity requires actual pending rows and no finalized history or window records",
            ));
        }
        Ok(())
    }

    fn validate_indicator_inventory(&self, check: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        for (entity, &count) in self.transition_counts.iter().enumerate() {
            check()?;
            for group in 0..self.compiled.indicator_groups.len() {
                check()?;
                let present = self
                    .indicator_groups
                    .contains(&(entity as u64, group as u64));
                if present != (count > 0) {
                    return Err(state_format(
                        "rolling indicator inventory does not match entity transition counts"
                            .to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn validate_used_entities(&self, check: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        for used in &self.used_entities {
            check()?;
            if !used {
                return Err(state_format(
                    "rolling entity dictionary contains an unused entry",
                ));
            }
        }
        Ok(())
    }
    fn install_transition_counts(&mut self, check: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        for ((entity, _), transition_count) in self.entities.iter().zip(&self.transition_counts) {
            check()?;
            if let Some(state) = self.decoded.histories.by_entity.get_mut(entity) {
                state.transition_count = *transition_count;
            } else if *transition_count != 0 {
                return Err(state_format(
                    "rolling entity transition count has no retained state",
                ));
            }
        }
        Ok(())
    }
    fn validate_cumulative_inventory(&self, check: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        for (entity_id, (entity, _)) in self.entities.iter().enumerate() {
            check()?;
            if self.decoded.histories.by_entity.contains_key(entity) {
                self.validate_cumulative_entity(entity_id, check)?;
            }
        }
        Ok(())
    }
    fn validate_cumulative_entity(
        &self,
        entity: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        for (group, declaration) in self.compiled.window_groups.iter().enumerate() {
            check()?;
            if matches!(declaration, CompiledWindowGroup::Cumulative { .. })
                && !self
                    .cumulative_groups
                    .contains(&(entity as u64, group as u64))
            {
                return Err(state_format("entity is missing a cumulative summary"));
            }
        }
        Ok(())
    }
    fn prepare_inventory_checked(&mut self, check: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        self.validate_buffer_only_entities(check)?;
        self.validate_used_entities(check)?;
        self.install_transition_counts(check)?;
        self.validate_cumulative_inventory(check)?;
        self.validate_indicator_inventory(check)
    }
    fn finish(self) -> Result<DecodedRollingState> {
        self.finish_checked("rolling", &mut || Ok(()))
    }
    fn finish_checked(
        mut self,
        node: &str,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<DecodedRollingState> {
        check()?;
        self.prepare_inventory_checked(check)?;
        super::state_codec::validate_decoded_state_checked(&self.decoded, self.compiled, check)?;
        super::state_codec::rebuild_windows_checked(
            &mut self.decoded.histories,
            self.compiled,
            node,
            check,
        )?;
        check()?;
        Ok(self.decoded)
    }
}

fn install_partition_values(
    values: &mut [ScalarValue],
    dictionary_values: &[ScalarValue],
    compiled: &CompiledRollingSpec,
) {
    for column in &compiled.partition_columns {
        values[column.index] = dictionary_values[column.index].clone();
    }
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::datatypes::TimeUnit;
    use serde_json::{Value, json};

    use super::*;
    use crate::operator::rolling::{RollingSpec, compile_spec};

    fn input_schema() -> Schema {
        Schema::new(vec![
            Field::new(
                "event_time",
                DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
                false,
            ),
            Field::new("symbol", DataType::Utf8, false),
            Field::new("sequence", DataType::UInt64, false),
            Field::new("price", DataType::Float64, true),
            Field::new("label", DataType::Utf8, true),
        ])
    }

    fn compiled(output: &Value) -> CompiledRollingSpec {
        let state_layout_version = if output["kind"]
            .as_str()
            .is_some_and(|kind| kind.starts_with("cumulative_"))
        {
            4
        } else if output["kind"] == "ewma" {
            2
        } else {
            1
        };
        let document = json!({
            "configuration_version": 1,
            "state_layout_version": state_layout_version,
            "partition_by": ["symbol"],
            "event_time": "event_time",
            "sequence_by": ["sequence"],
            "outputs": [output],
            "allowed_lateness_micros": 0,
            "late_policy": {"kind": "error", "scope": "envelope"},
            "value_policy": "stateful_numeric_v1"
        });
        let spec: RollingSpec = serde_json::from_value(document).unwrap();
        compile_spec(&spec, &input_schema()).unwrap()
    }

    fn mean_compiled() -> CompiledRollingSpec {
        compiled(&json!({
            "kind": "mean",
            "primitive_version": 1,
            "input": "price",
            "output": "mean_price",
            "frame": {"kind": "rows", "size": 2},
            "min_periods": 1
        }))
    }

    #[test]
    fn replay_schema_relaxes_only_omitted_history_fields() {
        let mut schema = input_schema();
        schema.fields = schema
            .fields()
            .iter()
            .map(|field| Arc::new(field.as_ref().clone().with_nullable(false)))
            .collect();
        schema.metadata.insert("origin", "feed");
        let replay = history_schema(&schema, &mean_compiled());
        assert_eq!(replay.metadata(), schema.metadata());
        for index in 0..4 {
            assert_eq!(replay.field(index), schema.field(index));
        }
        assert!(replay.field(4).is_nullable());
        assert!(!schema.field(4).is_nullable());
    }

    fn ewma_compiled() -> CompiledRollingSpec {
        compiled(&json!({
            "kind": "ewma",
            "primitive_version": 1,
            "input": "price",
            "output": "ema_price",
            "span": 3,
            "min_periods": 1
        }))
    }

    fn entity_values(symbol: &str) -> Vec<ScalarValue> {
        vec![
            ScalarValue::TimestampMicrosecond(None, Some(Arc::from("UTC"))),
            ScalarValue::Utf8(Some(symbol.to_owned())),
            ScalarValue::UInt64(None),
            ScalarValue::Float64(None),
            ScalarValue::Utf8(None),
        ]
    }

    fn row_values(event_time: i64, sequence: u64, price: f64) -> Vec<ScalarValue> {
        vec![
            ScalarValue::TimestampMicrosecond(Some(event_time), Some(Arc::from("UTC"))),
            ScalarValue::Utf8(None),
            ScalarValue::UInt64(Some(sequence)),
            ScalarValue::Float64(Some(price)),
            ScalarValue::Utf8(None),
        ]
    }

    fn decoder<'a>(schema: &'a Schema, compiled: &'a CompiledRollingSpec) -> StateDecoder<'a> {
        StateDecoder::new(schema, compiled, history_projection(compiled))
    }

    #[test]
    fn test_controlled_layout_five_decoder_binds_expected_metadata_and_cancels() {
        let schema = input_schema();
        let spec = serde_json::from_value(json!({
            "configuration_version":1,"state_layout_version":5,
            "partition_by":["symbol"],"event_time":"event_time","sequence_by":["sequence"],
            "outputs":[{"kind":"rsi","primitive_version":1,"input":"price","output":"rsi","period":2}],
            "allowed_lateness_micros":0,"late_policy":{"kind":"error","scope":"envelope"},
            "value_policy":"stateful_numeric_v1"
        })).unwrap();
        let compiled = compile_spec(&spec, &schema).unwrap();
        let mut values = row_values(1, 1, 2.0);
        values[1] = ScalarValue::Utf8(Some("a".into()));
        let row = buffered_row_from_values(values, &compiled).unwrap();
        let buffer = BTreeMap::from([(row.identity.clone(), row)]);
        let encoded = encode(
            &RollingHistories::default(),
            &buffer,
            &schema,
            &compiled,
            "graph",
            "features",
        )
        .unwrap();
        let mut reader = FileReader::try_new(Cursor::new(encoded), None).unwrap();
        let record = reader.next().unwrap().unwrap();
        let decoded =
            decode_record_checked(&record, &schema, &compiled, "features", &mut || Ok(())).unwrap();
        let ScalarValue::TimestampMicrosecond(_, Some(actual)) =
            &decoded.buffer.values().next().unwrap().values[0]
        else {
            panic!("timestamp")
        };
        let DataType::Timestamp(_, Some(expected)) = schema.field(0).data_type() else {
            panic!("timestamp")
        };
        assert!(Arc::ptr_eq(actual, expected));
        let mut calls = 0;
        let error = decode_record_checked(&record, &schema, &compiled, "features", &mut || {
            calls += 1;
            if calls == 3 {
                Err(crate::CalcFlowError::Cancelled {
                    run_id: "decode".into(),
                })
            } else {
                Ok(())
            }
        })
        .err()
        .unwrap();
        assert!(matches!(error, crate::CalcFlowError::Cancelled { run_id } if run_id == "decode"));
    }

    #[test]
    fn test_cumulative_rows_require_complete_unique_group_summaries() {
        let schema = input_schema();
        let compiled = compiled(&json!({
            "kind": "cumulative_sum", "primitive_version": 1,
            "input": "price", "output": "total", "min_periods": 1
        }));
        let mut state = decoder(&schema, &compiled);
        assert!(
            state
                .decode_entity(0, None, None, entity_values("a"))
                .is_err()
        );
        state
            .decode_entity(0, Some(1), None, entity_values("a"))
            .unwrap();
        let mut accumulator = super::super::CumulativeAccumulator::default();
        accumulator
            .add(
                &ScalarValue::Float64(Some(2.0)),
                super::super::Statistic::Sum,
                "test",
            )
            .unwrap();
        let bytes = accumulator.encode().unwrap();
        assert!(state.decode_cumulative(0, Some(0), None).is_err());
        assert!(state.decode_cumulative(0, Some(1), Some(&bytes)).is_err());
        assert!(state.decode_cumulative(1, Some(0), Some(&bytes)).is_err());
        state.decode_cumulative(0, Some(0), Some(&bytes)).unwrap();
        assert!(state.decode_cumulative(0, Some(0), Some(&bytes)).is_err());
        let decoded = state.finish().unwrap();
        assert_eq!(decoded.histories.by_entity.len(), 1);

        let mut missing = decoder(&schema, &compiled);
        missing
            .decode_entity(0, Some(1), None, entity_values("a"))
            .unwrap();
        let entity = missing.entity(0).unwrap().0.clone();
        missing
            .decoded
            .histories
            .by_entity
            .insert(entity, EntityRollingState::fresh(&compiled));
        missing.mark_used(0).unwrap();
        assert!(missing.finish().is_err());
        let old = mean_compiled();
        let mut old_state = decoder(&schema, &old);
        old_state
            .decode_entity(0, None, None, entity_values("a"))
            .unwrap();
        assert!(
            old_state
                .decode_cumulative(0, Some(0), Some(&bytes))
                .is_err()
        );
    }

    #[test]
    fn entity_dictionary_is_fail_closed_and_layout_aware() {
        let schema = input_schema();
        let stable = mean_compiled();
        let mut state = decoder(&schema, &stable);
        state
            .decode_entity(0, None, None, entity_values("b"))
            .unwrap();
        assert!(
            state
                .decode_entity(1, None, None, entity_values("a"))
                .is_err()
        );

        let mut noncontiguous = decoder(&schema, &stable);
        assert!(
            noncontiguous
                .decode_entity(1, None, None, entity_values("a"))
                .is_err()
        );
        let mut payload = decoder(&schema, &stable);
        assert!(
            payload
                .decode_entity(0, None, Some((0, 1, 1.0)), entity_values("a"))
                .is_err()
        );
        let mut stable_position = decoder(&schema, &stable);
        assert!(
            stable_position
                .decode_entity(0, Some(1), None, entity_values("a"))
                .is_err()
        );

        let cumulative = compiled(&json!({
            "kind": "cumulative_sum", "primitive_version": 1,
            "input": "price", "output": "total", "min_periods": 1
        }));
        let mut missing_count = decoder(&schema, &cumulative);
        assert!(
            missing_count
                .decode_entity(0, None, None, entity_values("a"))
                .is_err()
        );
        missing_count
            .decode_entity(0, Some(64), None, entity_values("a"))
            .unwrap();
        assert!(missing_count.finish().is_err());
    }

    #[test]
    fn history_rows_validate_projection_identity_order_and_position() {
        let schema = input_schema();
        let compiled = mean_compiled();
        let mut missing_position = decoder(&schema, &compiled);
        missing_position
            .decode_entity(0, None, None, entity_values("a"))
            .unwrap();
        assert!(
            missing_position
                .decode_history(0, None, None, row_values(1, 1, 10.0))
                .is_err()
        );
        assert!(
            missing_position
                .decode_history(0, Some(0), Some((0, 1, 1.0)), row_values(1, 1, 10.0))
                .is_err()
        );

        let mut invalid_projection = decoder(&schema, &compiled);
        invalid_projection
            .decode_entity(0, None, None, entity_values("a"))
            .unwrap();
        let mut repeated_partition = row_values(1, 1, 10.0);
        repeated_partition[1] = ScalarValue::Utf8(Some("a".to_owned()));
        assert!(
            invalid_projection
                .decode_history(0, Some(0), None, repeated_partition)
                .is_err()
        );
        let mut unprojected = row_values(1, 1, 10.0);
        unprojected[4] = ScalarValue::Utf8(Some("unexpected".to_owned()));
        assert!(
            invalid_projection
                .decode_history(0, Some(0), None, unprojected)
                .is_err()
        );
        assert!(
            invalid_projection
                .decode_history(1, Some(0), None, row_values(1, 1, 10.0))
                .is_err()
        );

        let mut positions = decoder(&schema, &compiled);
        positions
            .decode_entity(0, None, None, entity_values("a"))
            .unwrap();
        positions
            .decode_history(0, Some(0), None, row_values(1, 1, 10.0))
            .unwrap();
        assert!(
            positions
                .decode_history(0, Some(2), None, row_values(2, 2, 20.0))
                .is_err()
        );

        let mut entity_order = decoder(&schema, &compiled);
        entity_order
            .decode_entity(0, None, None, entity_values("a"))
            .unwrap();
        entity_order
            .decode_entity(1, None, None, entity_values("b"))
            .unwrap();
        entity_order
            .decode_history(1, Some(0), None, row_values(2, 1, 20.0))
            .unwrap();
        assert!(
            entity_order
                .decode_history(0, Some(0), None, row_values(1, 1, 10.0))
                .is_err()
        );
    }

    #[test]
    fn buffer_rows_validate_payload_partition_and_canonical_identity() {
        let schema = input_schema();
        let compiled = mean_compiled();
        let mut state = decoder(&schema, &compiled);
        state
            .decode_entity(0, None, None, entity_values("a"))
            .unwrap();
        assert!(
            state
                .decode_buffer(0, Some(0), None, row_values(1, 1, 10.0))
                .is_err()
        );
        assert!(
            state
                .decode_buffer(0, None, Some((0, 1, 1.0)), row_values(1, 1, 10.0))
                .is_err()
        );
        let mut repeated_partition = row_values(1, 1, 10.0);
        repeated_partition[1] = ScalarValue::Utf8(Some("a".to_owned()));
        assert!(
            state
                .decode_buffer(0, None, None, repeated_partition)
                .is_err()
        );
        assert!(
            state
                .decode_buffer(1, None, None, row_values(1, 1, 10.0))
                .is_err()
        );

        state
            .decode_buffer(0, None, None, row_values(2, 2, 20.0))
            .unwrap();
        assert!(
            state
                .decode_buffer(0, None, None, row_values(1, 1, 10.0))
                .is_err()
        );
        assert_eq!(state.finish().unwrap().buffer.len(), 1);
    }

    #[test]
    fn ewma_rows_validate_shape_group_order_and_uniqueness() {
        let schema = input_schema();
        let compiled = ewma_compiled();
        let nulls = null_values(&schema);
        let mut state = decoder(&schema, &compiled);
        state
            .decode_entity(0, None, None, entity_values("a"))
            .unwrap();
        assert!(state.decode_ewma(0, None, None, &nulls).is_err());
        assert!(
            state
                .decode_ewma(0, None, Some((0, 0, 1.0)), &nulls)
                .is_err()
        );
        assert!(
            state
                .decode_ewma(0, Some(0), Some((0, 1, 1.0)), &nulls)
                .is_err()
        );
        assert!(
            state
                .decode_ewma(0, None, Some((1, 1, 1.0)), &nulls)
                .is_err()
        );
        let mut populated = nulls.clone();
        populated[3] = ScalarValue::Float64(Some(1.0));
        assert!(
            state
                .decode_ewma(0, None, Some((0, 1, 1.0)), &populated)
                .is_err()
        );

        state.last_ewma = None;
        state
            .decode_ewma(0, None, Some((0, 2, 12.5)), &nulls)
            .unwrap();
        assert!(
            state
                .decode_ewma(0, None, Some((0, 2, 12.5)), &nulls)
                .is_err()
        );
        state.last_ewma = None;
        assert!(
            state
                .decode_ewma(0, None, Some((0, 2, 12.5)), &nulls)
                .is_err()
        );
        let decoded = state.finish().unwrap();
        assert_eq!(decoded.histories.by_entity.len(), 1);
    }

    #[test]
    fn row_decoder_rejects_null_keys_unknown_kind_and_partial_ewma_payload() {
        let input_schema = input_schema();
        let compiled = mean_compiled();
        let schema = Arc::new(Schema::new(state_fields(&input_schema)));
        let mut columns = EncodedColumns::new(&input_schema);
        columns.push(99, 0, None, entity_values("a"), None);
        let record = columns
            .finish(schema, super::super::ROLLING_COLUMNAR_STATE_LAYOUT_VERSION)
            .unwrap();
        let arrays = StateArrays::new(&record, input_schema.fields().len()).unwrap();
        let mut state = decoder(&input_schema, &compiled);
        assert!(
            state
                .decode_row(&record, &arrays, 0, &mut || Ok(()))
                .is_err()
        );

        let groups = UInt64Array::from(vec![Some(0)]);
        let counts = UInt64Array::from(vec![None]);
        let values = Float64Array::from(vec![Some(1.0)]);
        let partial = StateArrays {
            kinds: arrays.kinds,
            entity_ids: arrays.entity_ids,
            positions: arrays.positions,
            groups: &groups,
            counts: &counts,
            values: &values,
        };
        assert!(partial.ewma(0).is_err());

        let kinds = UInt8Array::from(vec![None]);
        let ids = UInt64Array::from(vec![Some(0)]);
        let null_keys = StateArrays {
            kinds: &kinds,
            entity_ids: &ids,
            positions: arrays.positions,
            groups: arrays.groups,
            counts: arrays.counts,
            values: arrays.values,
        };
        assert!(
            state
                .decode_row(&record, &null_keys, 0, &mut || Ok(()))
                .is_err()
        );
    }
}
