//! Table adapters for the shared native indicator transitions.

mod capture;
mod cells;
pub(super) use capture::Capture;
mod codec;
mod macd;
use macd::MacdGroup;
mod encoded_output;
mod ipc_encode_plan;
mod math_requirements;
pub(super) use cells::{ComputedCells, compute as compute_cells};
mod chunk_requirements;
pub(super) mod controlled;
mod finalization;
mod finite;
mod footprint;
mod footprint_state;
mod input;
pub(super) mod ipc_preflight;
pub(super) mod materialize;
mod native;
mod numeric_diagnostic;
pub(super) use numeric_diagnostic::Coordinate;
pub(super) use numeric_diagnostic::numeric_error;
mod prefix;
mod resources;
mod scalar_materialization_plan;
mod scalar_output_plan;
mod state_record;
mod state_schema_requirements;
pub(super) use resources::Resources;
mod storage;
pub(super) use storage::StateOwner;

pub(super) fn initial_state(
    compiled: &super::CompiledRollingSpec,
    node: &str,
    input_schema: &Schema,
    restore_worker: bool,
) -> Result<(StateOwner, Option<Resources>)> {
    let flat_input = input_schema.fields().iter().all(|field| {
        field.data_type().primitive_width().is_some()
            || matches!(
                field.data_type(),
                DataType::Boolean
                    | DataType::Utf8
                    | DataType::Binary
                    | DataType::LargeUtf8
                    | DataType::LargeBinary
            )
    });
    if compiled.indicator_groups.is_empty()
        || !restore_worker && compiled.kernel_plan.supports_slab() && flat_input
    {
        return Ok((
            StateOwner::new(super::RollingStreamState::default(), false),
            None,
        ));
    }
    let (resources, state) = Resources::for_indicator(node)?;
    Ok((StateOwner::Shared(state), Some(resources)))
}

mod decoded_record;
mod ipc_decode_plan;
mod recovery;
mod restore;
mod state_decode_requirements;
pub(crate) use recovery::{IndicatorRollingRecord, RollingIoReservation};

use datafusion::{
    arrow::{
        array::{Array, Float32Array, Float64Array},
        datatypes::{DataType, Schema},
        record_batch::RecordBatch,
    },
    common::ScalarValue,
};

use super::{CompiledEvaluation, RollingOutputSpec, RollingSpec, compile_error, internal_error};
use crate::{
    CalcFlowError, Result,
    array::indicators::{AtrKernel, MacdKernel, RsiKernel},
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum Group {
    Macd(MacdGroup),
    Rsi {
        input: usize,
        field: String,
        period: u64,
    },
    Atr {
        inputs: [usize; 3],
        fields: [String; 3],
        period: u64,
    },
}

#[derive(Clone, Copy)]
pub(super) enum State {
    Macd(MacdKernel),
    Rsi(RsiKernel),
    Atr(AtrKernel),
}

impl std::fmt::Debug for State {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Macd(_) => "MacdState",
            Self::Rsi(_) => "RsiState",
            Self::Atr(_) => "AtrState",
        })
    }
}

pub(super) const fn is_layout(layout: u32) -> bool {
    matches!(
        layout,
        super::ROLLING_INDICATOR_STATE_LAYOUT_VERSION | super::ROLLING_MACD_STATE_LAYOUT_VERSION
    )
}

pub(super) fn validate_spec(spec: &RollingSpec) -> Result<()> {
    for (index, output) in spec.outputs.iter().enumerate() {
        validate_output(spec.state_layout_version, index, output)?;
    }
    Ok(())
}
fn validate_output(layout: u32, index: usize, output: &RollingOutputSpec) -> Result<()> {
    match output {
        RollingOutputSpec::MacdComponent { .. } => {
            require_macd_layout(layout)?;
            let _ = macd::options(output).map_err(|error| option_error(error, index))?;
        }
        RollingOutputSpec::Rsi { period, .. } | RollingOutputSpec::Atr { period, .. } => {
            require_indicator_layout(layout)?;
            if *period == 0 {
                return Err(invalid(
                    &format!("rolling.outputs[{index}].period"),
                    "must be greater than zero",
                ));
            }
        }
        _ => {}
    }
    Ok(())
}
fn require_macd_layout(layout: u32) -> Result<()> {
    if layout != super::ROLLING_MACD_STATE_LAYOUT_VERSION {
        return Err(invalid(
            "rolling.state_layout_version",
            "MACD requires rolling state layout 6",
        ));
    }
    Ok(())
}
fn require_indicator_layout(layout: u32) -> Result<()> {
    if !is_layout(layout) {
        return Err(invalid(
            "rolling.state_layout_version",
            "RSI/ATR require rolling state layout 5 or 6",
        ));
    }
    Ok(())
}
fn option_error(error: CalcFlowError, index: usize) -> CalcFlowError {
    match error {
        CalcFlowError::InvalidArgument { field, message } => invalid(
            &format!(
                "rolling.outputs[{index}].{}",
                field.strip_prefix("options.").unwrap_or(&field)
            ),
            &message,
        ),
        error => error,
    }
}

fn invalid(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}

fn float_column(schema: &Schema, name: &str) -> Result<usize> {
    let index = super::compile::exact_field_index(schema, name)?;
    if !matches!(
        schema.field(index).data_type(),
        DataType::Float32 | DataType::Float64
    ) {
        return Err(compile_error(format!(
            "rolling indicator input {name:?} requires Float32 or Float64"
        )));
    }
    Ok(index)
}

pub(super) fn compile(
    schema: &Schema,
    output: &RollingOutputSpec,
    groups: &mut Vec<Group>,
) -> Result<CompiledEvaluation> {
    let group = declaration(schema, output)?;
    let index = if let Some(index) = groups.iter().position(|existing| *existing == group) {
        index
    } else {
        groups.push(group);
        groups.len() - 1
    };
    let offset = readout_width(&groups[..index])?;
    let component = match output {
        RollingOutputSpec::MacdComponent { component, .. } => component.ordinal(),
        _ => 0,
    };
    let readout = offset
        .checked_add(component)
        .ok_or_else(|| internal_error("indicator readout index overflowed"))?;
    Ok(CompiledEvaluation::Indicator(readout))
}

fn declaration(schema: &Schema, output: &RollingOutputSpec) -> Result<Group> {
    match output {
        RollingOutputSpec::MacdComponent { .. } => {
            MacdGroup::compile(schema, output).map(Group::Macd)
        }
        RollingOutputSpec::Rsi { input, period, .. } => Ok(Group::Rsi {
            input: float_column(schema, input)?,
            field: input.clone(),
            period: *period,
        }),
        RollingOutputSpec::Atr {
            high,
            low,
            close,
            period,
            ..
        } => atr_group(schema, [high, low, close], *period),
        _ => Err(internal_error("expected an indicator output")),
    }
}

fn atr_group(schema: &Schema, fields: [&String; 3], period: u64) -> Result<Group> {
    let mut inputs = [0; 3];
    for (index, field) in fields.into_iter().enumerate() {
        inputs[index] = float_column(schema, field)?;
    }
    Ok(Group::Atr {
        inputs,
        fields: fields.map(Clone::clone),
        period,
    })
}

impl Group {
    pub(super) fn fresh(&self) -> State {
        match self {
            Self::Macd(_) => State::Macd(MacdKernel::default()),
            Self::Rsi { .. } => State::Rsi(RsiKernel::default()),
            Self::Atr { .. } => State::Atr(AtrKernel::default()),
        }
    }

    fn push(&self, state: &mut State, row: &[ScalarValue]) -> Result<Option<f64>> {
        match (self, state) {
            (
                Self::Rsi {
                    input,
                    field,
                    period,
                },
                State::Rsi(state),
            ) => state.push(sample(&row[*input]), *period, field),
            (
                Self::Atr {
                    inputs,
                    fields,
                    period,
                },
                State::Atr(state),
            ) => state.push(
                inputs.map(|index| sample(&row[index])),
                *period,
                fields.each_ref().map(String::as_str),
            ),
            _ => Err(internal_error("indicator group has the wrong state")),
        }
    }
}

fn sample(value: &ScalarValue) -> Option<f64> {
    match value {
        ScalarValue::Float32(value) => value.map(f64::from),
        ScalarValue::Float64(value) => *value,
        _ => None,
    }
}

pub(super) fn readout_width(groups: &[Group]) -> Result<usize> {
    groups.iter().try_fold(0_usize, |width, group| {
        width
            .checked_add(group.readout_width())
            .ok_or_else(|| internal_error("indicator readout width overflowed"))
    })
}
impl Group {
    const fn readout_width(&self) -> usize {
        match self {
            Self::Macd(_) => 3,
            Self::Rsi { .. } | Self::Atr { .. } => 1,
        }
    }
    fn append(
        &self,
        state: &mut State,
        row: &[ScalarValue],
        values: &mut Vec<Option<f64>>,
    ) -> Result<()> {
        if let (Self::Macd(group), State::Macd(state)) = (self, &mut *state) {
            values.extend(group.push(state, row)?);
        } else {
            values.push(self.push(state, row)?);
        }
        Ok(())
    }
}
pub(super) fn advance(
    groups: &[Group],
    states: &mut [State],
    row: &[ScalarValue],
    node: &str,
    position: u64,
) -> Result<Vec<Option<f64>>> {
    if groups.len() != states.len() {
        return Err(internal_error("indicator group state width differs"));
    }
    let mut values = Vec::with_capacity(readout_width(groups)?);
    for (group, state) in groups.iter().zip(states) {
        group
            .append(state, row, &mut values)
            .map_err(|error| numeric_error(error, node, Coordinate::OrderedPosition(position)))?;
    }
    Ok(values)
}

pub(super) fn validate_row(
    groups: &[Group],
    row: &[ScalarValue],
    node: &str,
    coordinate: Coordinate,
) -> Result<()> {
    for group in groups {
        group
            .validate_row(row)
            .map_err(|error| numeric_error(error, node, coordinate))?;
    }
    Ok(())
}

enum FloatCol<'a> {
    F64(&'a Float64Array),
    F32(&'a Float32Array),
}

impl<'a> FloatCol<'a> {
    fn from_column(array: &'a dyn Array) -> Result<Self> {
        match array.data_type() {
            DataType::Float64 => array
                .as_any()
                .downcast_ref::<Float64Array>()
                .map(Self::F64)
                .ok_or_else(|| internal_error("expected Float64 indicator input")),
            DataType::Float32 => array
                .as_any()
                .downcast_ref::<Float32Array>()
                .map(Self::F32)
                .ok_or_else(|| internal_error("expected Float32 indicator input")),
            other => Err(internal_error(format!(
                "unexpected indicator input data type {other}"
            ))),
        }
    }

    #[inline]
    fn get(&self, row: usize) -> Option<f64> {
        match self {
            Self::F64(arr) => arr.is_valid(row).then(|| arr.value(row)),
            Self::F32(arr) => arr.is_valid(row).then(|| f64::from(arr.value(row))),
        }
    }
}

enum BatchValidator<'a> {
    Rsi {
        values: FloatCol<'a>,
        field: &'a str,
    },
    Atr {
        high: FloatCol<'a>,
        low: FloatCol<'a>,
        close: FloatCol<'a>,
        fields: [&'a str; 3],
    },
}

impl<'a> BatchValidator<'a> {
    fn from_group(group: &'a Group, batch: &'a RecordBatch) -> Result<Option<Self>> {
        match group {
            Group::Macd(_) => Ok(None),
            Group::Rsi { input, field, .. } => Ok(Some(Self::Rsi {
                values: FloatCol::from_column(batch.column(*input).as_ref())?,
                field,
            })),
            Group::Atr { inputs, fields, .. } => Ok(Some(Self::Atr {
                high: FloatCol::from_column(batch.column(inputs[0]).as_ref())?,
                low: FloatCol::from_column(batch.column(inputs[1]).as_ref())?,
                close: FloatCol::from_column(batch.column(inputs[2]).as_ref())?,
                fields: fields.each_ref().map(String::as_str),
            })),
        }
    }

    fn validate_row(&self, row: usize) -> Result<()> {
        use crate::array::indicators::{validate_atr_samples, validate_rsi_sample};
        match self {
            Self::Rsi { values, field } => {
                validate_rsi_sample(values.get(row), field)?;
            }
            Self::Atr {
                high,
                low,
                close,
                fields,
            } => {
                validate_atr_samples([high.get(row), low.get(row), close.get(row)], *fields)?;
            }
        }
        Ok(())
    }
}

fn validate_single_batch_input_order(
    groups: &[Group],
    batch: &RecordBatch,
    row_offset: usize,
    node: &str,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let validators: Vec<BatchValidator<'_>> = groups
        .iter()
        .filter_map(|group| BatchValidator::from_group(group, batch).transpose())
        .collect::<Result<_>>()?;
    for row in 0..batch.num_rows() {
        if row.is_multiple_of(4_096) {
            check()?;
        }
        for validator in &validators {
            validator
                .validate_row(row)
                .map_err(|err| numeric_error(err, node, Coordinate::InputRow(row_offset + row)))?;
        }
    }
    Ok(())
}

/// Validates RSI/ATR domain constraints directly over Arrow float columns in
/// original input order, preserving `Coordinate::InputRow(row)` diagnostics.
pub(super) fn validate_batches_input_order(
    groups: &[Group],
    batches: &[RecordBatch],
    node: &str,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    if groups.iter().all(|g| matches!(g, Group::Macd(_))) {
        return Ok(());
    }
    let mut row_offset = 0usize;
    for batch in batches {
        validate_single_batch_input_order(groups, batch, row_offset, node, check)?;
        row_offset += batch.num_rows();
    }
    Ok(())
}

impl Group {
    fn validate_row(&self, row: &[ScalarValue]) -> Result<()> {
        use crate::array::indicators::{validate_atr_samples, validate_rsi_sample};
        match self {
            Self::Macd(_) => {}
            Self::Rsi { input, field, .. } => {
                validate_rsi_sample(sample(&row[*input]), field)?;
            }
            Self::Atr { inputs, fields, .. } => {
                validate_atr_samples(
                    inputs.map(|index| sample(&row[index])),
                    fields.each_ref().map(String::as_str),
                )?;
            }
        }
        Ok(())
    }
}

impl State {
    pub(super) const fn logical_bytes(&self) -> u64 {
        match self {
            Self::Macd(_) => 56,
            Self::Rsi(_) => 48,
            Self::Atr(_) => 40,
        }
    }
}

pub(super) fn workers_for_layout(
    layout: u32,
    resources: Option<&Resources>,
) -> Option<std::sync::Arc<crate::array::RollingWorkers>> {
    if !is_layout(layout) {
        return None;
    }
    Some(resources.map_or_else(
        || std::sync::Arc::new(crate::array::RollingWorkers::default()),
        Resources::workers,
    ))
}

pub(super) fn pending_for_layout(
    layout: u32,
    node: &str,
) -> Option<std::sync::Arc<crate::array::RollingPending>> {
    is_layout(layout).then(|| std::sync::Arc::new(crate::array::RollingPending::rolling(node)))
}

mod work_identity;

#[cfg(test)]
mod macd_tests;
