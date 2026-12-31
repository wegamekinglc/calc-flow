//! State-table ownership for typed rolling stream transitions.

mod indicator;
mod periodic;

pub(in crate::operator::rolling) use periodic::PERIODIC_MIN_PARALLEL_ROWS;

use std::{borrow::Cow, sync::Arc, time::Instant};

use datafusion::arrow::array::{
    ArrayRef, Float64Array, Float64Builder, PrimitiveBuilder, UInt64Builder,
};
use datafusion::arrow::datatypes::ArrowPrimitiveType;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::ScalarValue;

use super::{
    DerivedBuilder, EntityRouting, LagValue, OutputStorage, Result, RollingKernelExecution,
    RollingKernelMetrics, RollingKernelPlan, RollingKernelState, RollingMetricsRecorder,
    RollingStage, RollingWork, StateCharge, Statistic, StreamKernelUpdate, TypedEwmaState,
    TypedFloatReadout, TypedFloatReadoutKind, TypedFrame, TypedGroupInput, TypedGroupPlan,
    TypedOutputKind, TypedOutputPlan, TypedWindowState, direct_entity_column,
    direct_entity_routing, internal_error, nanos, operator_error,
};
use crate::{
    accumulate::NumericAccumulator,
    state::{DualMeanSpec, EntityId, EntityKey, StateTable, ValueKind},
};

/// Numeric slabs retain just the first cycle for verified periodic input.
/// Only scalar fallback or explicit history maintenance need one ID per row.
pub(super) fn row_ids(locals: &[usize], rows: usize) -> Cow<'_, [usize]> {
    if locals.len() == rows {
        Cow::Borrowed(locals)
    } else {
        Cow::Owned(locals.iter().copied().cycle().take(rows).collect())
    }
}

pub(super) struct SlabUpdate {
    previous_charge: StateCharge,
    created: bool,
}

impl SlabUpdate {
    pub(in crate::operator::rolling) fn charge_change(
        &self,
        base: &RollingKernelState,
        node_id: &str,
    ) -> Result<(StateCharge, StateCharge)> {
        let new = charge(
            base.slab
                .as_ref()
                .ok_or_else(|| internal_error("rolling slab is absent"))?,
            node_id,
        )?;
        Ok((self.previous_charge, new))
    }

    pub(in crate::operator::rolling) fn rollback(self, base: &mut RollingKernelState) {
        base.slab
            .as_mut()
            .expect("rolling slab is present")
            .rollback()
            .expect("an active rolling slab transaction rolls back");
        if self.created {
            base.slab = None;
        }
    }

    #[allow(
        clippy::unused_self,
        reason = "consuming the update enforces that each slab transaction commits once"
    )]
    pub(in crate::operator::rolling) fn commit(self, base: &mut RollingKernelState) {
        base.slab
            .as_mut()
            .expect("rolling slab is present")
            .commit()
            .expect("an active rolling slab transaction commits");
    }
}

fn charge(table: &StateTable, node_id: &str) -> Result<StateCharge> {
    Ok(StateCharge {
        rows: u64::try_from(table.logical_rows())
            .map_err(|_| operator_error(node_id, "rolling slab row charge overflowed"))?,
        bytes: u64::try_from(table.logical_bytes())
            .map_err(|_| operator_error(node_id, "rolling slab byte charge overflowed"))?,
    })
}

fn batch_ewma_seed(
    groups: &[TypedGroupPlan],
    entities: &Vec<EntityId>,
    rows: usize,
) -> Option<TypedEwmaState> {
    let [
        TypedGroupPlan::Ewma {
            alpha, cumulative, ..
        },
    ] = groups
    else {
        return None;
    };
    // Keep both the resolved IDs and recurrence states within the former per-row ID budget.
    let remaining = rows
        .saturating_sub(entities.capacity())
        .saturating_mul(size_of::<EntityId>());
    (entities.len() <= remaining / size_of::<TypedEwmaState>())
        .then(|| TypedEwmaState::new(*alpha, *cumulative))
}

#[cfg(test)]
thread_local! {
    static GENERIC_SLAB_READOUTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

enum SlabBuilder {
    Float(Float64Builder),
    Count(UInt64Builder),
    Derived(DerivedBuilder),
}

impl SlabBuilder {
    fn new(output: &TypedOutputPlan, rows: usize) -> Result<Self> {
        match output.storage {
            OutputStorage::Float64 => Ok(Self::Float(Float64Builder::with_capacity(rows))),
            OutputStorage::Count => Ok(Self::Count(UInt64Builder::with_capacity(rows))),
            OutputStorage::Int8
            | OutputStorage::Int16
            | OutputStorage::Int32
            | OutputStorage::Int64
            | OutputStorage::UInt8
            | OutputStorage::UInt16
            | OutputStorage::UInt32
            | OutputStorage::UInt64
            | OutputStorage::Float32
            | OutputStorage::TimestampMicrosecond
            | OutputStorage::TimestampMicrosecondUtc
            | OutputStorage::Date32
            | OutputStorage::Date64
            | OutputStorage::Time64Microsecond
            | OutputStorage::DurationMicrosecond => Ok(Self::Derived(
                DerivedBuilder::new_with_inputs(*output, rows, &[])?,
            )),
            _ => Err(internal_error("rolling slab output storage mismatch")),
        }
    }

    fn append_row(
        &mut self,
        groups: &[TypedGroupPlan],
        output: &TypedOutputPlan,
        readouts: &indicator::RowReadouts<'_>,
        node_id: &str,
    ) -> Result<()> {
        if let TypedOutputKind::Difference { left, right } = output.kind {
            let numeric = Self::remap_difference_plan(groups, output, left, right);
            return self.append(readouts.accumulators, &numeric);
        }
        if matches!(groups[output.group], TypedGroupPlan::Cumulative { .. }) {
            let summary = readouts
                .scratch
                .cumulative
                .as_ref()
                .expect("cumulative state is present")[output.group]
                .as_ref()
                .expect("cumulative group was updated");
            return self.append_cumulative(summary, output, node_id);
        }
        if matches!(
            groups[output.group],
            TypedGroupPlan::Numeric { .. } | TypedGroupPlan::Count { .. }
        ) {
            let numeric = TypedOutputPlan {
                group: indicator::numeric_ordinal(groups, output.group),
                ..*output
            };
            return self.append(readouts.accumulators, &numeric);
        }
        self.append_non_numeric_row(output, readouts.scratch, node_id)
    }

    fn remap_difference_plan(
        groups: &[TypedGroupPlan],
        output: &TypedOutputPlan,
        left: TypedFloatReadout,
        right: TypedFloatReadout,
    ) -> TypedOutputPlan {
        TypedOutputPlan {
            kind: TypedOutputKind::Difference {
                left: TypedFloatReadout {
                    group: indicator::numeric_ordinal(groups, left.group),
                    ..left
                },
                right: TypedFloatReadout {
                    group: indicator::numeric_ordinal(groups, right.group),
                    ..right
                },
            },
            ..*output
        }
    }

    fn append_lag_value_row(
        &mut self,
        output: &TypedOutputPlan,
        pair: (LagValue, LagValue),
        node_id: &str,
    ) -> Result<()> {
        match output.kind {
            TypedOutputKind::Lag => self.append_lag(pair.0),
            TypedOutputKind::Delta => self.append_delta(pair.1, pair.0, node_id),
            _ => Err(internal_error("rolling lag output kind mismatch")),
        }
    }

    fn append_non_numeric_row(
        &mut self,
        output: &TypedOutputPlan,
        scratch: &indicator::RowScratch,
        node_id: &str,
    ) -> Result<()> {
        if let Some(values) = scratch.lag_values.as_ref() {
            return self.append_lag_value_row(output, values[output.group], node_id);
        }
        let value = Self::read_indicator_float(output, scratch)?;
        match self {
            Self::Float(builder) | Self::Derived(DerivedBuilder::Float(builder, _)) => {
                builder.append_option(value);
                Ok(())
            }
            Self::Count(_) | Self::Derived(_) => {
                Err(internal_error("rolling slab output storage mismatch"))
            }
        }
    }

    fn read_indicator_float(
        output: &TypedOutputPlan,
        scratch: &indicator::RowScratch,
    ) -> Result<Option<f64>> {
        let g = output.group;
        match output.kind {
            TypedOutputKind::Macd(component) => Ok(scratch.values[g][component]),
            TypedOutputKind::Rsi | TypedOutputKind::Atr | TypedOutputKind::Lag => {
                Ok(scratch.values[g][0])
            }
            TypedOutputKind::Delta => Ok(scratch.values[g][1]
                .zip(scratch.values[g][0])
                .map(|(cur, prev)| cur - prev)),
            TypedOutputKind::Ewma => {
                let count = scratch.valid_counts.as_ref().expect("EWMA counts")[g];
                Ok((count >= output.min_periods)
                    .then_some(scratch.values[g][0])
                    .flatten())
            }
            _ => Err(internal_error("rolling slab output kind mismatch")),
        }
    }

    fn append_lag(&mut self, value: LagValue) -> Result<()> {
        match (self, value) {
            (Self::Derived(DerivedBuilder::Signed(builder, _)), LagValue::Signed(value)) => {
                builder.append_option(value);
                Ok(())
            }
            (Self::Derived(DerivedBuilder::Unsigned(builder, _)), LagValue::Unsigned(value)) => {
                builder.append_option(value);
                Ok(())
            }
            _ => Err(internal_error("rolling lag builder type mismatch")),
        }
    }

    fn append_delta(
        &mut self,
        current: LagValue,
        reference: LagValue,
        node_id: &str,
    ) -> Result<()> {
        let value = match (current, reference) {
            (LagValue::Signed(Some(current)), LagValue::Signed(Some(reference))) => current
                .checked_sub(reference)
                .map(|difference| LagValue::Signed(Some(difference)))
                .ok_or_else(|| {
                    operator_error(node_id, "rolling delta integer subtraction overflowed")
                })?,
            (LagValue::Unsigned(Some(current)), LagValue::Unsigned(Some(reference))) => current
                .checked_sub(reference)
                .map(|difference| LagValue::Unsigned(Some(difference)))
                .ok_or_else(|| {
                    operator_error(node_id, "rolling delta integer subtraction overflowed")
                })?,
            (LagValue::Signed(current), LagValue::Signed(reference)) => LagValue::Signed(
                current
                    .zip(reference)
                    .map(|(current, reference)| current - reference),
            ),
            (LagValue::Unsigned(current), LagValue::Unsigned(reference)) => LagValue::Unsigned(
                current
                    .zip(reference)
                    .map(|(current, reference)| current - reference),
            ),
            _ => return Err(internal_error("rolling delta input type mismatch")),
        };
        self.append_lag(value)
    }

    fn append_cumulative(
        &mut self,
        summary: &TypedWindowState,
        output: &TypedOutputPlan,
        node_id: &str,
    ) -> Result<()> {
        if let Self::Derived(builder) = self {
            return builder.append(
                std::slice::from_ref(summary),
                &TypedOutputPlan {
                    group: 0,
                    ..*output
                },
                node_id,
            );
        }
        let (Self::Float(builder), TypedWindowState::Cumulative(summary)) = (self, summary) else {
            return Err(internal_error("cumulative slab builder type mismatch"));
        };
        let value = if summary.accumulator.valid_count() < output.min_periods {
            None
        } else if matches!(output.kind, TypedOutputKind::Statistic(Statistic::Variance)) {
            summary.accumulator.variance(output.ddof)
        } else {
            let ScalarValue::Float64(value) = summary.accumulator.scalar(node_id)? else {
                return Err(internal_error("cumulative slab output type mismatch"));
            };
            value
        };
        builder.append_option(value);
        Ok(())
    }

    fn append(
        &mut self,
        accumulators: &[NumericAccumulator],
        output: &TypedOutputPlan,
    ) -> Result<()> {
        if let TypedOutputKind::Difference { left, right } = output.kind {
            let Self::Float(builder) = self else {
                return Err(internal_error("rolling slab output storage mismatch"));
            };
            let left = Self::readout_float(accumulators, left)?;
            let right = Self::readout_float(accumulators, right)?;
            builder.append_option(left.zip(right).map(|(l, r)| l - r));
            return Ok(());
        }
        let accumulator = accumulators
            .get(output.group)
            .ok_or_else(|| internal_error("rolling slab output group is absent"))?;
        if accumulator.valid_count < output.min_periods {
            self.append_null();
            return Ok(());
        }
        match self {
            Self::Count(builder) => match output.kind {
                TypedOutputKind::Statistic(Statistic::Count) => {
                    builder.append_value(accumulator.valid_count);
                    Ok(())
                }
                _ => Err(internal_error("rolling slab output kind mismatch")),
            },
            Self::Float(builder) => {
                builder.append_option(Self::float_value(accumulator, output)?);
                Ok(())
            }
            Self::Derived(_) => Err(internal_error("rolling slab output kind mismatch")),
        }
    }

    fn dispersion_readout(accumulator: &NumericAccumulator, ddof: u8, stddev: bool) -> Option<f64> {
        if accumulator.valid_count <= u64::from(ddof) {
            return None;
        }
        Some(if stddev {
            accumulator.stddev(ddof)
        } else {
            accumulator.variance(ddof)
        })
    }

    pub(super) fn readout_float(
        accumulators: &[NumericAccumulator],
        readout: TypedFloatReadout,
    ) -> Result<Option<f64>> {
        let accumulator = accumulators
            .get(readout.group)
            .ok_or_else(|| internal_error("rolling slab readout group is absent"))?;
        if accumulator.valid_count < readout.min_periods {
            return Ok(None);
        }
        match readout.kind {
            TypedFloatReadoutKind::Mean => {
                Ok((accumulator.valid_count > 0).then(|| accumulator.mean()))
            }
            TypedFloatReadoutKind::Variance => {
                Ok(Self::dispersion_readout(accumulator, readout.ddof, false))
            }
            TypedFloatReadoutKind::Stddev => {
                Ok(Self::dispersion_readout(accumulator, readout.ddof, true))
            }
            TypedFloatReadoutKind::Ewma => Err(internal_error(
                "rolling slab EWMA difference readout is unsupported",
            )),
        }
    }

    fn append_null(&mut self) {
        match self {
            Self::Float(builder) => builder.append_null(),
            Self::Count(builder) => builder.append_null(),
            Self::Derived(builder) => builder.append_null(),
        }
    }

    fn float_value(
        accumulator: &NumericAccumulator,
        output: &TypedOutputPlan,
    ) -> Result<Option<f64>> {
        let value = match output.kind {
            TypedOutputKind::Statistic(Statistic::Sum) => accumulator.sum(),
            TypedOutputKind::Statistic(Statistic::Mean) if accumulator.valid_count == 0 => {
                return Ok(None);
            }
            TypedOutputKind::Statistic(Statistic::Mean) => accumulator.mean(),
            TypedOutputKind::Statistic(Statistic::Variance) => accumulator.variance(output.ddof),
            TypedOutputKind::Statistic(Statistic::Stddev) => accumulator.stddev(output.ddof),
            _ => return Err(internal_error("rolling slab output kind mismatch")),
        };
        Ok(Some(value))
    }

    fn finish(self) -> Result<ArrayRef> {
        match self {
            Self::Float(mut builder) => Ok(Arc::new(builder.finish())),
            Self::Count(mut builder) => Ok(Arc::new(builder.finish())),
            Self::Derived(builder) => builder.finish(),
        }
    }
}

pub(in crate::operator::rolling::kernel::slab) enum SlabOutputs {
    Monolithic(Vec<ArrayRef>),
    Chunked(super::ChunkedColumns),
}

impl SlabOutputs {
    #[cfg(test)]
    fn into_monolithic(self) -> Vec<ArrayRef> {
        match self {
            Self::Monolithic(cols) => cols,
            Self::Chunked(chunks) => super::concat_chunked_columns(&chunks),
        }
    }
}

struct SlabInput {
    inputs: Vec<TypedGroupInput>,
    last_identity: Option<Vec<u8>>,
}

impl RollingKernelPlan {
    pub(in crate::operator::rolling) fn supports_slab(&self) -> bool {
        indicator::supports_plan(&self.groups, &self.outputs)
    }

    pub(in crate::operator::rolling) fn supports_paged_means(
        &self,
        schema: &datafusion::arrow::datatypes::Schema,
    ) -> bool {
        self.supports_slab()
            && self.outputs.len() == 2
            && self.outputs.iter().all(|output| {
                output.kind == TypedOutputKind::Statistic(Statistic::Mean)
                    && output.storage == OutputStorage::Float64
            })
            && self.groups.iter().all(|group| {
                matches!(
                    group,
                    TypedGroupPlan::Numeric { input_index, frame: TypedFrame::Rows(_), .. }
                        if schema.field(*input_index).data_type()
                            == &datafusion::arrow::datatypes::DataType::Float64
                )
            })
    }

    pub(in crate::operator::rolling) fn paged_max_window(&self) -> usize {
        self.groups
            .iter()
            .filter_map(|group| match group {
                TypedGroupPlan::Numeric {
                    frame: TypedFrame::Rows(window),
                    ..
                } => Some(*window),
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    pub(in crate::operator::rolling) fn prepare_paged_restore(
        &self,
        last_identity: Option<Vec<u8>>,
    ) -> Result<RollingKernelState> {
        let mut state = RollingKernelState {
            kernel_fingerprint: Some(self.fingerprint.clone()),
            last_identity,
            ..RollingKernelState::default()
        };
        self.enable_paged_table(&mut state)?;
        Ok(state)
    }

    pub(in crate::operator::rolling) fn enable_paged_table<'a>(
        &self,
        state: &'a mut RollingKernelState,
    ) -> Result<&'a mut StateTable> {
        if !self.can_use_slab(state) {
            return Err(crate::operator::checkpoint::checkpoint_mismatch(
                "Rolling paged checkpoint requires StateTable execution",
            ));
        }
        self.ensure_slab(state);
        let table = Self::paged_table_mut(state)?;
        table.enable_checkpointing();
        Ok(table)
    }

    pub(in crate::operator::rolling) fn paged_table_mut(
        state: &mut RollingKernelState,
    ) -> Result<&mut StateTable> {
        state
            .slab
            .as_mut()
            .ok_or_else(|| internal_error("rolling slab is absent"))
    }

    pub(in crate::operator::rolling) fn can_use_slab(&self, state: &RollingKernelState) -> bool {
        self.supports_slab() && (state.slab.is_some() || state.states.is_empty())
    }

    fn ensure_slab(&self, state: &mut RollingKernelState) {
        if state.slab.is_some() {
            return;
        }
        let mut table = StateTable::new();
        table.add_keyed_column("transition_count", ValueKind::UInt64);
        let mut windows = self.groups.iter().filter_map(|group| match group {
            TypedGroupPlan::Numeric {
                frame: TypedFrame::Rows(window),
                dispersion,
                ..
            } => Some((*window, *dispersion)),
            TypedGroupPlan::Count {
                frame: TypedFrame::Rows(window),
                ..
            } => Some((*window, false)),
            _ => None,
        });
        if let Some((first_window, first_dispersion)) = windows.next() {
            let column = table.add_numeric_rows_column("numeric", first_window);
            table.set_numeric_dispersion(column, 0, first_dispersion);
            for (window, dispersion) in windows {
                let group = table.add_numeric_window(column, window);
                table.set_numeric_dispersion(column, group, dispersion);
            }
        }
        if let Some(window) = self
            .groups
            .iter()
            .filter_map(|group| match group {
                TypedGroupPlan::Lag { periods, .. } => Some(*periods),
                _ => None,
            })
            .max()
        {
            let storage = self
                .groups
                .iter()
                .find_map(|group| match group {
                    TypedGroupPlan::Lag { storage, .. } => Some(*storage),
                    _ => None,
                })
                .unwrap_or(OutputStorage::Float64);
            if storage.is_signed() {
                table.add_i64_rows_column("lag", window.max(1));
            } else if storage.is_unsigned() {
                table.add_u64_rows_column("lag", window.max(1));
            } else {
                table.add_f64_rows_column("lag", window.max(1));
            }
        }
        indicator::add_columns(&mut table, &self.groups);
        state.slab = Some(table);
    }

    pub(in crate::operator::rolling) fn encode_slab_state(
        state: &RollingKernelState,
    ) -> Result<Vec<u8>> {
        let table = state
            .slab
            .as_ref()
            .ok_or_else(|| internal_error("rolling layout-7 state is absent"))?;
        crate::state::encode_layout7(table)
    }

    pub(in crate::operator::rolling) fn decode_slab_state(
        &self,
        bytes: &[u8],
        last_identity: Option<Vec<u8>>,
    ) -> Result<RollingKernelState> {
        let mut state = RollingKernelState::default();
        self.ensure_slab(&mut state);
        let table = state.slab.as_mut().expect("slab initialized");
        let snapshot = crate::state::decode_layout7(table, bytes)?;
        table.restore(snapshot)?;
        state.kernel_fingerprint = Some(self.fingerprint.clone());
        state.last_identity = last_identity;
        Ok(state)
    }

    pub(in crate::operator::rolling) fn slab_charge(
        state: &RollingKernelState,
        node_id: &str,
    ) -> Result<Option<StateCharge>> {
        state
            .slab
            .as_ref()
            .map(|table| charge(table, node_id))
            .transpose()
    }

    pub(in crate::operator::rolling) fn execution_charge(
        state: &RollingKernelState,
        node_id: &str,
    ) -> Result<StateCharge> {
        let mut total = if let Some(charge) = Self::slab_charge(state, node_id)? {
            charge
        } else {
            let mut total = StateCharge::default();
            for (key, &index) in &state.entities {
                total =
                    total.checked_add(state.states[index].charge(key.len(), node_id)?, node_id)?;
            }
            total
        };
        let entities = state
            .slab
            .as_ref()
            .map_or(state.states.len(), StateTable::entity_count);
        total.rows =
            total
                .rows
                .max(u64::try_from(entities).map_err(|_| {
                    operator_error(node_id, "rolling entity row charge overflowed")
                })?);
        Ok(total)
    }

    pub(in crate::operator::rolling) fn slab_last_identity(
        state: &RollingKernelState,
    ) -> Option<Vec<u8>> {
        state.slab.as_ref()?;
        state.last_identity.clone()
    }

    pub(in crate::operator::rolling) fn slab_last_identity_bytes(
        state: &RollingKernelState,
    ) -> usize {
        state.last_identity.as_ref().map_or(0, Vec::len)
    }

    #[cfg(test)]
    pub(in crate::operator::rolling) fn slab_history_for_test(
        state: &RollingKernelState,
    ) -> Option<Vec<Option<f64>>> {
        state.slab.as_ref()?.first_f64_history(0)
    }

    #[cfg(test)]
    pub(in crate::operator::rolling) fn slab_histories_for_test(
        state: &RollingKernelState,
    ) -> Option<Vec<Vec<Option<f64>>>> {
        Some(state.slab.as_ref()?.all_f64_histories(0))
    }

    #[cfg(test)]
    pub(in crate::operator::rolling) fn slab_transition_counts_for_test(
        state: &RollingKernelState,
    ) -> Option<Vec<u64>> {
        Some(state.slab.as_ref()?.all_u64(0))
    }

    #[cfg(test)]
    pub(in crate::operator::rolling) fn slab_window_count_for_test(
        state: &RollingKernelState,
    ) -> Option<usize> {
        Some(state.slab.as_ref()?.numeric_window_count(0))
    }

    #[cfg(test)]
    pub(in crate::operator::rolling) fn slab_history_address_for_test(
        state: &RollingKernelState,
        offset: usize,
    ) -> Option<usize> {
        state.slab.as_ref()?.first_f64_slot_address(0, offset)
    }

    #[cfg(test)]
    pub(in crate::operator::rolling) fn slab_transition_count_for_test(
        state: &RollingKernelState,
    ) -> Option<u64> {
        state.slab.as_ref()?.first_u64(0)
    }

    #[cfg(test)]
    pub(in crate::operator::rolling) fn slab_slot_addresses_for_test(
        state: &RollingKernelState,
    ) -> Option<Vec<usize>> {
        Some(state.slab.as_ref()?.ring_slot_addresses(0))
    }

    fn slab_input(&self, input: &RecordBatch, node_id: &str) -> Result<SlabInput> {
        Ok(SlabInput {
            inputs: self.typed_inputs(input, node_id)?,
            last_identity: self.last_ordered_identity(input, node_id)?,
        })
    }

    fn route_slab(
        &self,
        state: &RollingKernelState,
        input: &RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<(EntityRouting, u64)> {
        let started = Instant::now();
        let residents = state.slab.as_ref().map_or(0, StateTable::entity_count);
        let routing = if input.num_rows() > 1
            && let Some(keys) = direct_entity_column(self, input)
        {
            direct_entity_routing(keys, residents, node_id, true)?
        } else {
            self.encoded_entity_routing(input, residents, node_id)?
        };
        if let Some(recorder) = observer {
            recorder.add(RollingWork::ResolvedRows, input.num_rows());
            recorder.add(RollingWork::TouchedEntities, routing.keys.len());
        }
        Ok((routing, nanos(started.elapsed())))
    }

    fn prepare_slab_entities(
        table: &mut StateTable,
        routing: &EntityRouting,
        node_id: &str,
        track_positions: bool,
    ) -> Result<(Vec<EntityId>, Vec<u64>)> {
        let mut resolved = Vec::with_capacity(routing.keys.len());
        for key in &routing.keys {
            resolved.push(table.resolve_or_append(EntityKey::new(key.clone()))?);
        }
        let mut positions = Vec::with_capacity(if track_positions { resolved.len() } else { 0 });
        for (&entity, row) in resolved.iter().zip(&routing.rows) {
            let rows = u64::try_from(row.count)
                .map_err(|_| operator_error(node_id, "rolling entity row count overflowed"))?;
            let previous = table.u64(0, entity)?;
            if track_positions {
                positions.push(previous);
            }
            let transitions = previous.checked_add(rows).ok_or_else(|| {
                operator_error(node_id, "rolling entity transition count overflowed")
            })?;
            table.set_u64(0, entity, transitions)?;
        }
        Ok((resolved, positions))
    }

    fn append_slab_outputs(
        builders: &mut [SlabBuilder],
        outputs: &[TypedOutputPlan],
        accumulators: &[NumericAccumulator],
    ) -> Result<()> {
        #[cfg(test)]
        GENERIC_SLAB_READOUTS.set(GENERIC_SLAB_READOUTS.get() + 1);
        for (builder, output) in builders.iter_mut().zip(outputs) {
            builder.append(accumulators, output)?;
        }
        Ok(())
    }

    fn emit_numeric_ticks(
        &self,
        table: &mut StateTable,
        resolved: &[EntityId],
        locals: &[usize],
        values: &Float64Array,
        emit: impl FnMut(usize, &[NumericAccumulator]) -> Result<()>,
    ) -> Result<bool> {
        if locals.len() < values.len() {
            // Only a verified, distinct UTF-8 cycle omits repeated local IDs.
            table.write_numeric_repeated_tick(
                0,
                resolved,
                values.len(),
                values,
                self.nan_as_value,
                emit,
            )
        } else {
            table.write_numeric_full_tick(0, resolved, locals, values, self.nan_as_value, emit)
        }
    }

    fn single_readout<T: ArrowPrimitiveType>(
        builder: &mut PrimitiveBuilder<T>,
        minimum: u64,
        read: impl Fn(&NumericAccumulator) -> T::Native,
    ) -> impl FnMut(usize, &[NumericAccumulator]) -> Result<()> {
        move |_, accumulators| {
            let accumulator = accumulators
                .first()
                .ok_or_else(|| internal_error("rolling slab output group is absent"))?;
            builder.append_option((accumulator.valid_count >= minimum).then(|| read(accumulator)));
            Ok(())
        }
    }

    fn write_single_float_stat_ticks(
        &self,
        table: &mut StateTable,
        resolved: &[EntityId],
        locals: &[usize],
        values: &Float64Array,
        builder: &mut Float64Builder,
        output: &TypedOutputPlan,
    ) -> Option<Result<bool>> {
        let TypedOutputKind::Statistic(stat) = output.kind else {
            return None;
        };
        let min_p = output.min_periods;
        let ddof = output.ddof;
        match stat {
            Statistic::Mean => Some(self.emit_numeric_ticks(
                table,
                resolved,
                locals,
                values,
                Self::single_readout(builder, min_p.max(1), NumericAccumulator::mean),
            )),
            Statistic::Sum => Some(self.emit_numeric_ticks(
                table,
                resolved,
                locals,
                values,
                Self::single_readout(builder, min_p, NumericAccumulator::sum),
            )),
            Statistic::Variance => Some(self.emit_numeric_ticks(
                table,
                resolved,
                locals,
                values,
                Self::single_readout(builder, min_p, |stats| stats.variance(ddof)),
            )),
            Statistic::Stddev => Some(self.emit_numeric_ticks(
                table,
                resolved,
                locals,
                values,
                Self::single_readout(builder, min_p, |stats| stats.stddev(ddof)),
            )),
            _ => None,
        }
    }

    fn mean_diff_value(
        accumulators: &[NumericAccumulator],
        left: TypedFloatReadout,
        right: TypedFloatReadout,
    ) -> Result<Option<f64>> {
        let left_acc = accumulators
            .get(left.group)
            .ok_or_else(|| internal_error("rolling slab readout group is absent"))?;
        let right_acc = accumulators
            .get(right.group)
            .ok_or_else(|| internal_error("rolling slab readout group is absent"))?;
        let ready = left_acc.valid_count >= left.min_periods.max(1)
            && right_acc.valid_count >= right.min_periods.max(1);
        Ok(ready.then(|| left_acc.mean() - right_acc.mean()))
    }

    fn write_single_mean_diff_ticks(
        &self,
        table: &mut StateTable,
        resolved: &[EntityId],
        locals: &[usize],
        values: &Float64Array,
        builder: &mut Float64Builder,
        pair: (TypedFloatReadout, TypedFloatReadout),
    ) -> Option<Result<bool>> {
        let (left, right) = pair;
        if left.kind != TypedFloatReadoutKind::Mean || right.kind != TypedFloatReadoutKind::Mean {
            return None;
        }
        Some(
            self.emit_numeric_ticks(table, resolved, locals, values, |_, accumulators| {
                builder.append_option(Self::mean_diff_value(accumulators, left, right)?);
                Ok(())
            }),
        )
    }

    fn try_write_single_numeric_ticks(
        &self,
        table: &mut StateTable,
        resolved: &[EntityId],
        locals: &[usize],
        values: &Float64Array,
        builders: &mut [SlabBuilder],
    ) -> Option<Result<bool>> {
        let [output] = self.outputs.as_slice() else {
            return None;
        };
        match builders {
            [SlabBuilder::Float(builder)] => {
                self.try_write_single_float_ticks(table, resolved, locals, values, builder, output)
            }
            [SlabBuilder::Count(builder)]
                if output.group == 0
                    && output.kind == TypedOutputKind::Statistic(Statistic::Count) =>
            {
                Some(self.emit_numeric_ticks(
                    table,
                    resolved,
                    locals,
                    values,
                    Self::single_readout(builder, output.min_periods, |stats| stats.valid_count),
                ))
            }
            _ => None,
        }
    }

    fn try_write_single_float_ticks(
        &self,
        table: &mut StateTable,
        resolved: &[EntityId],
        locals: &[usize],
        values: &Float64Array,
        builder: &mut Float64Builder,
        output: &TypedOutputPlan,
    ) -> Option<Result<bool>> {
        if output.group == 0
            && let Some(res) =
                self.write_single_float_stat_ticks(table, resolved, locals, values, builder, output)
        {
            return Some(res);
        }
        if let TypedOutputKind::Difference { left, right } = output.kind {
            return self.write_single_mean_diff_ticks(
                table,
                resolved,
                locals,
                values,
                builder,
                (left, right),
            );
        }
        None
    }

    fn write_numeric_slab_ticks(
        &self,
        table: &mut StateTable,
        resolved: &[EntityId],
        locals: &[usize],
        inputs: &[TypedGroupInput],
        builders: &mut [SlabBuilder],
    ) -> Result<bool> {
        if !indicator::numeric_only(&self.groups) {
            return Ok(false);
        }
        let Some(TypedGroupInput::Single(values)) = inputs.first() else {
            return Err(internal_error("rolling numeric slab input mismatch"));
        };
        if let Some(res) =
            self.try_write_single_numeric_ticks(table, resolved, locals, values, builders)
        {
            return res;
        }
        self.emit_numeric_ticks(table, resolved, locals, values, |_, accumulators| {
            Self::append_slab_outputs(builders, &self.outputs, accumulators)
        })
    }

    fn dual_mean_fast_spec(groups_len: usize, output: &TypedOutputPlan) -> Option<DualMeanSpec> {
        let TypedOutputKind::Difference { left, right } = output.kind else {
            return None;
        };
        let valid_groups =
            groups_len == 2 && left.group != right.group && left.group < 2 && right.group < 2;
        let both_means =
            left.kind == TypedFloatReadoutKind::Mean && right.kind == TypedFloatReadoutKind::Mean;
        (valid_groups && both_means).then_some(DualMeanSpec {
            left_group: left.group,
            left_min: left.min_periods.max(1),
            right_group: right.group,
            right_min: right.min_periods.max(1),
        })
    }

    fn single_mean_fast_min(groups_len: usize, output: &TypedOutputPlan) -> Option<u64> {
        let is_single = groups_len == 1
            && output.group == 0
            && output.kind == TypedOutputKind::Statistic(Statistic::Mean);
        is_single.then_some(output.min_periods.max(1))
    }

    fn single_sum_fast_min(groups_len: usize, output: &TypedOutputPlan) -> Option<u64> {
        let is_single = groups_len == 1
            && output.group == 0
            && output.kind == TypedOutputKind::Statistic(Statistic::Sum);
        is_single.then_some(output.min_periods)
    }

    fn try_fill_numeric_fast(
        &self,
        table: &mut StateTable,
        resolved: &[EntityId],
        locals: &[usize],
        inputs: &[TypedGroupInput],
    ) -> Result<Option<ArrayRef>> {
        if !indicator::numeric_only(&self.groups) {
            return Ok(None);
        }
        let Some(TypedGroupInput::Single(values)) = inputs.first() else {
            return Ok(None);
        };
        let [output] = self.outputs.as_slice() else {
            return Ok(None);
        };
        if let Some(minimum) = Self::single_mean_fast_min(self.groups.len(), output) {
            return table.write_numeric_single_mean_fast(
                0,
                resolved,
                locals,
                values,
                self.nan_as_value,
                minimum,
            );
        }
        if let Some(minimum) = Self::single_sum_fast_min(self.groups.len(), output) {
            return table.write_numeric_single_sum_fast(
                0,
                resolved,
                locals,
                values,
                self.nan_as_value,
                minimum,
            );
        }
        if let Some(spec) = Self::dual_mean_fast_spec(self.groups.len(), output) {
            return table.write_numeric_dual_mean_diff_fast(
                0,
                resolved,
                locals,
                values,
                self.nan_as_value,
                spec,
            );
        }
        Ok(None)
    }

    fn append_slab_row(
        &self,
        table: &mut StateTable,
        position: indicator::EntityRow<'_>,
        inputs: &[TypedGroupInput],
        row: usize,
        builders: &mut [SlabBuilder],
        scratch: &mut indicator::RowScratch,
    ) -> Result<()> {
        let readouts = indicator::update_into(
            table,
            position,
            &self.groups,
            inputs,
            row,
            self.nan_as_value,
            scratch,
        )?;
        for (builder, output) in builders.iter_mut().zip(&self.outputs) {
            builder.append_row(&self.groups, output, &readouts, position.node_id)?;
        }
        Ok(())
    }

    fn write_slab_ticks(
        &self,
        table: &mut StateTable,
        resolved: &Vec<EntityId>,
        args: (&[usize], usize, &[TypedGroupInput], &str),
        builders: &mut [SlabBuilder],
    ) -> Result<bool> {
        let (locals, input_rows, inputs, node_id) = args;
        let Some(seed) = batch_ewma_seed(&self.groups, resolved, input_rows) else {
            return self.write_numeric_slab_ticks(table, resolved, locals, inputs, builders);
        };
        let [TypedGroupInput::Single(values)] = inputs else {
            return Err(internal_error("rolling EWMA slab input mismatch"));
        };
        if let ([SlabBuilder::Float(builder)], [output]) = (&mut *builders, self.outputs.as_slice())
        {
            let minimum = output.min_periods;
            indicator::fill_ewma(table, resolved, locals, values, seed, node_id, |state| {
                builder.append_option((state.valid_count >= minimum).then_some(state.value));
                Ok(())
            })?;
            return Ok(true);
        }
        indicator::fill_ewma(table, resolved, locals, values, seed, node_id, |state| {
            for (builder, output) in builders.iter_mut().zip(&self.outputs) {
                let SlabBuilder::Float(builder) = builder else {
                    return Err(internal_error("rolling EWMA slab output type mismatch"));
                };
                builder.append_option(
                    (state.valid_count >= output.min_periods).then_some(state.value),
                );
            }
            Ok(())
        })?;
        Ok(true)
    }

    fn fill_slab_fallback(
        &self,
        table: &mut StateTable,
        resolved: &[EntityId],
        routing: &EntityRouting,
        positions: &mut [u64],
        batch: (&[TypedGroupInput], usize, &str),
        builders: &mut [SlabBuilder],
    ) -> Result<()> {
        let (inputs, input_rows, node_id) = batch;
        let mut scratch = indicator::RowScratch::new(&self.groups);
        for (row, &local) in row_ids(&routing.entity_ids, input_rows).iter().enumerate() {
            let ordered_position = positions.get_mut(local).map_or(0, |position| {
                let previous = *position;
                *position += 1;
                previous
            });
            self.append_slab_row(
                table,
                indicator::EntityRow {
                    entity: resolved[local],
                    first: routing.rows[local].first == row,
                    ordered_position,
                    node_id,
                },
                inputs,
                row,
                builders,
                &mut scratch,
            )?;
        }
        Ok(())
    }

    fn try_fill_fast_outputs(
        &self,
        table: &mut StateTable,
        fast_args: &indicator::BatchFastArgs<'_>,
    ) -> Result<Option<SlabOutputs>> {
        if let Some(array) = self.try_fill_numeric_fast(
            table,
            fast_args.resolved,
            fast_args.locals,
            fast_args.inputs,
        )? {
            return Ok(Some(SlabOutputs::Monolithic(vec![array])));
        }
        if let Some(chunks) = indicator::try_fill_ewma_chunked(table, fast_args)? {
            return Ok(Some(SlabOutputs::Chunked(chunks)));
        }
        Ok(indicator::try_fill_indicators_fast(table, fast_args)?.map(SlabOutputs::Monolithic))
    }

    fn fill_slab_outputs(
        &self,
        table: &mut StateTable,
        inputs: &[TypedGroupInput],
        routing: &EntityRouting,
        input_rows: usize,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<SlabOutputs> {
        let track_positions = self.groups.iter().any(|group| {
            matches!(
                group,
                TypedGroupPlan::Rsi { .. } | TypedGroupPlan::Atr { .. }
            )
        });
        let (resolved, mut positions) =
            Self::prepare_slab_entities(table, routing, node_id, track_positions)?;
        let locals = &routing.entity_ids;
        let _stage = observer.map(|recorder| recorder.stage(RollingStage::NumericUpdate));
        let fast_args = indicator::BatchFastArgs {
            resolved: &resolved,
            locals,
            positions: &positions,
            groups: &self.groups,
            inputs,
            outputs: &self.outputs,
            input_rows,
            node_id,
        };
        if let Some(outputs) = self.try_fill_fast_outputs(table, &fast_args)? {
            Self::record_serial_work(observer, input_rows);
            return Ok(outputs);
        }
        let mut builders = self
            .outputs
            .iter()
            .map(|output| SlabBuilder::new(output, input_rows))
            .collect::<Result<Vec<_>>>()?;
        if !self.write_slab_ticks(
            table,
            &resolved,
            (locals, input_rows, inputs, node_id),
            &mut builders,
        )? {
            self.fill_slab_fallback(
                table,
                &resolved,
                routing,
                &mut positions,
                (inputs, input_rows, node_id),
                &mut builders,
            )?;
        }
        Self::record_serial_work(observer, input_rows);
        builders
            .into_iter()
            .map(SlabBuilder::finish)
            .collect::<Result<Vec<_>>>()
            .map(SlabOutputs::Monolithic)
    }

    #[cfg(test)]
    fn fill_slab_rows(
        &self,
        table: &mut StateTable,
        inputs: &[TypedGroupInput],
        routing: &EntityRouting,
        input_rows: usize,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<Vec<ArrayRef>> {
        self.fill_slab_outputs(table, inputs, routing, input_rows, node_id, observer)
            .map(SlabOutputs::into_monolithic)
    }

    fn record_serial_work(observer: Option<&RollingMetricsRecorder>, input_rows: usize) {
        if let Some(recorder) = observer {
            recorder.add(RollingWork::NumericRows, input_rows);
            recorder.add(RollingWork::NumericSerialCalls, 1);
        }
    }

    fn begin_slab<'a>(
        &self,
        state: &'a mut RollingKernelState,
        input: &RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<PendingSlab<'a>> {
        self.validate_state(state, node_id)?;
        let batch = self.slab_input(input, node_id)?;
        let (routing, entity_encode_ns) = self.route_slab(state, input, node_id, observer)?;
        let created = state.slab.is_none();
        self.ensure_slab(state);
        let table = state.slab.as_mut().expect("slab initialized");
        let previous_charge = charge(table, node_id)?;
        table.begin()?;
        Ok(PendingSlab {
            state,
            batch,
            routing,
            entity_encode_ns,
            rows: input.num_rows(),
            update: Some(SlabUpdate {
                previous_charge,
                created,
            }),
        })
    }

    pub(in crate::operator::rolling) fn prepare_slab_ordered_stream(
        &self,
        state: &mut RollingKernelState,
        input: &RecordBatch,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<StreamKernelUpdate> {
        self.begin_slab(state, input, node_id, observer)?
            .serial(self, node_id, observer)
    }
}

/// Keep the first tick guarded even when a managed callback is dropped at an await.
struct PendingSlab<'a> {
    state: &'a mut RollingKernelState,
    update: Option<SlabUpdate>,
    batch: SlabInput,
    routing: EntityRouting,
    entity_encode_ns: u64,
    rows: usize,
}

impl Drop for PendingSlab<'_> {
    fn drop(&mut self) {
        if let Some(update) = self.update.take() {
            update.rollback(self.state);
        }
    }
}

impl PendingSlab<'_> {
    fn serial(
        mut self,
        plan: &RollingKernelPlan,
        node_id: &str,
        observer: Option<&RollingMetricsRecorder>,
    ) -> Result<StreamKernelUpdate> {
        let outputs = plan.fill_slab_outputs(
            self.state.slab.as_mut().expect("slab initialized"),
            &self.batch.inputs,
            &self.routing,
            self.rows,
            node_id,
            observer,
        )?;
        Ok(self.finish_outputs(plan, outputs))
    }

    fn finish_outputs(
        &mut self,
        plan: &RollingKernelPlan,
        outputs: SlabOutputs,
    ) -> StreamKernelUpdate {
        let (columns, chunked_columns) = match outputs {
            SlabOutputs::Monolithic(cols) => (cols, None),
            SlabOutputs::Chunked(chunks) => (Vec::new(), Some(chunks)),
        };
        // Routing reserves for resident entities; delivery only retains the touched subset.
        let mut entity_rows = std::mem::take(&mut self.routing.rows);
        entity_rows.shrink_to_fit();
        let local = RollingKernelState {
            kernel_fingerprint: Some(plan.fingerprint.clone()),
            last_identity: self.batch.last_identity.take(),
            ..RollingKernelState::default()
        };
        StreamKernelUpdate {
            execution: RollingKernelExecution {
                columns,
                entity_ids: std::mem::take(&mut self.routing.entity_ids),
                entity_rows,
                metrics: RollingKernelMetrics {
                    entity_encode_ns: self.entity_encode_ns,
                    entities: self.routing.keys.len(),
                    input_rows: self.rows,
                    output_rows: self.rows,
                    state_bytes: self
                        .state
                        .slab
                        .as_ref()
                        .map_or(0, StateTable::logical_bytes),
                    ..RollingKernelMetrics::default()
                },
                state: local,
            },
            chunked_columns,
            in_place: None,
            slab: self.update.take(),
        }
    }
}

#[cfg(test)]
mod tests {
    mod mean_lanes;
    use std::sync::Arc;

    use datafusion::arrow::{
        array::{Array, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };

    use super::super::{
        KernelComplexity, KernelSelection, OutputStorage, ROLLING_KERNEL_PLAN_VERSION,
        RollingKernelPlan, RollingKernelState, Statistic, TypedFrame, TypedGroupPlan,
        TypedOutputKind, TypedOutputPlan,
    };

    fn plan() -> RollingKernelPlan {
        RollingKernelPlan {
            version: ROLLING_KERNEL_PLAN_VERSION,
            state_layout_version: 7,
            selection: KernelSelection::OrderedPrimitive,
            complexity: KernelComplexity::AmortizedConstant,
            event_time_index: 0,
            order_columns: vec![0, 1],
            partition_columns: vec![1],
            sequence_columns: Vec::new(),
            nan_as_value: false,
            shared_rows: None,
            groups: vec![TypedGroupPlan::Numeric {
                input_index: 2,
                frame: TypedFrame::Rows(2),
                dispersion: true,
            }],
            outputs: [
                (Statistic::Mean, OutputStorage::Float64),
                (Statistic::Sum, OutputStorage::Float64),
                (Statistic::Count, OutputStorage::Count),
                (Statistic::Variance, OutputStorage::Float64),
            ]
            .into_iter()
            .map(|(statistic, storage)| TypedOutputPlan {
                group: 0,
                kind: TypedOutputKind::Statistic(statistic),
                storage,
                min_periods: 1,
                ddof: 0,
            })
            .collect(),
            fallback_reason: None,
            estimated_state_bytes_per_entity: 0,
            fingerprint: "slab-test".to_owned(),
            checkpoint_fingerprint: None,
            decay_pool: None,
        }
    }

    fn input(times: &[i64], values: &[Option<f64>]) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new(
                "time",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("key", DataType::Utf8, false),
            Field::new("value", DataType::Float64, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(TimestampMicrosecondArray::from_iter_values(
                    times.iter().copied(),
                )),
                Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                    "a",
                    times.len(),
                ))),
                Arc::new(Float64Array::from(values.to_vec())),
            ],
        )
        .unwrap()
    }

    #[test]
    fn single_count_and_variance_ticks_skip_generic_readout() {
        let batch = input(
            &[1, 2, 3, 4, 5, 6, 7],
            &[
                Some(3.0),
                Some(5.0),
                None,
                Some(9.0),
                Some(f64::NAN),
                Some(4.0),
                Some(8.0),
            ],
        );
        let visits = [Statistic::Count, Statistic::Variance].map(|statistic| {
            let mut plan = plan();
            plan.outputs
                .retain(|output| output.kind == TypedOutputKind::Statistic(statistic));
            plan.outputs[0].min_periods = 2;
            let variance = matches!(statistic, Statistic::Variance);
            plan.outputs[0].ddof = u8::from(variance);
            plan.groups[0] = TypedGroupPlan::Numeric {
                input_index: 2,
                frame: TypedFrame::Rows(2),
                dispersion: variance,
            };
            let mut state = RollingKernelState::default();
            super::GENERIC_SLAB_READOUTS.set(0);
            let mut update = plan
                .prepare_slab_ordered_stream(&mut state, &batch, "r", None)
                .unwrap();
            let actual = update.take_columns();
            let expected = if variance {
                Float64Array::from(vec![None, Some(2.0), None, None, None, None, Some(8.0)])
                    .to_data()
            } else {
                UInt64Array::from(vec![None, Some(2), None, None, None, None, Some(2)]).to_data()
            };
            assert_eq!(actual[0].to_data(), expected);
            update.rollback(&mut state);
            assert!(state.slab.is_none());
            super::GENERIC_SLAB_READOUTS.get()
        });
        assert_eq!(visits, [0, 0]);
    }

    #[test]
    fn partial_numeric_tick_uses_the_same_allocation_path_as_complete_ticks() {
        let mut plan = plan();
        plan.groups = vec![TypedGroupPlan::Numeric {
            input_index: 2,
            frame: TypedFrame::Rows(20),
            dispersion: false,
        }];
        plan.outputs.truncate(1);
        let entities = 64;
        let names: Vec<_> = (0..entities)
            .map(|index| format!("symbol-{index}"))
            .collect();
        let measure = |rows: i32| {
            let times: Vec<_> = (0..rows).map(i64::from).collect();
            let values: Vec<_> = (0..rows).map(|row| Some(f64::from(row))).collect();
            let fixture = input(&times, &values);
            let keys = names.iter().map(String::as_str).cycle().take(times.len());
            let mut columns = fixture.columns().to_vec();
            columns[1] = Arc::new(StringArray::from_iter_values(keys));
            let fixture = RecordBatch::try_new(fixture.schema(), columns).unwrap();
            let mut state = RollingKernelState::default();
            let mut update = None;
            let allocation = allocation_counter::measure(|| {
                update = Some(
                    plan.prepare_slab_ordered_stream(&mut state, &fixture, "r", None)
                        .unwrap(),
                );
            });
            let mut update = update.unwrap();
            let output = update.take_columns();
            let means = output[0].as_any().downcast_ref::<Float64Array>().unwrap();
            assert_eq!(means.len(), times.len());
            assert_eq!(means.null_count(), 0);
            for row in 0..rows {
                let oldest = row - (row / entities).min(19) * entities;
                let expected = f64::from(oldest + row) / 2.0;
                assert_eq!(
                    means.value(usize::try_from(row).unwrap()).to_bits(),
                    expected.to_bits()
                );
            }
            update.rollback(&mut state);
            assert!(state.slab.is_none());
            allocation
        };
        let complete = measure(9_984);
        let partial = measure(10_000);
        eprintln!("complete {complete:?}; partial {partial:?}");
        assert!(complete.count_total < 1_024);
        assert!(partial.count_total <= complete.count_total + 64);
    }

    #[test]
    fn test_numeric_slab_reuses_local_entity_indices_for_repeated_ticks() {
        let mut plan = plan();
        plan.outputs.truncate(1);
        let measure = |rows: usize| {
            let times = (0..i64::try_from(rows).unwrap()).collect::<Vec<_>>();
            let fixture = input(&times, &vec![Some(2.0); rows]);
            let mut columns = fixture.columns().to_vec();
            columns[1] = Arc::new(StringArray::from_iter_values(
                ["a", "b", "c", "d"].into_iter().cycle().take(rows),
            ));
            let fixture = RecordBatch::try_new(fixture.schema(), columns).unwrap();
            let mut state = RollingKernelState::default();
            plan.ensure_slab(&mut state);
            let inputs = plan.slab_input(&fixture, "r").unwrap();
            let (routing, _) = plan.route_slab(&state, &fixture, "r", None).unwrap();
            let table = state.slab.as_mut().unwrap();
            table.begin().unwrap();
            let mut result = None;
            let allocation = allocation_counter::measure(|| {
                result = Some(
                    plan.fill_slab_rows(table, &inputs.inputs, &routing, rows, "r", None)
                        .unwrap(),
                );
            });
            let result = result.unwrap();
            let means = result[0].as_any().downcast_ref::<Float64Array>().unwrap();
            assert_eq!(means.len(), rows);
            assert!(means.iter().all(|x| x == Some(2.0)));
            table.rollback().unwrap();
            allocation.bytes_total
        };
        let short = measure(4_096);
        let long = measure(32_768);
        // After routing, only the Float64 result and its validity grow with the row count.
        assert!(
            long - short <= (32_768 - 4_096) * 9,
            "four resident keys required {short} and {long} bytes after routing"
        );
    }

    fn average_plan() -> RollingKernelPlan {
        let mut plan = plan();
        plan.groups = vec![TypedGroupPlan::Ewma {
            input_index: 2,
            alpha: 0.0,
            cumulative: true,
        }];
        plan.outputs = [1, 3]
            .map(|min_periods| TypedOutputPlan {
                group: 0,
                kind: TypedOutputKind::Ewma,
                storage: OutputStorage::Float64,
                min_periods,
                ddof: 0,
            })
            .into();
        plan
    }

    #[test]
    fn cumulative_mean_allocations_scale_with_entities_and_validate_each_readout() {
        let plan = average_plan();
        let measure = |rows: i32| {
            let times = (0..rows).map(i64::from).collect::<Vec<_>>();
            let values = (0..rows)
                .map(|row| match row % 16 {
                    6 => None,
                    9 => Some(f64::NAN),
                    _ => Some(f64::from(row)),
                })
                .collect::<Vec<_>>();
            let record = input(&times, &values);
            let mut columns = record.columns().to_vec();
            columns[1] = Arc::new(StringArray::from_iter_values(
                ["a", "b", "c", "d"].into_iter().cycle().take(times.len()),
            ));
            let record = RecordBatch::try_new(record.schema(), columns).unwrap();
            let mut state = RollingKernelState::default();
            let mut update = None;
            let counts = allocation_counter::measure(|| {
                update = Some(
                    plan.prepare_slab_ordered_stream(&mut state, &record, "r", None)
                        .unwrap(),
                );
            });
            let mut update = update.unwrap();
            let columns = update.take_columns();
            for (column, minimum) in columns.iter().zip([1, 3]) {
                let means = column.as_any().downcast_ref::<Float64Array>().unwrap();
                let mut groups = [(0_u32, 0.0); 4];
                for (row, &value) in values.iter().enumerate() {
                    let (count, sum) = &mut groups[row % groups.len()];
                    if let Some(value) = value.filter(|value| !value.is_nan()) {
                        *count += 1;
                        *sum += value;
                    }
                    assert_eq!(means.is_valid(row), *count >= minimum);
                    if *count >= minimum {
                        assert!((means.value(row) - *sum / f64::from(*count)).abs() < 1e-10);
                    }
                }
            }
            update.rollback(&mut state);
            assert!(state.slab.is_none());
            counts.count_total
        };
        let short = measure(256);
        let long = measure(4_096);
        eprintln!("four entities, 256/4,096 rows: {short}/{long} allocations");
        assert!(
            long <= short + 32,
            "same four entities required {short} allocations for 256 rows and {long} for 4096"
        );
    }

    #[test]
    fn periodic_average_reserves_one_state_buffer_and_keeps_the_tail() {
        let mut plan = average_plan();
        plan.outputs.truncate(1);
        let mut state = RollingKernelState::default();
        plan.ensure_slab(&mut state);
        let table = state.slab.as_mut().unwrap();
        table.begin().unwrap();
        let entities = (0..64)
            .map(|key| {
                table
                    .resolve_or_append(super::EntityKey::new(vec![key]))
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let locals = (0..entities.len()).collect::<Vec<_>>();
        let input = Float64Array::from_iter_values((0..1_027).map(f64::from));
        let seed = super::batch_ewma_seed(&plan.groups, &entities, input.len()).unwrap();
        let mut values = Vec::with_capacity(64 + input.len());
        let mut run = |input: &Float64Array| {
            super::indicator::fill_ewma(table, &entities, &locals, input, seed, "r", |s| {
                values.push(s.value);
                Ok(())
            })
            .unwrap();
        };
        // Touch the state pages before measuring the recurrence scratch space.
        run(&Float64Array::new_null(64));
        let allocation = allocation_counter::measure(|| run(&input));
        assert_eq!(
            allocation.bytes_total,
            u64::try_from(entities.len() * size_of::<super::TypedEwmaState>()).unwrap()
        );
        assert_eq!(values.len(), 64 + input.len());
        assert_eq!(&values[values.len() - 3..], &[512.0, 513.0, 514.0]);
    }

    #[test]
    fn average_scratch_admission_includes_live_entity_ids() {
        let mut table = super::StateTable::new();
        table.begin().unwrap();
        let first = table
            .resolve_or_append(super::EntityKey::new(vec![0]))
            .unwrap();
        let second = table
            .resolve_or_append(super::EntityKey::new(vec![1]))
            .unwrap();
        let mut resolved = Vec::with_capacity(8);
        resolved.extend([first, second]);
        let minimum_rows = resolved.capacity()
            + (resolved.len() * size_of::<super::TypedEwmaState>())
                .div_ceil(size_of::<super::EntityId>());
        let average = average_plan();
        assert!(super::batch_ewma_seed(&average.groups, &resolved, minimum_rows - 1).is_none());
        assert!(super::batch_ewma_seed(&plan().groups, &resolved, minimum_rows).is_none());
        assert!(super::batch_ewma_seed(&average.groups, &resolved, minimum_rows).is_some());
    }

    #[test]
    fn cumulative_mean_overflow_mid_batch_preserves_committed_state() {
        let plan = average_plan();
        let mut state = RollingKernelState::default();
        let record = input(&[1, 2], &[Some(1.0), Some(2.0)]);
        let mut columns = record.columns().to_vec();
        columns[1] = Arc::new(StringArray::from(vec!["a", "b"]));
        let seed = RecordBatch::try_new(record.schema(), columns).unwrap();
        plan.prepare_slab_ordered_stream(&mut state, &seed, "r", None)
            .unwrap()
            .commit(&mut state);
        let (mut routing, _) = plan.route_slab(&state, &seed, "r", None).unwrap();
        let table = state.slab.as_mut().unwrap();
        table.begin().unwrap();
        let b = table
            .resolve_or_append(super::EntityKey::new(routing.keys.pop().unwrap()))
            .unwrap();
        table.set_u64(1, b, u64::MAX).unwrap();
        table.commit().unwrap();
        let committed = RollingKernelPlan::encode_slab_state(&state).unwrap();

        let mut state = plan
            .decode_slab_state(&committed, RollingKernelPlan::slab_last_identity(&state))
            .unwrap();
        let times = (3..19).collect::<Vec<_>>();
        let record = input(&times, &[Some(5.0); 16]);
        let mut columns = record.columns().to_vec();
        columns[1] = Arc::new(StringArray::from_iter_values(
            (0..times.len()).map(|row| if row == 3 { "b" } else { "a" }),
        ));
        let batch = RecordBatch::try_new(record.schema(), columns).unwrap();
        let Err(error) = plan.prepare_slab_ordered_stream(&mut state, &batch, "r", None) else {
            panic!("the second entity has exhausted its valid sample count");
        };
        assert!(error.to_string().contains("EWMA sample count overflowed"));
        assert_eq!(
            RollingKernelPlan::encode_slab_state(&state).unwrap(),
            committed
        );
    }

    #[test]
    fn repeated_numeric_tick_matches_dense_slices_after_restore_and_retry() {
        let plan = plan();
        let mut original = RollingKernelState::default();
        let seed = input(&[0], &[Some(3.0)]);
        plan.prepare_slab_ordered_stream(&mut original, &seed, "r", None)
            .unwrap()
            .commit(&mut original);
        let encoded = RollingKernelPlan::encode_slab_state(&original).unwrap();
        let mut restored = plan
            .decode_slab_state(&encoded, RollingKernelPlan::slab_last_identity(&original))
            .unwrap();

        // Start with a new resident so dense IDs differ from the on-disk order.
        let times = (1..=1_027).map(i64::from).collect::<Vec<_>>();
        let values = (1..=1_027)
            .map(|i| match i % 13 {
                0 => None,
                1 => Some(f64::NAN),
                _ => Some(f64::from(i) / 3.0),
            })
            .collect::<Vec<_>>();
        let batch = input(&times, &values);
        let mut columns = batch.columns().to_vec();
        columns[1] = Arc::new(StringArray::from_iter_values(
            ["é", "a", "c", ""].into_iter().cycle().take(times.len()),
        ));
        let batch = RecordBatch::try_new(batch.schema(), columns).unwrap();
        let mut update = plan
            .prepare_slab_ordered_stream(&mut restored, &batch, "r", None)
            .unwrap();
        let ids = update.entity_ids();
        assert_eq!(ids.len(), batch.num_rows());
        assert!(
            ids.iter()
                .copied()
                .eq((0..4).cycle().take(batch.num_rows()))
        );
        update.rollback(&mut restored);
        assert_eq!(
            restored.canonical_state_for_test(),
            original.canonical_state_for_test()
        );

        let mut update = plan
            .prepare_slab_ordered_stream(&mut restored, &batch, "r", None)
            .unwrap();
        let whole = update.take_columns();
        update.commit(&mut restored);
        for (start, count) in [(0, 512), (512, 515)] {
            let slice = batch.slice(start, count);
            let mut dense = plan
                .prepare_slab_ordered_stream(&mut original, &slice, "r", None)
                .unwrap();
            for (column, expected) in whole.iter().zip(dense.take_columns()) {
                assert_eq!(column.slice(start, count).to_data(), expected.to_data());
            }
            dense.commit(&mut original);
        }
        assert_eq!(
            restored.canonical_state_for_test(),
            original.canonical_state_for_test()
        );
    }

    #[test]
    fn kernel_slab_commit_and_rollback_preserve_aggregates_and_history() {
        let plan = plan();
        let mut state = RollingKernelState::default();
        let empty = state.canonical_state_for_test();
        let first = input(&[1, 2], &[Some(1.0), Some(3.0)]);
        let mut update = plan
            .prepare_slab_ordered_stream(&mut state, &first, "r", None)
            .unwrap();
        let columns = update.take_columns();
        let mean = columns[0].as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(mean.value(0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(mean.value(1).to_bits(), 2.0_f64.to_bits());
        let sum = columns[1].as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(sum.value(1).to_bits(), 4.0_f64.to_bits());
        let count = columns[2].as_any().downcast_ref::<UInt64Array>().unwrap();
        assert_eq!(count.value(1), 2);
        let variance = columns[3].as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(variance.value(1).to_bits(), 1.0_f64.to_bits());
        update.rollback(&mut state);
        assert_eq!(state.canonical_state_for_test(), empty);

        let update = plan
            .prepare_slab_ordered_stream(&mut state, &first, "r", None)
            .unwrap();
        update.commit(&mut state);
        let committed = state.canonical_state_for_test();
        let second = input(&[3], &[Some(5.0)]);
        let mut update = plan
            .prepare_slab_ordered_stream(&mut state, &second, "r", None)
            .unwrap();
        let columns = update.take_columns();
        let mean = columns[0].as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(mean.value(0).to_bits(), 4.0_f64.to_bits());
        update.rollback(&mut state);
        assert_eq!(state.canonical_state_for_test(), committed);
    }

    #[test]
    fn sparse_slab_update_retains_only_touched_entity_statistics() {
        const RESIDENTS: usize = 128;
        let plan = plan();
        let mut state = RollingKernelState::default();
        let seed = input(&[1; RESIDENTS], &[Some(1.0); RESIDENTS]);
        let mut columns = seed.columns().to_vec();
        columns[1] = Arc::new(StringArray::from_iter_values(
            (0..RESIDENTS).map(|id| format!("key-{id:03}")),
        ));
        let seed = RecordBatch::try_new(seed.schema(), columns).unwrap();
        plan.prepare_slab_ordered_stream(&mut state, &seed, "r", None)
            .unwrap()
            .commit(&mut state);
        let before = state.canonical_state_for_test();

        let times = (2..).take(RESIDENTS).collect::<Vec<_>>();
        let sparse = input(&times, &[Some(3.0); RESIDENTS]);
        let mut columns = sparse.columns().to_vec();
        columns[1] = Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
            "key-064", RESIDENTS,
        )));
        let sparse = RecordBatch::try_new(sparse.schema(), columns).unwrap();
        let mut update = plan
            .prepare_slab_ordered_stream(&mut state, &sparse, "r", None)
            .unwrap();
        let rows = update.entity_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].count, rows[0].first), (RESIDENTS, 0));
        let capacity = rows.capacity();
        assert_eq!(update.entity_ids().as_ref(), [0; RESIDENTS]);
        let output = update.take_columns();
        let sums = output[1].as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(sums.value(0).to_bits(), 4.0_f64.to_bits());
        assert!(
            sums.values()[1..]
                .iter()
                .all(|value| value.to_bits() == 6.0_f64.to_bits())
        );
        update.rollback(&mut state);
        assert_eq!(state.canonical_state_for_test(), before);
        assert_eq!(
            capacity, 1,
            "prepared capacities after touching one resident"
        );
    }

    #[test]
    fn multi_window_slab_shares_history_and_restores_every_accumulator() {
        let mut plan = plan();
        plan.groups = vec![
            TypedGroupPlan::Numeric {
                input_index: 2,
                frame: TypedFrame::Rows(2),
                dispersion: true,
            },
            TypedGroupPlan::Numeric {
                input_index: 2,
                frame: TypedFrame::Rows(4),
                dispersion: true,
            },
        ];
        plan.outputs = vec![
            TypedOutputPlan {
                group: 0,
                kind: TypedOutputKind::Statistic(Statistic::Mean),
                storage: OutputStorage::Float64,
                min_periods: 1,
                ddof: 0,
            },
            TypedOutputPlan {
                group: 1,
                kind: TypedOutputKind::Statistic(Statistic::Mean),
                storage: OutputStorage::Float64,
                min_periods: 1,
                ddof: 0,
            },
        ];
        let mut state = RollingKernelState::default();
        let first = input(&[1, 2, 3, 4], &[Some(1.0), Some(3.0), Some(5.0), Some(7.0)]);
        let update = plan
            .prepare_slab_ordered_stream(&mut state, &first, "r", None)
            .unwrap();
        update.commit(&mut state);
        assert_eq!(
            RollingKernelPlan::slab_history_for_test(&state)
                .unwrap()
                .len(),
            4,
            "dual windows must retain one shared history"
        );

        let encoded = RollingKernelPlan::encode_slab_state(&state).unwrap();
        let mut restored = plan
            .decode_slab_state(&encoded, RollingKernelPlan::slab_last_identity(&state))
            .unwrap();
        assert_eq!(
            restored.canonical_state_for_test(),
            state.canonical_state_for_test()
        );
        let second = input(&[5], &[Some(9.0)]);
        let mut uninterrupted = state.clone();
        for current in [&mut state, &mut restored] {
            let update = plan
                .prepare_slab_ordered_stream(current, &second, "r", None)
                .unwrap();
            update.commit(current);
        }
        assert_eq!(
            restored.canonical_state_for_test(),
            state.canonical_state_for_test()
        );
        let update = plan
            .prepare_slab_ordered_stream(&mut uninterrupted, &second, "r", None)
            .unwrap();
        let columns = update.execution.columns;
        let fast = columns[0].as_any().downcast_ref::<Float64Array>().unwrap();
        let slow = columns[1].as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(fast.value(0).to_bits(), 8.0_f64.to_bits());
        assert_eq!(slow.value(0).to_bits(), 6.0_f64.to_bits());
    }

    #[test]
    fn narrow_window_rebuild_uses_only_its_own_history() {
        let mut plan = plan();
        plan.groups = vec![
            TypedGroupPlan::Numeric {
                input_index: 2,
                frame: TypedFrame::Rows(2),
                dispersion: true,
            },
            TypedGroupPlan::Numeric {
                input_index: 2,
                frame: TypedFrame::Rows(4),
                dispersion: true,
            },
        ];
        plan.outputs = [0, 1]
            .into_iter()
            .map(|group| TypedOutputPlan {
                group,
                kind: TypedOutputKind::Statistic(Statistic::Mean),
                storage: OutputStorage::Float64,
                min_periods: 1,
                ddof: 0,
            })
            .collect();
        let times = (1..=64).collect::<Vec<_>>();
        let values = (1..=64)
            .map(|value| Some(f64::from(value)))
            .collect::<Vec<_>>();
        let mut state = RollingKernelState::default();
        let update = plan
            .prepare_slab_ordered_stream(&mut state, &input(&times, &values), "r", None)
            .unwrap();
        let columns = update.execution.columns;
        let narrow = columns[0].as_any().downcast_ref::<Float64Array>().unwrap();
        let wide = columns[1].as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(narrow.value(63).to_bits(), 63.5_f64.to_bits());
        assert_eq!(wide.value(63).to_bits(), 62.5_f64.to_bits());
    }

    #[test]
    fn slab_encodes_each_distinct_utf8_key_once_on_cold_and_warm_batches() {
        let plan = plan();
        let mut state = RollingKernelState::default();
        for start in [0, 6] {
            let times = (start..start + 6).collect::<Vec<_>>();
            let seed = input(&times, &[Some(1.0); 6]);
            let mut columns = seed.columns().to_vec();
            columns[1] = Arc::new(StringArray::from(vec!["é", "a", "", "a", "é", ""]));
            let batch = RecordBatch::try_new(seed.schema(), columns).unwrap();
            let expected = plan.encoded_entity_routing(&batch, 3, "r").unwrap();
            super::super::take_direct_entity_key_encodings();
            let (routing, _) = plan.route_slab(&state, &batch, "r", None).unwrap();
            assert_eq!(super::super::take_direct_entity_key_encodings(), 3);
            assert_eq!(routing.keys, expected.keys);
            assert_eq!(routing.rows, expected.rows);
            assert_eq!(routing.entity_ids, expected.entity_ids);
            plan.prepare_slab_ordered_stream(&mut state, &batch, "r", None)
                .unwrap()
                .commit(&mut state);
        }
    }

    #[test]
    fn warm_slab_routes_uniform_utf8_without_encoding_every_row() {
        const ROWS: usize = 64_000;
        let plan = plan();
        let mut state = RollingKernelState::default();
        plan.prepare_slab_ordered_stream(&mut state, &input(&[0], &[Some(1.0)]), "r", None)
            .unwrap()
            .commit(&mut state);
        let fixture = input(&vec![1; ROWS], &vec![Some(1.0); ROWS]);
        let measure = |batch: &RecordBatch| {
            let expected = plan.encoded_entity_routing(batch, 16, "r").unwrap();
            let mut actual = None;
            let usage = allocation_counter::measure(|| {
                actual = Some(plan.route_slab(&state, batch, "r", None).unwrap().0);
            });
            let actual = actual.unwrap();
            assert_eq!(actual.keys, expected.keys);
            assert_eq!(actual.rows, expected.rows);
            assert_eq!(
                super::row_ids(&actual.entity_ids, batch.num_rows()).as_ref(),
                expected.entity_ids
            );
            usage
        };
        let uniform = measure(&fixture);
        let mut columns = fixture.columns().to_vec();
        columns[1] = Arc::new(StringArray::from_iter_values(
            (0..ROWS).map(|row| if row == ROWS / 2 { "é" } else { "a" }),
        ));
        let mixed = measure(&RecordBatch::try_new(fixture.schema(), columns).unwrap());
        eprintln!("uniform {uniform:?}; mixed {mixed:?}");
        assert!(uniform.bytes_total <= 4096);
    }

    #[test]
    fn restored_slab_resolves_a_new_uniform_key_before_continuing_the_original() {
        let plan = plan();
        let mut state = RollingKernelState::default();
        plan.prepare_slab_ordered_stream(&mut state, &input(&[0], &[Some(3.0)]), "r", None)
            .unwrap()
            .commit(&mut state);
        let encoded = RollingKernelPlan::encode_slab_state(&state).unwrap();
        let mut restored = plan
            .decode_slab_state(&encoded, RollingKernelPlan::slab_last_identity(&state))
            .unwrap();
        for (start, key, expected) in [(1, "é", 9.0_f64), (3, "a", 6.0_f64)] {
            let fixture = input(&[start, start + 1], &[Some(9.0), Some(11.0)]);
            let mut columns = fixture.columns().to_vec();
            columns[1] = Arc::new(StringArray::from(vec![key, key]));
            let batch = RecordBatch::try_new(fixture.schema(), columns).unwrap();
            let mut update = plan
                .prepare_slab_ordered_stream(&mut restored, &batch, "r", None)
                .unwrap();
            let output = update.take_columns();
            let means = output[0].as_any().downcast_ref::<Float64Array>().unwrap();
            assert_eq!(means.value(0).to_bits(), expected.to_bits());
            assert_eq!(means.value(1).to_bits(), 10.0_f64.to_bits());
            update.commit(&mut restored);
        }
    }

    #[test]
    fn dual_mean_difference_uses_slab_and_skips_generic_readouts() {
        use super::super::{TypedFloatReadout, TypedFloatReadoutKind};

        let mut plan = plan();
        plan.groups = vec![
            TypedGroupPlan::Numeric {
                input_index: 2,
                frame: TypedFrame::Rows(5),
                dispersion: false,
            },
            TypedGroupPlan::Numeric {
                input_index: 2,
                frame: TypedFrame::Rows(20),
                dispersion: false,
            },
        ];
        plan.outputs = vec![TypedOutputPlan {
            group: 0,
            kind: TypedOutputKind::Difference {
                left: TypedFloatReadout {
                    group: 0,
                    kind: TypedFloatReadoutKind::Mean,
                    min_periods: 5,
                    ddof: 0,
                },
                right: TypedFloatReadout {
                    group: 1,
                    kind: TypedFloatReadoutKind::Mean,
                    min_periods: 20,
                    ddof: 0,
                },
            },
            storage: OutputStorage::Float64,
            min_periods: 0,
            ddof: 0,
        }];
        assert!(plan.supports_slab());

        let entities = 4;
        let rows = 400;
        let times = (0..i64::try_from(rows).unwrap()).collect::<Vec<_>>();
        let values = (0..rows)
            .map(|row| Some(100.0 + f64::from(u32::try_from(row % 37).unwrap()) / 4.0))
            .collect::<Vec<_>>();
        let base = input(&times, &values);
        let mut columns = base.columns().to_vec();
        columns[1] = Arc::new(StringArray::from_iter_values(
            ["a", "b", "c", "d"].into_iter().cycle().take(rows),
        ));
        let batch = RecordBatch::try_new(base.schema(), columns).unwrap();

        let reference = plan
            .prepare_ordered_stream(&RollingKernelState::default(), &batch, "r", None)
            .unwrap();
        let expected = reference.execution.columns[0]
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();

        let mut state = RollingKernelState::default();
        super::GENERIC_SLAB_READOUTS.set(0);
        let mut update = plan
            .prepare_slab_ordered_stream(&mut state, &batch, "r", None)
            .unwrap();
        let actual_cols = update.take_columns();
        let actual = actual_cols[0]
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert!(
            actual
                .iter()
                .map(|v| v.map(f64::to_bits))
                .eq(expected.iter().map(|v| v.map(f64::to_bits)))
        );
        assert_eq!(super::GENERIC_SLAB_READOUTS.get(), 0);
        update.commit(&mut state);
        let encoded = RollingKernelPlan::encode_slab_state(&state).unwrap();
        let restored = plan
            .decode_slab_state(&encoded, RollingKernelPlan::slab_last_identity(&state))
            .unwrap();
        assert_eq!(
            restored.canonical_state_for_test(),
            state.canonical_state_for_test()
        );
        assert_eq!(
            RollingKernelPlan::slab_window_count_for_test(&state),
            Some(2)
        );
        assert_eq!(entities, 4);
    }

    #[test]
    fn difference_variance_and_stddev_respect_ddof_and_min_periods_in_slab() {
        use super::super::{TypedFloatReadout, TypedFloatReadoutKind};

        let mut plan = plan();
        plan.groups = vec![
            TypedGroupPlan::Numeric {
                input_index: 2,
                frame: TypedFrame::Rows(3),
                dispersion: true,
            },
            TypedGroupPlan::Numeric {
                input_index: 2,
                frame: TypedFrame::Rows(6),
                dispersion: true,
            },
        ];
        plan.outputs = vec![TypedOutputPlan {
            group: 0,
            kind: TypedOutputKind::Difference {
                left: TypedFloatReadout {
                    group: 0,
                    kind: TypedFloatReadoutKind::Variance,
                    min_periods: 1,
                    ddof: 1,
                },
                right: TypedFloatReadout {
                    group: 1,
                    kind: TypedFloatReadoutKind::Stddev,
                    min_periods: 1,
                    ddof: 1,
                },
            },
            storage: OutputStorage::Float64,
            min_periods: 0,
            ddof: 0,
        }];
        assert!(plan.supports_slab());

        let batch = input(
            &[1, 2, 3, 4, 5, 6, 7, 8],
            &[
                Some(2.0),
                None,
                Some(4.0),
                Some(f64::NAN),
                Some(8.0),
                Some(10.0),
                Some(12.0),
                Some(16.0),
            ],
        );
        let reference = plan
            .prepare_ordered_stream(&RollingKernelState::default(), &batch, "r", None)
            .unwrap();
        let expected = reference.execution.columns[0]
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let mut state = RollingKernelState::default();
        let mut update = plan
            .prepare_slab_ordered_stream(&mut state, &batch, "r", None)
            .unwrap();
        let actual_cols = update.take_columns();
        let actual = actual_cols[0]
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert!(
            actual
                .iter()
                .map(|v| v.map(f64::to_bits))
                .eq(expected.iter().map(|v| v.map(f64::to_bits)))
        );
        update.rollback(&mut state);
        assert!(state.slab.is_none());
    }
}
