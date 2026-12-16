//! Single Float64 Rows extrema, preserving each queue's tie and expiry rules.

use super::{
    Arc, DerivedBuilder, ExtremaValue, OutputStorage, Result, RollingKernelPlan,
    RollingMetricsRecorder, ScanKind, Statistic, TypedEntityState, TypedFrame, TypedGroupInput,
    TypedGroupPlan, TypedOutputKind, TypedRowInputs, TypedWindowState, append_float_extrema,
    internal_error, operator_error, valid_float64, visit_single_rows,
};

#[cfg(test)]
thread_local! {
    pub(super) static ROW_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn try_fill(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    states: &mut [Arc<TypedEntityState>],
    builders: &mut [DerivedBuilder],
    node: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<bool> {
    let ([group], [output], [TypedGroupInput::Single(values)], [builder]) = (
        plan.groups.as_slice(),
        plan.outputs.as_slice(),
        inputs.columns,
        builders,
    ) else {
        return Ok(false);
    };
    if output.group != 0 || states.len() > inputs.entity_ids.len() / 2 {
        return Ok(false);
    }
    let minimum = output.min_periods;
    match (group, output.kind, builder) {
        (
            TypedGroupPlan::Extrema {
                frame: TypedFrame::Rows(_),
                storage: OutputStorage::Float64,
                ..
            },
            TypedOutputKind::Statistic(Statistic::Min | Statistic::Max),
            DerivedBuilder::Float(builder, OutputStorage::Float64),
        ) => visit_single_rows(states, inputs.entity_ids, node, observer, |group, row| {
            #[cfg(test)]
            ROW_VISITS.set(ROW_VISITS.get() + 1);
            let TypedWindowState::Extrema(state) = group else {
                return Err(internal_error("typed Float64 extrema state mismatch"));
            };
            let sample = valid_float64(values, row, false).map(ExtremaValue::Float);
            state.update(inputs.event_times.value(row), sample, node)?;
            if state.valid_count < minimum {
                builder.append_null();
                Ok(())
            } else {
                append_float_extrema(builder, state)
            }
        })?,
        (
            TypedGroupPlan::Scan {
                kind: ScanKind::Argmax | ScanKind::Argmin,
                storage: OutputStorage::Float64,
                ..
            },
            TypedOutputKind::Scan(ScanKind::Argmax | ScanKind::Argmin),
            DerivedBuilder::Count(builder),
        ) => visit_single_rows(states, inputs.entity_ids, node, observer, |group, row| {
            #[cfg(test)]
            ROW_VISITS.set(ROW_VISITS.get() + 1);
            let TypedWindowState::FloatRowsExtrema(state) = group else {
                return Err(internal_error("typed Float64 arg extrema state mismatch"));
            };
            let position = state
                .position
                .checked_add(1)
                .ok_or_else(|| operator_error(node, "typed rolling scan ordinal overflowed"))?;
            state.advance(position, valid_float64(values, row, false));
            let age = if state.valid_count() < minimum {
                None
            } else {
                state.age()
            };
            builder.append_option(age);
            Ok(())
        })?,
        _ => return Ok(false),
    }
    Ok(true)
}
