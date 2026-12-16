//! Single signed Rows sum, optionally paired with the same window's count.
//! Boolean predicates arrive here as nullable Int64 indicators.

use super::{
    Arc, Array, DerivedBuilder, ExactNumericState, ExactValue, Int64Array, Int64Builder,
    OutputStorage, Result, RollingKernelPlan, RollingMetricsRecorder, RollingWork, Statistic,
    SumState, TypedEntityState, TypedFrame, TypedGroupInput, TypedGroupPlan, TypedOutputKind,
    TypedOutputPlan, TypedRowInputs, TypedWindowState, UInt64Builder, append_signed_sum,
    exact_as_f64, internal_error, mean, operator_error,
};

struct Outputs<'a> {
    sum: &'a mut Int64Builder,
    minimum: u64,
    count: Option<(&'a mut UInt64Builder, u64)>,
}

impl<'a> Outputs<'a> {
    fn bind(plans: &[TypedOutputPlan], builders: &'a mut [DerivedBuilder]) -> Option<Self> {
        let mut sum = None;
        let mut count = None;
        for (plan, builder) in plans.iter().zip(builders) {
            match (plan.group, plan.kind, builder) {
                (
                    0,
                    TypedOutputKind::Statistic(Statistic::Sum),
                    DerivedBuilder::Signed(values, OutputStorage::Int64),
                ) if sum.is_none() => {
                    sum = Some((values, plan.min_periods));
                }
                (
                    0,
                    TypedOutputKind::Statistic(Statistic::Count),
                    DerivedBuilder::Count(values),
                ) if count.is_none() => {
                    count = Some((values, plan.min_periods));
                }
                _ => return None,
            }
        }
        let (sum, minimum) = sum?;
        Some(Self {
            sum,
            minimum,
            count,
        })
    }

    #[inline]
    fn append(&mut self, state: &ExactNumericState, node: &str) -> Result<()> {
        let valid = state.accumulator.valid_count;
        if valid < self.minimum {
            self.sum.append_null();
        } else {
            append_signed_sum(self.sum, &state.accumulator, node)?;
        }
        if let Some((builder, minimum)) = &mut self.count {
            builder.append_option((valid >= *minimum).then_some(valid));
        }
        Ok(())
    }
}

impl ExactNumericState {
    // Check the exact addition *before* eviction, just as in update(). If
    // either family needs the full transition, neither has been changed.
    #[inline]
    fn replace_signed(&mut self, window: usize, time: i64, new: i64) -> bool {
        if self.samples.len() != window {
            return false;
        }
        let Some(ExactValue::Signed(old)) =
            self.samples.values.front().and_then(|sample| sample.value)
        else {
            return false;
        };
        let Some(SumState::Signed(total)) = self.accumulator.sum else {
            return false;
        };
        let Some(next) = total
            .checked_add(i128::from(new))
            .and_then(|sum| sum.checked_sub(i128::from(old)))
        else {
            return false;
        };
        let leaving = Some(exact_as_f64(ExactValue::Signed(old)));
        let entering = Some(exact_as_f64(ExactValue::Signed(new)));
        if !self
            .accumulator
            .numeric
            .try_mean_pair(leaving, entering, window)
        {
            return false;
        }
        self.accumulator.sum = Some(SumState::Signed(next));
        self.samples.push(time, Some(ExactValue::Signed(new)));
        self.samples.values.pop_front();
        true
    }

    #[inline]
    fn push_signed(
        &mut self,
        window: usize,
        time: i64,
        sample: Option<i64>,
        node: &str,
    ) -> Result<()> {
        if sample.is_some_and(|new| self.replace_signed(window, time, new)) {
            return Ok(());
        }
        self.update(time, sample.map(ExactValue::Signed), node)
    }
}

fn signed_input(values: &Int64Array) -> impl Fn(usize) -> Option<i64> + '_ {
    let dense = values.null_count() == 0;
    move |row| (dense || values.is_valid(row)).then(|| values.value(row))
}

fn signed_rows<'a>(
    plan: &RollingKernelPlan,
    columns: &'a [TypedGroupInput],
) -> Option<(usize, &'a Int64Array)> {
    let [
        TypedGroupPlan::Signed {
            frame: TypedFrame::Rows(window),
            dispersion: false,
            ..
        },
    ] = plan.groups.as_slice()
    else {
        return None;
    };
    let [TypedGroupInput::Signed(values)] = columns else {
        return None;
    };
    Some((*window, values))
}

pub(super) fn try_fill(
    plan: &RollingKernelPlan,
    inputs: TypedRowInputs<'_>,
    states: &mut [Arc<TypedEntityState>],
    builders: &mut [DerivedBuilder],
    node: &str,
    observer: Option<&RollingMetricsRecorder>,
) -> Result<bool> {
    let Some((window, values)) = signed_rows(plan, inputs.columns) else {
        return Ok(false);
    };
    // Amortize borrowing the touched state over repeated entity visits.
    if states.len() > inputs.entity_ids.len() / 2 {
        return Ok(false);
    }
    let Some(mut outputs) = Outputs::bind(&plan.outputs, builders) else {
        return Ok(false);
    };
    let mut entities = mean::touched_entities(states, inputs.entity_ids, None, observer);
    let value = signed_input(values);
    let mut processed = 0;
    let result = inputs
        .entity_ids
        .iter()
        .enumerate()
        .try_for_each(|(row, &id)| {
            let entity = entities[id].as_deref_mut().expect("touched signed entity");
            entity.transition_count = entity.transition_count.checked_add(1).ok_or_else(|| {
                operator_error(node, "rolling entity transition count overflowed")
            })?;
            processed += 1;
            let [TypedWindowState::Exact(state)] = entity.groups.as_mut() else {
                return Err(internal_error("typed signed window state mismatch"));
            };
            state.push_signed(window, inputs.event_times.value(row), value(row), node)?;
            outputs.append(state, node)
        });
    if let Some(recorder) = observer {
        recorder.add(RollingWork::NumericRows, processed);
    }
    result.map(|()| true)
}
