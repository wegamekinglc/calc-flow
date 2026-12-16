use super::{
    Arc, DerivedBuilder, EXACT_ROW_UPDATES, Int64Array, OutputStorage, RollingKernelPlan,
    Statistic, TimestampMicrosecondArray, TypedEntityState, TypedFrame, TypedGroupInput,
    TypedGroupPlan, TypedOutputKind, TypedOutputPlan, TypedRowInputs, fill_typed_rows, tests,
};

fn flag_plan(with_count: bool) -> RollingKernelPlan {
    let sum = TypedOutputPlan {
        group: 0,
        kind: TypedOutputKind::Statistic(Statistic::Sum),
        storage: OutputStorage::Int64,
        min_periods: 1,
        ddof: 0,
    };
    let mut outputs = vec![sum];
    if with_count {
        outputs.push(TypedOutputPlan {
            kind: TypedOutputKind::Statistic(Statistic::Count),
            storage: OutputStorage::Count,
            ..sum
        });
    }
    tests::plan(
        vec![TypedGroupPlan::Signed {
            input_index: 3,
            frame: TypedFrame::Rows(20),
            dispersion: false,
        }],
        outputs,
    )
}

#[test]
fn flag_sum_and_count_skip_generic_transitions_after_warmup() {
    let visits = [false, true].map(|with_count| {
        let plan = flag_plan(with_count);
        let ids = (0..512).map(|row| row % 2).collect::<Vec<_>>();
        let mut states = (0..2)
            .map(|_| Arc::new(TypedEntityState::new(&plan.groups, 256)))
            .collect::<Vec<_>>();
        let flags = Int64Array::from_iter_values((0..512).map(|row| i64::from(row % 2)));
        let times = TimestampMicrosecondArray::from_iter_values(0..512);
        let inputs = TypedRowInputs {
            columns: &[TypedGroupInput::Signed(flags)],
            event_times: &times,
            entity_ids: &ids,
        };
        let mut builders = plan
            .outputs
            .iter()
            .map(|&out| DerivedBuilder::new(out, 512))
            .collect::<Vec<_>>();
        EXACT_ROW_UPDATES.set(0);
        fill_typed_rows(&plan, inputs, &mut states, &mut builders, "flags", None).unwrap();
        let DerivedBuilder::Signed(sum, _) = &mut builders[0] else {
            unreachable!()
        };
        let sums = sum.finish();
        assert_eq!(sums.value(510), 0);
        assert_eq!(sums.value(511), 20);
        if let Some(DerivedBuilder::Count(count)) = builders.get_mut(1) {
            assert_eq!(count.finish().value(510), 20);
        }
        EXACT_ROW_UPDATES.get()
    });
    // For both entities only warmup and the four scheduled rebuilds need
    // the full queue transition.
    assert_eq!(visits, [2 * (20 + 4); 2]);
}

fn run_rows(
    plan: &RollingKernelPlan,
    values: Int64Array,
    ids: &[usize],
    states: &mut [Arc<TypedEntityState>],
    generic: bool,
) -> super::Result<Vec<super::ArrayRef>> {
    let times = TimestampMicrosecondArray::from_iter_values(0..i64::try_from(ids.len()).unwrap());
    let inputs = TypedRowInputs {
        columns: &[TypedGroupInput::Signed(values)],
        event_times: &times,
        entity_ids: ids,
    };
    let mut builders = plan
        .outputs
        .iter()
        .map(|&out| DerivedBuilder::new(out, ids.len()))
        .collect::<Vec<_>>();
    if generic {
        super::fill_typed_rows_impl::<false>(plan, inputs, states, &mut builders, "flags", None)?;
    } else {
        fill_typed_rows(plan, inputs, states, &mut builders, "flags", None)?;
    }
    builders.into_iter().map(DerivedBuilder::finish).collect()
}

#[test]
fn signed_sum_matches_generic_across_slices_and_minimums() {
    let mut plan = flag_plan(true);
    plan.outputs[0].min_periods = 5;
    plan.outputs[1].min_periods = 3;
    plan.outputs.reverse();
    let mut fast = (0..3)
        .map(|_| Arc::new(TypedEntityState::new(&plan.groups, 1)))
        .collect::<Vec<_>>();
    let original = fast.clone();
    let mut generic = fast.clone();
    let ids = [0, 1, 0, 0, 1]
        .into_iter()
        .cycle()
        .take(515)
        .collect::<Vec<_>>();
    let series = (0..1031)
        .map(|i| match i % 41 {
            5 | 14 => None,
            6 => Some(9_007_199_254_740_993),
            7 => Some(-9_007_199_254_740_993),
            _ => Some(i64::from(i % 5) - 2),
        })
        .collect::<Int64Array>();
    for start in [1, 516] {
        let values = series.slice(start, ids.len());
        let expected = run_rows(&plan, values.clone(), &ids, &mut generic, true).unwrap();
        let actual = run_rows(&plan, values, &ids, &mut fast, false).unwrap();
        for (observed, reference) in actual.iter().zip(&expected) {
            assert_eq!(observed.to_data(), reference.to_data());
        }
        for (observed, reference) in fast.iter().zip(&generic) {
            assert_eq!(observed.transition_count, reference.transition_count);
            assert_eq!(observed.estimated_bytes(), reference.estimated_bytes());
        }
    }
    assert!(Arc::ptr_eq(&original[2], &fast[2]));
    assert_eq!(original[0].transition_count, 0);
}

#[test]
fn signed_sum_checks_integer_readout_and_transition_overflow() {
    let plan = flag_plan(false);
    let mut states = [Arc::new(TypedEntityState::new(&plan.groups, 20))];
    let mut values = vec![0; 21];
    values[19] = i64::MAX;
    values[20] = 1;
    let values = Int64Array::from(values);
    let error = run_rows(&plan, values.clone(), &[0; 21], &mut states, false).unwrap_err();
    assert!(error.to_string().contains("rolling integer sum overflowed"));
    Arc::make_mut(&mut states[0]).transition_count = u64::MAX;
    let error = run_rows(&plan, values, &[0; 21], &mut states, false).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("rolling entity transition count overflowed")
    );
}
