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
