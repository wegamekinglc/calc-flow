use super::{
    Arc, ArrayRef, DerivedBuilder, Float64Array, GENERIC_ROW_VISITS, OutputStorage,
    RollingKernelPlan, ScanKind, Statistic, TimestampMicrosecondArray, TypedEntityState,
    TypedFrame, TypedGroupInput, TypedGroupPlan, TypedOutputKind, TypedOutputPlan, TypedRowInputs,
    fill_typed_rows, fill_typed_rows_impl, tests,
};

fn extrema_plan(descending: bool, age: bool) -> RollingKernelPlan {
    let (group, kind, storage) = if age {
        let kind = if descending {
            ScanKind::Argmax
        } else {
            ScanKind::Argmin
        };
        (
            TypedGroupPlan::Scan {
                input_index: 3,
                kind,
                window: 20,
                storage: OutputStorage::Float64,
            },
            TypedOutputKind::Scan(kind),
            OutputStorage::Count,
        )
    } else {
        let statistic = if descending {
            Statistic::Max
        } else {
            Statistic::Min
        };
        (
            TypedGroupPlan::Extrema {
                input_index: 3,
                frame: TypedFrame::Rows(20),
                descending,
                storage: OutputStorage::Float64,
            },
            TypedOutputKind::Statistic(statistic),
            OutputStorage::Float64,
        )
    };
    tests::plan(
        vec![group],
        vec![TypedOutputPlan {
            group: 0,
            kind,
            storage,
            min_periods: 3,
            ddof: 0,
        }],
    )
}

fn run(
    plan: &RollingKernelPlan,
    values: Float64Array,
    ids: &[usize],
    states: &mut [Arc<TypedEntityState>],
    generic: bool,
) -> super::Result<ArrayRef> {
    let times = TimestampMicrosecondArray::from_iter_values(0..i64::try_from(ids.len()).unwrap());
    let inputs = TypedRowInputs {
        entity_ids: ids,
        event_times: &times,
        columns: &[TypedGroupInput::Single(values)],
    };
    let mut builders = [DerivedBuilder::new(plan.outputs[0], ids.len())];
    let fill = if generic {
        fill_typed_rows_impl::<false>
    } else {
        fill_typed_rows
    };
    fill(plan, inputs, states, &mut builders, "extrema", None)?;
    let [builder] = builders;
    builder.finish()
}

#[test]
fn float_extrema_skip_per_row_dispatch() {
    let ids = (0..512).map(|i| i % 2).collect::<Vec<_>>();
    let values = Float64Array::from_iter_values((0..512).map(|i| f64::from(i % 13)));
    let visits =
        [(false, false), (true, false), (false, true), (true, true)].map(|(descending, age)| {
            let plan = extrema_plan(descending, age);
            let mut states = (0..2)
                .map(|_| Arc::new(TypedEntityState::new(&plan.groups, 256)))
                .collect::<Vec<_>>();
            GENERIC_ROW_VISITS.set(0);
            let result = run(&plan, values.clone(), &ids, &mut states, false).unwrap();
            assert_eq!(result.len(), 512);
            assert_eq!(result.null_count(), 4);
            GENERIC_ROW_VISITS.get()
        });
    assert_eq!(visits, [0; 4]);
}

fn sample_with_ties(row: i32) -> Option<f64> {
    match row % 113 {
        0..=20 => Some(-0.0),
        21..=54 => Some(0.0),
        55..=64 => Some(f64::INFINITY),
        65..=71 => Some(f64::NEG_INFINITY),
        72..=94 => None,
        95..=111 => Some(f64::NAN),
        _ => Some(1.0),
    }
}

#[test]
fn float_extrema_match_generic_across_slices_and_ties() {
    let ids = [0, 1, 1, 0, 1]
        .into_iter()
        .cycle()
        .take(257)
        .collect::<Vec<_>>();
    let samples = (0..515).map(sample_with_ties).collect::<Float64Array>();
    for (descending, age) in [(false, false), (true, false), (false, true), (true, true)] {
        let plan = extrema_plan(descending, age);
        let mut fast = (0..3)
            .map(|_| Arc::new(TypedEntityState::new(&plan.groups, 1)))
            .collect::<Vec<_>>();
        let original = fast.clone();
        let mut generic = fast.clone();
        for offset in [1, 258] {
            let values = samples.slice(offset, ids.len());
            let expected = run(&plan, values.clone(), &ids, &mut generic, true).unwrap();
            GENERIC_ROW_VISITS.set(0);
            let actual = run(&plan, values, &ids, &mut fast, false).unwrap();
            assert_eq!(actual.to_data(), expected.to_data());
            assert_eq!(GENERIC_ROW_VISITS.get(), 0);
            for (observed, reference) in fast.iter().zip(&generic) {
                assert_eq!(observed.transition_count, reference.transition_count);
                assert_eq!(observed.estimated_bytes(), reference.estimated_bytes());
            }
        }
        assert!(Arc::ptr_eq(&fast[2], &original[2]));
        assert_eq!(original[0].transition_count, 0);
    }
}

#[test]
fn float_extrema_preserve_ordinal_overflow_errors() {
    for age in [false, true] {
        let plan = extrema_plan(true, age);
        let mut entity = TypedEntityState::new(&plan.groups, 2);
        match &mut entity.groups[0] {
            super::TypedWindowState::Extrema(state) => state.next_ordinal = u64::MAX,
            super::TypedWindowState::FloatRowsExtrema(state) => state.position = u64::MAX,
            _ => unreachable!(),
        }
        let original = Arc::new(entity);
        let errors = [true, false].map(|generic| {
            let values = Float64Array::from(vec![1.0, 2.0]);
            run(
                &plan,
                values,
                &[0, 0],
                &mut [Arc::clone(&original)],
                generic,
            )
            .unwrap_err()
            .to_string()
        });
        assert!(errors[0].contains("ordinal overflowed"));
        assert_eq!(errors[1], errors[0]);
        assert_eq!(original.transition_count, 0);
    }
}

#[test]
fn dense_extrema_process_a_complete_column_per_entity() {
    use super::extrema_rows::ROW_VISITS;
    let ids = (0..400).map(|row| row % 4).collect::<Vec<_>>();
    let values = (0..801).map(|row| match row % 106 {
        0..=25 => -0.0,
        26..=47 => 0.0,
        48 => f64::INFINITY,
        49 => f64::NEG_INFINITY,
        _ => f64::from(row % 19),
    });
    let values = Float64Array::from_iter_values(values);
    let visits =
        [(false, false), (true, false), (false, true), (true, true)].map(|(descending, age)| {
            let mut plan = extrema_plan(descending, age);
            plan.outputs[0].min_periods = 1;
            let mut fast = (0..4)
                .map(|_| Arc::new(TypedEntityState::new(&plan.groups, 1)))
                .collect::<Vec<_>>();
            let mut generic = fast.clone();
            ROW_VISITS.set(0);
            for start in [1, 401] {
                let input = values.slice(start, ids.len());
                let expected = run(&plan, input.clone(), &ids, &mut generic, true).unwrap();
                let actual = run(&plan, input, &ids, &mut fast, false).unwrap();
                assert_eq!(actual.to_data(), expected.to_data());
                for (a, b) in fast.iter().zip(&generic) {
                    assert_eq!(a.transition_count, b.transition_count);
                    assert_eq!(a.estimated_bytes(), b.estimated_bytes());
                    assert_eq!(format!("{:?}", a.groups), format!("{:?}", b.groups));
                }
            }
            ROW_VISITS.get()
        });
    assert_eq!(visits, [0; 4]);
}

#[test]
fn extrema_fall_back_for_partial_cycles_and_missing_history() {
    use super::extrema_rows::ROW_VISITS;
    let ids = (0..80).map(|row| row % 2).collect::<Vec<_>>();
    let dense = Float64Array::from_iter_values((0..80).map(f64::from));
    for age in [false, true] {
        let mut plan = extrema_plan(true, age);
        plan.outputs[0].min_periods = 1;
        // A clone of an empty deque loses its spare capacity. Give both paths
        // independent preallocated queues so they start with equal charges.
        let [mut fast, mut generic] = std::array::from_fn(|_| {
            (0..2)
                .map(|_| Arc::new(TypedEntityState::new(&plan.groups, 20)))
                .collect::<Vec<_>>()
        });
        let missing = (0..80)
            .map(|i| (i != 79).then(|| f64::from(i)))
            .collect::<Float64Array>();
        let nan = (0..80).map(|i| if i == 78 { f64::NAN } else { f64::from(i) });
        for (input, visits) in [
            (dense.slice(0, 79), 79),
            (missing, 80),
            (dense.clone(), 80),
            (Float64Array::from_iter_values(nan), 80),
            (dense.clone(), 80),
            (dense.clone(), 0),
        ] {
            let ids = &ids[..input.len()];
            let expected = run(&plan, input.clone(), ids, &mut generic, true).unwrap();
            ROW_VISITS.set(0);
            let actual = run(&plan, input, ids, &mut fast, false).unwrap();
            assert_eq!(actual.to_data(), expected.to_data());
            assert_eq!(ROW_VISITS.get(), visits);
            for (a, b) in fast.iter().zip(&generic) {
                assert_eq!(a.estimated_bytes(), b.estimated_bytes());
            }
        }
    }
}

#[test]
fn dense_extrema_keep_row_order_for_competing_counter_failures() {
    let ids = (0..80).map(|row| row % 2).collect::<Vec<_>>();
    let input = Float64Array::from_iter_values((0..80).map(f64::from));
    for age in [false, true] {
        let mut plan = extrema_plan(false, age);
        plan.outputs[0].min_periods = 1;
        let mut first = TypedEntityState::new(&plan.groups, 20);
        let mut second = first.clone();
        match &mut first.groups[0] {
            super::TypedWindowState::Extrema(state) => state.next_ordinal = u64::MAX - 1,
            super::TypedWindowState::FloatRowsExtrema(state) => state.position = u64::MAX - 1,
            _ => unreachable!(),
        }
        second.transition_count = u64::MAX;
        let mut states = [Arc::new(first), Arc::new(second)];
        let error = run(&plan, input.clone(), &ids, &mut states, false).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("rolling entity transition count overflowed")
        );
        assert_eq!(states[0].transition_count, 1);
    }
}
