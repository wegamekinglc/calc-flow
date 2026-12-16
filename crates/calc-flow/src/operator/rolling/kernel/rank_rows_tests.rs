use super::{
    Arc, ArrayRef, DerivedBuilder, Float64Array, GENERIC_ROW_VISITS, OutputStorage,
    RollingKernelPlan, ScanKind, TimestampMicrosecondArray, TypedEntityState, TypedGroupInput,
    TypedGroupPlan, TypedOutputKind, TypedOutputPlan, TypedRowInputs, fill_typed_rows,
    fill_typed_rows_impl, tests,
};

fn rank_plan(kind: ScanKind, window: usize, min_periods: u64) -> RollingKernelPlan {
    tests::plan(
        vec![TypedGroupPlan::Scan {
            input_index: 3,
            kind,
            window,
            storage: OutputStorage::Float64,
        }],
        vec![TypedOutputPlan {
            group: 0,
            kind: TypedOutputKind::Scan(kind),
            storage: if kind == ScanKind::Rank {
                OutputStorage::Count
            } else {
                OutputStorage::Float64
            },
            min_periods,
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
    fill(plan, inputs, states, &mut builders, "rank", None)?;
    let [builder] = builders;
    builder.finish()
}

#[test]
fn rank_and_quantile_reuse_sorted_windows_across_ticks() {
    let ids = (0..400).map(|i| i % 4).collect::<Vec<_>>();
    let values = Float64Array::from_iter_values((0..801).map(|i| match i % 37 {
        0 | 1 => f64::NEG_INFINITY,
        3 => f64::INFINITY,
        4..=12 => -0.0,
        13..=19 => 0.0,
        _ => f64::from(i % 17) - 8.0,
    }));
    let visits = [ScanKind::Rank, ScanKind::Quantile].map(|kind| {
        let plan = rank_plan(kind, 20, 1);
        let states = || {
            (0..4)
                .map(|_| Arc::new(TypedEntityState::new(&plan.groups, 1)))
                .collect::<Vec<_>>()
        };
        let mut generic = states();
        let mut fast = states();
        let mut total = 0;
        for offset in [1, 401] {
            let input = values.slice(offset, ids.len());
            let expected = run(&plan, input.clone(), &ids, &mut generic, true).unwrap();
            GENERIC_ROW_VISITS.set(0);
            let actual = run(&plan, input, &ids, &mut fast, false).unwrap();
            total += GENERIC_ROW_VISITS.get();
            assert_eq!(actual.to_data(), expected.to_data());
            for (current, reference) in fast.iter().zip(&generic) {
                assert_eq!(current.transition_count, reference.transition_count);
                assert_eq!(current.estimated_bytes(), reference.estimated_bytes());
                assert_eq!(
                    format!("{:?}", current.groups),
                    format!("{:?}", reference.groups)
                );
            }
        }
        total
    });
    assert_eq!(visits, [0, 0]);
}

#[test]
fn rank_cycles_match_generic_after_missing_and_uneven_history() {
    let ids = (0..80).map(|i| i % 2).collect::<Vec<_>>();
    let dense = Float64Array::from_iter_values((0..80).map(f64::from));
    for kind in [ScanKind::Rank, ScanKind::Quantile] {
        let plan = rank_plan(kind, 20, 1);
        let mut fast = (0..2)
            .map(|_| Arc::new(TypedEntityState::new(&plan.groups, 20)))
            .collect::<Vec<_>>();
        let mut generic = fast.clone();
        let frozen = fast.clone();
        let nan = (0..80).map(|i| if i == 79 { f64::NAN } else { f64::from(i) });
        let gaps = (0..80)
            .map(|row| (row != 78).then(|| f64::from(row % 5)))
            .collect::<Float64Array>();
        for (input, visits) in [
            (dense.slice(0, 1), 1),
            (dense.clone(), 0),
            (gaps, 80),
            (dense.clone(), 80),
            (dense.clone(), 0),
            (Float64Array::from_iter_values(nan), 80),
            (dense.clone(), 80),
            (dense.slice(0, 79), 79),
        ] {
            let ids = &ids[..input.len()];
            let expected = run(&plan, input.clone(), ids, &mut generic, true).unwrap();
            GENERIC_ROW_VISITS.set(0);
            let actual = run(&plan, input, ids, &mut fast, false).unwrap();
            assert_eq!(actual.to_data(), expected.to_data());
            assert_eq!(GENERIC_ROW_VISITS.get(), visits);
            for (current, reference) in fast.iter().zip(&generic) {
                assert_eq!(current.estimated_bytes(), reference.estimated_bytes());
                assert_eq!(current.transition_count, reference.transition_count);
            }
        }
        assert!(frozen.iter().all(|state| state.transition_count == 0));
    }
}

#[test]
fn rank_preserves_first_error_in_row_order() {
    let ids = (0..80).map(|row| row % 2).collect::<Vec<_>>();
    let plan = rank_plan(ScanKind::Rank, 20, 1);
    let mut first = TypedEntityState::new(&plan.groups, 20);
    let mut second = first.clone();
    let super::TypedWindowState::Scan(state) = &mut first.groups[0] else {
        unreachable!()
    };
    state.next_ordinal = u64::MAX - 1;
    second.transition_count = u64::MAX;
    let mut states = [Arc::new(first), Arc::new(second)];
    let values = Float64Array::from_iter_values((0..80).map(f64::from));
    let error = run(&plan, values, &ids, &mut states, false).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("rolling entity transition count overflowed")
    );
    assert_eq!(states[0].transition_count, 1);
}

#[test]
fn rank_window_bounds_and_minimums_after_partial_history_replay() {
    use super::{RecordBatch, StringArray, UInt64Array};

    let history = RecordBatch::try_from_iter([
        (
            "event_time",
            Arc::new(TimestampMicrosecondArray::from_iter_values([-1])) as ArrayRef,
        ),
        ("sequence", Arc::new(UInt64Array::from(vec![0_u64]))),
        ("symbol", Arc::new(StringArray::from(vec!["a"]))),
        ("price", Arc::new(Float64Array::from(vec![3.0]))),
    ])
    .unwrap();
    let input = Float64Array::from_iter_values((0..132).map(|i| f64::from(131 - i)));
    let ids = [0; 132];
    for kind in [ScanKind::Rank, ScanKind::Quantile] {
        for (window, minimum, visits) in [
            (1, 1, 132),
            (2, 1, 0),
            (64, 1, 0),
            (65, 1, 132),
            (20, 3, 132),
        ] {
            let plan = rank_plan(kind, window, minimum);
            let frozen = plan
                .rebuild_history(&history, "rank")
                .unwrap()
                .unwrap()
                .states;
            let mut generic = frozen.clone();
            let mut fast = frozen.clone();
            let expected = run(&plan, input.clone(), &ids, &mut generic, true).unwrap();
            GENERIC_ROW_VISITS.set(0);
            let actual = run(&plan, input.clone(), &ids, &mut fast, false).unwrap();
            assert_eq!(actual.to_data(), expected.to_data());
            assert_eq!(GENERIC_ROW_VISITS.get(), visits);
            assert_eq!(fast[0].estimated_bytes(), generic[0].estimated_bytes());
            assert_eq!(frozen[0].transition_count, 1);
        }
    }
}

#[test]
fn integer_rank_stays_exact_above_float_precision() {
    let mut plan = rank_plan(ScanKind::Rank, 20, 1);
    let TypedGroupPlan::Scan { storage, .. } = &mut plan.groups[0] else {
        unreachable!()
    };
    *storage = OutputStorage::Int64;
    let mut states = [Arc::new(TypedEntityState::new(&plan.groups, 40))];
    let times = TimestampMicrosecondArray::from_iter_values(0..40);
    let values = super::Int64Array::from_iter_values((0..40).map(|i| (1_i64 << 53) + i % 2));
    let inputs = TypedRowInputs {
        entity_ids: &[0; 40],
        event_times: &times,
        columns: &[TypedGroupInput::Signed(values)],
    };
    let mut builders = [DerivedBuilder::new(plan.outputs[0], 40)];
    GENERIC_ROW_VISITS.set(0);
    fill_typed_rows(&plan, inputs, &mut states, &mut builders, "rank", None).unwrap();
    let [DerivedBuilder::Count(mut ranks)] = builders else {
        unreachable!()
    };
    let ranks = ranks.finish();
    assert_eq!(ranks.value(39), 10);
    assert_eq!(GENERIC_ROW_VISITS.get(), 40);
}
