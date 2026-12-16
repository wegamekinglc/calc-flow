use super::{
    Arc, ArrayRef, DerivedBuilder, Float64Array, GENERIC_ROW_VISITS, OutputStorage,
    RollingKernelPlan, TimestampMicrosecondArray, TypedEntityState, TypedFrame, TypedGroupInput,
    TypedGroupPlan, TypedOutputKind, TypedOutputPlan, TypedRowInputs, fill_typed_rows,
    fill_typed_rows_impl, tests,
};

fn pair_plan(kind: TypedOutputKind) -> RollingKernelPlan {
    tests::plan(
        vec![TypedGroupPlan::Pair {
            left_index: 3,
            right_index: 4,
            frame: TypedFrame::Rows(20),
        }],
        vec![TypedOutputPlan {
            group: 0,
            kind,
            storage: OutputStorage::Float64,
            min_periods: 3,
            ddof: 1,
        }],
    )
}

fn run(
    plan: &RollingKernelPlan,
    left: Float64Array,
    right: Float64Array,
    ids: &[usize],
    states: &mut [Arc<TypedEntityState>],
    generic: bool,
) -> super::Result<ArrayRef> {
    let times = TimestampMicrosecondArray::from_iter_values(0..i64::try_from(ids.len()).unwrap());
    let inputs = TypedRowInputs {
        entity_ids: ids,
        event_times: &times,
        columns: &[TypedGroupInput::Pair(left, right)],
    };
    let mut builders = [DerivedBuilder::new(plan.outputs[0], ids.len())];
    let fill = if generic {
        fill_typed_rows_impl::<false>
    } else {
        fill_typed_rows
    };
    fill(plan, inputs, states, &mut builders, "pair", None)?;
    let [builder] = builders;
    builder.finish()
}

#[test]
fn pair_rows_skip_generic_dispatch() {
    let ids = (0..512).map(|i| i % 2).collect::<Vec<_>>();
    let left = Float64Array::from_iter_values((0..512).map(f64::from));
    let right = Float64Array::from_iter_values((0..512).map(|i| f64::from(2 * i + 1)));
    let visits = [TypedOutputKind::Correlation, TypedOutputKind::Covariance].map(|kind| {
        let plan = pair_plan(kind);
        let mut states = (0..2)
            .map(|_| Arc::new(TypedEntityState::new(&plan.groups, 256)))
            .collect::<Vec<_>>();
        GENERIC_ROW_VISITS.set(0);
        let result = run(&plan, left.clone(), right.clone(), &ids, &mut states, false).unwrap();
        assert_eq!(result.len(), 512);
        assert_eq!(result.null_count(), 4);
        let values = result.as_any().downcast_ref::<Float64Array>().unwrap();
        let expected = if kind == TypedOutputKind::Correlation {
            1.0
        } else {
            8.0
        };
        assert!((values.value(4) - expected).abs() < 1.0e-14);
        GENERIC_ROW_VISITS.get()
    });
    assert_eq!(visits, [0; 2]);
}

fn compare_batch(
    plan: &RollingKernelPlan,
    left: Float64Array,
    right: Float64Array,
    ids: &[usize],
    fast: &mut [Arc<TypedEntityState>],
    generic: &mut [Arc<TypedEntityState>],
) {
    let expected = run(plan, left.clone(), right.clone(), ids, generic, true).unwrap();
    let actual = run(plan, left, right, ids, fast, false).unwrap();
    assert_eq!(actual.to_data(), expected.to_data());
    for (observed, reference) in fast.iter().zip(generic.iter()) {
        assert_eq!(observed.transition_count, reference.transition_count);
        assert_eq!(observed.estimated_bytes(), reference.estimated_bytes());
        let (super::TypedWindowState::Pair(a), super::TypedWindowState::Pair(b)) =
            (&observed.groups[0], &reference.groups[0])
        else {
            unreachable!()
        };
        assert_eq!(a.accumulator.since_rebuild, b.accumulator.since_rebuild);
        assert_eq!(a.accumulator.n_prev, b.accumulator.n_prev);
        assert_eq!(a.accumulator.valid_count, b.accumulator.valid_count);
        assert_eq!(a.accumulator.finite_count, b.accumulator.finite_count);
        assert_eq!(a.samples.len(), b.samples.len());
        for (x, y) in a.samples.values.iter().zip(&b.samples.values) {
            assert_eq!(x.event_time, y.event_time);
            let bits = |(l, r): (f64, f64)| (l.to_bits(), r.to_bits());
            assert_eq!(x.value.map(bits), y.value.map(bits));
        }
    }
}

fn missing_pairs() -> Float64Array {
    (0..301)
        .map(|i| match i % 59 {
            1 => Some(f64::NAN),
            2 => Some(f64::INFINITY),
            3 => Some(f64::NEG_INFINITY),
            4..=11 => None,
            _ => Some(f64::from(i)),
        })
        .collect()
}

#[test]
fn pair_rows_match_generic_across_rebuilds_missing_samples_and_slices() {
    let dense = (0..300).map(|i| i % 3).collect::<Vec<_>>();
    let irregular = [0, 2, 0, 1]
        .into_iter()
        .cycle()
        .take(301)
        .collect::<Vec<_>>();
    let left = Float64Array::from_iter_values((0..601).map(|i| 1.0e12 + f64::from(i % 17) / 7.0));
    let right = Float64Array::from_iter_values((0..601).map(|i| {
        if (64..=145).contains(&i) {
            -0.0
        } else {
            f64::from(i % 23) / 3.0
        }
    }));
    let missing = missing_pairs();
    for kind in [TypedOutputKind::Covariance, TypedOutputKind::Correlation] {
        for ddof in [0, 1] {
            let mut plan = pair_plan(kind);
            plan.outputs[0].min_periods = 1;
            plan.outputs[0].ddof = ddof;
            let mut fast = (0..3)
                .map(|_| Arc::new(TypedEntityState::new(&plan.groups, 1)))
                .collect::<Vec<_>>();
            let original = fast.clone();
            let mut generic = fast.clone();
            for (x, y, ids) in [
                (left.slice(1, 300), right.slice(1, 300), &dense),
                (left.slice(301, 300), right.slice(301, 300), &dense),
                (missing.clone(), right.slice(0, 301), &irregular),
                (left.slice(1, 300), right.slice(1, 300), &dense),
                (left.slice(0, 300), missing.slice(1, 300), &dense),
            ] {
                compare_batch(&plan, x, y, ids, &mut fast, &mut generic);
            }
            assert!(original.iter().all(|state| state.transition_count == 0));
        }
    }
}

#[test]
fn pair_rows_preserve_full_minimum_across_partial_and_complete_cycles() {
    for window in [1, 2, 20] {
        let mut plan = pair_plan(TypedOutputKind::Covariance);
        plan.groups[0] = TypedGroupPlan::Pair {
            left_index: 3,
            right_index: 4,
            frame: TypedFrame::Rows(window),
        };
        plan.outputs[0].min_periods = u64::try_from(window).unwrap();
        plan.outputs[0].ddof = 0;
        let mut fast = (0..2)
            .map(|_| Arc::new(TypedEntityState::new(&plan.groups, 1)))
            .collect::<Vec<_>>();
        let mut generic = fast.clone();
        for len in [2 * window - 1, 2 * window, 2 * (window + 1), 132] {
            let ids = (0..len).map(|row| row % 2).collect::<Vec<_>>();
            let left =
                Float64Array::from_iter_values((0..i32::try_from(len).unwrap()).map(f64::from));
            let right = Float64Array::from_iter_values(left.values().iter().map(|x| -x));
            compare_batch(&plan, left, right, &ids, &mut fast, &mut generic);
        }
    }
}

#[test]
fn pair_rows_keep_transition_overflow_errors() {
    let plan = pair_plan(TypedOutputKind::Covariance);
    let mut state = TypedEntityState::new(&plan.groups, 100);
    state.transition_count = u64::MAX - 72;
    let original = Arc::new(state);
    let errors = [false, true].map(|generic| {
        let values = Float64Array::from_iter_values((0..100).map(f64::from));
        run(
            &plan,
            values.clone(),
            values,
            &[0; 100],
            &mut [Arc::clone(&original)],
            generic,
        )
        .unwrap_err()
        .to_string()
    });
    assert!(errors[0].contains("rolling entity transition count overflowed"));
    assert_eq!(errors[0], errors[1]);
    assert_eq!(original.transition_count, u64::MAX - 72);
}
