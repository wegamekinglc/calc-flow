use super::{Float64Array, NumericAccumulator, StateTable};
use crate::state::EntityKey;

fn full_rotation_fixture() -> (StateTable, [super::EntityId; 2]) {
    let mut table = StateTable::with_checkpointing(true);
    let column = table.add_numeric_rows_column("variance", 20);
    table.begin().unwrap();
    let order = [b"a", b"b"].map(|key| {
        let id = table
            .resolve_or_append(EntityKey::new(key.to_vec()))
            .unwrap();
        table.push_numeric_rows(column, id, Some(-1.0)).unwrap();
        id
    });
    table.commit().unwrap();
    (table, order)
}

#[test]
fn full_rotation_journals_once_per_entity_across_repeated_calls() {
    let (mut table, order) = full_rotation_fixture();
    let before = table.canonical_state_for_test();
    let values = Float64Array::from_iter_values((-1..202).map(f64::from)).slice(1, 201);
    table.begin().unwrap();
    for _ in 0..2 {
        assert!(
            table
                .write_numeric_repeated_tick(
                    0,
                    &order,
                    values.len(),
                    &values,
                    false,
                    |row, stats| {
                        if row >= 38 {
                            assert_eq!(stats[0].variance(0).to_bits(), 133.0_f64.to_bits());
                        }
                        Ok(())
                    }
                )
                .unwrap()
        );
    }
    let undo = &table.transaction.as_ref().unwrap().undo;
    let pages = undo
        .iter()
        .filter(|u| matches!(u, super::Undo::RingPage { .. }))
        .count();
    let slots = undo
        .iter()
        .filter(|u| matches!(u, super::Undo::RingSlot { .. }))
        .count();
    table.rollback().unwrap();
    assert_eq!(table.canonical_state_for_test(), before);
    assert_eq!((pages, slots), (order.len(), order.len()));
}

#[test]
fn full_rotation_requires_eight_slots_and_an_entire_turn_after_first_touch() {
    for (window, ticks, expected_pages) in [(7, 8, 0), (8, 8, 0), (8, 9, 1)] {
        let mut table = StateTable::with_checkpointing(false);
        let column = table.add_numeric_rows_column("variance", window);
        table.begin().unwrap();
        let id = table
            .resolve_or_append(EntityKey::new(b"a".to_vec()))
            .unwrap();
        table.push_numeric_rows(column, id, Some(7.0)).unwrap();
        table.commit().unwrap();
        let before = table.canonical_state_for_test();
        let values = Float64Array::from(vec![3.0; ticks]);
        table.begin().unwrap();
        table.push_numeric_rows(column, id, Some(5.0)).unwrap();
        let applied = table
            .write_numeric_repeated_tick(column, &[id], ticks, &values, false, |_, _| Ok(()))
            .unwrap();
        assert!(applied);
        table.push_numeric_rows(column, id, Some(11.0)).unwrap();
        let pages = table
            .transaction
            .as_ref()
            .unwrap()
            .undo
            .iter()
            .filter(|u| matches!(u, super::Undo::RingPage { .. }))
            .count();
        assert_eq!(pages, expected_pages);
        table.rollback().unwrap();
        assert_eq!(table.canonical_state_for_test(), before);
    }
}

fn rotation_sample(row: usize) -> Option<f64> {
    match row % 97 {
        0 => None,
        1 => Some(f64::NAN),
        2 => Some(f64::INFINITY),
        3 => Some(f64::NEG_INFINITY),
        4 => Some(-0.0),
        _ => Some(1.0e12 + f64::from(u32::try_from(row % 13).unwrap()) / 8.0),
    }
}

#[test]
fn full_rotation_failure_after_wrap_restores_frozen_page_for_retry() {
    for nan_as_value in [false, true] {
        let (mut table, order) = full_rotation_fixture();
        let mut scalar = table.clone();
        let cut = table.freeze(1).unwrap();
        let before = table.canonical_state_for_test();
        let values = (0..406)
            .map(rotation_sample)
            .collect::<Float64Array>()
            .slice(1, 405);
        table.begin().unwrap();
        let error = table
            .write_numeric_repeated_tick(0, &order, 405, &values, nan_as_value, |row, _| {
                if row == 404 {
                    return Err(super::internal("reject tail"));
                }
                Ok(())
            })
            .unwrap_err();
        assert!(error.to_string().contains("reject tail"));
        table.rollback().unwrap();
        assert_eq!(table.canonical_state_for_test(), before);
        scalar.begin().unwrap();
        table.begin().unwrap();
        let mut next = 0;
        let applied = table
            .write_numeric_repeated_tick(0, &order, 405, &values, nan_as_value, |row, stats| {
                assert_eq!(row, next);
                next += 1;
                let id = order[row % order.len()];
                let sample = rotation_sample(row + 1).filter(|v| nan_as_value || !v.is_nan());
                scalar.push_numeric_rows(0, id, sample)?;
                let expected = &scalar.numeric_accumulators(0, id)?[0];
                assert_pair_state(stats[0], *expected);
                if expected.valid_count > 1 {
                    assert_eq!(
                        stats[0].variance(1).to_bits(),
                        expected.variance(1).to_bits()
                    );
                }
                Ok(())
            })
            .unwrap();
        assert!(applied);
        assert_eq!(next, 405);
        table.commit().unwrap();
        scalar.commit().unwrap();
        for id in order {
            assert_eq!(cut.ring_history(0, id).unwrap(), vec![Some(-1.0)]);
        }
        table.settle_freeze(1, cut.complete()).unwrap();
    }
}

fn assert_pair_state(actual: NumericAccumulator, expected: NumericAccumulator) {
    let a = actual.layout7();
    let b = expected.layout7();
    assert_eq!(a.valid_count, b.valid_count);
    assert_eq!(a.finite_count, b.finite_count);
    assert_eq!(a.nan_count, b.nan_count);
    assert_eq!(a.pos_inf, b.pos_inf);
    assert_eq!(a.neg_inf, b.neg_inf);
    assert_eq!(a.sum_enabled, b.sum_enabled);
    assert_eq!(a.dispersion_enabled, b.dispersion_enabled);
    assert_eq!(a.since_rebuild, b.since_rebuild);
    assert_eq!(a.n_prev, b.n_prev);
    assert_eq!(a.shift.map(f64::to_bits), b.shift.map(f64::to_bits));
    let parts = |state: crate::accumulate::NumericAccumulatorLayout7| {
        [
            state.sum_value,
            state.sum_error,
            state.offsets_value,
            state.offsets_error,
            state.squares_value,
            state.squares_error,
        ]
        .map(f64::to_bits)
    };
    assert_eq!(parts(a), parts(b));
}

#[test]
fn dense_slice_rebuilds_and_retained_heads_match_scalar_across_partial_ticks() {
    for dispersion in [false, true] {
        let mut table = StateTable::with_checkpointing(true);
        let column = table.add_numeric_rows_column("dense", 17);
        table.set_numeric_dispersion(column, 0, dispersion);
        table.begin().unwrap();
        let order = [b"a", b"b", b"c"].map(|key| {
            table
                .resolve_or_append(EntityKey::new(key.to_vec()))
                .unwrap()
        });
        table.push_numeric_rows(column, order[0], None).unwrap();
        table
            .push_numeric_rows(column, order[1], Some(-3.0))
            .unwrap();
        table.commit().unwrap();
        let mut reference = table.clone();
        let input = Float64Array::from_iter_values((0..404).map(|i| {
            if i % 93 == 0 {
                1.0e18
            } else {
                1.0e12 + f64::from(i % 17) / 16.0
            }
        }))
        .slice(2, 402);
        for count in [102, 103, 104, 401] {
            let before = table.canonical_state_for_test();
            table.begin().unwrap();
            table
                .write_numeric_repeated_tick(column, &order, count, &input, false, |row, _| {
                    if row == count - 1 {
                        return Err(super::internal("reject output"));
                    }
                    Ok(())
                })
                .unwrap_err();
            table.rollback().unwrap();
            assert_eq!(table.canonical_state_for_test(), before);
            table.begin().unwrap();
            reference.begin().unwrap();
            let ok = table
                .write_numeric_repeated_tick(column, &order, count, &input, false, |row, stats| {
                    let id = order[row % order.len()];
                    reference.push_numeric_rows(column, id, Some(input.value(row)))?;
                    assert_pair_state(stats[0], reference.numeric_accumulators(column, id)?[0]);
                    Ok(())
                })
                .unwrap();
            assert!(ok);
            table.commit().unwrap();
            reference.commit().unwrap();
            for id in order {
                assert_eq!(
                    table.f64_history(column, id).unwrap(),
                    reference.f64_history(column, id).unwrap()
                );
            }
            assert_eq!(
                table.canonical_state_for_test(),
                reference.canonical_state_for_test()
            );
        }
    }
}
