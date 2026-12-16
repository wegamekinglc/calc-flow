//! Numeric updates over a verified repeated entity cycle.

use super::{
    Arc, Array, EntityId, Float64Array, KeyGroupId, NumericAccumulator, Result, RingPage,
    RingValue, StateTable, Transaction, Undo, internal,
};

pub(crate) struct NumericLane {
    pages: Vec<(usize, u32, RingPage)>,
    transaction_id: u64,
    max_window: usize,
    windows: Arc<[usize]>,
    values: Float64Array,
    start: usize,
    width: usize,
    nan_as_value: bool,
}

// Keep the validity check outside the row loop on dense Arrow slices.
pub(super) fn numeric_input(
    values: &Float64Array,
    nan_as_value: bool,
) -> impl Fn(usize) -> Option<f64> + '_ {
    let dense = (values.null_count() == 0).then(|| values.values());
    move |row| {
        if let Some(data) = dense {
            let raw = data[row];
            (nan_as_value || !raw.is_nan()).then_some(raw)
        } else {
            StateTable::numeric_input_value(values, row, nan_as_value)
        }
    }
}

impl RingPage {
    // Each slot in this ring will be overwritten. Save the post-first-tick
    // page once, so reverse replay can then undo earlier writes normally.
    fn journal_rotation(&mut self, transaction: &mut Transaction, slot: u32) {
        if self
            .slot_stamps
            .iter()
            .all(|&stamp| stamp == transaction.id)
        {
            return;
        }
        transaction.undo.push(Undo::RingPage {
            group: KeyGroupId(0),
            slot,
            value: Arc::new(self.clone()),
        });
        self.slot_stamps.fill(transaction.id);
    }

    // A lane owns its copy. A serial rotation has already saved its page.
    #[inline]
    fn advance_numeric(
        &mut self,
        windows: &[usize],
        max_window: usize,
        value: Option<f64>,
    ) -> Result<&[NumericAccumulator]> {
        let update = self.ring.write_numeric(self.ring.next_write_index(), value);
        let numeric = self.numeric.as_mut().expect("numeric group");
        let fast =
            matches!(windows, [window] if numeric[0].try_mean_pair(update.evicted, value, *window));
        if !fast {
            StateTable::update_numeric_windows(self, windows, max_window, update, value)?;
        }
        Ok(self.numeric.as_deref().expect("numeric group"))
    }
}

pub(super) fn write_rotations(
    transaction: &mut Transaction,
    pages: &mut [(u32, &mut RingPage)],
    window: usize,
    row_count: usize,
    value_at: impl Fn(usize) -> Option<f64>,
    mut emit: impl FnMut(usize, &[NumericAccumulator]) -> Result<()>,
) -> Result<()> {
    for (slot, page) in pages.iter_mut() {
        page.journal_rotation(transaction, *slot);
    }
    visit_recurrent(pages, row_count, |row, _, page| {
        emit(row, page.advance_numeric(&[window], window, value_at(row))?)
    })
}

pub(super) fn visit_recurrent(
    pages: &mut [(u32, &mut RingPage)],
    row_count: usize,
    mut append: impl FnMut(usize, u32, &mut RingPage) -> Result<()>,
) -> Result<()> {
    let width = pages.len();
    for start in (width..row_count).step_by(width) {
        for (row, (slot, page)) in (start..row_count).zip(pages.iter_mut()) {
            append(row, *slot, page)?;
        }
    }
    Ok(())
}

impl NumericLane {
    /// The original page stays alive through the transaction. Installation
    /// records its Arc once, regardless of how often the private ring wraps.
    pub(crate) fn scratch_bytes(width: usize, window: usize, groups: usize) -> Option<usize> {
        let slots = window.checked_mul(size_of::<RingValue>() + size_of::<u64>())?;
        let metadata = size_of::<(usize, u32, RingPage)>()
            + size_of::<Undo>()
            + size_of::<RingPage>()
            + 2 * size_of::<usize>();
        let page = metadata.checked_add(groups.checked_mul(size_of::<NumericAccumulator>())?)?;
        let pages = width.checked_mul(slots.checked_add(page)?)?;
        // One shared window list per group of lanes.
        pages
            .checked_add(groups.checked_mul(size_of::<usize>())?)?
            .checked_add(2 * size_of::<usize>())
    }

    pub(crate) fn row_count(&self) -> usize {
        (self.values.len() / self.width - 1) * self.pages.len()
    }

    pub(crate) fn evaluate(
        &mut self,
        mut visit: impl FnMut(usize) -> Result<()>,
        mut emit: impl FnMut(&[NumericAccumulator]) -> Result<()>,
    ) -> Result<()> {
        let value_at = numeric_input(&self.values, self.nan_as_value);
        for tick in (self.width..self.values.len()).step_by(self.width) {
            for (offset, (_, _, page)) in self.pages.iter_mut().enumerate() {
                let row = tick + self.start + offset;
                visit(row)?;
                emit(page.advance_numeric(&self.windows, self.max_window, value_at(row))?)?;
            }
        }
        Ok(())
    }

    pub(crate) fn install(&mut self, table: &mut StateTable) {
        let transaction = table
            .transaction
            .as_mut()
            .expect("first tick owns a transaction");
        assert_eq!(transaction.id, self.transaction_id);
        let pages = &mut table
            .partitions
            .get_mut(&KeyGroupId(0))
            .expect("validated partition")
            .rings[0];
        for (row, slot, updated) in self.pages.drain(..) {
            let page = pages[row].as_mut().expect("first tick touched the page");
            assert_eq!(page.id.slot, slot);
            // Reverse replay restores this page before undoing the first tick.
            let value = std::mem::replace(&mut page.value, Arc::new(updated));
            transaction.undo.push(Undo::RingPage {
                group: KeyGroupId(0),
                slot,
                value,
            });
        }
    }
}

fn numeric_stride(width: usize, rows: usize, lanes: usize) -> Result<usize> {
    if lanes < 2
        || width < lanes
        || !width.is_multiple_of(lanes)
        || rows <= width
        || !rows.is_multiple_of(width)
    {
        return Err(internal("invalid rolling numeric cycle"));
    }
    Ok(width / lanes)
}

impl StateTable {
    /// The first tick owns copy-on-write and metadata undo. Workers can be
    /// discarded at any await point without touching the live transaction.
    pub(crate) fn split_numeric_cycle(
        &mut self,
        order: &[EntityId],
        values: &Float64Array,
        nan_as_value: bool,
        lanes: usize,
        mut emit: impl FnMut(&[NumericAccumulator]) -> Result<()>,
    ) -> Result<Vec<NumericLane>> {
        let width = order.len();
        let stride = numeric_stride(width, values.len(), lanes)?;
        if !Self::full_tick_order_is_valid(order) || !self.full_tick_entities_are_valid(order) {
            return Err(internal("invalid rolling numeric cycle"));
        }
        let max_window = Self::numeric_max_window(&self.rings[0])?;
        let windows: Arc<[usize]> = Arc::from(self.rings[0].numeric_windows.as_slice());
        self.write_numeric_first_tick(0, order, values, nan_as_value, &mut |_, stats| {
            emit(stats)?;
            Ok(())
        })?;
        let transaction = self
            .transaction
            .as_mut()
            .expect("first tick owns a transaction");
        transaction.undo.reserve(width);
        let transaction_id = transaction.id;
        let pages = &mut self
            .partitions
            .get_mut(&KeyGroupId(0))
            .expect("validated partition")
            .rings[0];
        let requests = order
            .chunks_exact(stride)
            .enumerate()
            .map(|(lane, chunk)| {
                let local = chunk
                    .iter()
                    .map(|entity| {
                        let row = entity.row as usize;
                        let (slot, page) = Self::borrow_numeric_page(&mut pages[row]);
                        (row, slot, page.clone())
                    })
                    .collect();
                NumericLane {
                    pages: local,
                    transaction_id,
                    max_window,
                    windows: Arc::clone(&windows),
                    values: values.clone(),
                    start: lane * stride,
                    width,
                    nan_as_value,
                }
            })
            .collect();
        Ok(requests)
    }
}

#[cfg(test)]
mod tests {
    use super::{Float64Array, NumericLane, StateTable};

    fn evaluate_mean(lane: &mut NumericLane, minimum: u64) -> Float64Array {
        let mut values = Vec::with_capacity(lane.row_count());
        lane.evaluate(
            |_| Ok(()),
            |stats| {
                values.push((stats[0].valid_count >= minimum).then(|| stats[0].mean()));
                Ok(())
            },
        )
        .unwrap();
        Float64Array::from(values)
    }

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
    fn full_rotation_dense_slice_skips_per_row_validity_checks() {
        let (mut table, order) = full_rotation_fixture();
        let values = Float64Array::from_iter_values((-1..202).map(f64::from)).slice(1, 201);
        table.begin().unwrap();
        super::super::NUMERIC_INPUT_READS.set(0);
        assert!(
            table
                .write_numeric_repeated_tick(0, &order, values.len(), &values, false, |_, _| Ok(()))
                .unwrap()
        );
        let reads = super::super::NUMERIC_INPUT_READS.get();
        table.rollback().unwrap();
        assert_eq!(reads, order.len());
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
                    assert_eq!(stats[0].valid_count, expected.valid_count);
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

    #[test]
    fn finite_mean_lanes_skip_generic_updates_between_rebuilds() {
        use super::super::{NUMERIC_INPUT_READS, NUMERIC_WINDOW_UPDATES};
        let mut table = StateTable::with_checkpointing(true);
        let column = table.add_numeric_rows_column("mean", 20);
        table.set_numeric_dispersion(column, 0, false);
        table.begin().unwrap();
        let order = [b"a", b"b"].map(|key| {
            table
                .resolve_or_append(EntityKey::new(key.to_vec()))
                .unwrap()
        });
        let values = Float64Array::from_iter_values((-1..513).map(f64::from)).slice(1, 512);
        let mut lanes = table
            .split_numeric_cycle(&order, &values, false, 2, |_| Ok(()))
            .unwrap();
        NUMERIC_INPUT_READS.set(0);
        NUMERIC_WINDOW_UPDATES.set(0);
        for (index, lane) in lanes.iter_mut().enumerate() {
            let output = evaluate_mean(lane, 20);
            // The mean of 20 consecutive values two apart trails by 19.
            let expected = (1..256).map(|tick| {
                (tick >= 19).then(|| f64::from(2 * tick + i32::try_from(index).unwrap() - 19))
            });
            assert_eq!(output, expected.collect::<Float64Array>());
        }
        // After the first tick, each lane has 19 warmup updates and
        // rebuilds at ticks 64, 128, 192 and 256.
        assert_eq!(NUMERIC_WINDOW_UPDATES.get(), 2 * (19 + 4));
        assert_eq!(NUMERIC_INPUT_READS.get(), 0);
    }

    #[test]
    fn dense_numeric_input_uses_the_arrow_slice_and_nan_policy() {
        let values = Float64Array::from(vec![0.0, -0.0, f64::NAN, f64::INFINITY]).slice(1, 3);
        for policy in [false, true] {
            let read = super::numeric_input(&values, policy);
            for row in 0..3 {
                let expected = StateTable::numeric_input_value(&values, row, policy);
                assert_eq!(read(row).map(f64::to_bits), expected.map(f64::to_bits));
            }
        }
    }

    #[test]
    fn sliced_mean_lanes_preserve_nulls_and_nan_policy() {
        for nan_as_value in [false, true] {
            let mut table = StateTable::with_checkpointing(true);
            let column = table.add_numeric_rows_column("mean", 2);
            table.set_numeric_dispersion(column, 0, false);
            table.begin().unwrap();
            let order = [b"a", b"b"].map(|key| {
                table
                    .resolve_or_append(EntityKey::new(key.to_vec()))
                    .unwrap()
            });
            let values = Float64Array::from(vec![
                None,
                Some(1.0),
                Some(2.0),
                Some(f64::NAN),
                None,
                Some(3.0),
                Some(4.0),
            ])
            .slice(1, 6);
            let mut lanes = table
                .split_numeric_cycle(&order, &values, nan_as_value, 2, |_| Ok(()))
                .unwrap();
            let a = evaluate_mean(&mut lanes[0], 1);
            let b = evaluate_mean(&mut lanes[1], 1);
            if nan_as_value {
                assert!(a.iter().all(|value| value.is_some_and(f64::is_nan)));
            } else {
                assert_eq!(a, Float64Array::from(vec![1.0, 3.0]));
            }
            assert_eq!(b, Float64Array::from(vec![2.0, 4.0]));
        }
    }

    #[test]
    fn mean_install_records_one_undo_per_page_even_after_wraparound() {
        let mut table = StateTable::with_checkpointing(true);
        let column = table.add_numeric_rows_column("mean", 20);
        table.begin().unwrap();
        let order = [b"a", b"b", b"c", b"d"].map(|key| {
            table
                .resolve_or_append(EntityKey::new(key.to_vec()))
                .unwrap()
        });
        for &entity in &order {
            table.push_numeric_rows(column, entity, Some(7.0)).unwrap();
        }
        table.commit().unwrap();
        let original = table.canonical_state_for_test();
        let values = Float64Array::from_iter_values((0..1024).map(f64::from));
        table.begin().unwrap();
        let mut lanes = table
            .split_numeric_cycle(&order, &values, false, 2, |_| Ok(()))
            .unwrap();
        let before = table.transaction.as_ref().unwrap().undo.len();
        for lane in &mut lanes {
            lane.evaluate(|_| Ok(()), |_| Ok(())).unwrap();
            lane.install(&mut table);
        }
        let installed = table.transaction.as_ref().unwrap().undo.len() - before;
        // A subsequent write in the same transaction must also roll back.
        table.push_numeric_rows(column, order[0], None).unwrap();
        table.rollback().unwrap();
        assert_eq!(table.canonical_state_for_test(), original);
        assert_eq!(installed, order.len());
    }
}
