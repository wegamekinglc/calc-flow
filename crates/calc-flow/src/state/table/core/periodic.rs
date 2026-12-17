//! Independent copies of first-touched pages for a verified repeated entity cycle.

use super::{
    Arc, Array, EntityId, Float64Array, KeyGroupId, NumericAccumulator, NumericHistory, Page,
    Result, Ring, RingPage, RingValue, StateTable, Transaction, Undo, internal,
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
fn numeric_input(values: &Float64Array, nan_as_value: bool) -> impl Fn(usize) -> Option<f64> + '_ {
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

#[cfg(test)]
thread_local! {
    static SLOT_WRITES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One window per entity, borrowed once after the first tick has made
/// every page writable. The output callback still observes input order.
struct SingleWindow<'a> {
    ring: &'a mut Ring,
    accumulator: &'a mut NumericAccumulator,
}

impl<'a> SingleWindow<'a> {
    fn borrow(transaction: &mut Transaction, slot: u32, page: &'a mut RingPage) -> Self {
        // Every slot will be overwritten. Undo restores this snapshot
        // before unwinding the first tick (and any earlier writes).
        if !page
            .slot_stamps
            .iter()
            .all(|&stamp| stamp == transaction.id)
        {
            transaction.undo.push(Undo::RingPage {
                group: KeyGroupId(0),
                slot,
                value: Arc::new(page.clone()),
            });
            page.slot_stamps.fill(transaction.id);
        }
        Self {
            ring: &mut page.ring,
            accumulator: &mut page.numeric.as_mut().expect("numeric group")[0],
        }
    }

    #[inline]
    fn push(&mut self, window: usize, entering: Option<f64>) -> Result<()> {
        #[cfg(test)]
        SLOT_WRITES.set(SLOT_WRITES.get() + 1);
        let leaving = self
            .ring
            .write_numeric(self.ring.next_write_index(), entering)
            .evicted;
        let history = NumericHistory {
            ring: self.ring,
            offset: 0,
        };
        self.accumulator
            .advance_periodic(leaving, entering, window, history)
            .map_err(|error| internal(&format!("rolling numeric arithmetic failed: {error:?}")))
    }
    // The first window has already filled the ring. Skip all overwritten
    // rotations, keeping the same physical head for subsequent checkpoints.
    fn install_tail(&mut self, values: &[f64], width: usize, entity: usize) {
        let window = self.ring.capacity();
        let count = values.len() / width + usize::from(entity < values.len() % width);
        let head = self.ring.position(count % window);
        self.ring.head = head;
        let start = entity + (count - window) * width;
        let (before, after) = self.ring.slots.split_at_mut(head);
        for (slot, &value) in after
            .iter_mut()
            .chain(before)
            .zip(values[start..].iter().step_by(width))
        {
            #[cfg(test)]
            SLOT_WRITES.set(SLOT_WRITES.get() + 1);
            *slot = RingValue::Float64(Some(value));
        }
    }
}

// Once an entire finite window is in this batch, its evictions and any
// compensated rebuilds can read the Arrow slice directly. No intermediate
// ring state is observable between callbacks, which see only accumulators.
fn finish_dense_cycle(
    windows: &mut [SingleWindow<'_>],
    window: usize,
    values: &[f64],
    mut emit: impl FnMut(usize, &[NumericAccumulator]) -> Result<()>,
) -> Result<()> {
    let width = windows.len();
    let stride = window * width;
    for start in (stride..values.len()).step_by(width) {
        for (row, state) in (start..values.len()).zip(windows.iter_mut()) {
            let evicted = row - stride;
            let history = values[evicted + width..=row]
                .iter()
                .step_by(width)
                .copied()
                .map(Some);
            state
                .accumulator
                .advance_periodic(Some(values[evicted]), Some(values[row]), window, history)
                .map_err(|error| {
                    internal(&format!("rolling numeric arithmetic failed: {error:?}"))
                })?;
            emit(row, std::slice::from_ref(state.accumulator))?;
        }
    }
    for (entity, state) in windows.iter_mut().enumerate() {
        state.install_tail(values, width, entity);
    }
    Ok(())
}

fn dense_input(values: &Float64Array, rows: usize, window: usize, width: usize) -> Option<&[f64]> {
    let data = &values.values()[..rows];
    (rows / width / 2 >= window && values.null_count() == 0 && data.iter().all(|v| v.is_finite()))
        .then_some(data)
}

pub(super) fn write_single_window(
    transaction: &mut Transaction,
    pages: &mut [Option<Page<RingPage>>],
    window: usize,
    row_count: usize,
    values: &Float64Array,
    nan_as_value: bool,
    mut emit: impl FnMut(usize, &[NumericAccumulator]) -> Result<()>,
) -> Result<()> {
    let width = pages.len();
    transaction.undo.reserve(width);
    let mut windows = pages
        .iter_mut()
        .map(StateTable::borrow_numeric_page)
        .map(|(slot, page)| SingleWindow::borrow(transaction, slot, page))
        .collect::<Vec<_>>();
    let value_at = numeric_input(values, nan_as_value);
    let dense = dense_input(values, row_count, window, width);
    let limit = if dense.is_some() {
        width * window
    } else {
        row_count
    };
    for start in (width..limit).step_by(width) {
        for (row, state) in (start..limit).zip(&mut windows) {
            state.push(window, value_at(row))?;
            emit(row, std::slice::from_ref(state.accumulator))?;
        }
    }
    if let Some(data) = dense {
        return finish_dense_cycle(&mut windows, window, data, emit);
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

    pub(crate) fn single_numeric_window(&self) -> bool {
        self.windows.as_ref() == [self.max_window]
    }

    // The first tick has already detached each private ring page. One
    // accumulator per page can use the same scalar transition as serial Rows.
    pub(crate) fn evaluate_single_window(
        &mut self,
        mut visit: impl FnMut(usize) -> Result<()>,
        mut emit: impl FnMut(&NumericAccumulator),
    ) -> Result<()> {
        debug_assert!(self.single_numeric_window());
        let value_at = numeric_input(&self.values, self.nan_as_value);
        for tick in (self.width..self.values.len()).step_by(self.width) {
            for (offset, (_, _, page)) in self.pages.iter_mut().enumerate() {
                let row = tick + self.start + offset;
                visit(row)?;
                let mut state = SingleWindow {
                    ring: &mut page.ring,
                    accumulator: &mut page.numeric.as_mut().expect("numeric group")[0],
                };
                state.push(self.max_window, value_at(row))?;
                emit(state.accumulator);
            }
        }
        Ok(())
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
                let value = value_at(row);
                let update = page.ring.write_numeric(page.ring.next_write_index(), value);
                let fast = if let [window] = self.windows.as_ref() {
                    page.numeric.as_mut().expect("numeric group")[0].try_mean_pair(
                        update.evicted,
                        value,
                        *window,
                    )
                } else {
                    false
                };
                if !fast {
                    StateTable::update_numeric_windows(
                        page,
                        &self.windows,
                        self.max_window,
                        update,
                        value,
                    )?;
                }
                emit(page.numeric.as_deref().expect("numeric group"))?;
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
mod rotation_tests;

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

    #[test]
    fn repeated_single_window_avoids_per_row_dispatch() {
        use super::super::{NUMERIC_INPUT_READS, NUMERIC_WINDOW_UPDATES};
        let mut table = StateTable::with_checkpointing(true);
        let column = table.add_numeric_rows_column("variance", 20);
        table.begin().unwrap();
        let order = [b"a", b"b"].map(|key| {
            table
                .resolve_or_append(EntityKey::new(key.to_vec()))
                .unwrap()
        });
        let values = Float64Array::from_iter_values((-1..201).map(f64::from)).slice(1, 201);
        NUMERIC_WINDOW_UPDATES.set(0);
        NUMERIC_INPUT_READS.set(0);
        super::SLOT_WRITES.set(0);
        let mut seen = 0;
        let used = table
            .write_numeric_repeated_tick(column, &order, 201, &values, false, |row, stats| {
                assert_eq!(row, seen);
                assert_eq!(stats[0].valid_count, (row / 2 + 1).min(20) as u64);
                if row >= 38 {
                    assert_eq!(stats[0].variance(0).to_bits(), 133.0_f64.to_bits());
                }
                seen += 1;
                Ok(())
            })
            .unwrap();
        assert!(used);
        assert_eq!(seen, 201);
        for (offset, id) in order.into_iter().enumerate() {
            let last = 200 - offset;
            let expected = (0..20)
                .rev()
                .map(|i| Some(f64::from(u32::try_from(last - i * 2).unwrap())))
                .collect::<Vec<_>>();
            assert_eq!(table.f64_history(column, id).unwrap(), expected);
        }
        // The batch provides all outgoing values after the first window.
        assert_eq!(super::SLOT_WRITES.get(), 2 * (19 + 20));
        table.rollback().unwrap();
        // Only the initial tick needs general input and multi-window dispatch.
        assert_eq!(
            [NUMERIC_INPUT_READS.get(), NUMERIC_WINDOW_UPDATES.get()],
            [2; 2]
        );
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
