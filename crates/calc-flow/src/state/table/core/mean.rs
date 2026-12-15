//! Independent copies of first-touched pages for a verified repeated entity cycle.

use datafusion::arrow::{
    array::{Array, BooleanBufferBuilder, Float64Builder},
    buffer::NullBuffer,
};

use super::{
    Arc, EntityId, Float64Array, KeyGroupId, NumericAccumulator, Result, RingPage, RingValue,
    StateTable, Undo, internal,
};

pub(crate) struct MeanLane {
    pages: Vec<(usize, u32, RingPage)>,
    transaction_id: u64,
    window: usize,
    values: Float64Array,
    start: usize,
    width: usize,
    nan_as_value: bool,
    minimum: u64,
    output: Vec<f64>,
    valid: BooleanBufferBuilder,
    last_null_end: usize,
}

fn mean(stats: &NumericAccumulator, minimum: u64) -> Option<f64> {
    (stats.valid_count >= minimum).then(|| stats.mean())
}

// Keep the validity check outside the row loop on dense Arrow slices.
fn mean_input(values: &Float64Array, nan_as_value: bool) -> impl Fn(usize) -> Option<f64> + '_ {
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

impl MeanLane {
    /// The original page stays alive through the transaction. Installation
    /// records its Arc once, regardless of how often the private ring wraps.
    pub(crate) fn scratch_bytes(
        rows: usize,
        width: usize,
        window: usize,
        lanes: usize,
    ) -> Option<usize> {
        let slots = window.checked_mul(size_of::<RingValue>() + size_of::<u64>())?;
        let page = size_of::<(usize, u32, RingPage)>()
            + size_of::<NumericAccumulator>()
            + size_of::<Undo>()
            + size_of::<RingPage>()
            + 2 * size_of::<usize>();
        let pages = width.checked_mul(slots.checked_add(page)?)?;
        let metadata = lanes.checked_mul(size_of::<Self>() + size_of::<Float64Array>())?;
        Self::output_bytes(rows, width, lanes)?
            .checked_add(pages)?
            .checked_add(metadata)
    }

    fn output_bytes(rows: usize, width: usize, lanes: usize) -> Option<usize> {
        if lanes == 0 {
            return None;
        }
        // Account for the first-tick, per-lane and final value buffers, plus
        // each separately rounded Arrow bitmap.
        let mask = |len: usize| len.div_ceil(8).checked_next_multiple_of(64);
        let lane_rows = rows.checked_sub(width)?.checked_div(lanes)?;
        let value_bytes = width
            .checked_mul(size_of::<f64>())?
            .checked_add(rows.checked_sub(width)?.checked_mul(size_of::<f64>())?)?
            .checked_add(rows.checked_mul(size_of::<f64>())?)?;
        value_bytes
            .checked_add(mask(width)?)?
            .checked_add(lanes.checked_mul(mask(lane_rows)?)?)?
            .checked_add(mask(rows)?)
    }

    pub(crate) fn row_count(&self) -> usize {
        (self.values.len() / self.width - 1) * self.pages.len()
    }

    /// Exclusive upper bound on nullable rows in this lane's output.
    pub(crate) fn last_null_end(&self) -> usize {
        self.last_null_end
    }

    pub(crate) fn evaluate(
        &mut self,
        mut visit: impl FnMut(usize) -> Result<()>,
    ) -> Result<Float64Array> {
        let value_at = mean_input(&self.values, self.nan_as_value);
        for tick in (self.width..self.values.len()).step_by(self.width) {
            for (offset, (_, _, page)) in self.pages.iter_mut().enumerate() {
                let row = tick + self.start + offset;
                visit(row)?;
                let value = value_at(row);
                let update = page.ring.write_numeric(page.ring.next_write_index(), value);
                let stats = &mut page.numeric.as_mut().expect("numeric group")[0];
                if !stats.try_mean_pair(update.evicted, value, self.window) {
                    StateTable::update_numeric_windows(
                        page,
                        &[self.window],
                        self.window,
                        update,
                        value,
                    )?;
                }
                let stats = page.numeric.as_deref().expect("numeric group");
                if let Some(value) = mean(&stats[0], self.minimum) {
                    self.output.push(value);
                } else {
                    self.valid.set_bit(self.output.len(), false);
                    self.output.push(0.0);
                    self.last_null_end = self.output.len();
                }
            }
        }
        let nulls = (self.last_null_end != 0).then(|| NullBuffer::new(self.valid.finish()));
        Ok(Float64Array::new(
            std::mem::take(&mut self.output).into(),
            nulls,
        ))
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

fn mean_stride(width: usize, rows: usize, lanes: usize) -> Result<usize> {
    if lanes < 2
        || width < lanes
        || !width.is_multiple_of(lanes)
        || rows <= width
        || !rows.is_multiple_of(width)
    {
        return Err(internal("invalid rolling mean cycle"));
    }
    Ok(width / lanes)
}

impl StateTable {
    /// The first tick owns copy-on-write and metadata undo. Workers can be
    /// discarded at any await point without touching the live transaction.
    pub(crate) fn split_mean_cycle(
        &mut self,
        order: &[EntityId],
        values: &Float64Array,
        nan_as_value: bool,
        minimum: u64,
        lanes: usize,
    ) -> Result<(Float64Array, Vec<MeanLane>)> {
        let width = order.len();
        let stride = mean_stride(width, values.len(), lanes)?;
        if !Self::full_tick_order_is_valid(order) || !self.full_tick_entities_are_valid(order) {
            return Err(internal("invalid rolling mean cycle"));
        }
        let window = Self::numeric_max_window(&self.rings[0])?;
        if self.rings[0].numeric_windows != [window] {
            return Err(internal("rolling mean requires one numeric window"));
        }
        let mut first = Float64Builder::with_capacity(width);
        self.write_numeric_first_tick(0, order, values, nan_as_value, &mut |_, stats| {
            first.append_option(mean(&stats[0], minimum));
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
        // Allocate on the operator after scratch admission. Workers only clear
        // bits for missing means and leave the dense suffix untouched.
        let lane_rows = (values.len() - width) / lanes;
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
                let mut valid = BooleanBufferBuilder::new(lane_rows);
                valid.append_n(lane_rows, true);
                MeanLane {
                    output: Vec::with_capacity(lane_rows),
                    valid,
                    last_null_end: 0,
                    pages: local,
                    transaction_id,
                    window,
                    values: values.clone(),
                    start: lane * stride,
                    width,
                    nan_as_value,
                    minimum,
                }
            })
            .collect();
        Ok((first.finish(), requests))
    }
}

#[cfg(test)]
mod tests {
    use super::{Float64Array, MeanLane, StateTable};
    use crate::state::EntityKey;

    #[test]
    fn long_mean_cycles_only_write_the_boundary_windows() {
        use super::super::RING_WRITES;
        let mut table = StateTable::with_checkpointing(true);
        let column = table.add_numeric_rows_column("mean", 20);
        table.set_numeric_dispersion(column, 0, false);
        table.begin().unwrap();
        let order = [b"a", b"b"].map(|key| {
            table
                .resolve_or_append(EntityKey::new(key.to_vec()))
                .unwrap()
        });
        let values = Float64Array::from_iter_values((0..2602).map(f64::from));
        let (_, mut lanes) = table
            .split_mean_cycle(&order, &values, false, 20, 2)
            .unwrap();
        RING_WRITES.set(0);
        for (index, lane) in lanes.iter_mut().enumerate() {
            let output = lane.evaluate(|_| Ok(())).unwrap();
            let expected = (1..1301).map(|tick| {
                (tick >= 19).then(|| f64::from(2 * tick + i32::try_from(index).unwrap() - 19))
            });
            assert_eq!(output, expected.collect::<Float64Array>());
        }
        assert_eq!(RING_WRITES.get(), 2 * (19 + 20));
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
        let (_, mut lanes) = table
            .split_mean_cycle(&order, &values, false, 20, 2)
            .unwrap();
        NUMERIC_INPUT_READS.set(0);
        NUMERIC_WINDOW_UPDATES.set(0);
        for (index, lane) in lanes.iter_mut().enumerate() {
            let output = lane.evaluate(|_| Ok(())).unwrap();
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
    fn dense_mean_input_uses_the_arrow_slice_and_nan_policy() {
        let values = Float64Array::from(vec![0.0, -0.0, f64::NAN, f64::INFINITY]).slice(1, 3);
        for policy in [false, true] {
            let read = super::mean_input(&values, policy);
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
            let (_, mut lanes) = table
                .split_mean_cycle(&order, &values, nan_as_value, 1, 2)
                .unwrap();
            let a = lanes[0].evaluate(|_| Ok(())).unwrap();
            let b = lanes[1].evaluate(|_| Ok(())).unwrap();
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
        let (_, mut lanes) = table
            .split_mean_cycle(&order, &values, false, 20, 2)
            .unwrap();
        let before = table.transaction.as_ref().unwrap().undo.len();
        for lane in &mut lanes {
            lane.evaluate(|_| Ok(())).unwrap();
            lane.install(&mut table);
        }
        let installed = table.transaction.as_ref().unwrap().undo.len() - before;
        // A subsequent write in the same transaction must also roll back.
        table.push_numeric_rows(column, order[0], None).unwrap();
        table.rollback().unwrap();
        assert_eq!(table.canonical_state_for_test(), original);
        assert_eq!(installed, order.len());
    }

    #[test]
    fn mean_output_reservation_covers_first_lane_and_final_buffers() {
        let rows = 1_024;
        let width = 20;
        let lanes = 2;
        let mask = |len: usize| len.div_ceil(8).checked_next_multiple_of(64).unwrap();
        let lane_rows = (rows - width) / lanes;
        let expected = (width + (rows - width) + rows) * size_of::<f64>()
            + mask(width)
            + lanes * mask(lane_rows)
            + mask(rows);
        assert_eq!(MeanLane::output_bytes(rows, width, lanes), Some(expected));
    }
}
