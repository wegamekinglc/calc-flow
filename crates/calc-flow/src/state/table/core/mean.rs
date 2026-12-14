//! Independent copies of first-touched pages for a verified repeated entity cycle.

use datafusion::arrow::{
    array::{BooleanBufferBuilder, Float64Builder},
    buffer::NullBuffer,
};

use super::{
    EntityId, Float64Array, KeyGroupId, NumericAccumulator, Result, RingColumn, RingPage,
    RingValue, StateTable, Transaction, Undo, internal,
};

pub(crate) struct MeanLane {
    pages: Vec<(usize, u32, RingPage)>,
    transaction: Transaction,
    schema: RingColumn,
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

impl MeanLane {
    /// Only the lane copies and their output are additional to the serial path.
    /// Each ring slot can contribute one stamp and one prior value to undo.
    pub(crate) fn scratch_bytes(
        rows: usize,
        width: usize,
        window: usize,
        lanes: usize,
    ) -> Option<usize> {
        let slots = window
            .checked_mul(size_of::<RingValue>() + size_of::<u64>() + 2 * size_of::<Undo>())?;
        let pages = width.checked_mul(slots.checked_add(
            size_of::<(usize, u32, RingPage)>() + size_of::<NumericAccumulator>(),
        )?)?;
        let metadata = lanes.checked_mul(
            size_of::<Self>()
                + size_of::<Float64Array>()
                + size_of::<usize>()
                + 1
                + "numeric".len(),
        )?;
        Self::output_bytes(rows, width, lanes)?
            .checked_add(pages)?
            .checked_add(metadata)
    }

    fn output_bytes(rows: usize, width: usize, lanes: usize) -> Option<usize> {
        // Account for the first tick and each separately rounded Arrow bitmap.
        let mask = |len: usize| len.div_ceil(8).checked_next_multiple_of(64);
        let lane_rows = rows.checked_sub(width)?.checked_div(lanes)?;
        rows.checked_mul(size_of::<f64>())?
            .checked_add(mask(width)?)?
            .checked_add(lanes.checked_mul(mask(lane_rows)?)?)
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
        let window = StateTable::numeric_max_window(&self.schema)?;
        for tick in (self.width..self.values.len()).step_by(self.width) {
            for (offset, (_, slot, page)) in self.pages.iter_mut().enumerate() {
                let row = tick + self.start + offset;
                visit(row)?;
                let value = StateTable::numeric_input_value(&self.values, row, self.nan_as_value);
                let stats = StateTable::push_numeric_recurrent_page(
                    &mut self.transaction,
                    page,
                    &self.schema,
                    window,
                    KeyGroupId(0),
                    *slot,
                    value,
                )?;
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
        assert_eq!(transaction.id, self.transaction.id);
        let pages = &mut table
            .partitions
            .get_mut(&KeyGroupId(0))
            .expect("validated partition")
            .rings[0];
        for (row, slot, updated) in self.pages.drain(..) {
            let (current, page) = StateTable::borrow_numeric_page(&mut pages[row]);
            assert_eq!(current, slot);
            *page = updated;
        }
        transaction.undo.append(&mut self.transaction.undo);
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
        let mut first = Float64Builder::with_capacity(width);
        self.write_numeric_first_tick(0, order, values, nan_as_value, &mut |_, stats| {
            first.append_option(mean(&stats[0], minimum));
            Ok(())
        })?;
        let id = self
            .transaction
            .as_ref()
            .expect("first tick owns a transaction")
            .id;
        let pages = &mut self
            .partitions
            .get_mut(&KeyGroupId(0))
            .expect("validated partition")
            .rings[0];
        let window = Self::numeric_max_window(&self.rings[0])?;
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
                    transaction: Transaction {
                        id,
                        undo: Vec::with_capacity(2 * stride * window),
                    },
                    schema: self.rings[0].clone(),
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
    use super::{Float64Array, StateTable};
    use crate::state::EntityKey;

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
}
