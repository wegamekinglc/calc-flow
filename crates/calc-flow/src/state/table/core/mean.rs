//! Independent copies of first-touched pages for a verified repeated entity cycle.

use datafusion::arrow::array::Float64Builder;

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
}

fn emit(builder: &mut Float64Builder, stats: &NumericAccumulator, minimum: u64) {
    builder.append_option((stats.valid_count >= minimum).then(|| stats.mean()));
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
        rows.checked_mul(size_of::<f64>())?
            .checked_add(rows.div_ceil(8))?
            .checked_add(pages)?
            .checked_add(metadata)
    }

    pub(crate) fn row_count(&self) -> usize {
        (self.values.len() / self.width - 1) * self.pages.len()
    }

    pub(crate) fn evaluate(
        &mut self,
        mut visit: impl FnMut(usize) -> Result<()>,
    ) -> Result<Float64Array> {
        let mut output = Float64Builder::with_capacity(self.row_count());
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
                emit(&mut output, &stats[0], self.minimum);
            }
        }
        Ok(output.finish())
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
            emit(&mut first, &stats[0], minimum);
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
                MeanLane {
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
