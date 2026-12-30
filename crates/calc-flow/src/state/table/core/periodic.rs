//! Independent copies of first-touched pages for a verified repeated entity cycle.

mod dense;

use datafusion::arrow::{
    array::{ArrayRef, BooleanBufferBuilder},
    buffer::NullBuffer,
};

pub(crate) use dense::DualMeanSpec;
use dense::{
    DenseSlice, SingleFastKind, advance_pair_scalar_row, install_ring_window,
    run_dual_mean_diff_dense, run_single_stat_dense,
};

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

fn borrow_numeric_page_journaled<'a>(
    transaction: &mut Transaction,
    page: &'a mut Option<Page<RingPage>>,
) -> &'a mut RingPage {
    let page = page.as_mut().expect("ring page");
    #[cfg(test)]
    super::RECURRENT_PAGE_BORROWS.set(super::RECURRENT_PAGE_BORROWS.get() + 1);
    let slot = page.id.slot;
    // Every slot will be overwritten. Retain the original Arc in Undo so
    // rollback restores both its contents and its original buffer address.
    if !page
        .value
        .slot_stamps
        .iter()
        .all(|&stamp| stamp == transaction.id)
    {
        let mut working = (*page.value).clone();
        working.slot_stamps.fill(transaction.id);
        let previous = std::mem::replace(&mut page.value, Arc::new(working));
        transaction.undo.push(Undo::RingPage {
            group: KeyGroupId(0),
            slot,
            value: previous,
        });
    }
    Arc::get_mut(&mut page.value).expect("first touch made the ring page writable")
}

/// One window per entity, borrowed once after the first tick has made
/// every page writable. The output callback still observes input order.
struct SingleWindow<'a> {
    ring: &'a mut Ring,
    accumulator: &'a mut NumericAccumulator,
}

impl<'a> SingleWindow<'a> {
    fn borrow(transaction: &mut Transaction, page: &'a mut Option<Page<RingPage>>) -> Self {
        let page = borrow_numeric_page_journaled(transaction, page);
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

    fn install_tail(&mut self, values: &[f64], width: usize, entity: usize) {
        let count = values.len() / width + usize::from(entity < values.len() % width);
        install_ring_window(self.ring, values, width, entity, count);
    }
}

/// Two shared windows per entity, borrowed once after the first tick.
struct DualWindow<'a> {
    ring: &'a mut Ring,
    accumulators: &'a mut [NumericAccumulator],
}

impl<'a> DualWindow<'a> {
    fn borrow(transaction: &mut Transaction, page: &'a mut Option<Page<RingPage>>) -> Self {
        let page = borrow_numeric_page_journaled(transaction, page);
        Self {
            ring: &mut page.ring,
            accumulators: page.numeric.as_mut().expect("numeric group"),
        }
    }

    #[inline]
    fn push(
        &mut self,
        windows: [usize; 2],
        max_window: usize,
        entering: Option<f64>,
    ) -> Result<()> {
        #[cfg(test)]
        SLOT_WRITES.set(SLOT_WRITES.get() + 1);
        let update = self
            .ring
            .write_numeric(self.ring.next_write_index(), entering);
        for (acc, window) in self.accumulators.iter_mut().zip(windows) {
            let leaving = StateTable::numeric_leaving(self.ring, update, window, max_window);
            let offset = self.ring.len.saturating_sub(window);
            let history = NumericHistory {
                ring: self.ring,
                offset,
            };
            acc.advance_periodic(leaving, entering, window, history)
                .map_err(|error| {
                    internal(&format!("rolling numeric arithmetic failed: {error:?}"))
                })?;
        }
        Ok(())
    }

    fn install_tail(&mut self, values: &[f64], width: usize, entity: usize) {
        let count = values.len() / width + usize::from(entity < values.len() % width);
        install_ring_window(self.ring, values, width, entity, count);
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
            let leaving = Some(values[evicted]);
            let entering = Some(values[row]);
            if !state.accumulator.try_mean_pair(leaving, entering, window) {
                let history = values[evicted + width..=row]
                    .iter()
                    .step_by(width)
                    .copied()
                    .map(Some);
                state
                    .accumulator
                    .advance_periodic(leaving, entering, window, history)
                    .map_err(|error| {
                        internal(&format!("rolling numeric arithmetic failed: {error:?}"))
                    })?;
            }
            emit(row, std::slice::from_ref(state.accumulator))?;
        }
    }
    for (entity, state) in windows.iter_mut().enumerate() {
        state.install_tail(values, width, entity);
    }
    Ok(())
}

fn finish_dense_dual_cycle(
    duals: &mut [DualWindow<'_>],
    windows: [usize; 2],
    max_window: usize,
    values: &[f64],
    mut emit: impl FnMut(usize, &[NumericAccumulator]) -> Result<()>,
) -> Result<()> {
    let width = duals.len();
    let stride = max_window * width;
    let strides = [windows[0] * width, windows[1] * width];
    for start in (stride..values.len()).step_by(width) {
        for (row, state) in (start..values.len()).zip(duals.iter_mut()) {
            let entering = Some(values[row]);
            for (g, &window) in windows.iter().enumerate() {
                let evicted = row - strides[g];
                let leaving = Some(values[evicted]);
                let acc = &mut state.accumulators[g];
                if !acc.try_mean_pair(leaving, entering, window) {
                    let history = values[evicted + width..=row]
                        .iter()
                        .step_by(width)
                        .copied()
                        .map(Some);
                    acc.advance_periodic(leaving, entering, window, history)
                        .map_err(|error| {
                            internal(&format!("rolling numeric arithmetic failed: {error:?}"))
                        })?;
                }
            }
            emit(row, state.accumulators)?;
        }
    }
    for (entity, state) in duals.iter_mut().enumerate() {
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
        .map(|page| SingleWindow::borrow(transaction, page))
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

pub(super) fn write_dual_window(
    transaction: &mut Transaction,
    pages: &mut [Option<Page<RingPage>>],
    windows: [usize; 2],
    row_count: usize,
    values: &Float64Array,
    nan_as_value: bool,
    mut emit: impl FnMut(usize, &[NumericAccumulator]) -> Result<()>,
) -> Result<()> {
    let max_window = windows[0].max(windows[1]);
    let width = pages.len();
    transaction.undo.reserve(width);
    let mut duals = pages
        .iter_mut()
        .map(|page| DualWindow::borrow(transaction, page))
        .collect::<Vec<_>>();
    let value_at = numeric_input(values, nan_as_value);
    let dense = dense_input(values, row_count, max_window, width);
    let limit = if dense.is_some() {
        width * max_window
    } else {
        row_count
    };
    for start in (width..limit).step_by(width) {
        for (row, state) in (start..limit).zip(&mut duals) {
            state.push(windows, max_window, value_at(row))?;
            emit(row, state.accumulators)?;
        }
    }
    if let Some(data) = dense {
        return finish_dense_dual_cycle(&mut duals, windows, max_window, data, emit);
    }
    Ok(())
}

fn mark_null(valid: &mut Option<BooleanBufferBuilder>, rows: usize, index: usize) {
    let builder = valid.get_or_insert_with(|| {
        let mut mask = BooleanBufferBuilder::new(rows);
        mask.append_n(rows, true);
        mask
    });
    builder.set_bit(index, false);
}

#[inline]
fn push_page_single(page: &mut RingPage, window: usize, entering: Option<f64>) -> Result<u64> {
    #[cfg(test)]
    SLOT_WRITES.set(SLOT_WRITES.get() + 1);
    let update = page
        .ring
        .write_numeric(page.ring.next_write_index(), entering);
    let acc = &mut page.numeric.as_mut().expect("numeric group")[0];
    if !acc.try_mean_pair(update.evicted, entering, window) {
        let history = NumericHistory {
            ring: &page.ring,
            offset: 0,
        };
        acc.advance_periodic(update.evicted, entering, window, history)
            .map_err(|error| internal(&format!("rolling numeric arithmetic failed: {error:?}")))?;
    }
    Ok(acc.valid_count)
}

#[inline]
fn push_page_dual(
    page: &mut RingPage,
    windows: [usize; 2],
    max_window: usize,
    entering: Option<f64>,
) -> Result<()> {
    #[cfg(test)]
    SLOT_WRITES.set(SLOT_WRITES.get() + 1);
    let update = page
        .ring
        .write_numeric(page.ring.next_write_index(), entering);
    let numeric = page.numeric.as_mut().expect("numeric group");
    for (acc, window) in numeric.iter_mut().zip(windows) {
        let leaving = StateTable::numeric_leaving(&page.ring, update, window, max_window);
        if !acc.try_mean_pair(leaving, entering, window) {
            let offset = page.ring.len.saturating_sub(window);
            let history = NumericHistory {
                ring: &page.ring,
                offset,
            };
            acc.advance_periodic(leaving, entering, window, history)
                .map_err(|error| {
                    internal(&format!("rolling numeric arithmetic failed: {error:?}"))
                })?;
        }
    }
    Ok(())
}

#[inline]
fn emit_dual_page_value(
    page: &RingPage,
    spec: DualMeanSpec,
    out: &mut Vec<f64>,
    on_null: &mut impl FnMut(usize),
) {
    let numeric = page.numeric.as_ref().expect("numeric group");
    let left = &numeric[spec.left_group];
    let right = &numeric[spec.right_group];
    if left.valid_count >= spec.left_min && right.valid_count >= spec.right_min {
        out.push(left.mean() - right.mean());
    } else {
        on_null(out.len());
        out.push(0.0);
    }
}

#[derive(Clone, Copy)]
struct SingleRingTail {
    start_tick: usize,
    minimum: u64,
    kind: SingleFastKind,
}

#[derive(Clone, Copy)]
struct SingleRingStep {
    max_window: usize,
    row_base: usize,
    minimum: u64,
    kind: SingleFastKind,
}

fn step_single_ring_tick(
    pages: &mut [(usize, u32, RingPage)],
    step: SingleRingStep,
    value_at: &impl Fn(usize) -> Option<f64>,
    out: &mut Vec<f64>,
    on_null: &mut impl FnMut(usize),
) -> Result<()> {
    for (offset, (_, _, page)) in pages.iter_mut().enumerate() {
        let valid_count =
            push_page_single(page, step.max_window, value_at(step.row_base + offset))?;
        if valid_count >= step.minimum {
            out.push(
                step.kind
                    .readout(&page.numeric.as_ref().expect("numeric group")[0]),
            );
        } else {
            on_null(out.len());
            out.push(0.0);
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

    pub(crate) const fn entity_count(&self) -> usize {
        self.pages.len()
    }

    pub(crate) fn single_numeric_window(&self) -> bool {
        self.windows.as_ref() == [self.max_window]
    }

    pub(crate) fn window_count(&self) -> usize {
        self.windows.len()
    }

    fn finish_single_stat_ring(
        &mut self,
        tail: SingleRingTail,
        out: &mut Vec<f64>,
        on_null: &mut impl FnMut(usize),
        rows_done: &mut usize,
        check: &mut impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        let total_ticks = self.values.len() / self.width;
        let stride = self.pages.len();
        let value_at = numeric_input(&self.values, self.nan_as_value);
        let mut since_check = 0_usize;
        for tick in tail.start_tick..total_ticks {
            if since_check >= 1024 {
                check(*rows_done, tick * self.width + self.start)?;
                since_check = 0;
            }
            let step = SingleRingStep {
                max_window: self.max_window,
                row_base: tick * self.width + self.start,
                minimum: tail.minimum,
                kind: tail.kind,
            };
            step_single_ring_tick(&mut self.pages, step, &value_at, out, on_null)?;
            *rows_done += stride;
            since_check += stride;
        }
        Ok(())
    }

    fn install_lane_rings(&mut self, synced_ticks: usize) {
        let data = self.values.values();
        for (offset, (_, _, page)) in self.pages.iter_mut().enumerate() {
            install_ring_window(
                &mut page.ring,
                data,
                self.width,
                self.start + offset,
                synced_ticks,
            );
        }
    }

    fn tick0_is_finite(&self) -> bool {
        let stride = self.pages.len();
        self.values.values()[self.start..self.start + stride]
            .iter()
            .all(|v| v.is_finite())
    }

    fn can_dense_single_mean(&self, total_ticks: usize, minimum: u64) -> bool {
        self.values.null_count() == 0
            && total_ticks / 2 >= self.max_window
            && minimum <= u64::try_from(self.max_window).unwrap_or(u64::MAX)
    }

    fn warmup_single_stat(
        &mut self,
        minimum: u64,
        kind: SingleFastKind,
        out: &mut Vec<f64>,
        on_null: &mut impl FnMut(usize),
        rows_done: &mut usize,
        check: &mut impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<bool> {
        let stride = self.pages.len();
        let mut all_finite = self.tick0_is_finite();
        let mut since_check = 0_usize;
        for tick in 1..self.max_window {
            if since_check >= 1024 {
                check(*rows_done, tick * self.width + self.start)?;
                since_check = 0;
            }
            all_finite &= self.push_single_stat_tick(tick, minimum, kind, out, on_null)?;
            *rows_done += stride;
            since_check += stride;
        }
        Ok(all_finite)
    }

    fn push_single_stat_tick(
        &mut self,
        tick: usize,
        minimum: u64,
        kind: SingleFastKind,
        out: &mut Vec<f64>,
        on_null: &mut impl FnMut(usize),
    ) -> Result<bool> {
        let data = self.values.values();
        let row_base = tick * self.width + self.start;
        let mut all_finite = true;
        for (offset, (_, _, page)) in self.pages.iter_mut().enumerate() {
            let raw = data[row_base + offset];
            all_finite &= raw.is_finite();
            let entering = (self.nan_as_value || !raw.is_nan()).then_some(raw);
            let valid_count = push_page_single(page, self.max_window, entering)?;
            if valid_count >= minimum {
                out.push(kind.readout(&page.numeric.as_ref().expect("numeric group")[0]));
            } else {
                on_null(out.len());
                out.push(0.0);
            }
        }
        Ok(all_finite)
    }

    fn evaluate_single_stat(
        &mut self,
        minimum: u64,
        kind: SingleFastKind,
        out: &mut Vec<f64>,
        on_null: &mut impl FnMut(usize),
        check: &mut impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        debug_assert!(self.single_numeric_window());
        let total_ticks = self.values.len() / self.width;
        if total_ticks <= 1 {
            return Ok(());
        }
        let mut rows_done = 0_usize;
        check(0, self.width + self.start)?;
        if !self.can_dense_single_mean(total_ticks, minimum) {
            return self.finish_single_stat_ring(
                SingleRingTail {
                    start_tick: 1,
                    minimum,
                    kind,
                },
                out,
                on_null,
                &mut rows_done,
                check,
            );
        }
        if !self.warmup_single_stat(minimum, kind, out, on_null, &mut rows_done, check)? {
            return self.finish_single_stat_ring(
                SingleRingTail {
                    start_tick: self.max_window,
                    minimum,
                    kind,
                },
                out,
                on_null,
                &mut rows_done,
                check,
            );
        }
        let slice = DenseSlice {
            data: self.values.values(),
            width: self.width,
            start: self.start,
            first_tick: self.max_window,
            end_tick: total_ticks,
        };
        let stopped = run_single_stat_dense(
            &mut self.pages,
            slice,
            self.max_window,
            kind,
            out,
            &mut rows_done,
            check,
        )?;
        self.install_lane_rings(stopped.unwrap_or(total_ticks));
        if let Some(resume_tick) = stopped {
            return self.finish_single_stat_ring(
                SingleRingTail {
                    start_tick: resume_tick,
                    minimum,
                    kind,
                },
                out,
                on_null,
                &mut rows_done,
                check,
            );
        }
        Ok(())
    }

    pub(crate) fn evaluate_single_mean(
        &mut self,
        minimum: u64,
        out: &mut Vec<f64>,
        on_null: &mut impl FnMut(usize),
        check: &mut impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        self.evaluate_single_stat(minimum, SingleFastKind::Mean, out, on_null, check)
    }

    pub(crate) fn evaluate_single_sum(
        &mut self,
        minimum: u64,
        out: &mut Vec<f64>,
        on_null: &mut impl FnMut(usize),
        check: &mut impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        self.evaluate_single_stat(minimum, SingleFastKind::Sum, out, on_null, check)
    }

    fn finish_dual_mean_diff_ring(
        &mut self,
        start_tick: usize,
        spec: DualMeanSpec,
        out: &mut Vec<f64>,
        on_null: &mut impl FnMut(usize),
        rows_done: &mut usize,
        check: &mut impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        let windows = [self.windows[0], self.windows[1]];
        let total_ticks = self.values.len() / self.width;
        let stride = self.pages.len();
        let value_at = numeric_input(&self.values, self.nan_as_value);
        let mut since_check = 0_usize;
        for tick in start_tick..total_ticks {
            if since_check >= 1024 {
                check(*rows_done, tick * self.width + self.start)?;
                since_check = 0;
            }
            let row_base = tick * self.width + self.start;
            for (offset, (_, _, page)) in self.pages.iter_mut().enumerate() {
                push_page_dual(page, windows, self.max_window, value_at(row_base + offset))?;
                emit_dual_page_value(page, spec, out, on_null);
            }
            *rows_done += stride;
            since_check += stride;
        }
        Ok(())
    }

    fn push_dual_warmup_tick(
        &mut self,
        tick: usize,
        windows: [usize; 2],
        spec: DualMeanSpec,
        out: &mut Vec<f64>,
        on_null: &mut impl FnMut(usize),
    ) -> Result<bool> {
        let data = self.values.values();
        let row_base = tick * self.width + self.start;
        let mut all_finite = true;
        for (offset, (_, _, page)) in self.pages.iter_mut().enumerate() {
            let raw = data[row_base + offset];
            all_finite &= raw.is_finite();
            let entering = (self.nan_as_value || !raw.is_nan()).then_some(raw);
            push_page_dual(page, windows, self.max_window, entering)?;
            emit_dual_page_value(page, spec, out, on_null);
        }
        Ok(all_finite)
    }

    fn warmup_dual_mean_diff(
        &mut self,
        windows: [usize; 2],
        spec: DualMeanSpec,
        out: &mut Vec<f64>,
        on_null: &mut impl FnMut(usize),
        rows_done: &mut usize,
        check: &mut impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<bool> {
        let stride = self.pages.len();
        let mut all_finite = self.tick0_is_finite();
        let mut since_check = 0_usize;
        for tick in 1..self.max_window {
            if since_check >= 1024 {
                check(*rows_done, tick * self.width + self.start)?;
                since_check = 0;
            }
            all_finite &= self.push_dual_warmup_tick(tick, windows, spec, out, on_null)?;
            *rows_done += stride;
            since_check += stride;
        }
        Ok(all_finite)
    }

    fn can_dense_dual_mean(
        &self,
        windows: [usize; 2],
        total_ticks: usize,
        spec: DualMeanSpec,
    ) -> bool {
        let left_max = u64::try_from(windows[spec.left_group]).unwrap_or(u64::MAX);
        let right_max = u64::try_from(windows[spec.right_group]).unwrap_or(u64::MAX);
        self.values.null_count() == 0
            && total_ticks / 2 >= self.max_window
            && spec.left_min <= left_max
            && spec.right_min <= right_max
    }

    fn run_dual_mean_dense_lane(
        &mut self,
        spec: DualMeanSpec,
        out: &mut Vec<f64>,
        on_null: &mut impl FnMut(usize),
        rows_done: &mut usize,
        check: &mut impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        let windows = [self.windows[0], self.windows[1]];
        let total_ticks = self.values.len() / self.width;
        if !self.warmup_dual_mean_diff(windows, spec, out, on_null, rows_done, check)? {
            return self.finish_dual_mean_diff_ring(
                self.max_window,
                spec,
                out,
                on_null,
                rows_done,
                check,
            );
        }
        let slice = DenseSlice {
            data: self.values.values(),
            width: self.width,
            start: self.start,
            first_tick: self.max_window,
            end_tick: total_ticks,
        };
        let stopped =
            run_dual_mean_diff_dense(&mut self.pages, slice, spec, windows, out, rows_done, check)?;
        self.install_lane_rings(stopped.unwrap_or(total_ticks));
        if let Some(resume_tick) = stopped {
            return self.finish_dual_mean_diff_ring(
                resume_tick,
                spec,
                out,
                on_null,
                rows_done,
                check,
            );
        }
        Ok(())
    }

    pub(crate) fn evaluate_dual_mean_difference(
        &mut self,
        spec: DualMeanSpec,
        out: &mut Vec<f64>,
        on_null: &mut impl FnMut(usize),
        check: &mut impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        let [w0, w1] = self.windows.as_ref() else {
            return Err(internal(
                "dual mean difference requires two numeric windows",
            ));
        };
        let windows = [*w0, *w1];
        let total_ticks = self.values.len() / self.width;
        if total_ticks <= 1 {
            return Ok(());
        }
        let mut rows_done = 0_usize;
        check(0, self.width + self.start)?;
        if !self.can_dense_dual_mean(windows, total_ticks, spec) {
            return self.finish_dual_mean_diff_ring(1, spec, out, on_null, &mut rows_done, check);
        }
        self.run_dual_mean_dense_lane(spec, out, on_null, &mut rows_done, check)
    }

    fn finish_single_window_ring(
        &mut self,
        start_tick: usize,
        end_tick: usize,
        rows_done: &mut usize,
        check: &mut impl FnMut(usize, usize) -> Result<()>,
        emit: &mut impl FnMut(&NumericAccumulator),
    ) -> Result<bool> {
        let stride = self.pages.len();
        let value_at = numeric_input(&self.values, self.nan_as_value);
        let mut all_finite = true;
        let mut since_check = 0_usize;
        for tick in start_tick..end_tick {
            if since_check >= 1024 {
                check(*rows_done, tick * self.width + self.start)?;
                since_check = 0;
            }
            let row_base = tick * self.width + self.start;
            for (offset, (_, _, page)) in self.pages.iter_mut().enumerate() {
                let entering = value_at(row_base + offset);
                all_finite &= entering.is_some_and(f64::is_finite);
                let mut state = SingleWindow {
                    ring: &mut page.ring,
                    accumulator: &mut page.numeric.as_mut().expect("numeric group")[0],
                };
                state.push(self.max_window, entering)?;
                emit(state.accumulator);
            }
            *rows_done += stride;
            since_check += stride;
        }
        Ok(all_finite)
    }

    fn run_single_window_dense(
        &mut self,
        total_ticks: usize,
        rows_done: &mut usize,
        check: &mut impl FnMut(usize, usize) -> Result<()>,
        emit: &mut impl FnMut(&NumericAccumulator),
    ) -> Result<Option<usize>> {
        let stride = self.pages.len();
        let data = self.values.values();
        let mut resume_tick = None;
        let mut since_check = 0_usize;
        for tick in self.max_window..total_ticks {
            if since_check >= 1024 {
                check(*rows_done, tick * self.width + self.start)?;
                since_check = 0;
            }
            let enter_base = tick * self.width + self.start;
            if !data[enter_base..enter_base + stride]
                .iter()
                .all(|v| v.is_finite())
            {
                resume_tick = Some(tick);
                break;
            }
            let leave_base = (tick - self.max_window) * self.width + self.start;
            for (offset, (_, _, page)) in self.pages.iter_mut().enumerate() {
                let row = enter_base + offset;
                let evicted = leave_base + offset;
                let history = data[evicted + self.width..=row]
                    .iter()
                    .step_by(self.width)
                    .copied()
                    .map(Some);
                let acc = &mut page.numeric.as_mut().expect("numeric group")[0];
                acc.advance_periodic(
                    Some(data[evicted]),
                    Some(data[row]),
                    self.max_window,
                    history,
                )
                .map_err(|error| {
                    internal(&format!("rolling numeric arithmetic failed: {error:?}"))
                })?;
                emit(acc);
            }
            *rows_done += stride;
            since_check += stride;
        }
        let synced_ticks = resume_tick.unwrap_or(total_ticks);
        for (offset, (_, _, page)) in self.pages.iter_mut().enumerate() {
            install_ring_window(
                &mut page.ring,
                data,
                self.width,
                self.start + offset,
                synced_ticks,
            );
        }
        Ok(resume_tick)
    }

    fn can_dense_single_window(&self, total_ticks: usize) -> bool {
        self.values.null_count() == 0 && total_ticks / 2 >= self.max_window
    }

    fn run_single_window_dense_lane(
        &mut self,
        total_ticks: usize,
        rows_done: &mut usize,
        check: &mut impl FnMut(usize, usize) -> Result<()>,
        emit: &mut impl FnMut(&NumericAccumulator),
    ) -> Result<()> {
        let tick0_finite = self.tick0_is_finite();
        let warmup_finite =
            self.finish_single_window_ring(1, self.max_window, rows_done, check, emit)?;
        let resume = if tick0_finite && warmup_finite {
            self.run_single_window_dense(total_ticks, rows_done, check, emit)?
        } else {
            Some(self.max_window)
        };
        if let Some(start_tick) = resume {
            self.finish_single_window_ring(start_tick, total_ticks, rows_done, check, emit)?;
        }
        Ok(())
    }

    // The first tick has already detached each private ring page. One
    // accumulator per page can use the same scalar transition as serial Rows.
    pub(crate) fn evaluate_single_window(
        &mut self,
        mut check: impl FnMut(usize, usize) -> Result<()>,
        mut emit: impl FnMut(&NumericAccumulator),
    ) -> Result<()> {
        debug_assert!(self.single_numeric_window());
        let total_ticks = self.values.len() / self.width;
        if total_ticks <= 1 {
            return Ok(());
        }
        let mut rows_done = 0_usize;
        check(0, self.width + self.start)?;
        if !self.can_dense_single_window(total_ticks) {
            self.finish_single_window_ring(1, total_ticks, &mut rows_done, &mut check, &mut emit)?;
            return Ok(());
        }
        self.run_single_window_dense_lane(total_ticks, &mut rows_done, &mut check, &mut emit)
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

fn numeric_lane_ranges(
    width: usize,
    rows: usize,
    lanes: usize,
) -> Result<Vec<std::ops::Range<usize>>> {
    if lanes < 2 || width < lanes || rows <= width || !rows.is_multiple_of(width) {
        return Err(internal("invalid rolling numeric cycle"));
    }
    let base = width / lanes;
    let rem = width % lanes;
    let mut start = 0;
    let mut ranges = Vec::with_capacity(lanes);
    for lane in 0..lanes {
        let count = base + usize::from(lane < rem);
        ranges.push(start..start + count);
        start += count;
    }
    Ok(ranges)
}

fn finish_single_serial_tail(
    pages: &mut [&mut RingPage],
    data: &[f64],
    max_window: usize,
    kind: SingleFastKind,
    full_ticks: usize,
    out: &mut Vec<f64>,
) -> Result<Option<usize>> {
    let width = pages.len();
    let tail_start = full_ticks * width;
    if !data[tail_start..].iter().all(|v| v.is_finite()) {
        for (entity, page) in pages.iter_mut().enumerate() {
            install_ring_window(&mut page.ring, data, width, entity, full_ticks);
        }
        return Ok(Some(tail_start));
    }
    for (entity, page) in pages.iter_mut().enumerate() {
        let row = tail_start + entity;
        if row < data.len() {
            let evicted = row - max_window * width;
            let acc = &mut page.numeric.as_mut().expect("numeric group")[0];
            let leaving = Some(data[evicted]);
            let entering = Some(data[row]);
            if !acc.try_mean_pair(leaving, entering, max_window) {
                let history = data[evicted + width..=row]
                    .iter()
                    .step_by(width)
                    .copied()
                    .map(Some);
                acc.advance_periodic(leaving, entering, max_window, history)
                    .map_err(|error| {
                        internal(&format!("rolling numeric arithmetic failed: {error:?}"))
                    })?;
            }
            out.push(kind.readout(acc));
        }
        let count = full_ticks + usize::from(row < data.len());
        install_ring_window(&mut page.ring, data, width, entity, count);
    }
    Ok(None)
}

#[derive(Clone, Copy)]
struct SingleSerialConfig {
    max_window: usize,
    nan_as_value: bool,
    minimum: u64,
    kind: SingleFastKind,
}

fn warmup_single_serial(
    pages: &mut [&mut RingPage],
    data: &[f64],
    config: SingleSerialConfig,
    out: &mut Vec<f64>,
    valid: &mut Option<BooleanBufferBuilder>,
) -> Result<bool> {
    let width = pages.len();
    let mut all_finite = data[..width].iter().all(|v| v.is_finite());
    for tick in 1..config.max_window {
        let row_base = tick * width;
        for (entity, page) in pages.iter_mut().enumerate() {
            let row = row_base + entity;
            let raw = data[row];
            all_finite &= raw.is_finite();
            let entering = (config.nan_as_value || !raw.is_nan()).then_some(raw);
            let valid_count = push_page_single(page, config.max_window, entering)?;
            if valid_count >= config.minimum {
                out.push(
                    config
                        .kind
                        .readout(&page.numeric.as_ref().expect("numeric group")[0]),
                );
            } else {
                mark_null(valid, data.len(), row);
                out.push(0.0);
            }
        }
    }
    Ok(all_finite)
}

fn finish_single_serial_ring_rows(
    pages: &mut [&mut RingPage],
    data: &[f64],
    resume_row: usize,
    config: SingleSerialConfig,
    out: &mut Vec<f64>,
    valid: &mut Option<BooleanBufferBuilder>,
) -> Result<()> {
    let width = pages.len();
    for start_row in (resume_row..data.len()).step_by(width) {
        for (row, page) in (start_row..data.len()).zip(pages.iter_mut()) {
            let raw = data[row];
            let entering = (config.nan_as_value || !raw.is_nan()).then_some(raw);
            let valid_count = push_page_single(page, config.max_window, entering)?;
            if valid_count >= config.minimum {
                out.push(
                    config
                        .kind
                        .readout(&page.numeric.as_ref().expect("numeric group")[0]),
                );
            } else {
                mark_null(valid, data.len(), row);
                out.push(0.0);
            }
        }
    }
    Ok(())
}

fn finish_dual_serial_tail(
    pages: &mut [&mut RingPage],
    data: &[f64],
    windows: [usize; 2],
    spec: DualMeanSpec,
    full_ticks: usize,
    out: &mut Vec<f64>,
) -> Result<Option<usize>> {
    let width = pages.len();
    let tail_start = full_ticks * width;
    if !data[tail_start..].iter().all(|v| v.is_finite()) {
        for (entity, page) in pages.iter_mut().enumerate() {
            install_ring_window(&mut page.ring, data, width, entity, full_ticks);
        }
        return Ok(Some(tail_start));
    }
    for (entity, page) in pages.iter_mut().enumerate() {
        let row = tail_start + entity;
        if row < data.len() {
            let numeric = page.numeric.as_mut().expect("numeric group");
            advance_pair_scalar_row(numeric, data, width, row, windows)?;
            out.push(numeric[spec.left_group].mean() - numeric[spec.right_group].mean());
        }
        let count = full_ticks + usize::from(row < data.len());
        install_ring_window(&mut page.ring, data, width, entity, count);
    }
    Ok(None)
}

#[derive(Clone, Copy)]
struct DualSerialConfig {
    windows: [usize; 2],
    max_window: usize,
    nan_as_value: bool,
    spec: DualMeanSpec,
}

fn warmup_dual_serial(
    pages: &mut [&mut RingPage],
    data: &[f64],
    config: DualSerialConfig,
    out: &mut Vec<f64>,
    valid: &mut Option<BooleanBufferBuilder>,
) -> Result<bool> {
    let width = pages.len();
    let mut all_finite = data[..width].iter().all(|v| v.is_finite());
    for tick in 1..config.max_window {
        let row_base = tick * width;
        for (entity, page) in pages.iter_mut().enumerate() {
            let row = row_base + entity;
            let raw = data[row];
            all_finite &= raw.is_finite();
            let entering = (config.nan_as_value || !raw.is_nan()).then_some(raw);
            push_page_dual(page, config.windows, config.max_window, entering)?;
            let numeric = page.numeric.as_ref().expect("numeric group");
            let left = &numeric[config.spec.left_group];
            let right = &numeric[config.spec.right_group];
            if left.valid_count >= config.spec.left_min
                && right.valid_count >= config.spec.right_min
            {
                out.push(left.mean() - right.mean());
            } else {
                mark_null(valid, data.len(), row);
                out.push(0.0);
            }
        }
    }
    Ok(all_finite)
}

fn finish_dual_serial_ring_rows(
    pages: &mut [&mut RingPage],
    data: &[f64],
    resume_row: usize,
    config: DualSerialConfig,
    out: &mut Vec<f64>,
    valid: &mut Option<BooleanBufferBuilder>,
) -> Result<()> {
    let width = pages.len();
    for start_row in (resume_row..data.len()).step_by(width) {
        for (row, page) in (start_row..data.len()).zip(pages.iter_mut()) {
            let raw = data[row];
            let entering = (config.nan_as_value || !raw.is_nan()).then_some(raw);
            push_page_dual(page, config.windows, config.max_window, entering)?;
            let numeric = page.numeric.as_ref().expect("numeric group");
            let left = &numeric[config.spec.left_group];
            let right = &numeric[config.spec.right_group];
            if left.valid_count >= config.spec.left_min
                && right.valid_count >= config.spec.right_min
            {
                out.push(left.mean() - right.mean());
            } else {
                mark_null(valid, data.len(), row);
                out.push(0.0);
            }
        }
    }
    Ok(())
}

fn full_tick_locals_match(order_len: usize, locals: &[usize]) -> bool {
    let Some((first, rest)) = locals.split_at_checked(order_len) else {
        return false;
    };
    first.iter().copied().eq(0..order_len)
        && rest.chunks(order_len).all(|tick| first.starts_with(tick))
}

fn install_serial_rings(pages: &mut [&mut RingPage], data: &[f64], ticks_done: usize) {
    let width = pages.len();
    for (entity, page) in pages.iter_mut().enumerate() {
        install_ring_window(&mut page.ring, data, width, entity, ticks_done);
    }
}

fn run_single_serial_dense_or_tail(
    pages: &mut [&mut RingPage],
    data: &[f64],
    full_ticks: usize,
    config: SingleSerialConfig,
    out: &mut Vec<f64>,
) -> Result<Option<usize>> {
    let width = pages.len();
    let mut rows_done = 0_usize;
    let slice = DenseSlice {
        data,
        width,
        start: 0,
        first_tick: config.max_window,
        end_tick: full_ticks,
    };
    if let Some(stop_tick) = run_single_stat_dense(
        pages,
        slice,
        config.max_window,
        config.kind,
        out,
        &mut rows_done,
        &mut |_, _| Ok(()),
    )? {
        install_serial_rings(pages, data, stop_tick);
        return Ok(Some(stop_tick * width));
    }
    finish_single_serial_tail(pages, data, config.max_window, config.kind, full_ticks, out)
}

fn run_single_serial_body(
    pages: &mut [&mut RingPage],
    data: &[f64],
    full_ticks: usize,
    config: SingleSerialConfig,
    out: &mut Vec<f64>,
    valid: &mut Option<BooleanBufferBuilder>,
) -> Result<()> {
    let width = pages.len();
    let all_finite = warmup_single_serial(pages, data, config, out, valid)?;
    let resume_row = if all_finite {
        run_single_serial_dense_or_tail(pages, data, full_ticks, config, out)?
    } else {
        Some(config.max_window * width)
    };
    if let Some(resume) = resume_row {
        finish_single_serial_ring_rows(pages, data, resume, config, out, valid)?;
    }
    Ok(())
}

fn run_dual_serial_body(
    pages: &mut [&mut RingPage],
    data: &[f64],
    full_ticks: usize,
    config: DualSerialConfig,
    out: &mut Vec<f64>,
    valid: &mut Option<BooleanBufferBuilder>,
) -> Result<()> {
    let width = pages.len();
    let all_finite = warmup_dual_serial(pages, data, config, out, valid)?;
    let resume_row = if all_finite {
        let mut rows_done = 0_usize;
        let slice = DenseSlice {
            data,
            width,
            start: 0,
            first_tick: config.max_window,
            end_tick: full_ticks,
        };
        if let Some(stop_tick) = run_dual_mean_diff_dense(
            pages,
            slice,
            config.spec,
            config.windows,
            out,
            &mut rows_done,
            &mut |_, _| Ok(()),
        )? {
            install_serial_rings(pages, data, stop_tick);
            Some(stop_tick * width)
        } else {
            finish_dual_serial_tail(pages, data, config.windows, config.spec, full_ticks, out)?
        }
    } else {
        Some(config.max_window * width)
    };
    if let Some(resume) = resume_row {
        finish_dual_serial_ring_rows(pages, data, resume, config, out, valid)?;
    }
    Ok(())
}

#[inline]
fn emit_single_stat_row(
    acc: &NumericAccumulator,
    minimum: u64,
    kind: SingleFastKind,
    row: usize,
    row_count: usize,
    out: &mut Vec<f64>,
    valid: &mut Option<BooleanBufferBuilder>,
) {
    if acc.valid_count >= minimum {
        out.push(kind.readout(acc));
    } else {
        mark_null(valid, row_count, row);
        out.push(0.0);
    }
}

impl StateTable {
    fn validated_repeated_row_count(
        &self,
        order: &[EntityId],
        locals: &[usize],
        values_len: usize,
    ) -> Option<usize> {
        if order.is_empty() {
            return None;
        }
        let row_count = if locals.len() < values_len {
            values_len
        } else if values_len >= locals.len() && full_tick_locals_match(order.len(), locals) {
            locals.len()
        } else {
            return None;
        };
        let valid_order = row_count >= order.len()
            && Self::full_tick_order_is_valid(order)
            && self.full_tick_entities_are_valid(order);
        valid_order.then_some(row_count)
    }

    fn single_mean_fast_geometry(
        &self,
        column: usize,
        order: &[EntityId],
        locals: &[usize],
        values: &Float64Array,
        minimum: u64,
    ) -> Result<Option<(usize, usize)>> {
        let Some(row_count) = self.validated_repeated_row_count(order, locals, values.len()) else {
            return Ok(None);
        };
        let schema = &self.rings[column];
        let max_window = Self::numeric_max_window(schema)?;
        let full_ticks = row_count / order.len();
        let dense = values.null_count() == 0 && full_ticks / 2 >= max_window;
        let admitted = Self::reuse_numeric_pages(order, row_count)
            && Self::single_window_rotation(schema, max_window, full_ticks)
            && minimum <= u64::try_from(max_window).unwrap_or(u64::MAX);
        Ok((dense && admitted).then_some((row_count, max_window)))
    }

    fn dual_mean_fast_geometry(
        &self,
        column: usize,
        order: &[EntityId],
        locals: &[usize],
        values: &Float64Array,
        spec: DualMeanSpec,
    ) -> Result<Option<(usize, usize, [usize; 2])>> {
        let Some(row_count) = self.validated_repeated_row_count(order, locals, values.len()) else {
            return Ok(None);
        };
        let schema = &self.rings[column];
        let max_window = Self::numeric_max_window(schema)?;
        let full_ticks = row_count / order.len();
        let Some(windows) = Self::dual_window_rotation(schema, max_window, full_ticks) else {
            return Ok(None);
        };
        let dense = values.null_count() == 0 && full_ticks / 2 >= max_window;
        let bounds = spec.left_min <= u64::try_from(windows[spec.left_group]).unwrap_or(u64::MAX)
            && spec.right_min <= u64::try_from(windows[spec.right_group]).unwrap_or(u64::MAX);
        let admitted = Self::reuse_numeric_pages(order, row_count) && bounds;
        Ok((dense && admitted).then_some((row_count, max_window, windows)))
    }

    fn borrow_serial_ring_pages(
        &mut self,
        column: usize,
        start: usize,
        width: usize,
    ) -> Result<Vec<&mut RingPage>> {
        let transaction = self
            .transaction
            .as_mut()
            .ok_or_else(|| internal("state-table mutation requires a transaction"))?;
        let partition = self
            .partitions
            .get_mut(&KeyGroupId(0))
            .expect("full-tick group was validated");
        transaction.undo.reserve(width);
        Ok(partition.rings[column][start..start + width]
            .iter_mut()
            .map(|page| borrow_numeric_page_journaled(transaction, page))
            .collect())
    }

    fn write_numeric_single_stat_fast(
        &mut self,
        column: usize,
        order: &[EntityId],
        locals: &[usize],
        values: &Float64Array,
        opts: (bool, u64, SingleFastKind),
    ) -> Result<Option<ArrayRef>> {
        let (nan_as_value, minimum, kind) = opts;
        let Some((row_count, max_window)) =
            self.single_mean_fast_geometry(column, order, locals, values, minimum)?
        else {
            return Ok(None);
        };
        let width = order.len();
        let mut out = Vec::with_capacity(row_count);
        let mut valid = None;
        self.write_numeric_first_tick(column, order, values, nan_as_value, &mut |row, stats| {
            emit_single_stat_row(
                &stats[0], minimum, kind, row, row_count, &mut out, &mut valid,
            );
            Ok(())
        })?;
        let mut pages = self.borrow_serial_ring_pages(column, order[0].row as usize, width)?;
        let config = SingleSerialConfig {
            max_window,
            nan_as_value,
            minimum,
            kind,
        };
        run_single_serial_body(
            &mut pages,
            &values.values()[..row_count],
            row_count / width,
            config,
            &mut out,
            &mut valid,
        )?;
        let nulls = valid.map(|mut mask| NullBuffer::new(mask.finish()));
        Ok(Some(Arc::new(Float64Array::new(out.into(), nulls))))
    }

    /// Direct-slice 1T fast path for single-window rolling mean on dense periodic cycles.
    pub(crate) fn write_numeric_single_mean_fast(
        &mut self,
        column: usize,
        order: &[EntityId],
        locals: &[usize],
        values: &Float64Array,
        nan_as_value: bool,
        minimum: u64,
    ) -> Result<Option<ArrayRef>> {
        self.write_numeric_single_stat_fast(
            column,
            order,
            locals,
            values,
            (nan_as_value, minimum, SingleFastKind::Mean),
        )
    }

    /// Direct-slice 1T fast path for single-window rolling sum on dense periodic cycles.
    pub(crate) fn write_numeric_single_sum_fast(
        &mut self,
        column: usize,
        order: &[EntityId],
        locals: &[usize],
        values: &Float64Array,
        nan_as_value: bool,
        minimum: u64,
    ) -> Result<Option<ArrayRef>> {
        self.write_numeric_single_stat_fast(
            column,
            order,
            locals,
            values,
            (nan_as_value, minimum, SingleFastKind::Sum),
        )
    }

    /// Direct-slice 1T fast path for two-window rolling mean difference on dense periodic cycles.
    pub(crate) fn write_numeric_dual_mean_diff_fast(
        &mut self,
        column: usize,
        order: &[EntityId],
        locals: &[usize],
        values: &Float64Array,
        nan_as_value: bool,
        spec: DualMeanSpec,
    ) -> Result<Option<ArrayRef>> {
        let Some((row_count, max_window, windows)) =
            self.dual_mean_fast_geometry(column, order, locals, values, spec)?
        else {
            return Ok(None);
        };
        let width = order.len();
        let mut out = Vec::with_capacity(row_count);
        let mut valid = None;
        self.write_numeric_first_tick(column, order, values, nan_as_value, &mut |row, stats| {
            let left = &stats[spec.left_group];
            let right = &stats[spec.right_group];
            if left.valid_count >= spec.left_min && right.valid_count >= spec.right_min {
                out.push(left.mean() - right.mean());
            } else {
                mark_null(&mut valid, row_count, row);
                out.push(0.0);
            }
            Ok(())
        })?;
        let transaction = self
            .transaction
            .as_mut()
            .ok_or_else(|| internal("state-table mutation requires a transaction"))?;
        let partition = self
            .partitions
            .get_mut(&KeyGroupId(0))
            .expect("full-tick group was validated");
        let start = order[0].row as usize;
        transaction.undo.reserve(width);
        let mut pages = partition.rings[column][start..start + width]
            .iter_mut()
            .map(|page| borrow_numeric_page_journaled(transaction, page))
            .collect::<Vec<_>>();
        let config = DualSerialConfig {
            windows,
            max_window,
            nan_as_value,
            spec,
        };
        run_dual_serial_body(
            &mut pages,
            &values.values()[..row_count],
            row_count / width,
            config,
            &mut out,
            &mut valid,
        )?;
        let nulls = valid.map(|mut mask| NullBuffer::new(mask.finish()));
        Ok(Some(Arc::new(Float64Array::new(out.into(), nulls))))
    }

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
        let ranges = numeric_lane_ranges(width, values.len(), lanes)?;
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
        let requests = ranges
            .into_iter()
            .map(|range| {
                let start = range.start;
                let local = order[range]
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
                    start,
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

    #[test]
    fn repeated_dual_window_skips_ring_writes_in_steady_state() {
        use super::super::{NUMERIC_INPUT_READS, NUMERIC_WINDOW_UPDATES};

        let mut table = StateTable::with_checkpointing(true);
        let column = table.add_numeric_rows_column("dual", 5);
        table.set_numeric_dispersion(column, 0, false);
        let slow = table.add_numeric_window(column, 20);
        table.set_numeric_dispersion(column, slow, false);
        table.begin().unwrap();
        let order = [b"a", b"b", b"c"].map(|key| {
            table
                .resolve_or_append(EntityKey::new(key.to_vec()))
                .unwrap()
        });
        // Warm one entity with null and one with finite value to cover warm state.
        table.push_numeric_rows(column, order[0], None).unwrap();
        table
            .push_numeric_rows(column, order[1], Some(-7.5))
            .unwrap();
        table.commit().unwrap();

        let mut reference = table.clone();
        let values = Float64Array::from_iter_values((0..305).map(|i| {
            if i % 71 == 0 {
                1.0e16
            } else {
                100.0 + f64::from(i % 29) / 8.0
            }
        }))
        .slice(2, 302);

        table.begin().unwrap();
        reference.begin().unwrap();
        NUMERIC_WINDOW_UPDATES.set(0);
        NUMERIC_INPUT_READS.set(0);
        super::SLOT_WRITES.set(0);
        let ok = table
            .write_numeric_repeated_tick(column, &order, 302, &values, false, |row, stats| {
                let id = order[row % order.len()];
                reference.push_numeric_rows(column, id, Some(values.value(row)))?;
                let expected = reference.numeric_accumulators(column, id)?;
                assert_eq!(stats.len(), 2);
                for g in 0..2 {
                    assert_eq!(stats[g].valid_count, expected[g].valid_count);
                    assert_eq!(stats[g].mean().to_bits(), expected[g].mean().to_bits());
                }
                Ok(())
            })
            .unwrap();
        assert!(ok);
        // Warmup writes 19 slots per entity + install_tail writes 20 slots per entity.
        assert_eq!(super::SLOT_WRITES.get(), 3 * (19 + 20));
        table.commit().unwrap();
        reference.commit().unwrap();
        assert_eq!(
            table.canonical_state_for_test(),
            reference.canonical_state_for_test()
        );
    }

    fn warm_dual_lane_fixture() -> (StateTable, [super::EntityId; 4]) {
        let mut table = StateTable::with_checkpointing(true);
        let col = table.add_numeric_rows_column("fast", 5);
        table.set_numeric_dispersion(col, 0, false);
        let slow = table.add_numeric_window(col, 20);
        table.set_numeric_dispersion(col, slow, false);
        table.begin().unwrap();
        let order = [b"e0", b"e1", b"e2", b"e3"]
            .map(|k| table.resolve_or_append(EntityKey::new(k.to_vec())).unwrap());
        // Warm with unequal histories to test desynchronized since_rebuild and sticky NaN.
        table.push_numeric_rows(col, order[0], None).unwrap();
        table.push_numeric_rows(col, order[1], Some(1.5)).unwrap();
        table.push_numeric_rows(col, order[1], Some(2.5)).unwrap();
        table
            .push_numeric_rows(col, order[2], Some(f64::NAN))
            .unwrap();
        table.commit().unwrap();
        (table, order)
    }

    fn dual_lane_test_values(rows: usize, mid_special: Option<f64>) -> Float64Array {
        let overflow_bits = 1.0e308_f64.to_bits();
        Float64Array::from_iter_values((0..rows).map(|r| {
            let is_overflow_band = mid_special.is_some_and(|v| v.to_bits() == overflow_bits)
                && (250..290).contains(&r);
            match mid_special {
                Some(special) if r == 261 || is_overflow_band => special,
                _ => 50.0 + f64::from(u32::try_from(r % 41).unwrap()) / 4.0,
            }
        }))
    }

    fn dual_lane_test_spec(reversed: bool) -> super::DualMeanSpec {
        if reversed {
            super::DualMeanSpec {
                left_group: 1,
                left_min: 20,
                right_group: 0,
                right_min: 5,
            }
        } else {
            super::DualMeanSpec {
                left_group: 0,
                left_min: 5,
                right_group: 1,
                right_min: 20,
            }
        }
    }

    fn eval_dual_lane_reference(
        reference: &mut StateTable,
        order: &[super::EntityId],
        values: &Float64Array,
        nan_as_value: bool,
        spec: super::DualMeanSpec,
    ) -> Vec<Vec<Option<f64>>> {
        reference.begin().unwrap();
        let mut ref_lanes = reference
            .split_numeric_cycle(order, values, nan_as_value, 2, |_| Ok(()))
            .unwrap();
        let mut ref_outs = Vec::new();
        for lane in &mut ref_lanes {
            let mut out = Vec::with_capacity(lane.row_count());
            lane.evaluate(
                |_| Ok(()),
                |stats| {
                    let l = &stats[spec.left_group];
                    let r = &stats[spec.right_group];
                    out.push(
                        (l.valid_count >= spec.left_min && r.valid_count >= spec.right_min)
                            .then(|| l.mean() - r.mean()),
                    );
                    Ok(())
                },
            )
            .unwrap();
            lane.install(reference);
            ref_outs.push(out);
        }
        reference.commit().unwrap();
        ref_outs
    }

    fn assert_dual_lane_outputs(
        case_name: &str,
        lane_idx: usize,
        out: Vec<f64>,
        nulls: Vec<bool>,
        expected: &[Option<f64>],
    ) {
        let actual: Vec<Option<f64>> = out
            .into_iter()
            .zip(nulls)
            .map(|(v, is_null)| (!is_null).then_some(v))
            .collect();
        for (pos, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                a.map(f64::to_bits),
                b.map(f64::to_bits),
                "case {case_name} lane {lane_idx} pos {pos}: actual={a:?} expected={b:?}"
            );
        }
    }

    fn assert_dense_dual_lane_case(
        case_name: &str,
        mid_special: Option<f64>,
        nan_as_value: bool,
        reversed: bool,
    ) {
        let (mut table, order) = warm_dual_lane_fixture();
        let mut reference = table.clone();
        let values = dual_lane_test_values(600, mid_special);
        let spec = dual_lane_test_spec(reversed);
        let ref_outs =
            eval_dual_lane_reference(&mut reference, &order, &values, nan_as_value, spec);

        table.begin().unwrap();
        let mut cand_lanes = table
            .split_numeric_cycle(&order, &values, nan_as_value, 2, |_| Ok(()))
            .unwrap();
        super::SLOT_WRITES.set(0);
        for (lane_idx, lane) in cand_lanes.iter_mut().enumerate() {
            let mut out = Vec::with_capacity(lane.row_count());
            let mut nulls = vec![false; lane.row_count()];
            lane.evaluate_dual_mean_difference(
                spec,
                &mut out,
                &mut |pos| nulls[pos] = true,
                &mut |_, _| Ok(()),
            )
            .unwrap();
            lane.install(&mut table);
            assert_dual_lane_outputs(case_name, lane_idx, out, nulls, &ref_outs[lane_idx]);
        }
        let overflow_bits = 1.0e308_f64.to_bits();
        if mid_special.is_none_or(|v| v.to_bits() == overflow_bits) {
            assert_eq!(super::SLOT_WRITES.get(), 4 * (19 + 20), "case {case_name}");
        }
        table.commit().unwrap();
        assert_eq!(
            table.canonical_state_for_test(),
            reference.canonical_state_for_test(),
            "case {case_name} canonical state mismatch"
        );
    }

    #[test]
    fn dense_parallel_lanes_skip_ring_writes_and_match_serial_state() {
        for (case_name, mid_special, nan_as_value, reversed) in [
            ("finite_cold_warm", None, false, false),
            ("mid_nan_skip", Some(f64::NAN), false, false),
            ("mid_nan_value", Some(f64::NAN), true, false),
            ("mid_inf", Some(f64::INFINITY), false, false),
            ("sum_overflow_1e308", Some(1.0e308), false, true),
        ] {
            assert_dense_dual_lane_case(case_name, mid_special, nan_as_value, reversed);
        }
    }

    fn warm_single_sum_fixture() -> (StateTable, Vec<super::EntityId>) {
        let mut table = StateTable::with_checkpointing(true);
        table.add_numeric_rows_column("x", 10);
        table.begin().unwrap();
        let order: Vec<super::EntityId> = [b"a", b"b", b"c", b"d"]
            .into_iter()
            .map(|k| table.resolve_or_append(EntityKey::new(k.to_vec())).unwrap())
            .collect();
        table.commit().unwrap();
        (table, order)
    }

    fn eval_single_sum_reference(
        reference: &mut StateTable,
        order: &[super::EntityId],
        values: &Float64Array,
        nan_as_value: bool,
    ) -> Vec<Vec<Option<f64>>> {
        reference.begin().unwrap();
        let mut ref_lanes = reference
            .split_numeric_cycle(order, values, nan_as_value, 2, |_| Ok(()))
            .unwrap();
        let mut ref_outs = Vec::new();
        for lane in &mut ref_lanes {
            let mut out = Vec::with_capacity(lane.row_count());
            lane.evaluate(
                |_| Ok(()),
                |stats| {
                    out.push((stats[0].valid_count >= 1).then_some(stats[0].sum()));
                    Ok(())
                },
            )
            .unwrap();
            lane.install(reference);
            ref_outs.push(out);
        }
        reference.commit().unwrap();
        ref_outs
    }

    fn assert_dense_single_sum_case(case_name: &str, mid_special: Option<f64>, nan_as_value: bool) {
        let (mut lane_table, order) = warm_single_sum_fixture();
        let mut serial_table = lane_table.clone();
        let mut ref_table = lane_table.clone();
        let values = dual_lane_test_values(600, mid_special);
        let ref_outs = eval_single_sum_reference(&mut ref_table, &order, &values, nan_as_value);

        serial_table.begin().unwrap();
        let serial_arr = serial_table
            .write_numeric_single_sum_fast(0, &order, &[0, 1, 2, 3], &values, nan_as_value, 1)
            .unwrap()
            .expect("single sum serial fast path should activate");
        serial_table.commit().unwrap();
        assert_eq!(serial_arr.len(), values.len());
        assert_eq!(
            serial_table.canonical_state_for_test(),
            ref_table.canonical_state_for_test(),
            "case {case_name} serial sum state mismatch"
        );

        lane_table.begin().unwrap();
        let mut lanes = lane_table
            .split_numeric_cycle(&order, &values, nan_as_value, 2, |_| Ok(()))
            .unwrap();
        for (lane_idx, lane) in lanes.iter_mut().enumerate() {
            let mut out = Vec::with_capacity(lane.row_count());
            let mut nulls = vec![false; lane.row_count()];
            lane.evaluate_single_sum(
                1,
                &mut out,
                &mut |pos| nulls[pos] = true,
                &mut |_, _| Ok(()),
            )
            .unwrap();
            lane.install(&mut lane_table);
            assert_dual_lane_outputs(case_name, lane_idx, out, nulls, &ref_outs[lane_idx]);
        }
        lane_table.commit().unwrap();
        assert_eq!(
            lane_table.canonical_state_for_test(),
            ref_table.canonical_state_for_test(),
            "case {case_name} parallel sum state mismatch"
        );
    }

    #[test]
    fn dense_single_sum_lanes_and_serial_match_reference() {
        for (case_name, mid_special, nan_as_value) in [
            ("finite", None, false),
            ("mid_nan", Some(f64::NAN), false),
            ("mid_inf", Some(f64::INFINITY), false),
            ("sum_overflow_1e308", Some(1.0e308), false),
        ] {
            assert_dense_single_sum_case(case_name, mid_special, nan_as_value);
        }
    }

    fn assert_exact_scaled_single_case(label: &str, values: &Float64Array) {
        let (mut single_table, order) = warm_single_sum_fixture();
        let mut single_ref = single_table.clone();
        let ref_outs = eval_single_sum_reference(&mut single_ref, &order, values, false);
        single_table.begin().unwrap();
        let mut lanes = single_table
            .split_numeric_cycle(&order, values, false, 2, |_| Ok(()))
            .unwrap();
        for (lane_idx, lane) in lanes.iter_mut().enumerate() {
            let mut out = Vec::with_capacity(lane.row_count());
            let mut nulls = vec![false; lane.row_count()];
            lane.evaluate_single_sum(
                1,
                &mut out,
                &mut |pos| nulls[pos] = true,
                &mut |_, _| Ok(()),
            )
            .unwrap();
            lane.install(&mut single_table);
            assert_dual_lane_outputs(label, lane_idx, out, nulls, &ref_outs[lane_idx]);
        }
        single_table.commit().unwrap();
        assert_eq!(
            single_table.canonical_state_for_test(),
            single_ref.canonical_state_for_test(),
            "{label} single state mismatch"
        );
    }

    fn warm_dual_mean_fixture() -> (StateTable, [crate::state::EntityId; 4], super::DualMeanSpec) {
        let mut dual_table = StateTable::with_checkpointing(true);
        let col = dual_table.add_numeric_rows_column("fast", 5);
        assert_eq!(dual_table.add_numeric_window(col, 20), 1);
        dual_table.begin().unwrap();
        let order = [b"a", b"b", b"c", b"d"].map(|key| {
            dual_table
                .resolve_or_append(EntityKey::new(key.to_vec()))
                .unwrap()
        });
        let spec = super::DualMeanSpec {
            left_group: 0,
            left_min: 5,
            right_group: 1,
            right_min: 20,
        };
        let warm = Float64Array::from_iter_values((0..40).map(|i| f64::from(i % 7) * 0.5));
        dual_table
            .write_numeric_dual_mean_diff_fast(0, &order, &[0, 1, 2, 3], &warm, false, spec)
            .unwrap();
        dual_table.commit().unwrap();
        (dual_table, order, spec)
    }

    fn assert_exact_scaled_dual_case(label: &str, values: &Float64Array) {
        let (mut dual_table, dual_order, spec) = warm_dual_mean_fixture();
        let mut dual_ref = dual_table.clone();
        dual_ref.begin().unwrap();
        let mut ref_lanes = dual_ref
            .split_numeric_cycle(&dual_order, values, false, 2, |_| Ok(()))
            .unwrap();
        let mut dual_ref_outs = Vec::new();
        for lane in &mut ref_lanes {
            let mut out = Vec::with_capacity(lane.row_count());
            lane.evaluate(
                |_| Ok(()),
                |stats| {
                    let ok = stats[0].valid_count >= 5 && stats[1].valid_count >= 20;
                    out.push(ok.then(|| stats[0].mean() - stats[1].mean()));
                    Ok(())
                },
            )
            .unwrap();
            lane.install(&mut dual_ref);
            dual_ref_outs.push(out);
        }
        dual_ref.commit().unwrap();

        dual_table.begin().unwrap();
        let mut dual_lanes = dual_table
            .split_numeric_cycle(&dual_order, values, false, 2, |_| Ok(()))
            .unwrap();
        for (lane_idx, lane) in dual_lanes.iter_mut().enumerate() {
            let mut out = Vec::with_capacity(lane.row_count());
            let mut nulls = vec![false; lane.row_count()];
            lane.evaluate_dual_mean_difference(
                spec,
                &mut out,
                &mut |pos| nulls[pos] = true,
                &mut |_, _| Ok(()),
            )
            .unwrap();
            lane.install(&mut dual_table);
            assert_dual_lane_outputs(label, lane_idx, out, nulls, &dual_ref_outs[lane_idx]);
        }
        dual_table.commit().unwrap();
        assert_eq!(
            dual_table.canonical_state_for_test(),
            dual_ref.canonical_state_for_test(),
            "{label} dual state mismatch"
        );
    }

    #[test]
    fn exact_scaled_single_and_dual_mean_match_compensated_reference() {
        let exact_vals = Float64Array::from_iter_values((0..640).map(|i| match i % 29 {
            0 => -0.0,
            1 => 0.0,
            2 => -12.5,
            3 => 1024.0 + 0.000_976_562_5, // 1/1024
            _ => f64::from(i % 100) * 0.25 - 10.0,
        }));
        let mixed_vals = Float64Array::from_iter_values((0..640).map(|i| {
            if i == 320 {
                1.0 / 3.0 // non-exact triggers compensated fallback mid-batch
            } else {
                f64::from(i % 64) * 0.125
            }
        }));
        for (label, values) in [("exact", exact_vals), ("mixed", mixed_vals)] {
            assert_exact_scaled_single_case(label, &values);
            assert_exact_scaled_dual_case(label, &values);
        }
    }
}
