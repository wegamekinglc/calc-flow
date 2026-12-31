//! Owned work for complete cycles of distinct entities in managed rolling jobs.

use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

use datafusion::arrow::{
    array::{ArrayRef, BooleanBufferBuilder},
    buffer::NullBuffer,
    datatypes::{DataType, Schema},
};

use super::{
    Arc, EntityId, Float64Array, NumericAccumulator, OutputStorage, PendingSlab, RecordBatch,
    Result, RollingKernelPlan, RollingKernelState, RollingStage, RollingWork, SlabBuilder,
    SlabOutputs, StateTable, StreamKernelUpdate, TypedFloatReadoutKind, TypedGroupInput,
    TypedOutputKind, TypedOutputPlan, indicator,
};
use crate::{
    CalcFlowError,
    operator::{
        StreamOperatorContext,
        rolling::{
            kernel::entity_parallel::{
                LaneProgress, NumericLaneStop, NumericPhase, NumericSite, TaggedNumericError,
                take_numeric_results,
            },
            ordered_stream::{OrderedMorsel, run_ordered_morsels},
        },
    },
    runtime::streaming::{
        TaskId,
        morsel_pool::{JobMorselOwner, MorselLease, NumericReservation},
    },
    state::{DualMeanSpec, NumericLane},
};

pub(in crate::operator::rolling) const PERIODIC_MIN_PARALLEL_ROWS: usize = 250_000;
const OUTPUT_CHUNK_ROWS: usize = 64_000;

struct Schedule<'a> {
    owner: &'a JobMorselOwner,
    task_id: TaskId,
    lanes: usize,
    reservation: Arc<NumericReservation>,
}

impl PendingSlab<'_> {
    fn lane_count(&self, window: usize, context: &StreamOperatorContext<'_>) -> Option<usize> {
        let width = self.routing.keys.len();
        if width < 2 || !self.rows.is_multiple_of(width) {
            return None;
        }
        let workers = tokio::runtime::Handle::try_current()
            .ok()?
            .metrics()
            .num_workers()
            .min(context.job().morsel_worker_count());
        let ids = self.routing.entity_ids.as_slice();
        // Only a proven, distinct cycle elides per-row IDs.
        if ids.len() != width || window > self.rows / width / 64 {
            return None;
        }
        let capacity = workers.min(self.rows / 125_000).min(width).min(16);
        (capacity >= 2).then_some(capacity)
    }

    fn schedule<'a>(
        &self,
        plan: &RollingKernelPlan,
        context: &'a StreamOperatorContext<'_>,
    ) -> Option<Schedule<'a>> {
        if !plan.periodic_numeric() {
            return None;
        }
        let window = plan.paged_max_window();
        let task_id = context.task_id()?;
        let owner = context.job().morsel_owner()?;
        let lanes = self.lane_count(window, context)?;
        let bytes = self.scratch_bytes(plan, window, lanes)?;
        let reservation = owner.reserve_numeric(self.rows, bytes)?;
        Some(Schedule {
            owner,
            task_id,
            lanes,
            reservation,
        })
    }

    fn scratch_bytes(
        &self,
        plan: &RollingKernelPlan,
        window: usize,
        lanes: usize,
    ) -> Option<usize> {
        let width = self.routing.keys.len();
        let state_bytes = NumericLane::scratch_bytes(width, window, plan.groups.len())?;
        let column = output_bytes(self.rows, width, lanes)?.checked_add(
            (lanes + 1) * size_of::<Column>() + size_of::<Vec<f64>>() + size_of::<ArrayRef>(),
        )?;
        column
            .checked_mul(plan.outputs.len())?
            .checked_add(state_bytes)?
            .checked_add(lanes * (size_of::<Lane>() + size_of::<NumericLane>()))
    }
}

impl RollingKernelPlan {
    fn periodic_numeric(&self) -> bool {
        indicator::numeric_only(&self.groups)
            && self.supports_slab()
            && self
                .outputs
                .iter()
                .all(|o| o.storage == OutputStorage::Float64)
    }

    pub(in crate::operator::rolling) fn supports_periodic_lanes(&self, schema: &Schema) -> bool {
        matches!(self.partition_columns.as_slice(), [key] if schema.field(*key).data_type() == &DataType::Utf8)
            && self.periodic_numeric()
    }

    pub(in crate::operator::rolling) async fn prepare_managed_slab(
        &self,
        state: &mut RollingKernelState,
        input: &RecordBatch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<StreamKernelUpdate> {
        let node = context.operator_id();
        let observer = context.rolling_metrics();
        let mut pending = self.begin_slab(state, input, node, observer)?;
        if super::direct_entity_column(self, input).is_none() {
            return pending.serial(self, node, observer);
        }
        let Some(schedule) = pending.schedule(self, context) else {
            return pending.serial(self, node, observer);
        };
        let Some(TypedGroupInput::Single(values)) = pending.batch.inputs.first() else {
            return pending.serial(self, node, observer);
        };
        let table = pending.state.slab.as_mut().expect("slab initialized");
        let (resolved, _) = Self::prepare_slab_entities(table, &pending.routing, node, false)?;
        let outputs = schedule
            .execute(table, &resolved, values, self, context)
            .await?;
        Ok(pending.finish_outputs(self, outputs))
    }
}

impl Schedule<'_> {
    async fn execute(
        self,
        table: &mut StateTable,
        resolved: &[EntityId],
        values: &Float64Array,
        plan: &RollingKernelPlan,
        context: &StreamOperatorContext<'_>,
    ) -> Result<SlabOutputs> {
        let observer = context.rolling_metrics();
        let numeric_stage = observer.map(|r| r.stage(RollingStage::NumericUpdate));
        let mut first = columns(plan, resolved.len());
        let pages = table.split_numeric_cycle(
            resolved,
            values,
            plan.nan_as_value,
            self.lanes,
            |stats| append_numeric(&mut first, stats),
        )?;
        if let Some(recorder) = observer {
            recorder.add(RollingWork::NumericRows, resolved.len());
        }
        let requests = pages
            .into_iter()
            .map(|work| Lane {
                columns: columns_from_owner(plan, work.row_count(), self.owner),
                work,
            })
            .collect::<Vec<_>>();
        let total_rows = values.len();
        let mut exits = run_ordered_morsels(
            self.owner,
            requests,
            self.reservation,
            observer,
            self.task_id,
            format!("operator:{}", context.operator_id()),
        )
        .await?;
        drop(numeric_stage);
        let _stage = observer.map(|r| r.stage(RollingStage::ArrowOutput));
        let mut results =
            take_numeric_results(exits.as_mut_slice(), &context.job().job_id().to_string())?;
        let results = results.as_mut_slice();
        let outputs = build_slab_outputs(
            &mut first,
            results,
            plan.outputs.len(),
            total_rows,
            self.owner,
        );
        for lane in results {
            lane.work.install(table);
        }
        Ok(outputs)
    }
}

struct Lane {
    work: NumericLane,
    columns: Vec<Column>,
}

impl OrderedMorsel for Lane {
    type Output = Self;

    fn row_count(&self) -> usize {
        self.work.row_count()
    }

    fn run(
        mut self,
        lease: &MorselLease,
        progress: &mut LaneProgress,
    ) -> std::result::Result<Self, NumericLaneStop> {
        let expected_rows = self.work.row_count();
        let mut check = |rows_done: usize, row: usize| {
            progress.active_site = Some(NumericSite {
                row: u32::try_from(row).expect("admitted morsel rows fit u32"),
                phase: NumericPhase::Transition,
                ordinal: 0,
            });
            progress.work.numeric_rows = u64::try_from(rows_done).unwrap_or(u64::MAX);
            lease.check()
        };
        let result = evaluate_numeric(&mut self.work, &mut check, &mut self.columns);
        match result {
            Ok(()) => {
                progress.active_site = None;
                progress.work.numeric_rows = u64::try_from(expected_rows).unwrap_or(u64::MAX);
            }
            Err(CalcFlowError::Cancelled { .. }) => return Err(NumericLaneStop::Cancelled),
            Err(error) => {
                return Err(NumericLaneStop::Ordinary(TaggedNumericError {
                    site: progress.active_site.expect("validated lane transition"),
                    error,
                }));
            }
        }
        Ok(self)
    }
}

fn try_evaluate_single_window(
    work: &mut NumericLane,
    check: &mut impl FnMut(usize, usize) -> Result<()>,
    column: &mut Column,
) -> Option<Result<()>> {
    if column.plan.group != 0 || !work.single_numeric_window() {
        return None;
    }
    let TypedOutputKind::Statistic(stat) = column.plan.kind else {
        return None;
    };
    try_evaluate_single_stat(work, check, column, stat)
}

fn try_evaluate_single_stat(
    work: &mut NumericLane,
    check: &mut impl FnMut(usize, usize) -> Result<()>,
    column: &mut Column,
    stat: super::Statistic,
) -> Option<Result<()>> {
    let minimum = column.plan.min_periods;
    match stat {
        super::Statistic::Mean => Some(evaluate_dense_single_lane(
            work,
            column,
            minimum.max(1),
            true,
            check,
        )),
        super::Statistic::Sum => Some(evaluate_dense_single_lane(
            work, column, minimum, false, check,
        )),
        _ => try_evaluate_single_dispersion(work, check, column, stat),
    }
}

fn try_evaluate_single_dispersion(
    work: &mut NumericLane,
    check: &mut impl FnMut(usize, usize) -> Result<()>,
    column: &mut Column,
    stat: super::Statistic,
) -> Option<Result<()>> {
    let minimum = column.plan.min_periods;
    let ddof = column.plan.ddof;
    match stat {
        super::Statistic::Variance => Some(work.evaluate_single_window(check, |state| {
            column.append((state.valid_count >= minimum).then(|| state.variance(ddof)));
        })),
        super::Statistic::Stddev => Some(work.evaluate_single_window(check, |state| {
            column.append((state.valid_count >= minimum).then(|| state.stddev(ddof)));
        })),
        _ => None,
    }
}

fn evaluate_dense_single_lane(
    work: &mut NumericLane,
    column: &mut Column,
    minimum: u64,
    is_mean: bool,
    check: &mut impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    let values = &mut column.values;
    let valid = &mut column.valid;
    let last_null_end = &mut column.last_null_end;
    let mut on_null = |pos: usize| {
        valid.set_bit(pos, false);
        if pos + 1 > *last_null_end {
            *last_null_end = pos + 1;
        }
    };
    if is_mean {
        work.evaluate_single_mean(minimum, values, &mut on_null, check)
    } else {
        work.evaluate_single_sum(minimum, values, &mut on_null, check)
    }
}

fn dual_mean_spec(work: &NumericLane, column: &Column) -> Option<DualMeanSpec> {
    let TypedOutputKind::Difference { left, right } = column.plan.kind else {
        return None;
    };
    let valid = left.kind == TypedFloatReadoutKind::Mean
        && right.kind == TypedFloatReadoutKind::Mean
        && left.group != right.group
        && left.group < 2
        && right.group < 2
        && work.window_count() == 2;
    valid.then_some(DualMeanSpec {
        left_group: left.group,
        left_min: left.min_periods.max(1),
        right_group: right.group,
        right_min: right.min_periods.max(1),
    })
}

fn try_evaluate_dual_mean_diff(
    work: &mut NumericLane,
    check: &mut impl FnMut(usize, usize) -> Result<()>,
    column: &mut Column,
) -> Option<Result<()>> {
    let spec = dual_mean_spec(work, column)?;
    let values = &mut column.values;
    let valid_bits = &mut column.valid;
    let last_null_end = &mut column.last_null_end;
    let mut on_null = |pos: usize| {
        valid_bits.set_bit(pos, false);
        if pos + 1 > *last_null_end {
            *last_null_end = pos + 1;
        }
    };
    Some(work.evaluate_dual_mean_difference(spec, values, &mut on_null, check))
}

fn evaluate_numeric(
    work: &mut NumericLane,
    check: &mut impl FnMut(usize, usize) -> Result<()>,
    columns: &mut [Column],
) -> Result<()> {
    // Preserve specialized single-output inner loops without per-row dispatch or ring writes.
    if let [column] = columns {
        if let Some(result) = try_evaluate_single_window(work, check, column) {
            return result;
        }
        if let Some(result) = try_evaluate_dual_mean_diff(work, check, column) {
            return result;
        }
    }
    let mut seen = 0_usize;
    let visit = |row: usize| {
        if seen.is_multiple_of(1024) {
            check(seen, row)?;
        }
        seen += 1;
        Ok(())
    };
    work.evaluate(visit, |stats| append_numeric(columns, stats))
}

struct Column {
    plan: TypedOutputPlan,
    values: Vec<f64>,
    valid: BooleanBufferBuilder,
    last_null_end: usize,
}

impl Column {
    fn new(plan: TypedOutputPlan, rows: usize) -> Self {
        Self::with_values(plan, rows, Vec::with_capacity(rows))
    }

    fn with_values(plan: TypedOutputPlan, rows: usize, values: Vec<f64>) -> Self {
        let mut valid = BooleanBufferBuilder::new(rows);
        valid.append_n(rows, true);
        Self {
            plan,
            values,
            valid,
            last_null_end: 0,
        }
    }

    #[inline]
    fn append(&mut self, value: Option<f64>) {
        if let Some(value) = value {
            self.values.push(value);
        } else {
            self.valid.set_bit(self.values.len(), false);
            self.values.push(0.0);
            self.last_null_end = self.values.len();
        }
    }
}

fn columns(plan: &RollingKernelPlan, rows: usize) -> Vec<Column> {
    plan.outputs
        .iter()
        .map(|&output| Column::new(output, rows))
        .collect()
}

fn columns_from_owner(
    plan: &RollingKernelPlan,
    rows: usize,
    owner: &JobMorselOwner,
) -> Vec<Column> {
    plan.outputs
        .iter()
        .map(|&output| Column::with_values(output, rows, owner.take_numeric_scratch(rows)))
        .collect()
}

#[cfg(test)]
thread_local! {
    static GENERIC_READOUTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn append_numeric(columns: &mut [Column], stats: &[NumericAccumulator]) -> Result<()> {
    #[cfg(test)]
    GENERIC_READOUTS.set(GENERIC_READOUTS.get() + 1);
    for column in columns {
        let value = if let TypedOutputKind::Difference { left, right } = column.plan.kind {
            let left = SlabBuilder::readout_float(stats, left)?;
            let right = SlabBuilder::readout_float(stats, right)?;
            left.zip(right).map(|(l, r)| l - r)
        } else {
            let accumulator = &stats[column.plan.group];
            if accumulator.valid_count < column.plan.min_periods {
                None
            } else {
                SlabBuilder::float_value(accumulator, &column.plan)?
            }
        };
        column.append(value);
    }
    Ok(())
}

// The operator reserves both the private and final values before dispatch.
// Include the separately rounded validity maps, even for dense input.
fn output_bytes(rows: usize, first: usize, lanes: usize) -> Option<usize> {
    rows.checked_mul(2 * size_of::<f64>())?
        .checked_add(mask_bytes(first)?)?
        .checked_add(lane_mask_bytes(rows, first, lanes)?)?
        .checked_add(mask_bytes(rows)?)
}

fn mask_bytes(rows: usize) -> Option<usize> {
    rows.div_ceil(8).checked_next_multiple_of(64)
}

fn lane_mask_bytes(rows: usize, first: usize, lanes: usize) -> Option<usize> {
    if lanes == 0 || first == 0 || rows < first {
        return None;
    }
    if first.is_multiple_of(lanes) {
        let per_lane = (rows - first).checked_div(lanes)?;
        return lanes.checked_mul(mask_bytes(per_lane)?);
    }
    variable_lane_mask_bytes(rows - first, first, lanes)
}

fn variable_lane_mask_bytes(tail_rows: usize, first: usize, lanes: usize) -> Option<usize> {
    let ticks = tail_rows.checked_div(first)?;
    let base = first / lanes;
    let rem = first % lanes;
    let wide = rem.checked_mul(mask_bytes(ticks.checked_mul(base + 1)?)?)?;
    let narrow = (lanes - rem).checked_mul(mask_bytes(ticks.checked_mul(base)?)?)?;
    wide.checked_add(narrow)
}

fn interleave_small_2(
    values: &mut Vec<f64>,
    dst: &mut [f64],
    l0: &[f64],
    l1: &[f64],
    stride: usize,
) {
    for (c0, c1) in l0.chunks_exact(stride).zip(l1.chunks_exact(stride)) {
        dst[..stride].copy_from_slice(c0);
        dst[stride..].copy_from_slice(c1);
        values.extend_from_slice(dst);
    }
}

fn interleave_small_4(values: &mut Vec<f64>, dst: &mut [f64], lanes: [&[f64]; 4], stride: usize) {
    let ticks = lanes[0].len() / stride;
    let [l0, l1, l2, l3] = lanes;
    let (s2, s3, width) = (stride * 2, stride * 3, dst.len());
    for tick in 0..ticks {
        let s = tick * stride;
        let e = s + stride;
        dst[..stride].copy_from_slice(&l0[s..e]);
        dst[stride..s2].copy_from_slice(&l1[s..e]);
        dst[s2..s3].copy_from_slice(&l2[s..e]);
        dst[s3..width].copy_from_slice(&l3[s..e]);
        values.extend_from_slice(dst);
    }
}

fn interleave_small_8(values: &mut Vec<f64>, dst: &mut [f64], lanes: [&[f64]; 8], stride: usize) {
    let ticks = lanes[0].len() / stride;
    let [l0, l1, l2, l3, l4, l5, l6, l7] = lanes;
    let (s2, s3, s4) = (stride * 2, stride * 3, stride * 4);
    let (s5, s6, s7, width) = (stride * 5, stride * 6, stride * 7, dst.len());
    for tick in 0..ticks {
        let s = tick * stride;
        let e = s + stride;
        dst[..stride].copy_from_slice(&l0[s..e]);
        dst[stride..s2].copy_from_slice(&l1[s..e]);
        dst[s2..s3].copy_from_slice(&l2[s..e]);
        dst[s3..s4].copy_from_slice(&l3[s..e]);
        dst[s4..s5].copy_from_slice(&l4[s..e]);
        dst[s5..s6].copy_from_slice(&l5[s..e]);
        dst[s6..s7].copy_from_slice(&l6[s..e]);
        dst[s7..width].copy_from_slice(&l7[s..e]);
        values.extend_from_slice(dst);
    }
}

fn interleave_small_generic(
    values: &mut Vec<f64>,
    dst: &mut [f64],
    slices: &[&[f64]],
    stride: usize,
) {
    let ticks = slices[0].len() / stride;
    for tick in 0..ticks {
        let s = tick * stride;
        let e = s + stride;
        for (lane_index, src) in slices.iter().enumerate() {
            let base = lane_index * stride;
            dst[base..base + stride].copy_from_slice(&src[s..e]);
        }
        values.extend_from_slice(dst);
    }
}

fn interleave_dense_suffix_small(
    values: &mut Vec<f64>,
    lanes: &[&[f64]],
    stride: usize,
    width: usize,
) {
    let mut tick_buf = [0.0_f64; 64];
    let dst = &mut tick_buf[..width];
    match lanes {
        [l0, l1] => interleave_small_2(values, dst, l0, l1, stride),
        [l0, l1, l2, l3] => interleave_small_4(values, dst, [*l0, *l1, *l2, *l3], stride),
        [l0, l1, l2, l3, l4, l5, l6, l7] => {
            interleave_small_8(
                values,
                dst,
                [*l0, *l1, *l2, *l3, *l4, *l5, *l6, *l7],
                stride,
            );
        }
        slices => interleave_small_generic(values, dst, slices, stride),
    }
}

fn interleave_dense_suffix(values: &mut Vec<f64>, lanes: &[&[f64]], stride: usize, width: usize) {
    if width <= 64 {
        interleave_dense_suffix_small(values, lanes, stride, width);
        return;
    }
    let ticks = lanes[0].len() / stride;
    for tick in 0..ticks {
        let s = tick * stride;
        let e = s + stride;
        for src in lanes {
            values.extend_from_slice(&src[s..e]);
        }
    }
}

fn interleave_nullable_prefix(
    values: &mut Vec<f64>,
    validity: &mut Option<BooleanBufferBuilder>,
    results: &[Lane],
    index: usize,
    stride: usize,
    null_prefix: usize,
) {
    for start in (0..null_prefix).step_by(stride) {
        for lane in results {
            let column = &lane.columns[index];
            values.extend_from_slice(&column.values[start..start + stride]);
            if let Some(mask) = validity {
                mask.append_packed_range(start..start + stride, column.valid.as_slice());
            }
        }
    }
}

fn interleave_variable_dense_suffix(
    values: &mut Vec<f64>,
    results: &[Lane],
    index: usize,
    start_tick: usize,
    total_ticks: usize,
) {
    for tick in start_tick..total_ticks {
        for lane in results {
            let stride = lane.work.entity_count();
            let s = tick * stride;
            values.extend_from_slice(&lane.columns[index].values[s..s + stride]);
        }
    }
}

fn interleave_variable_nullable_prefix(
    values: &mut Vec<f64>,
    validity: &mut Option<BooleanBufferBuilder>,
    results: &[Lane],
    index: usize,
    null_ticks: usize,
) {
    for tick in 0..null_ticks {
        for lane in results {
            let stride = lane.work.entity_count();
            let start = tick * stride;
            let column = &lane.columns[index];
            values.extend_from_slice(&column.values[start..start + stride]);
            if let Some(mask) = validity {
                mask.append_packed_range(start..start + stride, column.valid.as_slice());
            }
        }
    }
}

fn interleave_uniform_body(
    values: &mut Vec<f64>,
    validity: &mut Option<BooleanBufferBuilder>,
    results: &[Lane],
    index: usize,
    stride: usize,
    null_ticks: usize,
    width: usize,
) {
    let lane_len = results[0].columns[index].values.len();
    let null_prefix = null_ticks * stride;
    interleave_nullable_prefix(values, validity, results, index, stride, null_prefix);
    if null_prefix < lane_len {
        let slices = results
            .iter()
            .map(|lane| &lane.columns[index].values[null_prefix..])
            .collect::<Vec<_>>();
        interleave_dense_suffix(values, &slices, stride, width);
    }
}

fn max_lane_null_ticks(results: &[Lane], index: usize) -> usize {
    results
        .iter()
        .map(|lane| {
            lane.columns[index]
                .last_null_end
                .div_ceil(lane.work.entity_count())
        })
        .max()
        .unwrap_or(0)
}

fn build_chunk_col_array(
    first: &Column,
    results: &[Lane],
    col_idx: usize,
    tick_range: std::ops::Range<usize>,
    width: usize,
    stride: usize,
    has_nulls: bool,
) -> ArrayRef {
    let rows = tick_range.len() * width;
    let mut vals = Vec::with_capacity(rows);
    let mut validity = has_nulls.then(|| BooleanBufferBuilder::new(rows));
    let body_start = if tick_range.start == 0 {
        vals.extend_from_slice(&first.values);
        if let Some(mask) = &mut validity {
            mask.append_packed_range(0..width, first.valid.as_slice());
        }
        1
    } else {
        tick_range.start
    };
    for tick in body_start..tick_range.end {
        let src_start = (tick - 1) * stride;
        let src_end = src_start + stride;
        for lane in results {
            vals.extend_from_slice(&lane.columns[col_idx].values[src_start..src_end]);
            if let Some(mask) = &mut validity {
                mask.append_packed_range(
                    src_start..src_end,
                    lane.columns[col_idx].valid.as_slice(),
                );
            }
        }
    }
    let nulls = validity.map(|mut mask| NullBuffer::new(mask.finish()));
    Arc::new(Float64Array::new(vals.into(), nulls))
}

type ChunkSlot = Mutex<Option<(std::ops::Range<usize>, Vec<ArrayRef>)>>;

fn interleave_chunked_parallel(
    first: &mut [Column],
    results: &mut [Lane],
    col_count: usize,
    total_rows: usize,
    owner: &JobMorselOwner,
) -> SlabOutputs {
    let width = first[0].values.len();
    let stride = results[0].work.entity_count();
    let total_ticks = total_rows / width;
    let chunk_ticks = (OUTPUT_CHUNK_ROWS / width).max(1);
    let tick_ranges: Vec<std::ops::Range<usize>> = (0..total_ticks)
        .step_by(chunk_ticks)
        .map(|s| s..(s + chunk_ticks).min(total_ticks))
        .collect();
    let null_end_ticks: Vec<usize> = (0..col_count)
        .map(|idx| {
            let lane_null_ticks = max_lane_null_ticks(results, idx);
            let first_null = usize::from(first[idx].last_null_end > 0);
            if lane_null_ticks > 0 {
                lane_null_ticks + 1
            } else {
                first_null
            }
        })
        .collect();
    let next = AtomicUsize::new(0);
    let slots: Vec<ChunkSlot> = (0..tick_ranges.len()).map(|_| Mutex::new(None)).collect();
    let first_ref: &[Column] = first;
    let results_ref: &[Lane] = results;
    let workers = results_ref.len().min(tick_ranges.len()).max(1);
    let run_worker = || loop {
        let chunk_idx = next.fetch_add(1, Ordering::Relaxed);
        if chunk_idx >= tick_ranges.len() {
            break;
        }
        let tr = tick_ranges[chunk_idx].clone();
        let cols: Vec<ArrayRef> = (0..col_count)
            .map(|col_idx| {
                let has_nulls = tr.start < null_end_ticks[col_idx];
                build_chunk_col_array(
                    &first_ref[col_idx],
                    results_ref,
                    col_idx,
                    tr.clone(),
                    width,
                    stride,
                    has_nulls,
                )
            })
            .collect();
        *slots[chunk_idx].lock().expect("chunk interleave slot lock") =
            Some((tr.start * width..tr.end * width, cols));
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = (1..workers).map(|_| scope.spawn(run_worker)).collect();
        run_worker();
        for handle in handles {
            let _ = handle.join();
        }
    });
    for col in first.iter_mut() {
        col.values = Vec::new();
    }
    for lane in results.iter_mut() {
        for col in &mut lane.columns {
            owner.return_numeric_scratch(std::mem::take(&mut col.values));
        }
    }
    let chunks = slots
        .into_iter()
        .map(|s| s.into_inner().expect("chunk slot").expect("chunk filled"))
        .collect();
    SlabOutputs::Chunked(chunks)
}

fn build_slab_outputs(
    first: &mut [Column],
    results: &mut [Lane],
    col_count: usize,
    total_rows: usize,
    owner: &JobMorselOwner,
) -> SlabOutputs {
    let first_stride = results[0].work.entity_count();
    let uniform = results
        .iter()
        .all(|lane| lane.work.entity_count() == first_stride);
    if uniform && results.len() >= 2 && total_rows > OUTPUT_CHUNK_ROWS {
        return interleave_chunked_parallel(first, results, col_count, total_rows, owner);
    }
    let outputs = (0..col_count)
        .map(|index| interleave(&mut first[index], results, index, total_rows, owner))
        .collect();
    SlabOutputs::Monolithic(outputs)
}

fn interleave(
    first: &mut Column,
    results: &mut [Lane],
    index: usize,
    total_rows: usize,
    owner: &JobMorselOwner,
) -> ArrayRef {
    let width = first.values.len();
    let total_ticks = total_rows / width - 1;
    let first_stride = results[0].work.entity_count();
    let uniform = results
        .iter()
        .all(|lane| lane.work.entity_count() == first_stride);
    let null_ticks = max_lane_null_ticks(results, index);
    let mut values = Vec::with_capacity(total_rows);
    let mut validity =
        (null_ticks > 0 || first.last_null_end > 0).then(|| BooleanBufferBuilder::new(total_rows));
    values.extend_from_slice(&first.values);
    if let Some(mask) = &mut validity {
        mask.append_packed_range(0..width, first.valid.as_slice());
    }
    first.values = Vec::new();
    if uniform {
        interleave_uniform_body(
            &mut values,
            &mut validity,
            results,
            index,
            first_stride,
            null_ticks,
            width,
        );
    } else {
        interleave_variable_nullable_prefix(&mut values, &mut validity, results, index, null_ticks);
        if null_ticks < total_ticks {
            interleave_variable_dense_suffix(&mut values, results, index, null_ticks, total_ticks);
        }
    }
    for lane in results.iter_mut() {
        owner.return_numeric_scratch(std::mem::take(&mut lane.columns[index].values));
    }
    let nulls = validity.map(|mut mask| {
        mask.append_n(values.len() - mask.len(), true);
        NullBuffer::new(mask.finish())
    });
    Arc::new(Float64Array::new(values.into(), nulls))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_worker_uses_reserved_output_storage() {
        let mut table = StateTable::with_checkpointing(true);
        table.add_numeric_rows_column("mean", 20);
        table.begin().unwrap();
        let order = [b"a", b"b", b"c", b"d"].map(|key| {
            table
                .resolve_or_append(crate::state::EntityKey::new(key.to_vec()))
                .unwrap()
        });
        let values = Float64Array::from(vec![2.0; 262_144]);
        let mut lanes = table
            .split_numeric_cycle(&order, &values, false, 2, |_| Ok(()))
            .unwrap();
        let mut output = [Column::new(
            TypedOutputPlan {
                group: 0,
                kind: TypedOutputKind::Statistic(super::super::Statistic::Mean),
                storage: OutputStorage::Float64,
                min_periods: 20,
                ddof: 0,
            },
            lanes[0].row_count(),
        )];
        let allocation = allocation_counter::measure(|| {
            evaluate_numeric(&mut lanes[0], &mut |_, _| Ok(()), &mut output).unwrap();
        });
        assert_eq!(output[0].values.len(), lanes[0].row_count());
        assert_eq!(output[0].last_null_end, 36);
        assert_eq!(output[0].values[36].to_bits(), 2.0_f64.to_bits());
        // Allow small Arrow metadata, but neither the 1 MiB value buffer nor
        // the 16 KiB validity bitmap should be allocated by the worker.
        eprintln!("mean worker {allocation:?}");
        assert!(allocation.bytes_total < 4096, "{allocation:?}");
        table.rollback().unwrap();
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
        assert_eq!(output_bytes(rows, width, lanes), Some(expected));
        assert_eq!(output_bytes(rows, width, 0), None);
        assert_eq!(output_bytes(width, rows, lanes), None);
        assert_eq!(output_bytes(usize::MAX, width, lanes), None);
    }

    #[test]
    fn parallel_variance_binds_readout_once() {
        let mut table = StateTable::with_checkpointing(true);
        table.add_numeric_rows_column("x", 2);
        table.begin().unwrap();
        let order = [b"a", b"b", b"c", b"d"].map(|key| {
            table
                .resolve_or_append(crate::state::EntityKey::new(key.to_vec()))
                .unwrap()
        });
        let data = Float64Array::from_iter_values((0..32).map(f64::from));
        let mut lanes = table
            .split_numeric_cycle(&order, &data, false, 2, |_| Ok(()))
            .unwrap();
        let plan = TypedOutputPlan {
            group: 0,
            kind: TypedOutputKind::Statistic(super::super::Statistic::Variance),
            storage: OutputStorage::Float64,
            min_periods: 2,
            ddof: 0,
        };
        GENERIC_READOUTS.set(0);
        for lane in &mut lanes {
            let mut columns = [Column::new(plan, lane.row_count())];
            evaluate_numeric(lane, &mut |_, _| Ok(()), &mut columns).unwrap();
            assert_eq!(columns[0].values, vec![4.0; 14]);
            assert_eq!(columns[0].last_null_end, 0);
        }
        table.rollback().unwrap();
        assert_eq!(GENERIC_READOUTS.get(), 0);
    }

    #[test]
    fn parallel_sum_and_stddev_bind_readout_once() {
        let data = Float64Array::from_iter_values((0..32).map(f64::from));
        for (stat, expected_first) in [
            (super::super::Statistic::Sum, 4.0_f64),
            (super::super::Statistic::Stddev, 2.0_f64),
        ] {
            let mut table = StateTable::with_checkpointing(true);
            table.add_numeric_rows_column("x", 2);
            table.begin().unwrap();
            let order = [b"a", b"b", b"c", b"d"].map(|key| {
                table
                    .resolve_or_append(crate::state::EntityKey::new(key.to_vec()))
                    .unwrap()
            });
            let mut lanes = table
                .split_numeric_cycle(&order, &data, false, 2, |_| Ok(()))
                .unwrap();
            let plan = TypedOutputPlan {
                group: 0,
                kind: TypedOutputKind::Statistic(stat),
                storage: OutputStorage::Float64,
                min_periods: 2,
                ddof: 0,
            };
            GENERIC_READOUTS.set(0);
            for (lane_idx, lane) in lanes.iter_mut().enumerate() {
                let mut columns = [Column::new(plan, lane.row_count())];
                evaluate_numeric(lane, &mut |_, _| Ok(()), &mut columns).unwrap();
                assert_eq!(columns[0].last_null_end, 0);
                if stat == super::super::Statistic::Stddev {
                    assert_eq!(columns[0].values, vec![expected_first; 14]);
                } else {
                    let expected =
                        expected_first + 4.0 * f64::from(u32::try_from(lane_idx).unwrap());
                    assert_eq!(columns[0].values[0].to_bits(), expected.to_bits());
                }
            }
            assert_eq!(GENERIC_READOUTS.get(), 0);
            table.rollback().unwrap();
        }
    }
}
