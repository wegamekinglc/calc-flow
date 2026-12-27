//! Multi-aggregate typed column storage and tight `SoA` kernels for `PeriodicSlab`.

use std::{ops::Range, sync::Arc};

use datafusion::arrow::{
    array::{ArrayRef, Float64Array, Int64Array, UInt64Array},
    record_batch::RecordBatch,
};

use super::{
    AccumulatorValue, AggregateFunction, CompensatedSum, Result, ScalarColumn, ScalarValue,
    TypedValues, float_average,
    periodic_slab::{BLOCK_ROWS, SlabRun, SoaScratch},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FloatColKind {
    Sum,
    Avg,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IntColKind {
    Sum,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SlabColKind {
    Float(FloatColKind),
    Int(IntColKind),
    Count,
}

impl SlabColKind {
    pub(super) fn classify(function: AggregateFunction, column: &ScalarColumn<'_>) -> Option<Self> {
        if column.nulls.is_some() {
            return None;
        }
        if function == AggregateFunction::Count {
            return Some(Self::Count);
        }
        match column.values {
            TypedValues::Float64(_) => classify_float(function).map(Self::Float),
            TypedValues::Int64(_) => classify_int(function).map(Self::Int),
            _ => None,
        }
    }

    pub(super) fn empty_state(self) -> SlabColumnState {
        match self {
            Self::Float(kind) => SlabColumnState::Float(FloatColumnData::empty(kind)),
            Self::Int(kind) => SlabColumnState::Int(IntColumnData::empty(kind)),
            Self::Count => SlabColumnState::Count(Vec::new()),
        }
    }
}

fn classify_float(function: AggregateFunction) -> Option<FloatColKind> {
    match function {
        AggregateFunction::Sum => Some(FloatColKind::Sum),
        AggregateFunction::Avg => Some(FloatColKind::Avg),
        AggregateFunction::Min => Some(FloatColKind::Min),
        AggregateFunction::Max => Some(FloatColKind::Max),
        AggregateFunction::Count => None,
    }
}

fn classify_int(function: AggregateFunction) -> Option<IntColKind> {
    match function {
        AggregateFunction::Sum => Some(IntColKind::Sum),
        AggregateFunction::Min => Some(IntColKind::Min),
        AggregateFunction::Max => Some(IntColKind::Max),
        AggregateFunction::Avg | AggregateFunction::Count => None,
    }
}

#[derive(Clone)]
pub(super) enum FloatColumnData {
    Sum(Vec<CompensatedSum>),
    Avg {
        sums: Vec<CompensatedSum>,
        counts: Vec<u64>,
    },
    Min(Vec<f64>),
    Max(Vec<f64>),
}

#[derive(Clone)]
pub(super) enum IntColumnData {
    Sum(Vec<i64>),
    Min(Vec<i64>),
    Max(Vec<i64>),
}

#[derive(Clone)]
pub(super) enum SlabColumnState {
    Float(FloatColumnData),
    Int(IntColumnData),
    Count(Vec<u64>),
}

impl FloatColumnData {
    fn empty(kind: FloatColKind) -> Self {
        match kind {
            FloatColKind::Sum => Self::Sum(Vec::new()),
            FloatColKind::Avg => Self::Avg {
                sums: Vec::new(),
                counts: Vec::new(),
            },
            FloatColKind::Min => Self::Min(Vec::new()),
            FloatColKind::Max => Self::Max(Vec::new()),
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Sum(v) => v.clear(),
            Self::Avg { sums, counts } => {
                sums.clear();
                counts.clear();
            }
            Self::Min(v) | Self::Max(v) => v.clear(),
        }
    }

    fn compact_prefix(&mut self, head_cells: usize, live_cells: usize) {
        match self {
            Self::Sum(v) => compact_vec(v, head_cells, live_cells),
            Self::Avg { sums, counts } => {
                compact_vec(sums, head_cells, live_cells);
                compact_vec(counts, head_cells, live_cells);
            }
            Self::Min(v) | Self::Max(v) => compact_vec(v, head_cells, live_cells),
        }
    }

    fn last_window_seed(&self, width: usize) -> Self {
        match self {
            Self::Sum(v) => Self::Sum(v[v.len() - width..].to_vec()),
            Self::Avg { sums, counts } => Self::Avg {
                sums: sums[sums.len() - width..].to_vec(),
                counts: counts[counts.len() - width..].to_vec(),
            },
            Self::Min(v) => Self::Min(v[v.len() - width..].to_vec()),
            Self::Max(v) => Self::Max(v[v.len() - width..].to_vec()),
        }
    }

    fn append_computed(&mut self, computed: &Self, width: usize, cont: bool) {
        match (self, computed) {
            (Self::Sum(dst), Self::Sum(src)) => append_slice(dst, src, width, cont),
            (
                Self::Avg {
                    sums: ds,
                    counts: dc,
                },
                Self::Avg {
                    sums: ss,
                    counts: sc,
                },
            ) => {
                append_slice(ds, ss, width, cont);
                append_slice(dc, sc, width, cont);
            }
            (Self::Min(dst), Self::Min(src)) | (Self::Max(dst), Self::Max(src)) => {
                append_slice(dst, src, width, cont);
            }
            _ => unreachable!("matching float slab column kinds"),
        }
    }

    fn extend_from(&mut self, other: Self) {
        match (self, other) {
            (Self::Sum(dst), Self::Sum(src)) => dst.extend(src),
            (
                Self::Avg {
                    sums: ds,
                    counts: dc,
                },
                Self::Avg {
                    sums: ss,
                    counts: sc,
                },
            ) => {
                ds.extend(ss);
                dc.extend(sc);
            }
            (Self::Min(dst), Self::Min(src)) | (Self::Max(dst), Self::Max(src)) => dst.extend(src),
            _ => unreachable!("matching float slab column kinds"),
        }
    }

    fn materialize_at(&self, index: usize) -> AccumulatorValue {
        match self {
            Self::Sum(v) => AccumulatorValue::FloatSum(Some(v[index])),
            Self::Avg { sums, counts } => AccumulatorValue::FloatAverage {
                sum: sums[index],
                count: counts[index],
            },
            Self::Min(v) => AccumulatorValue::Min(Some(ScalarValue::Float64(v[index].to_bits()))),
            Self::Max(v) => AccumulatorValue::Max(Some(ScalarValue::Float64(v[index].to_bits()))),
        }
    }

    fn build_output_array(&self, start: usize, len: usize) -> ArrayRef {
        match self {
            Self::Sum(v) => {
                let totals: Vec<f64> = v[start..start + len].iter().map(|s| s.total()).collect();
                Arc::new(Float64Array::from(totals))
            }
            Self::Avg { sums, counts } => {
                let avgs: Vec<f64> = sums[start..start + len]
                    .iter()
                    .zip(&counts[start..start + len])
                    .map(|(s, &c)| float_average(s.total(), c))
                    .collect();
                Arc::new(Float64Array::from(avgs))
            }
            Self::Min(v) | Self::Max(v) => {
                Arc::new(Float64Array::from(v[start..start + len].to_vec()))
            }
        }
    }
}

impl IntColumnData {
    fn empty(kind: IntColKind) -> Self {
        match kind {
            IntColKind::Sum => Self::Sum(Vec::new()),
            IntColKind::Min => Self::Min(Vec::new()),
            IntColKind::Max => Self::Max(Vec::new()),
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Sum(v) | Self::Min(v) | Self::Max(v) => v.clear(),
        }
    }

    fn compact_prefix(&mut self, head_cells: usize, live_cells: usize) {
        match self {
            Self::Sum(v) | Self::Min(v) | Self::Max(v) => compact_vec(v, head_cells, live_cells),
        }
    }

    fn last_window_seed(&self, width: usize) -> Self {
        match self {
            Self::Sum(v) => Self::Sum(v[v.len() - width..].to_vec()),
            Self::Min(v) => Self::Min(v[v.len() - width..].to_vec()),
            Self::Max(v) => Self::Max(v[v.len() - width..].to_vec()),
        }
    }

    fn append_computed(&mut self, computed: &Self, width: usize, cont: bool) {
        match (self, computed) {
            (Self::Sum(dst), Self::Sum(src))
            | (Self::Min(dst), Self::Min(src))
            | (Self::Max(dst), Self::Max(src)) => append_slice(dst, src, width, cont),
            _ => unreachable!("matching int slab column kinds"),
        }
    }

    fn extend_from(&mut self, other: Self) {
        match (self, other) {
            (Self::Sum(dst), Self::Sum(src))
            | (Self::Min(dst), Self::Min(src))
            | (Self::Max(dst), Self::Max(src)) => dst.extend(src),
            _ => unreachable!("matching int slab column kinds"),
        }
    }

    fn materialize_at(&self, index: usize) -> AccumulatorValue {
        match self {
            Self::Sum(v) => AccumulatorValue::SignedSum(Some(i128::from(v[index]))),
            Self::Min(v) => AccumulatorValue::Min(Some(ScalarValue::Signed(v[index]))),
            Self::Max(v) => AccumulatorValue::Max(Some(ScalarValue::Signed(v[index]))),
        }
    }

    fn build_output_array(&self, start: usize, len: usize) -> ArrayRef {
        match self {
            Self::Sum(v) | Self::Min(v) | Self::Max(v) => {
                Arc::new(Int64Array::from(v[start..start + len].to_vec()))
            }
        }
    }
}

impl SlabColumnState {
    pub(super) fn clear(&mut self) {
        match self {
            Self::Float(col) => col.clear(),
            Self::Int(col) => col.clear(),
            Self::Count(v) => v.clear(),
        }
    }

    pub(super) fn compact_prefix(&mut self, head_cells: usize, live_cells: usize) {
        match self {
            Self::Float(col) => col.compact_prefix(head_cells, live_cells),
            Self::Int(col) => col.compact_prefix(head_cells, live_cells),
            Self::Count(v) => compact_vec(v, head_cells, live_cells),
        }
    }

    pub(super) fn last_window_seed(&self, width: usize) -> Self {
        match self {
            Self::Float(col) => Self::Float(col.last_window_seed(width)),
            Self::Int(col) => Self::Int(col.last_window_seed(width)),
            Self::Count(v) => Self::Count(v[v.len() - width..].to_vec()),
        }
    }

    pub(super) fn append_computed(&mut self, computed: &Self, width: usize, cont: bool) {
        match (self, computed) {
            (Self::Float(dst), Self::Float(src)) => dst.append_computed(src, width, cont),
            (Self::Int(dst), Self::Int(src)) => dst.append_computed(src, width, cont),
            (Self::Count(dst), Self::Count(src)) => append_slice(dst, src, width, cont),
            _ => unreachable!("matching slab column kinds"),
        }
    }

    pub(super) fn extend_from(&mut self, other: Self) {
        match (self, other) {
            (Self::Float(dst), Self::Float(src)) => dst.extend_from(src),
            (Self::Int(dst), Self::Int(src)) => dst.extend_from(src),
            (Self::Count(dst), Self::Count(src)) => dst.extend(src),
            _ => unreachable!("matching slab column kinds"),
        }
    }

    pub(super) fn materialize_at(&self, index: usize) -> AccumulatorValue {
        match self {
            Self::Float(col) => col.materialize_at(index),
            Self::Int(col) => col.materialize_at(index),
            Self::Count(v) => AccumulatorValue::Count(v[index]),
        }
    }

    pub(super) fn build_output_array(&self, start: usize, len: usize) -> ArrayRef {
        match self {
            Self::Float(col) => col.build_output_array(start, len),
            Self::Int(col) => col.build_output_array(start, len),
            Self::Count(v) => Arc::new(UInt64Array::from(v[start..start + len].to_vec())),
        }
    }
}

fn compact_vec<T: Copy>(values: &mut Vec<T>, head_cells: usize, live_cells: usize) {
    values.copy_within(head_cells.., 0);
    values.truncate(live_cells);
}

fn append_slice<T: Copy>(dst: &mut Vec<T>, src: &[T], width: usize, cont: bool) {
    if cont {
        let start = dst.len() - width;
        dst[start..].copy_from_slice(&src[..width]);
        dst.extend_from_slice(&src[width..]);
    } else {
        dst.extend_from_slice(src);
    }
}

fn scatter_lanes<T: Copy>(
    slot_to_group: &[usize],
    ranges: &[Range<usize>],
    parts: impl Iterator<Item = Vec<T>>,
    default: T,
) -> Vec<T> {
    let mut combined = vec![default; slot_to_group.len()];
    for (range, part) in ranges.iter().zip(parts) {
        for (offset, value) in part.into_iter().enumerate() {
            combined[slot_to_group[range.start + offset]] = value;
        }
    }
    combined
}

pub(super) fn assemble_slot_lanes(
    slots: &[usize],
    ranges: &[Range<usize>],
    parts: Vec<Vec<SlabColumnState>>,
) -> Vec<SlabColumnState> {
    let width = slots.len();
    let mut slot_to_group = vec![0_usize; width];
    for (group_idx, &slot) in slots.iter().enumerate() {
        slot_to_group[slot] = group_idx;
    }
    let col_count = parts[0].len();
    let mut per_col: Vec<Vec<SlabColumnState>> = (0..col_count)
        .map(|_| Vec::with_capacity(parts.len()))
        .collect();
    for lane in parts {
        for (col_idx, col) in lane.into_iter().enumerate() {
            per_col[col_idx].push(col);
        }
    }
    per_col
        .into_iter()
        .map(|col_parts| assemble_one_column(&slot_to_group, ranges, col_parts))
        .collect()
}

impl SlabColumnState {
    fn into_float(self) -> FloatColumnData {
        match self {
            Self::Float(f) => f,
            _ => unreachable!(),
        }
    }

    fn into_int(self) -> IntColumnData {
        match self {
            Self::Int(i) => i,
            _ => unreachable!(),
        }
    }

    fn into_count(self) -> Vec<u64> {
        match self {
            Self::Count(v) => v,
            _ => unreachable!(),
        }
    }

    fn as_float(&self) -> &FloatColumnData {
        match self {
            Self::Float(f) => f,
            _ => unreachable!(),
        }
    }

    fn as_int(&self) -> &IntColumnData {
        match self {
            Self::Int(i) => i,
            _ => unreachable!(),
        }
    }

    fn as_count(&self) -> &[u64] {
        match self {
            Self::Count(c) => c.as_slice(),
            _ => unreachable!(),
        }
    }
}

impl FloatColumnData {
    fn into_sum(self) -> Vec<CompensatedSum> {
        match self {
            Self::Sum(v) => v,
            _ => unreachable!(),
        }
    }

    fn into_min(self) -> Vec<f64> {
        match self {
            Self::Min(v) => v,
            _ => unreachable!(),
        }
    }

    fn into_max(self) -> Vec<f64> {
        match self {
            Self::Max(v) => v,
            _ => unreachable!(),
        }
    }

    fn as_sum(&self) -> &[CompensatedSum] {
        match self {
            Self::Sum(v) => v.as_slice(),
            _ => unreachable!(),
        }
    }

    fn as_min(&self) -> &[f64] {
        match self {
            Self::Min(v) => v.as_slice(),
            _ => unreachable!(),
        }
    }

    fn as_max(&self) -> &[f64] {
        match self {
            Self::Max(v) => v.as_slice(),
            _ => unreachable!(),
        }
    }
}

impl IntColumnData {
    fn into_sum(self) -> Vec<i64> {
        match self {
            Self::Sum(v) => v,
            _ => unreachable!(),
        }
    }

    fn into_min(self) -> Vec<i64> {
        match self {
            Self::Min(v) => v,
            _ => unreachable!(),
        }
    }

    fn into_max(self) -> Vec<i64> {
        match self {
            Self::Max(v) => v,
            _ => unreachable!(),
        }
    }

    fn as_sum(&self) -> &[i64] {
        match self {
            Self::Sum(v) => v.as_slice(),
            _ => unreachable!(),
        }
    }

    fn as_min(&self) -> &[i64] {
        match self {
            Self::Min(v) => v.as_slice(),
            _ => unreachable!(),
        }
    }

    fn as_max(&self) -> &[i64] {
        match self {
            Self::Max(v) => v.as_slice(),
            _ => unreachable!(),
        }
    }
}

fn assemble_one_column(
    slot_to_group: &[usize],
    ranges: &[Range<usize>],
    parts: Vec<SlabColumnState>,
) -> SlabColumnState {
    match &parts[0] {
        SlabColumnState::Float(_) => SlabColumnState::Float(assemble_float_column(
            slot_to_group,
            ranges,
            parts.into_iter().map(SlabColumnState::into_float).collect(),
        )),
        SlabColumnState::Int(_) => SlabColumnState::Int(assemble_int_column(
            slot_to_group,
            ranges,
            parts.into_iter().map(SlabColumnState::into_int).collect(),
        )),
        SlabColumnState::Count(_) => SlabColumnState::Count(scatter_lanes(
            slot_to_group,
            ranges,
            parts.into_iter().map(SlabColumnState::into_count),
            0_u64,
        )),
    }
}

fn assemble_float_avg(
    slot_to_group: &[usize],
    ranges: &[Range<usize>],
    parts: Vec<FloatColumnData>,
) -> FloatColumnData {
    let mut sum_parts = Vec::with_capacity(parts.len());
    let mut cnt_parts = Vec::with_capacity(parts.len());
    for part in parts {
        let FloatColumnData::Avg { sums, counts } = part else {
            unreachable!()
        };
        sum_parts.push(sums);
        cnt_parts.push(counts);
    }
    FloatColumnData::Avg {
        sums: scatter_lanes(
            slot_to_group,
            ranges,
            sum_parts.into_iter(),
            CompensatedSum::new(0.0),
        ),
        counts: scatter_lanes(slot_to_group, ranges, cnt_parts.into_iter(), 0_u64),
    }
}

fn assemble_float_column(
    slot_to_group: &[usize],
    ranges: &[Range<usize>],
    parts: Vec<FloatColumnData>,
) -> FloatColumnData {
    match &parts[0] {
        FloatColumnData::Sum(_) => FloatColumnData::Sum(scatter_lanes(
            slot_to_group,
            ranges,
            parts.into_iter().map(FloatColumnData::into_sum),
            CompensatedSum::new(0.0),
        )),
        FloatColumnData::Avg { .. } => assemble_float_avg(slot_to_group, ranges, parts),
        FloatColumnData::Min(_) => FloatColumnData::Min(scatter_lanes(
            slot_to_group,
            ranges,
            parts.into_iter().map(FloatColumnData::into_min),
            0.0_f64,
        )),
        FloatColumnData::Max(_) => FloatColumnData::Max(scatter_lanes(
            slot_to_group,
            ranges,
            parts.into_iter().map(FloatColumnData::into_max),
            0.0_f64,
        )),
    }
}

fn assemble_int_column(
    slot_to_group: &[usize],
    ranges: &[Range<usize>],
    parts: Vec<IntColumnData>,
) -> IntColumnData {
    match &parts[0] {
        IntColumnData::Sum(_) => IntColumnData::Sum(scatter_lanes(
            slot_to_group,
            ranges,
            parts.into_iter().map(IntColumnData::into_sum),
            0_i64,
        )),
        IntColumnData::Min(_) => IntColumnData::Min(scatter_lanes(
            slot_to_group,
            ranges,
            parts.into_iter().map(IntColumnData::into_min),
            0_i64,
        )),
        IntColumnData::Max(_) => IntColumnData::Max(scatter_lanes(
            slot_to_group,
            ranges,
            parts.into_iter().map(IntColumnData::into_max),
            0_i64,
        )),
    }
}

pub(super) fn eval_columns_window_chunk(
    record: &RecordBatch,
    specs: &[(usize, SlabColKind)],
    runs: &[SlabRun],
    slots: &[usize],
    first_seed: Option<&[SlabColumnState]>,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<Vec<SlabColumnState>>> {
    let mut columns = Vec::with_capacity(specs.len());
    for (idx, &(col_index, kind)) in specs.iter().enumerate() {
        let seed = first_seed.map(|seeds| &seeds[idx]);
        let Some(col) = eval_one_column_chunk(record, col_index, kind, runs, slots, seed, check)?
        else {
            return Ok(None);
        };
        columns.push(col);
    }
    Ok(Some(columns))
}

fn eval_one_column_chunk(
    record: &RecordBatch,
    col_index: usize,
    kind: SlabColKind,
    runs: &[SlabRun],
    slots: &[usize],
    seed: Option<&SlabColumnState>,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<SlabColumnState>> {
    match kind {
        SlabColKind::Float(fkind) => {
            let values = record
                .column(col_index)
                .as_any()
                .downcast_ref::<Float64Array>()
                .expect("validated Float64 slab column")
                .values();
            let seed = seed.map(SlabColumnState::as_float);
            Ok(eval_float_chunk(fkind, values, runs, slots, seed, check)?
                .map(SlabColumnState::Float))
        }
        SlabColKind::Int(ikind) => {
            let values = record
                .column(col_index)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("validated Int64 slab column")
                .values();
            let seed = seed.map(SlabColumnState::as_int);
            Ok(eval_int_chunk(ikind, values, runs, slots, seed, check)?.map(SlabColumnState::Int))
        }
        SlabColKind::Count => {
            let seed = seed.map(SlabColumnState::as_count);
            Ok(eval_count_chunk(runs, slots.len(), seed).map(SlabColumnState::Count))
        }
    }
}

fn eval_float_chunk(
    kind: FloatColKind,
    values: &[f64],
    runs: &[SlabRun],
    slots: &[usize],
    seed: Option<&FloatColumnData>,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<FloatColumnData>> {
    match kind {
        FloatColKind::Sum => eval_f64_sum_chunk(
            values,
            runs,
            slots,
            seed.map(FloatColumnData::as_sum),
            check,
        )
        .map(|v| Some(FloatColumnData::Sum(v))),
        FloatColKind::Avg => eval_f64_avg_chunk(values, runs, slots, seed, check),
        FloatColKind::Min => eval_f64_extreme_chunk(
            values,
            runs,
            slots,
            seed.map(FloatColumnData::as_min),
            false,
            check,
        )
        .map(|v| Some(FloatColumnData::Min(v))),
        FloatColKind::Max => eval_f64_extreme_chunk(
            values,
            runs,
            slots,
            seed.map(FloatColumnData::as_max),
            true,
            check,
        )
        .map(|v| Some(FloatColumnData::Max(v))),
    }
}

fn eval_f64_sum_chunk(
    values: &[f64],
    runs: &[SlabRun],
    slots: &[usize],
    first_seed: Option<&[CompensatedSum]>,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<CompensatedSum>> {
    let width = slots.len();
    let mut scratch = SoaScratch::new(width);
    let mut out = Vec::with_capacity(runs.len() * width);
    for (idx, run) in runs.iter().enumerate() {
        if idx == 0
            && let Some(seed) = first_seed
        {
            scratch.seed_slots(slots, seed);
        } else {
            scratch.reset_zero();
        }
        scratch.add_cycles(&values[run.pos..run.pos + run.rows], width, 0..width, check)?;
        for &slot in slots {
            out.push(CompensatedSum {
                sum: scratch.sums[slot],
                correction: scratch.corrs[slot],
            });
        }
    }
    Ok(out)
}

fn eval_f64_avg_chunk(
    values: &[f64],
    runs: &[SlabRun],
    slots: &[usize],
    seed: Option<&FloatColumnData>,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<FloatColumnData>> {
    let (sum_seed, count_seed) = match seed {
        Some(FloatColumnData::Avg { sums, counts }) => {
            (Some(sums.as_slice()), Some(counts.as_slice()))
        }
        None => (None, None),
        _ => unreachable!(),
    };
    let Some(counts) = eval_count_chunk(runs, slots.len(), count_seed) else {
        return Ok(None);
    };
    let sums = eval_f64_sum_chunk(values, runs, slots, sum_seed, check)?;
    Ok(Some(FloatColumnData::Avg { sums, counts }))
}

fn eval_f64_extreme_chunk(
    values: &[f64],
    runs: &[SlabRun],
    slots: &[usize],
    first_seed: Option<&[f64]>,
    is_max: bool,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<f64>> {
    let width = slots.len();
    let mut acc = vec![0.0_f64; width];
    let mut out = Vec::with_capacity(runs.len() * width);
    for (idx, run) in runs.iter().enumerate() {
        let slice = &values[run.pos..run.pos + run.rows];
        let start_offset = if idx == 0
            && let Some(seed) = first_seed
        {
            for (&slot, &val) in slots.iter().zip(seed) {
                acc[slot] = val;
            }
            0
        } else {
            acc.copy_from_slice(&slice[..width]);
            width
        };
        update_f64_extreme_cycles(
            &mut acc,
            &slice[start_offset..],
            width,
            0..width,
            is_max,
            check,
        )?;
        for &slot in slots {
            out.push(acc[slot]);
        }
    }
    Ok(out)
}

fn update_f64_extreme_cycles(
    acc: &mut [f64],
    data: &[f64],
    width: usize,
    slot_range: Range<usize>,
    is_max: bool,
    check: &impl Fn() -> Result<()>,
) -> Result<()> {
    let block_rows = (BLOCK_ROWS / width).max(1) * width;
    for block in data.chunks(block_rows) {
        check()?;
        for cycle in block.chunks_exact(width) {
            update_f64_extreme_slice(acc, &cycle[slot_range.clone()], is_max);
        }
    }
    Ok(())
}

fn update_f64_extreme_slice(acc: &mut [f64], values: &[f64], is_max: bool) {
    if is_max {
        for (cur, &val) in acc.iter_mut().zip(values) {
            if val.total_cmp(cur).is_gt() {
                *cur = val;
            }
        }
    } else {
        for (cur, &val) in acc.iter_mut().zip(values) {
            if val.total_cmp(cur).is_lt() {
                *cur = val;
            }
        }
    }
}

fn eval_int_chunk(
    kind: IntColKind,
    values: &[i64],
    runs: &[SlabRun],
    slots: &[usize],
    seed: Option<&IntColumnData>,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<IntColumnData>> {
    match kind {
        IntColKind::Sum => {
            eval_i64_sum_chunk(values, runs, slots, seed.map(IntColumnData::as_sum), check)
                .map(|v| v.map(IntColumnData::Sum))
        }
        IntColKind::Min => eval_i64_extreme_chunk(
            values,
            runs,
            slots,
            seed.map(IntColumnData::as_min),
            false,
            check,
        )
        .map(|v| Some(IntColumnData::Min(v))),
        IntColKind::Max => eval_i64_extreme_chunk(
            values,
            runs,
            slots,
            seed.map(IntColumnData::as_max),
            true,
            check,
        )
        .map(|v| Some(IntColumnData::Max(v))),
    }
}

fn eval_i64_sum_chunk(
    values: &[i64],
    runs: &[SlabRun],
    slots: &[usize],
    first_seed: Option<&[i64]>,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<Vec<i64>>> {
    let width = slots.len();
    let mut acc = vec![0_i64; width];
    let mut out = Vec::with_capacity(runs.len() * width);
    for (idx, run) in runs.iter().enumerate() {
        if idx == 0
            && let Some(seed) = first_seed
        {
            for (&slot, &val) in slots.iter().zip(seed) {
                acc[slot] = val;
            }
        } else {
            acc.fill(0);
        }
        if !add_i64_cycles(
            &mut acc,
            &values[run.pos..run.pos + run.rows],
            width,
            0..width,
            check,
        )? {
            return Ok(None);
        }
        for &slot in slots {
            out.push(acc[slot]);
        }
    }
    Ok(Some(out))
}

fn add_i64_cycles(
    acc: &mut [i64],
    data: &[i64],
    width: usize,
    slot_range: Range<usize>,
    check: &impl Fn() -> Result<()>,
) -> Result<bool> {
    let block_rows = (BLOCK_ROWS / width).max(1) * width;
    for block in data.chunks(block_rows) {
        check()?;
        for cycle in block.chunks_exact(width) {
            for (cur, &val) in acc.iter_mut().zip(&cycle[slot_range.clone()]) {
                let Some(next) = cur.checked_add(val) else {
                    return Ok(false);
                };
                *cur = next;
            }
        }
    }
    Ok(true)
}

fn eval_i64_extreme_chunk(
    values: &[i64],
    runs: &[SlabRun],
    slots: &[usize],
    first_seed: Option<&[i64]>,
    is_max: bool,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<i64>> {
    let width = slots.len();
    let mut acc = vec![0_i64; width];
    let mut out = Vec::with_capacity(runs.len() * width);
    for (idx, run) in runs.iter().enumerate() {
        let slice = &values[run.pos..run.pos + run.rows];
        let start_offset = if idx == 0
            && let Some(seed) = first_seed
        {
            for (&slot, &val) in slots.iter().zip(seed) {
                acc[slot] = val;
            }
            0
        } else {
            acc.copy_from_slice(&slice[..width]);
            width
        };
        update_i64_extreme_cycles(
            &mut acc,
            &slice[start_offset..],
            width,
            0..width,
            is_max,
            check,
        )?;
        for &slot in slots {
            out.push(acc[slot]);
        }
    }
    Ok(out)
}

fn update_i64_extreme_cycles(
    acc: &mut [i64],
    data: &[i64],
    width: usize,
    slot_range: Range<usize>,
    is_max: bool,
    check: &impl Fn() -> Result<()>,
) -> Result<()> {
    let block_rows = (BLOCK_ROWS / width).max(1) * width;
    for block in data.chunks(block_rows) {
        check()?;
        for cycle in block.chunks_exact(width) {
            update_i64_extreme_slice(acc, &cycle[slot_range.clone()], is_max);
        }
    }
    Ok(())
}

fn update_i64_extreme_slice(acc: &mut [i64], values: &[i64], is_max: bool) {
    if is_max {
        for (cur, &val) in acc.iter_mut().zip(values) {
            if val > *cur {
                *cur = val;
            }
        }
    } else {
        for (cur, &val) in acc.iter_mut().zip(values) {
            if val < *cur {
                *cur = val;
            }
        }
    }
}

fn eval_count_chunk(
    runs: &[SlabRun],
    width: usize,
    first_seed: Option<&[u64]>,
) -> Option<Vec<u64>> {
    let mut out = Vec::with_capacity(runs.len() * width);
    for (idx, run) in runs.iter().enumerate() {
        let cycles = u64::try_from(run.rows / width).ok()?;
        if idx == 0
            && let Some(seed) = first_seed
        {
            for &prev in seed {
                out.push(prev.checked_add(cycles)?);
            }
        } else {
            out.resize(out.len() + width, cycles);
        }
    }
    Some(out)
}

struct SlotLaneWindow<'a> {
    run: SlabRun,
    slots: &'a [usize],
    slot_range: Range<usize>,
}

pub(super) fn eval_columns_slot_lane(
    record: &RecordBatch,
    specs: &[(usize, SlabColKind)],
    run: SlabRun,
    slots: &[usize],
    slot_range: Range<usize>,
    first_seed: Option<&[SlabColumnState]>,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<Vec<SlabColumnState>>> {
    let mut columns = Vec::with_capacity(specs.len());
    for (idx, &(col_index, kind)) in specs.iter().enumerate() {
        let seed = first_seed.map(|seeds| &seeds[idx]);
        let window = SlotLaneWindow {
            run,
            slots,
            slot_range: slot_range.clone(),
        };
        let Some(col) = eval_one_column_slot_lane(record, col_index, kind, window, seed, check)?
        else {
            return Ok(None);
        };
        columns.push(col);
    }
    Ok(Some(columns))
}

fn eval_one_column_slot_lane(
    record: &RecordBatch,
    col_index: usize,
    kind: SlabColKind,
    window: SlotLaneWindow<'_>,
    seed: Option<&SlabColumnState>,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<SlabColumnState>> {
    match kind {
        SlabColKind::Float(fkind) => {
            let values = record
                .column(col_index)
                .as_any()
                .downcast_ref::<Float64Array>()
                .expect("validated Float64 slab column")
                .values();
            let seed = seed.map(SlabColumnState::as_float);
            Ok(eval_float_slot_lane(
                fkind,
                values,
                window.run,
                window.slots,
                window.slot_range,
                seed,
                check,
            )?
            .map(SlabColumnState::Float))
        }
        SlabColKind::Int(ikind) => {
            let values = record
                .column(col_index)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("validated Int64 slab column")
                .values();
            let seed = seed.map(SlabColumnState::as_int);
            Ok(eval_int_slot_lane(
                ikind,
                values,
                window.run,
                window.slots,
                window.slot_range,
                seed,
                check,
            )?
            .map(SlabColumnState::Int))
        }
        SlabColKind::Count => {
            let seed = seed.map(SlabColumnState::as_count);
            Ok(
                eval_count_slot_lane(window.run, window.slots, window.slot_range, seed)
                    .map(SlabColumnState::Count),
            )
        }
    }
}

fn eval_float_slot_lane(
    kind: FloatColKind,
    values: &[f64],
    run: SlabRun,
    slots: &[usize],
    slot_range: Range<usize>,
    seed: Option<&FloatColumnData>,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<FloatColumnData>> {
    match kind {
        FloatColKind::Sum => eval_f64_sum_slot_lane(
            values,
            run,
            slots,
            slot_range,
            seed.map(FloatColumnData::as_sum),
            check,
        )
        .map(|v| Some(FloatColumnData::Sum(v))),
        FloatColKind::Avg => eval_f64_avg_slot_lane(values, run, slots, slot_range, seed, check),
        FloatColKind::Min => eval_f64_extreme_slot_lane(
            values,
            run,
            slots,
            slot_range,
            seed.map(FloatColumnData::as_min),
            false,
            check,
        )
        .map(|v| Some(FloatColumnData::Min(v))),
        FloatColKind::Max => eval_f64_extreme_slot_lane(
            values,
            run,
            slots,
            slot_range,
            seed.map(FloatColumnData::as_max),
            true,
            check,
        )
        .map(|v| Some(FloatColumnData::Max(v))),
    }
}

fn eval_f64_sum_slot_lane(
    values: &[f64],
    run: SlabRun,
    slots: &[usize],
    slot_range: Range<usize>,
    first_seed: Option<&[CompensatedSum]>,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<CompensatedSum>> {
    let width = slots.len();
    let lane_width = slot_range.len();
    let mut scratch = SoaScratch::new(lane_width);
    if let Some(seed) = first_seed {
        scratch.seed_range(slot_range.clone(), slots, seed);
    }
    scratch.add_cycles(
        &values[run.pos..run.pos + run.rows],
        width,
        slot_range,
        check,
    )?;
    let mut out = Vec::with_capacity(lane_width);
    for i in 0..lane_width {
        out.push(CompensatedSum {
            sum: scratch.sums[i],
            correction: scratch.corrs[i],
        });
    }
    Ok(out)
}

fn eval_f64_avg_slot_lane(
    values: &[f64],
    run: SlabRun,
    slots: &[usize],
    slot_range: Range<usize>,
    seed: Option<&FloatColumnData>,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<FloatColumnData>> {
    let (sum_seed, count_seed) = match seed {
        Some(FloatColumnData::Avg { sums, counts }) => {
            (Some(sums.as_slice()), Some(counts.as_slice()))
        }
        None => (None, None),
        _ => unreachable!(),
    };
    let Some(counts) = eval_count_slot_lane(run, slots, slot_range.clone(), count_seed) else {
        return Ok(None);
    };
    let sums = eval_f64_sum_slot_lane(values, run, slots, slot_range, sum_seed, check)?;
    Ok(Some(FloatColumnData::Avg { sums, counts }))
}

fn seed_slice_range<T: Copy>(
    dst: &mut [T],
    slot_range: &Range<usize>,
    slots: &[usize],
    seed: &[T],
) {
    for (&slot, &val) in slots.iter().zip(seed) {
        if slot_range.contains(&slot) {
            dst[slot - slot_range.start] = val;
        }
    }
}

fn eval_f64_extreme_slot_lane(
    values: &[f64],
    run: SlabRun,
    slots: &[usize],
    slot_range: Range<usize>,
    first_seed: Option<&[f64]>,
    is_max: bool,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<f64>> {
    let width = slots.len();
    let slice = &values[run.pos..run.pos + run.rows];
    let mut acc = vec![0.0_f64; slot_range.len()];
    let start_offset = if let Some(seed) = first_seed {
        seed_slice_range(&mut acc, &slot_range, slots, seed);
        0
    } else {
        acc.copy_from_slice(&slice[slot_range.clone()]);
        width
    };
    update_f64_extreme_cycles(
        &mut acc,
        &slice[start_offset..],
        width,
        slot_range,
        is_max,
        check,
    )?;
    Ok(acc)
}

fn eval_int_slot_lane(
    kind: IntColKind,
    values: &[i64],
    run: SlabRun,
    slots: &[usize],
    slot_range: Range<usize>,
    seed: Option<&IntColumnData>,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<IntColumnData>> {
    match kind {
        IntColKind::Sum => eval_i64_sum_slot_lane(
            values,
            run,
            slots,
            slot_range,
            seed.map(IntColumnData::as_sum),
            check,
        )
        .map(|v| v.map(IntColumnData::Sum)),
        IntColKind::Min => eval_i64_extreme_slot_lane(
            values,
            run,
            slots,
            slot_range,
            seed.map(IntColumnData::as_min),
            false,
            check,
        )
        .map(|v| Some(IntColumnData::Min(v))),
        IntColKind::Max => eval_i64_extreme_slot_lane(
            values,
            run,
            slots,
            slot_range,
            seed.map(IntColumnData::as_max),
            true,
            check,
        )
        .map(|v| Some(IntColumnData::Max(v))),
    }
}

fn eval_i64_sum_slot_lane(
    values: &[i64],
    run: SlabRun,
    slots: &[usize],
    slot_range: Range<usize>,
    first_seed: Option<&[i64]>,
    check: &impl Fn() -> Result<()>,
) -> Result<Option<Vec<i64>>> {
    let width = slots.len();
    let mut acc = vec![0_i64; slot_range.len()];
    if let Some(seed) = first_seed {
        seed_slice_range(&mut acc, &slot_range, slots, seed);
    }
    if !add_i64_cycles(
        &mut acc,
        &values[run.pos..run.pos + run.rows],
        width,
        slot_range,
        check,
    )? {
        return Ok(None);
    }
    Ok(Some(acc))
}

fn eval_i64_extreme_slot_lane(
    values: &[i64],
    run: SlabRun,
    slots: &[usize],
    slot_range: Range<usize>,
    first_seed: Option<&[i64]>,
    is_max: bool,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<i64>> {
    let width = slots.len();
    let slice = &values[run.pos..run.pos + run.rows];
    let mut acc = vec![0_i64; slot_range.len()];
    let start_offset = if let Some(seed) = first_seed {
        seed_slice_range(&mut acc, &slot_range, slots, seed);
        0
    } else {
        acc.copy_from_slice(&slice[slot_range.clone()]);
        width
    };
    update_i64_extreme_cycles(
        &mut acc,
        &slice[start_offset..],
        width,
        slot_range,
        is_max,
        check,
    )?;
    Ok(acc)
}

fn eval_count_slot_lane(
    run: SlabRun,
    slots: &[usize],
    slot_range: Range<usize>,
    first_seed: Option<&[u64]>,
) -> Option<Vec<u64>> {
    let width = slots.len();
    let cycles = u64::try_from(run.rows / width).ok()?;
    let mut out = vec![0_u64; slot_range.len()];
    if let Some(seed) = first_seed {
        seed_slice_range(&mut out, &slot_range, slots, seed);
        for val in &mut out {
            *val = val.checked_add(cycles)?;
        }
    } else {
        out.fill(cycles);
    }
    Some(out)
}
