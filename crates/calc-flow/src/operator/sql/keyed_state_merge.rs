//! Compiled per-aggregate typed merge kernels and fast restore evaluation for
//! compact SQL `KeyedState`.

use super::{
    AggregateFunctionExpr, AggregateState, ArrayRef, PartialGroups, Result, ScalarValue, State,
    Transaction,
    columns::{FloatColumn, SignedColumn, StateColumn, UnsignedColumn},
};
use crate::operator::keyed::GroupId;
use datafusion::arrow::{
    array::{
        Array, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
        Int64Array, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    },
    datatypes::DataType,
};

#[derive(Clone, Copy)]
pub(super) enum SignedKind {
    I8,
    I16,
    I32,
    I64,
}

#[derive(Clone, Copy)]
pub(super) enum UnsignedKind {
    U8,
    U16,
    U32,
    U64,
}

#[derive(Clone, Copy)]
pub(super) enum FloatKind {
    F32,
    F64,
}

#[derive(Clone, Copy)]
pub(super) enum IntKind {
    Signed(SignedKind),
    Unsigned(UnsignedKind),
}

#[derive(Clone, Copy)]
pub(super) enum PrimKind {
    Int(IntKind),
    Float(FloatKind),
    Bool,
}

#[derive(Clone, Copy)]
pub(super) enum BitOpKind {
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy)]
pub(super) enum AvgSumKind {
    Float64,
    Float32,
    Int64,
    UInt64,
}

#[derive(Clone, Copy)]
pub(super) enum SumIntKind {
    Int64,
    UInt64,
}

#[derive(Clone, Copy)]
pub(super) enum MergeKernel {
    Sequential,
    DirectCountI64,
    MinMax { is_max: bool, kind: PrimKind },
    BitOp { op: BitOpKind, kind: IntKind },
    AvgNumeric { sum_kind: AvgSumKind },
    SumInt { kind: SumIntKind },
    Fallback,
}

pub(super) fn compile_merge_kernel(
    expression: &AggregateFunctionExpr,
    is_sequential: bool,
) -> MergeKernel {
    if is_sequential {
        return MergeKernel::Sequential;
    }
    if expression.is_distinct() || !expression.order_bys().is_empty() {
        return MergeKernel::Fallback;
    }
    let Ok(fields) = expression.state_fields() else {
        return MergeKernel::Fallback;
    };
    let field = expression.field();
    let result_dt = field.data_type();
    compile_named_kernel(expression.fun().name(), &fields, result_dt)
}

fn compile_named_kernel(
    name: &str,
    fields: &[datafusion::arrow::datatypes::FieldRef],
    result_dt: &DataType,
) -> MergeKernel {
    match name {
        "count" => compile_count_kernel(fields, result_dt),
        "min" => compile_minmax_kernel(fields, result_dt, false),
        "max" => compile_minmax_kernel(fields, result_dt, true),
        "avg" => compile_avg_kernel(fields, result_dt),
        "sum" => compile_sum_kernel(fields, result_dt),
        other => compile_bitop_named(other, fields, result_dt),
    }
}

fn compile_bitop_named(
    name: &str,
    fields: &[datafusion::arrow::datatypes::FieldRef],
    result_dt: &DataType,
) -> MergeKernel {
    let op = match name {
        "bit_and" => BitOpKind::And,
        "bit_or" => BitOpKind::Or,
        "bit_xor" => BitOpKind::Xor,
        _ => return MergeKernel::Fallback,
    };
    compile_bitop_kernel(fields, result_dt, op)
}

fn compile_count_kernel(
    fields: &[datafusion::arrow::datatypes::FieldRef],
    result_dt: &DataType,
) -> MergeKernel {
    if fields.len() == 1
        && fields[0].data_type() == &DataType::Int64
        && result_dt == &DataType::Int64
    {
        MergeKernel::DirectCountI64
    } else {
        MergeKernel::Fallback
    }
}

fn classify_signed(dt: &DataType) -> Option<SignedKind> {
    match dt {
        DataType::Int8 => Some(SignedKind::I8),
        DataType::Int16 => Some(SignedKind::I16),
        DataType::Int32 => Some(SignedKind::I32),
        DataType::Int64 => Some(SignedKind::I64),
        _ => None,
    }
}

fn classify_unsigned(dt: &DataType) -> Option<UnsignedKind> {
    match dt {
        DataType::UInt8 => Some(UnsignedKind::U8),
        DataType::UInt16 => Some(UnsignedKind::U16),
        DataType::UInt32 => Some(UnsignedKind::U32),
        DataType::UInt64 => Some(UnsignedKind::U64),
        _ => None,
    }
}

fn classify_int(dt: &DataType) -> Option<IntKind> {
    classify_signed(dt)
        .map(IntKind::Signed)
        .or_else(|| classify_unsigned(dt).map(IntKind::Unsigned))
}

fn classify_prim(dt: &DataType) -> Option<PrimKind> {
    if let Some(int_kind) = classify_int(dt) {
        return Some(PrimKind::Int(int_kind));
    }
    match dt {
        DataType::Float32 => Some(PrimKind::Float(FloatKind::F32)),
        DataType::Float64 => Some(PrimKind::Float(FloatKind::F64)),
        DataType::Boolean => Some(PrimKind::Bool),
        _ => None,
    }
}

fn compile_minmax_kernel(
    fields: &[datafusion::arrow::datatypes::FieldRef],
    result_dt: &DataType,
    is_max: bool,
) -> MergeKernel {
    if fields.len() != 1 || fields[0].data_type() != result_dt {
        return MergeKernel::Fallback;
    }
    classify_prim(result_dt).map_or(MergeKernel::Fallback, |kind| MergeKernel::MinMax {
        is_max,
        kind,
    })
}

fn compile_bitop_kernel(
    fields: &[datafusion::arrow::datatypes::FieldRef],
    result_dt: &DataType,
    op: BitOpKind,
) -> MergeKernel {
    if fields.len() != 1 || fields[0].data_type() != result_dt {
        return MergeKernel::Fallback;
    }
    classify_int(result_dt).map_or(MergeKernel::Fallback, |kind| MergeKernel::BitOp {
        op,
        kind,
    })
}

fn classify_avg_sum_kind(dt: &DataType) -> Option<AvgSumKind> {
    match dt {
        DataType::Float64 => Some(AvgSumKind::Float64),
        DataType::Float32 => Some(AvgSumKind::Float32),
        DataType::Int64 => Some(AvgSumKind::Int64),
        DataType::UInt64 => Some(AvgSumKind::UInt64),
        _ => None,
    }
}

fn compile_avg_kernel(
    fields: &[datafusion::arrow::datatypes::FieldRef],
    result_dt: &DataType,
) -> MergeKernel {
    if fields.len() != 2
        || fields[0].data_type() != &DataType::UInt64
        || result_dt != &DataType::Float64
    {
        return MergeKernel::Fallback;
    }
    classify_avg_sum_kind(fields[1].data_type()).map_or(MergeKernel::Fallback, |sum_kind| {
        MergeKernel::AvgNumeric { sum_kind }
    })
}

fn compile_sum_kernel(
    fields: &[datafusion::arrow::datatypes::FieldRef],
    result_dt: &DataType,
) -> MergeKernel {
    if fields.len() != 1 || fields[0].data_type() != result_dt {
        return MergeKernel::Fallback;
    }
    match result_dt {
        DataType::Int64 => MergeKernel::SumInt {
            kind: SumIntKind::Int64,
        },
        DataType::UInt64 => MergeKernel::SumInt {
            kind: SumIntKind::UInt64,
        },
        _ => MergeKernel::Fallback,
    }
}

pub(super) struct MergeSliceCtx<'a> {
    pub(super) partial: &'a PartialGroups,
    pub(super) expression: &'a AggregateFunctionExpr,
    pub(super) index: usize,
    pub(super) arrays: &'a [ArrayRef],
    pub(super) slots: &'a [usize],
    pub(super) rank_start: usize,
    pub(super) name: &'a str,
}

pub(super) fn merge_chunk(
    state: &mut State,
    kernel: MergeKernel,
    ctx: &MergeSliceCtx<'_>,
) -> Result<()> {
    match kernel {
        MergeKernel::Sequential => merge_sequential_chunk(state, ctx),
        MergeKernel::DirectCountI64 => merge_direct_count_chunk(state, ctx),
        MergeKernel::MinMax { is_max, kind } => merge_minmax_chunk(state, is_max, kind, ctx),
        MergeKernel::BitOp { op, kind } => merge_bitop_chunk(state, op, kind, ctx),
        MergeKernel::AvgNumeric { sum_kind } => merge_avg_chunk(state, sum_kind, ctx),
        MergeKernel::SumInt { kind } => merge_sum_int_chunk(state, kind, ctx),
        MergeKernel::Fallback => merge_fallback_chunk(state, ctx),
    }
}

fn merge_fallback_chunk(state: &mut State, ctx: &MergeSliceCtx<'_>) -> Result<()> {
    for (offset, &slot) in ctx.slots.iter().enumerate() {
        let group = GroupId::new(slot)?;
        Transaction::merge_accumulator_rank(
            state,
            ctx.expression,
            ctx.index,
            group,
            ctx.arrays,
            ctx.rank_start + offset,
            ctx.name,
        )?;
    }
    Ok(())
}

fn merge_sequential_chunk(state: &mut State, ctx: &MergeSliceCtx<'_>) -> Result<()> {
    if ctx.arrays.iter().all(Array::is_empty) {
        return Ok(());
    }
    if !ctx.partial.accumulators[ctx.index].ordered_last()
        && try_merge_sequential_slice(
            &mut state.aggregates[ctx.index],
            ctx.arrays,
            ctx.slots,
            ctx.rank_start,
        )
    {
        return Ok(());
    }
    for (offset, &slot) in ctx.slots.iter().enumerate() {
        let group = GroupId::new(slot)?;
        Transaction::merge_sequential_rank_fallback(
            state,
            ctx.partial,
            ctx.index,
            group,
            ctx.arrays,
            ctx.rank_start + offset,
            ctx.name,
        )?;
    }
    Ok(())
}

fn try_merge_sequential_slice(
    agg: &mut AggregateState,
    arrays: &[ArrayRef],
    slots: &[usize],
    rank_start: usize,
) -> bool {
    match arrays {
        [arr] => try_copy_single_sequential(agg, arr, slots, rank_start),
        [cnt_arr, sum_arr] => try_copy_avg_f64_sequential(agg, cnt_arr, sum_arr, slots, rank_start),
        _ => false,
    }
}

fn copy_typed_slice<T: Copy>(
    st: &mut [Option<T>],
    res: &mut [Option<T>],
    init: &mut [bool],
    slots: &[usize],
    rank_start: usize,
    read: impl Fn(usize) -> Option<T>,
) {
    for (offset, &slot) in slots.iter().enumerate() {
        let val = read(rank_start + offset);
        st[slot] = val;
        res[slot] = val;
        init[slot] = true;
    }
}

fn try_copy_typed_array<T: Copy, A: Array + 'static>(
    st: &mut [Option<T>],
    res: &mut [Option<T>],
    init: &mut [bool],
    arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    read_val: fn(&A, usize) -> T,
) -> bool {
    let Some(vals) = arr.as_any().downcast_ref::<A>() else {
        return false;
    };
    copy_typed_slice(st, res, init, slots, rank_start, |r| {
        vals.is_valid(r).then(|| read_val(vals, r))
    });
    true
}

fn try_copy_single_sequential(
    agg: &mut AggregateState,
    arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
) -> bool {
    match (agg.states.as_mut_slice(), &mut agg.result) {
        ([StateColumn::Float(FloatColumn::F64(st))], StateColumn::Float(FloatColumn::F64(res))) => {
            try_copy_typed_array::<f64, Float64Array>(
                st,
                res,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                Float64Array::value,
            )
        }
        ([StateColumn::Float(FloatColumn::F32(st))], StateColumn::Float(FloatColumn::F32(res))) => {
            try_copy_typed_array::<f32, Float32Array>(
                st,
                res,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                Float32Array::value,
            )
        }
        (
            [StateColumn::Signed(SignedColumn::I64(st))],
            StateColumn::Signed(SignedColumn::I64(res)),
        ) => try_copy_typed_array::<i64, Int64Array>(
            st,
            res,
            &mut agg.initialized,
            arr,
            slots,
            rank_start,
            Int64Array::value,
        ),
        (
            [StateColumn::Unsigned(UnsignedColumn::U64(st))],
            StateColumn::Unsigned(UnsignedColumn::U64(res)),
        ) => try_copy_typed_array::<u64, UInt64Array>(
            st,
            res,
            &mut agg.initialized,
            arr,
            slots,
            rank_start,
            UInt64Array::value,
        ),
        _ => false,
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "AVG(Float64) divides Float64 sum by UInt64 count per DataFusion semantics"
)]
fn try_copy_avg_f64_sequential(
    agg: &mut AggregateState,
    cnt_arr: &ArrayRef,
    sum_arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
) -> bool {
    let (
        [
            StateColumn::Unsigned(UnsignedColumn::U64(cnt_st)),
            StateColumn::Float(FloatColumn::F64(sum_st)),
        ],
        StateColumn::Float(FloatColumn::F64(res)),
        Some(cnts),
        Some(sums),
    ) = (
        agg.states.as_mut_slice(),
        &mut agg.result,
        cnt_arr.as_any().downcast_ref::<UInt64Array>(),
        sum_arr.as_any().downcast_ref::<Float64Array>(),
    )
    else {
        return false;
    };
    for (offset, &slot) in slots.iter().enumerate() {
        let rank = rank_start + offset;
        let cnt = cnts.is_valid(rank).then(|| cnts.value(rank));
        let sum = sums.is_valid(rank).then(|| sums.value(rank));
        cnt_st[slot] = cnt;
        sum_st[slot] = sum;
        res[slot] = match (cnt, sum) {
            (Some(c), Some(s)) if c != 0 => Some(s / c as f64),
            _ => None,
        };
        agg.initialized[slot] = true;
    }
    true
}

fn apply_direct_count_slot(
    st: &mut [Option<i64>],
    res: &mut [Option<i64>],
    init: &mut [bool],
    deltas: &Int64Array,
    slot: usize,
    rank: usize,
) -> bool {
    if rank >= deltas.len() || !deltas.is_valid(rank) {
        return false;
    }
    let base = if init[slot] { st[slot].unwrap_or(0) } else { 0 };
    let Some(total) = base.checked_add(deltas.value(rank)) else {
        return false;
    };
    st[slot] = Some(total);
    res[slot] = Some(total);
    init[slot] = true;
    true
}

fn merge_direct_count_chunk(state: &mut State, ctx: &MergeSliceCtx<'_>) -> Result<()> {
    let [arr] = ctx.arrays else {
        return merge_fallback_chunk(state, ctx);
    };
    let Some(deltas) = arr.as_any().downcast_ref::<Int64Array>() else {
        return merge_fallback_chunk(state, ctx);
    };
    let mut fallbacks = Vec::new();
    {
        let agg = &mut state.aggregates[ctx.index];
        let (
            [StateColumn::Signed(SignedColumn::I64(st))],
            StateColumn::Signed(SignedColumn::I64(res)),
        ) = (agg.states.as_mut_slice(), &mut agg.result)
        else {
            return merge_fallback_chunk(state, ctx);
        };
        for (offset, &slot) in ctx.slots.iter().enumerate() {
            let rank = ctx.rank_start + offset;
            if !apply_direct_count_slot(st, res, &mut agg.initialized, deltas, slot, rank) {
                fallbacks.push((slot, rank));
            }
        }
    }
    run_rank_fallbacks(state, ctx, &fallbacks)
}

fn run_rank_fallbacks(
    state: &mut State,
    ctx: &MergeSliceCtx<'_>,
    fallbacks: &[(usize, usize)],
) -> Result<()> {
    for &(slot, rank) in fallbacks {
        let group = GroupId::new(slot)?;
        Transaction::merge_accumulator_rank(
            state,
            ctx.expression,
            ctx.index,
            group,
            ctx.arrays,
            rank,
            ctx.name,
        )?;
    }
    Ok(())
}

fn merge_slot_combine<T: Copy>(
    st: &mut [Option<T>],
    res: &mut [Option<T>],
    init: &mut [bool],
    slots: &[usize],
    rank_start: usize,
    read: impl Fn(usize) -> Option<T>,
    combine: impl Fn(T, T) -> T,
) {
    for (offset, &slot) in slots.iter().enumerate() {
        let incoming = read(rank_start + offset);
        match (init[slot], st[slot], incoming) {
            (true, Some(prev), Some(val)) => {
                let next = combine(prev, val);
                st[slot] = Some(next);
                res[slot] = Some(next);
            }
            (_, _, Some(val)) => {
                st[slot] = Some(val);
                res[slot] = Some(val);
                init[slot] = true;
            }
            (false, _, None) => {
                st[slot] = None;
                res[slot] = None;
                init[slot] = true;
            }
            (true, _, None) => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn merge_ord_minmax<T, A>(
    st: &mut [Option<T>],
    res: &mut [Option<T>],
    init: &mut [bool],
    arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    is_max: bool,
    read_val: impl Fn(&A, usize) -> T,
) -> bool
where
    T: Copy + Ord,
    A: Array + 'static,
{
    let Some(vals) = arr.as_any().downcast_ref::<A>() else {
        return false;
    };
    merge_slot_combine(
        st,
        res,
        init,
        slots,
        rank_start,
        |r| (r < vals.len() && vals.is_valid(r)).then(|| read_val(vals, r)),
        |a, b| if is_max { a.max(b) } else { a.min(b) },
    );
    true
}

fn merge_minmax_chunk(
    state: &mut State,
    is_max: bool,
    kind: PrimKind,
    ctx: &MergeSliceCtx<'_>,
) -> Result<()> {
    let [arr] = ctx.arrays else {
        return merge_fallback_chunk(state, ctx);
    };
    if arr.is_empty() {
        return Ok(());
    }
    let agg = &mut state.aggregates[ctx.index];
    let ok = match kind {
        PrimKind::Int(int_kind) => {
            merge_int_minmax(agg, int_kind, arr, ctx.slots, ctx.rank_start, is_max)
        }
        PrimKind::Float(float_kind) => {
            merge_float_minmax(agg, float_kind, arr, ctx.slots, ctx.rank_start, is_max)
        }
        PrimKind::Bool => merge_bool_minmax(agg, arr, ctx.slots, ctx.rank_start, is_max),
    };
    if ok {
        Ok(())
    } else {
        merge_fallback_chunk(state, ctx)
    }
}

fn merge_int_minmax(
    agg: &mut AggregateState,
    kind: IntKind,
    arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    is_max: bool,
) -> bool {
    match kind {
        IntKind::Signed(sk) => merge_signed_minmax(agg, sk, arr, slots, rank_start, is_max),
        IntKind::Unsigned(uk) => merge_unsigned_minmax(agg, uk, arr, slots, rank_start, is_max),
    }
}

fn merge_signed_minmax(
    agg: &mut AggregateState,
    kind: SignedKind,
    arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    is_max: bool,
) -> bool {
    let ([StateColumn::Signed(st)], StateColumn::Signed(res)) =
        (agg.states.as_mut_slice(), &mut agg.result)
    else {
        return false;
    };
    match (kind, st, res) {
        (SignedKind::I8, SignedColumn::I8(s), SignedColumn::I8(r)) => {
            merge_ord_minmax::<i8, Int8Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                is_max,
                Int8Array::value,
            )
        }
        (SignedKind::I16, SignedColumn::I16(s), SignedColumn::I16(r)) => {
            merge_ord_minmax::<i16, Int16Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                is_max,
                Int16Array::value,
            )
        }
        (SignedKind::I32, SignedColumn::I32(s), SignedColumn::I32(r)) => {
            merge_ord_minmax::<i32, Int32Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                is_max,
                Int32Array::value,
            )
        }
        (SignedKind::I64, SignedColumn::I64(s), SignedColumn::I64(r)) => {
            merge_ord_minmax::<i64, Int64Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                is_max,
                Int64Array::value,
            )
        }
        _ => false,
    }
}

fn merge_unsigned_minmax(
    agg: &mut AggregateState,
    kind: UnsignedKind,
    arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    is_max: bool,
) -> bool {
    let ([StateColumn::Unsigned(st)], StateColumn::Unsigned(res)) =
        (agg.states.as_mut_slice(), &mut agg.result)
    else {
        return false;
    };
    match (kind, st, res) {
        (UnsignedKind::U8, UnsignedColumn::U8(s), UnsignedColumn::U8(r)) => {
            merge_ord_minmax::<u8, UInt8Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                is_max,
                UInt8Array::value,
            )
        }
        (UnsignedKind::U16, UnsignedColumn::U16(s), UnsignedColumn::U16(r)) => {
            merge_ord_minmax::<u16, UInt16Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                is_max,
                UInt16Array::value,
            )
        }
        (UnsignedKind::U32, UnsignedColumn::U32(s), UnsignedColumn::U32(r)) => {
            merge_ord_minmax::<u32, UInt32Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                is_max,
                UInt32Array::value,
            )
        }
        (UnsignedKind::U64, UnsignedColumn::U64(s), UnsignedColumn::U64(r)) => {
            merge_ord_minmax::<u64, UInt64Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                is_max,
                UInt64Array::value,
            )
        }
        _ => false,
    }
}

fn combine_f32_extreme(a: f32, b: f32, is_max: bool) -> f32 {
    let take_b = if is_max {
        b.total_cmp(&a).is_gt()
    } else {
        b.total_cmp(&a).is_lt()
    };
    if take_b { b } else { a }
}

fn combine_f64_extreme(a: f64, b: f64, is_max: bool) -> f64 {
    let take_b = if is_max {
        b.total_cmp(&a).is_gt()
    } else {
        b.total_cmp(&a).is_lt()
    };
    if take_b { b } else { a }
}

#[allow(clippy::too_many_arguments)]
fn merge_typed_combine<T: Copy, A: Array + 'static>(
    st: &mut [Option<T>],
    res: &mut [Option<T>],
    init: &mut [bool],
    arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    read_val: fn(&A, usize) -> T,
    combine: impl Fn(T, T) -> T,
) -> bool {
    let Some(vals) = arr.as_any().downcast_ref::<A>() else {
        return false;
    };
    merge_slot_combine(
        st,
        res,
        init,
        slots,
        rank_start,
        |idx| (idx < vals.len() && vals.is_valid(idx)).then(|| read_val(vals, idx)),
        combine,
    );
    true
}

fn merge_float_minmax(
    agg: &mut AggregateState,
    kind: FloatKind,
    arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    is_max: bool,
) -> bool {
    let ([StateColumn::Float(st)], StateColumn::Float(res)) =
        (agg.states.as_mut_slice(), &mut agg.result)
    else {
        return false;
    };
    match (kind, st, res) {
        (FloatKind::F32, FloatColumn::F32(s), FloatColumn::F32(r)) => {
            merge_typed_combine::<f32, Float32Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                Float32Array::value,
                |a, b| combine_f32_extreme(a, b, is_max),
            )
        }
        (FloatKind::F64, FloatColumn::F64(s), FloatColumn::F64(r)) => {
            merge_typed_combine::<f64, Float64Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                Float64Array::value,
                |a, b| combine_f64_extreme(a, b, is_max),
            )
        }
        _ => false,
    }
}

fn merge_bool_minmax(
    agg: &mut AggregateState,
    arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    is_max: bool,
) -> bool {
    let ([StateColumn::Boolean(s)], StateColumn::Boolean(r)) =
        (agg.states.as_mut_slice(), &mut agg.result)
    else {
        return false;
    };
    merge_ord_minmax::<bool, BooleanArray>(
        s,
        r,
        &mut agg.initialized,
        arr,
        slots,
        rank_start,
        is_max,
        BooleanArray::value,
    )
}

fn apply_bitop<T>(a: T, b: T, op: BitOpKind) -> T
where
    T: std::ops::BitAnd<Output = T> + std::ops::BitOr<Output = T> + std::ops::BitXor<Output = T>,
{
    match op {
        BitOpKind::And => a & b,
        BitOpKind::Or => a | b,
        BitOpKind::Xor => a ^ b,
    }
}

#[allow(clippy::too_many_arguments)]
fn merge_int_bitop_typed<T, A>(
    st: &mut [Option<T>],
    res: &mut [Option<T>],
    init: &mut [bool],
    arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    op: BitOpKind,
    read_val: impl Fn(&A, usize) -> T,
) -> bool
where
    T: Copy
        + std::ops::BitAnd<Output = T>
        + std::ops::BitOr<Output = T>
        + std::ops::BitXor<Output = T>,
    A: Array + 'static,
{
    let Some(vals) = arr.as_any().downcast_ref::<A>() else {
        return false;
    };
    merge_slot_combine(
        st,
        res,
        init,
        slots,
        rank_start,
        |r| (r < vals.len() && vals.is_valid(r)).then(|| read_val(vals, r)),
        |a, b| apply_bitop(a, b, op),
    );
    true
}

fn merge_bitop_chunk(
    state: &mut State,
    op: BitOpKind,
    kind: IntKind,
    ctx: &MergeSliceCtx<'_>,
) -> Result<()> {
    let [arr] = ctx.arrays else {
        return merge_fallback_chunk(state, ctx);
    };
    if arr.is_empty() {
        return Ok(());
    }
    let agg = &mut state.aggregates[ctx.index];
    let ok = match kind {
        IntKind::Signed(sk) => merge_signed_bitop(agg, sk, arr, ctx.slots, ctx.rank_start, op),
        IntKind::Unsigned(uk) => merge_unsigned_bitop(agg, uk, arr, ctx.slots, ctx.rank_start, op),
    };
    if ok {
        Ok(())
    } else {
        merge_fallback_chunk(state, ctx)
    }
}

fn merge_signed_bitop(
    agg: &mut AggregateState,
    kind: SignedKind,
    arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    op: BitOpKind,
) -> bool {
    let ([StateColumn::Signed(st)], StateColumn::Signed(res)) =
        (agg.states.as_mut_slice(), &mut agg.result)
    else {
        return false;
    };
    match (kind, st, res) {
        (SignedKind::I8, SignedColumn::I8(s), SignedColumn::I8(r)) => {
            merge_int_bitop_typed::<i8, Int8Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                op,
                Int8Array::value,
            )
        }
        (SignedKind::I16, SignedColumn::I16(s), SignedColumn::I16(r)) => {
            merge_int_bitop_typed::<i16, Int16Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                op,
                Int16Array::value,
            )
        }
        (SignedKind::I32, SignedColumn::I32(s), SignedColumn::I32(r)) => {
            merge_int_bitop_typed::<i32, Int32Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                op,
                Int32Array::value,
            )
        }
        (SignedKind::I64, SignedColumn::I64(s), SignedColumn::I64(r)) => {
            merge_int_bitop_typed::<i64, Int64Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                op,
                Int64Array::value,
            )
        }
        _ => false,
    }
}

fn merge_unsigned_bitop(
    agg: &mut AggregateState,
    kind: UnsignedKind,
    arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    op: BitOpKind,
) -> bool {
    let ([StateColumn::Unsigned(st)], StateColumn::Unsigned(res)) =
        (agg.states.as_mut_slice(), &mut agg.result)
    else {
        return false;
    };
    match (kind, st, res) {
        (UnsignedKind::U8, UnsignedColumn::U8(s), UnsignedColumn::U8(r)) => {
            merge_int_bitop_typed::<u8, UInt8Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                op,
                UInt8Array::value,
            )
        }
        (UnsignedKind::U16, UnsignedColumn::U16(s), UnsignedColumn::U16(r)) => {
            merge_int_bitop_typed::<u16, UInt16Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                op,
                UInt16Array::value,
            )
        }
        (UnsignedKind::U32, UnsignedColumn::U32(s), UnsignedColumn::U32(r)) => {
            merge_int_bitop_typed::<u32, UInt32Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                op,
                UInt32Array::value,
            )
        }
        (UnsignedKind::U64, UnsignedColumn::U64(s), UnsignedColumn::U64(r)) => {
            merge_int_bitop_typed::<u64, UInt64Array>(
                s,
                r,
                &mut agg.initialized,
                arr,
                slots,
                rank_start,
                op,
                UInt64Array::value,
            )
        }
        _ => false,
    }
}

fn merge_sum_int_chunk(state: &mut State, kind: SumIntKind, ctx: &MergeSliceCtx<'_>) -> Result<()> {
    let [arr] = ctx.arrays else {
        return merge_fallback_chunk(state, ctx);
    };
    if arr.is_empty() {
        return Ok(());
    }
    let agg = &mut state.aggregates[ctx.index];
    let ok = match (kind, agg.states.as_mut_slice(), &mut agg.result) {
        (
            SumIntKind::Int64,
            [StateColumn::Signed(SignedColumn::I64(s))],
            StateColumn::Signed(SignedColumn::I64(r)),
        ) => merge_typed_combine::<i64, Int64Array>(
            s,
            r,
            &mut agg.initialized,
            arr,
            ctx.slots,
            ctx.rank_start,
            Int64Array::value,
            i64::wrapping_add,
        ),
        (
            SumIntKind::UInt64,
            [StateColumn::Unsigned(UnsignedColumn::U64(s))],
            StateColumn::Unsigned(UnsignedColumn::U64(r)),
        ) => merge_typed_combine::<u64, UInt64Array>(
            s,
            r,
            &mut agg.initialized,
            arr,
            ctx.slots,
            ctx.rank_start,
            UInt64Array::value,
            u64::wrapping_add,
        ),
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        merge_fallback_chunk(state, ctx)
    }
}

fn merge_avg_chunk(state: &mut State, sum_kind: AvgSumKind, ctx: &MergeSliceCtx<'_>) -> Result<()> {
    let [cnt_arr, sum_arr] = ctx.arrays else {
        return merge_fallback_chunk(state, ctx);
    };
    if cnt_arr.is_empty() || sum_arr.is_empty() {
        return Ok(());
    }
    let Some(cnts) = cnt_arr.as_any().downcast_ref::<UInt64Array>() else {
        return merge_fallback_chunk(state, ctx);
    };
    let mut fallbacks = Vec::new();
    let handled = {
        let agg = &mut state.aggregates[ctx.index];
        match sum_kind {
            AvgSumKind::Float64 => merge_avg_f64(
                agg,
                cnts,
                sum_arr,
                ctx.slots,
                ctx.rank_start,
                &mut fallbacks,
            ),
            AvgSumKind::Float32 => merge_avg_f32(
                agg,
                cnts,
                sum_arr,
                ctx.slots,
                ctx.rank_start,
                &mut fallbacks,
            ),
            AvgSumKind::Int64 => merge_avg_i64(
                agg,
                cnts,
                sum_arr,
                ctx.slots,
                ctx.rank_start,
                &mut fallbacks,
            ),
            AvgSumKind::UInt64 => merge_avg_u64(
                agg,
                cnts,
                sum_arr,
                ctx.slots,
                ctx.rank_start,
                &mut fallbacks,
            ),
        }
    };
    if !handled {
        return merge_fallback_chunk(state, ctx);
    }
    run_rank_fallbacks(state, ctx, &fallbacks)
}

fn combine_optional_sum<T: Copy>(
    prev: Option<T>,
    incoming: Option<T>,
    add: &impl Fn(T, T) -> Option<T>,
) -> std::result::Result<Option<T>, ()> {
    match (prev, incoming) {
        (Some(a), Some(b)) => add(a, b).map(Some).ok_or(()),
        (Some(a), None) => Ok(Some(a)),
        (None, Some(b)) => Ok(Some(b)),
        (None, None) => Ok(None),
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "AVG divides numeric sum by UInt64 count per DataFusion semantics"
)]
fn avg_slot_result<T: Copy>(
    total_cnt: u64,
    total_sum: Option<T>,
    to_f64: &impl Fn(T) -> f64,
) -> Option<f64> {
    (total_cnt != 0)
        .then(|| total_sum.map(|s| to_f64(s) / total_cnt as f64))
        .flatten()
}

#[allow(clippy::too_many_arguments)]
fn merge_avg_one_slot<T: Copy>(
    cnt_st: &mut [Option<u64>],
    sum_st: &mut [Option<T>],
    res: &mut [Option<f64>],
    init: &mut [bool],
    slot: usize,
    in_cnt: u64,
    in_sum: Option<T>,
    add_sum: &impl Fn(T, T) -> Option<T>,
    to_f64: &impl Fn(T) -> f64,
) -> bool {
    if in_cnt > 0 && in_sum.is_none() {
        return false;
    }
    let prev_cnt = if init[slot] {
        cnt_st[slot].unwrap_or(0)
    } else {
        0
    };
    let prev_sum = if init[slot] { sum_st[slot] } else { None };
    let Some(total_cnt) = prev_cnt.checked_add(in_cnt) else {
        return false;
    };
    let Ok(total_sum) = combine_optional_sum(prev_sum, in_sum, add_sum) else {
        return false;
    };
    cnt_st[slot] = Some(total_cnt);
    sum_st[slot] = total_sum;
    res[slot] = avg_slot_result(total_cnt, total_sum, to_f64);
    init[slot] = true;
    true
}

#[allow(clippy::too_many_arguments)]
fn merge_avg_typed<T: Copy>(
    cnt_st: &mut [Option<u64>],
    sum_st: &mut [Option<T>],
    res: &mut [Option<f64>],
    init: &mut [bool],
    cnts: &UInt64Array,
    slots: &[usize],
    rank_start: usize,
    read_sum: impl Fn(usize) -> Option<T>,
    add_sum: impl Fn(T, T) -> Option<T>,
    to_f64: impl Fn(T) -> f64,
    fallbacks: &mut Vec<(usize, usize)>,
) {
    for (offset, &slot) in slots.iter().enumerate() {
        let rank = rank_start + offset;
        let in_cnt = if rank < cnts.len() && cnts.is_valid(rank) {
            cnts.value(rank)
        } else {
            0
        };
        let in_sum = read_sum(rank);
        if !merge_avg_one_slot(
            cnt_st, sum_st, res, init, slot, in_cnt, in_sum, &add_sum, &to_f64,
        ) {
            fallbacks.push((slot, rank));
        }
    }
}

fn merge_avg_f64(
    agg: &mut AggregateState,
    cnts: &UInt64Array,
    sum_arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    fallbacks: &mut Vec<(usize, usize)>,
) -> bool {
    let (
        [
            StateColumn::Unsigned(UnsignedColumn::U64(cnt_st)),
            StateColumn::Float(FloatColumn::F64(sum_st)),
        ],
        StateColumn::Float(FloatColumn::F64(res)),
        Some(sums),
    ) = (
        agg.states.as_mut_slice(),
        &mut agg.result,
        sum_arr.as_any().downcast_ref::<Float64Array>(),
    )
    else {
        return false;
    };
    merge_avg_typed(
        cnt_st,
        sum_st,
        res,
        &mut agg.initialized,
        cnts,
        slots,
        rank_start,
        |r| (r < sums.len() && sums.is_valid(r)).then(|| sums.value(r)),
        |a, b| Some(a + b),
        std::convert::identity,
        fallbacks,
    );
    true
}

fn merge_avg_f32(
    agg: &mut AggregateState,
    cnts: &UInt64Array,
    sum_arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    fallbacks: &mut Vec<(usize, usize)>,
) -> bool {
    let (
        [
            StateColumn::Unsigned(UnsignedColumn::U64(cnt_st)),
            StateColumn::Float(FloatColumn::F32(sum_st)),
        ],
        StateColumn::Float(FloatColumn::F64(res)),
        Some(sums),
    ) = (
        agg.states.as_mut_slice(),
        &mut agg.result,
        sum_arr.as_any().downcast_ref::<Float32Array>(),
    )
    else {
        return false;
    };
    merge_avg_typed(
        cnt_st,
        sum_st,
        res,
        &mut agg.initialized,
        cnts,
        slots,
        rank_start,
        |r| (r < sums.len() && sums.is_valid(r)).then(|| sums.value(r)),
        |a, b| Some(a + b),
        f64::from,
        fallbacks,
    );
    true
}

#[allow(clippy::cast_precision_loss)]
fn merge_avg_i64(
    agg: &mut AggregateState,
    cnts: &UInt64Array,
    sum_arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    fallbacks: &mut Vec<(usize, usize)>,
) -> bool {
    let (
        [
            StateColumn::Unsigned(UnsignedColumn::U64(cnt_st)),
            StateColumn::Signed(SignedColumn::I64(sum_st)),
        ],
        StateColumn::Float(FloatColumn::F64(res)),
        Some(sums),
    ) = (
        agg.states.as_mut_slice(),
        &mut agg.result,
        sum_arr.as_any().downcast_ref::<Int64Array>(),
    )
    else {
        return false;
    };
    merge_avg_typed(
        cnt_st,
        sum_st,
        res,
        &mut agg.initialized,
        cnts,
        slots,
        rank_start,
        |r| (r < sums.len() && sums.is_valid(r)).then(|| sums.value(r)),
        i64::checked_add,
        |v| v as f64,
        fallbacks,
    );
    true
}

#[allow(clippy::cast_precision_loss)]
fn merge_avg_u64(
    agg: &mut AggregateState,
    cnts: &UInt64Array,
    sum_arr: &ArrayRef,
    slots: &[usize],
    rank_start: usize,
    fallbacks: &mut Vec<(usize, usize)>,
) -> bool {
    let (
        [
            StateColumn::Unsigned(UnsignedColumn::U64(cnt_st)),
            StateColumn::Unsigned(UnsignedColumn::U64(sum_st)),
        ],
        StateColumn::Float(FloatColumn::F64(res)),
        Some(sums),
    ) = (
        agg.states.as_mut_slice(),
        &mut agg.result,
        sum_arr.as_any().downcast_ref::<UInt64Array>(),
    )
    else {
        return false;
    };
    merge_avg_typed(
        cnt_st,
        sum_st,
        res,
        &mut agg.initialized,
        cnts,
        slots,
        rank_start,
        |r| (r < sums.len() && sums.is_valid(r)).then(|| sums.value(r)),
        u64::checked_add,
        |v| v as f64,
        fallbacks,
    );
    true
}

/// Fast typed restore evaluation avoiding `Box<dyn Accumulator>` /
/// `Box<dyn GroupsAccumulator>` for `count`/`sum`/`min`/`max`/`bit_*`/`avg`.
pub(super) fn try_typed_restored_result(
    expression: &AggregateFunctionExpr,
    values: &[ScalarValue],
) -> Option<ScalarValue> {
    if expression.is_distinct() || !expression.order_bys().is_empty() {
        return None;
    }
    let field = expression.field();
    let result_dt = field.data_type();
    match expression.fun().name() {
        "count" => try_restored_count(values, result_dt),
        "sum" | "min" | "max" | "bit_and" | "bit_or" | "bit_xor" => {
            try_restored_identity(values, result_dt)
        }
        "avg" => try_restored_avg(values, result_dt),
        _ => None,
    }
}

fn try_restored_count(values: &[ScalarValue], result_dt: &DataType) -> Option<ScalarValue> {
    let [ScalarValue::Int64(Some(count))] = values else {
        return None;
    };
    (result_dt == &DataType::Int64).then_some(ScalarValue::Int64(Some(*count)))
}

fn try_restored_identity(values: &[ScalarValue], result_dt: &DataType) -> Option<ScalarValue> {
    let [value] = values else {
        return None;
    };
    (value.data_type() == *result_dt).then(|| value.clone())
}

#[allow(
    clippy::cast_precision_loss,
    reason = "AVG divides numeric sum by UInt64 count per DataFusion semantics"
)]
fn avg_sum_scalar_to_f64(sum: &ScalarValue) -> std::result::Result<Option<f64>, ()> {
    match sum {
        ScalarValue::Float64(v) => Ok(*v),
        ScalarValue::Float32(v) => Ok(v.map(f64::from)),
        ScalarValue::Int64(v) => Ok(v.map(|n| n as f64)),
        ScalarValue::UInt64(v) => Ok(v.map(|n| n as f64)),
        _ => Err(()),
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "AVG divides numeric sum by UInt64 count per DataFusion semantics"
)]
fn try_restored_avg(values: &[ScalarValue], result_dt: &DataType) -> Option<ScalarValue> {
    if result_dt != &DataType::Float64 {
        return None;
    }
    let [ScalarValue::UInt64(count), sum] = values else {
        return None;
    };
    let sum_f64 = avg_sum_scalar_to_f64(sum).ok()?;
    let result = match (*count, sum_f64) {
        (Some(c), Some(s)) if c != 0 => Some(s / c as f64),
        (None | Some(0), _) | (_, None) => None,
        _ => return None,
    };
    Some(ScalarValue::Float64(result))
}
