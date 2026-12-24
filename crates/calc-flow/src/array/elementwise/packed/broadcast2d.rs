//! Row-slice dense 2D broadcast kernels (`[R, C] op [1, C]` / `[C]` / `[R, 1]`).
//!
//! Eliminates per-element `index / width` and `index % width` divisions and
//! parallelizes cleanly across whole rows.

use super::super::{ArrayView, PrimitiveOutput, Shape, padded_shape, validate_output};
use super::MIN_PARALLEL_FAST;
use crate::{
    Result,
    array::{
        ArrayExecutionOptions, FloatValues, NativeArray, control,
        parallel::{array_lanes, for_each_chunk_mut, for_each_chunk_mut_checked},
    },
};

const PARALLEL_BAND_PER_LANE: usize = 262_144;

#[derive(Clone, Copy)]
enum Broadcast2D<'a, T> {
    RowRight {
        mat: &'a [T],
        row: &'a [T],
        cols: usize,
    },
    RowLeft {
        row: &'a [T],
        mat: &'a [T],
        cols: usize,
    },
    ColRight {
        mat: &'a [T],
        col: &'a [T],
        cols: usize,
    },
    ColLeft {
        col: &'a [T],
        mat: &'a [T],
        cols: usize,
    },
}

fn make_row_2d<'a, T>(
    full: &'a [T],
    vec_slice: &'a [T],
    cols: usize,
    full_on_left: bool,
) -> Broadcast2D<'a, T> {
    if full_on_left {
        Broadcast2D::RowRight {
            mat: full,
            row: vec_slice,
            cols,
        }
    } else {
        Broadcast2D::RowLeft {
            row: vec_slice,
            mat: full,
            cols,
        }
    }
}

fn make_col_2d<'a, T>(
    full: &'a [T],
    vec_slice: &'a [T],
    cols: usize,
    full_on_left: bool,
) -> Broadcast2D<'a, T> {
    if full_on_left {
        Broadcast2D::ColRight {
            mat: full,
            col: vec_slice,
            cols,
        }
    } else {
        Broadcast2D::ColLeft {
            col: vec_slice,
            mat: full,
            cols,
        }
    }
}

fn match_2d_side<'a, T>(
    full: &'a [T],
    other: ArrayView<'a>,
    dims: [usize; 2],
    full_on_left: bool,
    slice_of: impl Fn(ArrayView<'a>) -> Option<&'a [T]>,
) -> Option<Broadcast2D<'a, T>> {
    let [rows, cols] = dims;
    let [orows, ocols] = padded_shape(other);
    let vec_slice = slice_of(other)?;
    if orows == 1 && ocols == cols {
        return Some(make_row_2d(full, vec_slice, cols, full_on_left));
    }
    if orows == rows && ocols == 1 {
        return Some(make_col_2d(full, vec_slice, cols, full_on_left));
    }
    None
}

fn is_dense_2d(left: ArrayView<'_>, right: ArrayView<'_>, shape: Shape) -> bool {
    shape.rank == 2 && shape.len > 0 && !left.has_nulls() && !right.has_nulls()
}

fn full_slice<'a, T>(
    view: ArrayView<'a>,
    len: usize,
    slice_of: &impl Fn(ArrayView<'a>) -> Option<&'a [T]>,
) -> Option<&'a [T]> {
    if view.len() == len {
        slice_of(view)
    } else {
        None
    }
}

fn classify_2d<'a, T>(
    left: ArrayView<'a>,
    right: ArrayView<'a>,
    shape: Shape,
    slice_of: impl Fn(ArrayView<'a>) -> Option<&'a [T]>,
) -> Option<Broadcast2D<'a, T>> {
    if !is_dense_2d(left, right, shape) {
        return None;
    }
    if let Some(full) = full_slice(left, shape.len, &slice_of) {
        return match_2d_side(full, right, shape.dimensions, true, slice_of);
    }
    if let Some(full) = full_slice(right, shape.len, &slice_of) {
        return match_2d_side(full, left, shape.dimensions, false, slice_of);
    }
    None
}

fn fill_row_right<T: Copy>(
    mat: &[T],
    row_vec: &[T],
    cols: usize,
    start: usize,
    dst: &mut [T],
    op: &(impl Fn(T, T) -> T + Sync),
) {
    let src = &mat[start..start + dst.len()];
    for (out_row, in_row) in dst.chunks_exact_mut(cols).zip(src.chunks_exact(cols)) {
        for ((slot, &a), &b) in out_row.iter_mut().zip(in_row).zip(row_vec) {
            *slot = op(a, b);
        }
    }
}

fn fill_row_left<T: Copy>(
    row_vec: &[T],
    mat: &[T],
    cols: usize,
    start: usize,
    dst: &mut [T],
    op: &(impl Fn(T, T) -> T + Sync),
) {
    let src = &mat[start..start + dst.len()];
    for (out_row, in_row) in dst.chunks_exact_mut(cols).zip(src.chunks_exact(cols)) {
        for ((slot, &a), &b) in out_row.iter_mut().zip(row_vec).zip(in_row) {
            *slot = op(a, b);
        }
    }
}

fn fill_col_right<T: Copy>(
    mat: &[T],
    col_vec: &[T],
    cols: usize,
    start: usize,
    dst: &mut [T],
    op: &(impl Fn(T, T) -> T + Sync),
) {
    let r0 = start / cols;
    let src = &mat[start..start + dst.len()];
    for (r_off, (out_row, in_row)) in dst
        .chunks_exact_mut(cols)
        .zip(src.chunks_exact(cols))
        .enumerate()
    {
        let scalar = col_vec[r0 + r_off];
        for (slot, &a) in out_row.iter_mut().zip(in_row) {
            *slot = op(a, scalar);
        }
    }
}

fn fill_col_left<T: Copy>(
    col_vec: &[T],
    mat: &[T],
    cols: usize,
    start: usize,
    dst: &mut [T],
    op: &(impl Fn(T, T) -> T + Sync),
) {
    let r0 = start / cols;
    let src = &mat[start..start + dst.len()];
    for (r_off, (out_row, in_row)) in dst
        .chunks_exact_mut(cols)
        .zip(src.chunks_exact(cols))
        .enumerate()
    {
        let scalar = col_vec[r0 + r_off];
        for (slot, &b) in out_row.iter_mut().zip(in_row) {
            *slot = op(scalar, b);
        }
    }
}

fn fill_band<T: Copy>(
    kind: Broadcast2D<'_, T>,
    start: usize,
    dst: &mut [T],
    op: &(impl Fn(T, T) -> T + Sync),
) {
    match kind {
        Broadcast2D::RowRight { mat, row, cols } => fill_row_right(mat, row, cols, start, dst, op),
        Broadcast2D::RowLeft { row, mat, cols } => fill_row_left(row, mat, cols, start, dst, op),
        Broadcast2D::ColRight { mat, col, cols } => fill_col_right(mat, col, cols, start, dst, op),
        Broadcast2D::ColLeft { col, mat, cols } => fill_col_left(col, mat, cols, start, dst, op),
    }
}

const fn band_cols<T>(kind: &Broadcast2D<'_, T>) -> usize {
    match kind {
        Broadcast2D::RowRight { cols, .. }
        | Broadcast2D::RowLeft { cols, .. }
        | Broadcast2D::ColRight { cols, .. }
        | Broadcast2D::ColLeft { cols, .. } => *cols,
    }
}

fn run_2d_serial_checked<T: PrimitiveOutput>(
    kind: Broadcast2D<'_, T>,
    shape: Shape,
    check: &mut dyn FnMut() -> Result<()>,
    op: &(impl Fn(T, T) -> T + Sync),
) -> Result<Vec<T>> {
    let cols = band_cols(&kind);
    let rows_per_check = control::CHECK_INTERVAL.div_ceil(cols).max(1);
    let step = rows_per_check * cols;
    let mut out = vec![T::default(); shape.len];
    let mut offset = 0_usize;
    for dst in out.chunks_mut(step) {
        check()?;
        fill_band(kind, offset, dst, op);
        offset += dst.len();
    }
    Ok(out)
}

fn run_2d_checked<T: PrimitiveOutput + Send + Sync>(
    kind: Broadcast2D<'_, T>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    threshold: usize,
    check: &mut dyn FnMut() -> Result<()>,
    op: &(impl Fn(T, T) -> T + Sync),
) -> Result<NativeArray> {
    check()?;
    validate_output(T::DTYPE, shape, false, execution)?;
    let cols = band_cols(&kind);
    let lanes = array_lanes(shape.len, threshold);
    let out = if lanes <= 1 {
        run_2d_serial_checked(kind, shape, check, op)?
    } else {
        let mut buf = vec![T::default(); shape.len];
        for_each_chunk_mut_checked(
            &mut buf,
            lanes,
            cols,
            lanes * PARALLEL_BAND_PER_LANE,
            check,
            |start, dst| fill_band(kind, start, dst, op),
        )?;
        buf
    };
    control::finish(T::wrap(out, shape.owned(), None), check)
}

fn run_2d_unchecked<T: PrimitiveOutput + Send + Sync>(
    kind: Broadcast2D<'_, T>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    threshold: usize,
    op: &(impl Fn(T, T) -> T + Sync),
) -> Result<NativeArray> {
    validate_output(T::DTYPE, shape, false, execution)?;
    let cols = band_cols(&kind);
    let lanes = array_lanes(shape.len, threshold);
    let mut out = vec![T::default(); shape.len];
    for_each_chunk_mut(&mut out, lanes, cols, |start, dst| {
        fill_band(kind, start, dst, op);
    });
    T::wrap(out, shape.owned(), None)
}

fn eval_2d<T: PrimitiveOutput + Send + Sync>(
    kind: Broadcast2D<'_, T>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    threshold: usize,
    op: &(impl Fn(T, T) -> T + Sync),
) -> Result<NativeArray> {
    if let Some(cb) = check {
        run_2d_checked(kind, shape, execution, threshold, cb, op)
    } else {
        run_2d_unchecked(kind, shape, execution, threshold, op)
    }
}

pub(super) fn try_binary_2d_f64(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    threshold: usize,
    op: &(impl Fn(f64, f64) -> f64 + Sync),
) -> Option<Result<NativeArray>> {
    let kind = classify_2d(left, right, shape, |v| v.packed_f64())?;
    Some(eval_2d(kind, shape, execution, check, threshold, op))
}

fn packed_f32(view: ArrayView<'_>) -> Option<&[f32]> {
    match view.packed_float()? {
        FloatValues::Float32(values) => Some(values),
        FloatValues::Float64(_) => None,
    }
}

pub(super) fn try_binary_2d_f32(
    left: ArrayView<'_>,
    right: ArrayView<'_>,
    shape: Shape,
    execution: &ArrayExecutionOptions,
    check: Option<&mut dyn FnMut() -> Result<()>>,
    threshold: usize,
    op: &(impl Fn(f32, f32) -> f32 + Sync),
) -> Option<Result<NativeArray>> {
    let kind = classify_2d(left, right, shape, packed_f32)?;
    Some(eval_2d(kind, shape, execution, check, threshold, op))
}

fn apply_owned_row_f64(
    values: &mut [f64],
    row_vec: &[f64],
    cols: usize,
    op: &(impl Fn(f64, f64) -> f64 + Sync),
) {
    let lanes = array_lanes(values.len(), MIN_PARALLEL_FAST);
    for_each_chunk_mut(values, lanes, cols, |_, dst| {
        for out_row in dst.chunks_exact_mut(cols) {
            for (slot, &b) in out_row.iter_mut().zip(row_vec) {
                *slot = op(*slot, b);
            }
        }
    });
}

fn apply_owned_col_f64(
    values: &mut [f64],
    col_vec: &[f64],
    cols: usize,
    op: &(impl Fn(f64, f64) -> f64 + Sync),
) {
    let lanes = array_lanes(values.len(), MIN_PARALLEL_FAST);
    for_each_chunk_mut(values, lanes, cols, |start, dst| {
        let r0 = start / cols;
        for (r_off, out_row) in dst.chunks_exact_mut(cols).enumerate() {
            let scalar = col_vec[r0 + r_off];
            for slot in out_row {
                *slot = op(*slot, scalar);
            }
        }
    });
}

fn apply_owned_2d_slices(
    values: &mut [f64],
    [rows, cols]: [usize; 2],
    [r_rows, r_cols]: [usize; 2],
    rhs: &[f64],
    op: &(impl Fn(f64, f64) -> f64 + Sync),
) -> bool {
    if r_rows == 1 && r_cols == cols {
        apply_owned_row_f64(values, rhs, cols, op);
        return true;
    }
    if r_rows == rows && r_cols == 1 {
        apply_owned_col_f64(values, rhs, cols, op);
        return true;
    }
    false
}

/// Applies an in-place dense non-null Float64 2D row/col broadcast operation.
pub(super) fn apply_owned_2d_f64(
    values: &mut [f64],
    shape: &[usize],
    right: ArrayView<'_>,
    op: &(impl Fn(f64, f64) -> f64 + Sync),
) -> bool {
    let [rows, cols] = *shape else {
        return false;
    };
    if values.is_empty() {
        return true;
    }
    let Some(rhs) = right.packed_f64() else {
        return false;
    };
    apply_owned_2d_slices(values, [rows, cols], padded_shape(right), rhs, op)
}
