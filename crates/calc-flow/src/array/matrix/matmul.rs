//! Register-blocked, B-packed, and multi-threaded dense matrix multiplication.
//!
//! Preserves Calc Flow's exact numerical contract: every output element
//! accumulates in strictly increasing inner-index order starting from `+0.0`,
//! with promoted-dtype arithmetic and no FMA or reassociation.

use std::ops::Range;

use super::{Check, Numeric, Product, empty_product};
use crate::{
    Result,
    array::{control, parallel},
};

const MR: usize = 4;
const NR: usize = 4;
const KC: usize = 256;
const CHECK_ROW_TILE: usize = 1024;
const MIN_PARALLEL_OPS: usize = 2_000_000;
const PARALLEL_BAND_OPS: usize = 256_000_000;

fn pack_b_panel<T: Numeric + From<R>, R: Copy>(
    right: &[R],
    cols: usize,
    k_range: Range<usize>,
    j0: usize,
    jw: usize,
    buf: &mut [T; KC * NR],
) {
    let k_len = k_range.len();
    for kk in 0..k_len {
        let src = &right[(k_range.start + kk) * cols + j0..][..jw];
        let dst = &mut buf[kk * NR..kk * NR + NR];
        for (d, &s) in dst[..jw].iter_mut().zip(src) {
            *d = T::from(s);
        }
        for slot in &mut dst[jw..] {
            *slot = T::default();
        }
    }
}

#[inline]
fn kernel_4x4<T: Numeric + From<L>, L: Copy>(
    a_rows: [&[L]; MR],
    b_pack: &[T],
    kc_len: usize,
    acc: &mut [[T; NR]; MR],
) {
    for kk in 0..kc_len {
        let off = kk * NR;
        let b = [
            b_pack[off],
            b_pack[off + 1],
            b_pack[off + 2],
            b_pack[off + 3],
        ];
        for (row_acc, a_row) in acc.iter_mut().zip(a_rows) {
            let a = T::from(a_row[kk]);
            for (slot, &bv) in row_acc.iter_mut().zip(&b) {
                *slot = *slot + a * bv;
            }
        }
    }
}

#[inline]
fn load_4x_tile<T: Numeric>(dst: &[T], cols: usize, j0: usize, jw: usize) -> [[T; NR]; MR] {
    let mut acc = [[T::default(); NR]; MR];
    for (r, row_acc) in acc.iter_mut().enumerate() {
        row_acc[..jw].copy_from_slice(&dst[r * cols + j0..r * cols + j0 + jw]);
    }
    acc
}

#[inline]
fn store_4x_tile<T: Numeric>(
    dst: &mut [T],
    cols: usize,
    j0: usize,
    jw: usize,
    acc: &[[T; NR]; MR],
) {
    for (r, row_acc) in acc.iter().enumerate() {
        dst[r * cols + j0..r * cols + j0 + jw].copy_from_slice(&row_acc[..jw]);
    }
}

fn eval_panel_rows<T: Numeric + From<L>, L: Copy>(
    left_band: &[L],
    b_pack: &[T],
    plan: Product,
    k_range: Range<usize>,
    col_span: (usize, usize),
    dst_band: &mut [T],
) {
    let (j0, jw) = col_span;
    let rows = dst_band.len() / plan.columns;
    let kc_len = k_range.len();
    let full = rows - (rows % MR);
    for r0 in (0..full).step_by(MR) {
        let a_rows = [
            &left_band[r0 * plan.inner + k_range.start..][..kc_len],
            &left_band[(r0 + 1) * plan.inner + k_range.start..][..kc_len],
            &left_band[(r0 + 2) * plan.inner + k_range.start..][..kc_len],
            &left_band[(r0 + 3) * plan.inner + k_range.start..][..kc_len],
        ];
        let tile_dst = &mut dst_band[r0 * plan.columns..(r0 + MR) * plan.columns];
        let mut acc = load_4x_tile(tile_dst, plan.columns, j0, jw);
        kernel_4x4(a_rows, b_pack, kc_len, &mut acc);
        store_4x_tile(tile_dst, plan.columns, j0, jw, &acc);
    }
    for r in full..rows {
        eval_1row_panel(
            &left_band[r * plan.inner + k_range.start..][..kc_len],
            b_pack,
            &mut dst_band[r * plan.columns + j0..r * plan.columns + j0 + jw],
        );
    }
}

#[inline]
fn eval_1row_panel<T: Numeric + From<L>, L: Copy>(a_row: &[L], b_pack: &[T], dst: &mut [T]) {
    let jw = dst.len();
    let mut acc = [T::default(); NR];
    acc[..jw].copy_from_slice(dst);
    for (kk, &a_raw) in a_row.iter().enumerate() {
        let a = T::from(a_raw);
        let off = kk * NR;
        for (slot, &bv) in acc[..jw].iter_mut().zip(&b_pack[off..off + jw]) {
            *slot = *slot + a * bv;
        }
    }
    dst.copy_from_slice(&acc[..jw]);
}

fn eval_band_unchecked<T, L: Copy, R: Copy>(
    left_band: &[L],
    right: &[R],
    plan: Product,
    dst_band: &mut [T],
) where
    T: Numeric + From<L> + From<R>,
{
    let mut b_pack = [T::default(); KC * NR];
    for j0 in (0..plan.columns).step_by(NR) {
        let jw = NR.min(plan.columns - j0);
        for k0 in (0..plan.inner).step_by(KC) {
            let k_end = (k0 + KC).min(plan.inner);
            pack_b_panel(right, plan.columns, k0..k_end, j0, jw, &mut b_pack);
            eval_panel_rows(left_band, &b_pack, plan, k0..k_end, (j0, jw), dst_band);
        }
    }
}

fn eval_band_checked<T, L: Copy, R: Copy>(
    left: &[L],
    right: &[R],
    plan: Product,
    output: &mut [T],
    check: Check<'_>,
) -> Result<()>
where
    T: Numeric + From<L> + From<R>,
{
    let mut b_pack = [T::default(); KC * NR];
    let mut work = 0_usize;
    for r0 in (0..plan.rows).step_by(CHECK_ROW_TILE) {
        let r_end = (r0 + CHECK_ROW_TILE).min(plan.rows);
        let left_band = &left[r0 * plan.inner..r_end * plan.inner];
        let dst_band = &mut output[r0 * plan.columns..r_end * plan.columns];
        for j0 in (0..plan.columns).step_by(NR) {
            let jw = NR.min(plan.columns - j0);
            for k0 in (0..plan.inner).step_by(KC) {
                let k_end = (k0 + KC).min(plan.inner);
                let ops = (r_end - r0) * (k_end - k0) * jw;
                if work == 0 || work + ops >= control::CHECK_INTERVAL {
                    check()?;
                    work = 0;
                }
                work += ops;
                pack_b_panel(right, plan.columns, k0..k_end, j0, jw, &mut b_pack);
                eval_panel_rows(left_band, &b_pack, plan, k0..k_end, (j0, jw), dst_band);
            }
        }
    }
    Ok(())
}

fn eval_checked_dispatch<T, L, R>(
    left: &[L],
    right: &[R],
    plan: Product,
    lanes: usize,
    output: &mut [T],
    cb: Check<'_>,
) -> Result<()>
where
    T: Numeric + From<L> + From<R> + Send,
    L: Copy + Sync,
    R: Copy + Sync,
{
    if lanes <= 1 {
        return eval_band_checked::<T, L, R>(left, right, plan, output, cb);
    }
    let ops_per_row = plan.inner.saturating_mul(plan.columns).max(1);
    let band_rows = (PARALLEL_BAND_OPS / ops_per_row).max(MR * lanes);
    parallel::for_each_chunk_mut_checked(
        output,
        lanes,
        MR * plan.columns,
        band_rows.saturating_mul(plan.columns),
        cb,
        |elem_start, dst_band| {
            let row_start = elem_start / plan.columns;
            let row_count = dst_band.len() / plan.columns;
            let left_band = &left[row_start * plan.inner..(row_start + row_count) * plan.inner];
            eval_band_unchecked::<T, L, R>(left_band, right, plan, dst_band);
        },
    )
}

pub(super) fn matmul_dense<T, L, R>(
    left: &[L],
    right: &[R],
    plan: Product,
    check: Option<Check<'_>>,
) -> Result<crate::array::NativeArray>
where
    T: Numeric + From<L> + From<R> + Send,
    L: Copy + Sync,
    R: Copy + Sync,
{
    if plan.inner == 0 {
        return match check {
            Some(cb) => empty_product::<T>(plan, cb),
            None => T::wrap(
                vec![T::default(); plan.len],
                vec![plan.rows, plan.columns],
                None,
            ),
        };
    }
    let mut output = vec![T::default(); plan.len];
    let ops = plan
        .rows
        .saturating_mul(plan.inner)
        .saturating_mul(plan.columns);
    let lanes = if plan.rows >= MR {
        parallel::array_lanes(ops, MIN_PARALLEL_OPS)
    } else {
        1
    };
    if let Some(cb) = check {
        eval_checked_dispatch::<T, L, R>(left, right, plan, lanes, &mut output, cb)?;
    } else {
        parallel::for_each_chunk_mut(
            &mut output,
            lanes,
            MR * plan.columns,
            |elem_start, dst_band| {
                let row_start = elem_start / plan.columns;
                let row_count = dst_band.len() / plan.columns;
                let left_band = &left[row_start * plan.inner..(row_start + row_count) * plan.inner];
                eval_band_unchecked::<T, L, R>(left_band, right, plan, dst_band);
            },
        );
    }
    T::wrap(output, vec![plan.rows, plan.columns], None)
}
