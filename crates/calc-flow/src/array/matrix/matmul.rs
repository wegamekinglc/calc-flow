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
const NR_F64: usize = 8;
const NR_F32: usize = 16;
const KC: usize = 256;
const CHECK_ROW_TILE: usize = 1024;
const MIN_PARALLEL_OPS: usize = 2_000_000;
const PARALLEL_BAND_OPS: usize = 256_000_000;

fn pack_b_panel<const NR: usize, T: Numeric + From<R>, R: Copy>(
    right: &[R],
    cols: usize,
    k_range: Range<usize>,
    j0: usize,
    jw: usize,
    buf: &mut [[T; NR]; KC],
) {
    let k_len = k_range.len();
    for (kk, dst) in buf[..k_len].iter_mut().enumerate() {
        let src = &right[(k_range.start + kk) * cols + j0..][..jw];
        for (d, &s) in dst[..jw].iter_mut().zip(src) {
            *d = T::from(s);
        }
        for slot in &mut dst[jw..] {
            *slot = T::default();
        }
    }
}

#[inline]
fn kernel_4x<const NR: usize, T: Numeric + From<L>, L: Copy>(
    a_rows: [&[L]; MR],
    b_pack: &[[T; NR]],
    acc: &mut [[T; NR]; MR],
) {
    let [r0, r1, r2, r3] = a_rows;
    for (b, ((&a0, &a1), (&a2, &a3))) in b_pack.iter().zip(r0.iter().zip(r1).zip(r2.iter().zip(r3)))
    {
        let a0 = T::from(a0);
        let a1 = T::from(a1);
        let a2 = T::from(a2);
        let a3 = T::from(a3);
        for j in 0..NR {
            let bv = b[j];
            acc[0][j] = acc[0][j] + a0 * bv;
            acc[1][j] = acc[1][j] + a1 * bv;
            acc[2][j] = acc[2][j] + a2 * bv;
            acc[3][j] = acc[3][j] + a3 * bv;
        }
    }
}

#[inline]
fn load_4x_tile<const NR: usize, T: Numeric>(
    dst: &[T],
    cols: usize,
    j0: usize,
    jw: usize,
) -> [[T; NR]; MR] {
    let mut acc = [[T::default(); NR]; MR];
    for (r, row_acc) in acc.iter_mut().enumerate() {
        row_acc[..jw].copy_from_slice(&dst[r * cols + j0..r * cols + j0 + jw]);
    }
    acc
}

#[inline]
fn store_4x_tile<const NR: usize, T: Numeric>(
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

fn eval_panel_rows<const NR: usize, T: Numeric + From<L>, L: Copy>(
    left_band: &[L],
    b_pack: &[[T; NR]],
    plan: Product,
    k_range: Range<usize>,
    col_span: (usize, usize),
    dst_band: &mut [T],
) {
    let (j0, jw) = col_span;
    let rows = dst_band.len() / plan.columns;
    let kc_len = k_range.len();
    let b_panel = &b_pack[..kc_len];
    let full = rows - (rows % MR);
    for r0 in (0..full).step_by(MR) {
        let a_rows = [
            &left_band[r0 * plan.inner + k_range.start..][..kc_len],
            &left_band[(r0 + 1) * plan.inner + k_range.start..][..kc_len],
            &left_band[(r0 + 2) * plan.inner + k_range.start..][..kc_len],
            &left_band[(r0 + 3) * plan.inner + k_range.start..][..kc_len],
        ];
        let tile_dst = &mut dst_band[r0 * plan.columns..(r0 + MR) * plan.columns];
        let mut acc = load_4x_tile::<NR, T>(tile_dst, plan.columns, j0, jw);
        kernel_4x::<NR, T, L>(a_rows, b_panel, &mut acc);
        store_4x_tile::<NR, T>(tile_dst, plan.columns, j0, jw, &acc);
    }
    for r in full..rows {
        eval_1row_panel::<NR, T, L>(
            &left_band[r * plan.inner + k_range.start..][..kc_len],
            b_panel,
            &mut dst_band[r * plan.columns + j0..r * plan.columns + j0 + jw],
        );
    }
}

#[inline]
fn eval_1row_panel<const NR: usize, T: Numeric + From<L>, L: Copy>(
    a_row: &[L],
    b_pack: &[[T; NR]],
    dst: &mut [T],
) {
    let jw = dst.len();
    let mut acc = [T::default(); NR];
    acc[..jw].copy_from_slice(dst);
    for (&a_raw, b) in a_row.iter().zip(b_pack) {
        let a = T::from(a_raw);
        for j in 0..NR {
            acc[j] = acc[j] + a * b[j];
        }
    }
    dst.copy_from_slice(&acc[..jw]);
}

fn eval_band_unchecked<const NR: usize, T, L: Copy, R: Copy>(
    left_band: &[L],
    right: &[R],
    plan: Product,
    dst_band: &mut [T],
) where
    T: Numeric + From<L> + From<R>,
{
    let mut b_pack = [[T::default(); NR]; KC];
    for j0 in (0..plan.columns).step_by(NR) {
        let jw = NR.min(plan.columns - j0);
        for k0 in (0..plan.inner).step_by(KC) {
            let k_end = (k0 + KC).min(plan.inner);
            pack_b_panel::<NR, T, R>(right, plan.columns, k0..k_end, j0, jw, &mut b_pack);
            eval_panel_rows::<NR, T, L>(left_band, &b_pack, plan, k0..k_end, (j0, jw), dst_band);
        }
    }
}

fn eval_band_checked<const NR: usize, T, L: Copy, R: Copy>(
    left: &[L],
    right: &[R],
    plan: Product,
    output: &mut [T],
    check: Check<'_>,
) -> Result<()>
where
    T: Numeric + From<L> + From<R>,
{
    let mut b_pack = [[T::default(); NR]; KC];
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
                pack_b_panel::<NR, T, R>(right, plan.columns, k0..k_end, j0, jw, &mut b_pack);
                eval_panel_rows::<NR, T, L>(
                    left_band,
                    &b_pack,
                    plan,
                    k0..k_end,
                    (j0, jw),
                    dst_band,
                );
            }
        }
    }
    Ok(())
}

fn eval_checked_dispatch<const NR: usize, T, L, R>(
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
        return eval_band_checked::<NR, T, L, R>(left, right, plan, output, cb);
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
            eval_band_unchecked::<NR, T, L, R>(left_band, right, plan, dst_band);
        },
    )
}

fn matmul_dense_nr<const NR: usize, T, L, R>(
    left: &[L],
    right: &[R],
    plan: Product,
    lanes: usize,
    output: &mut [T],
    check: Option<Check<'_>>,
) -> Result<()>
where
    T: Numeric + From<L> + From<R> + Send,
    L: Copy + Sync,
    R: Copy + Sync,
{
    if let Some(cb) = check {
        return eval_checked_dispatch::<NR, T, L, R>(left, right, plan, lanes, output, cb);
    }
    parallel::for_each_chunk_mut(output, lanes, MR * plan.columns, |elem_start, dst_band| {
        let row_start = elem_start / plan.columns;
        let row_count = dst_band.len() / plan.columns;
        let left_band = &left[row_start * plan.inner..(row_start + row_count) * plan.inner];
        eval_band_unchecked::<NR, T, L, R>(left_band, right, plan, dst_band);
    });
    Ok(())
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
    if size_of::<T>() <= 4 {
        matmul_dense_nr::<NR_F32, T, L, R>(left, right, plan, lanes, &mut output, check)?;
    } else {
        matmul_dense_nr::<NR_F64, T, L, R>(left, right, plan, lanes, &mut output, check)?;
    }
    T::wrap(output, vec![plan.rows, plan.columns], None)
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::{
        array::AsArray,
        datatypes::{Float32Type, Float64Type},
    };

    use crate::array::{ArrayExecutionOptions, NativeArray, matmul};

    fn scalar_ref_f64(
        lhs: &[f64],
        rhs: &[f64],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Vec<f64> {
        let mut out = vec![0.0_f64; rows * cols];
        for row in 0..rows {
            for col in 0..cols {
                let mut acc = 0.0_f64;
                for kk in 0..inner {
                    acc += lhs[row * inner + kk] * rhs[kk * cols + col];
                }
                out[row * cols + col] = acc;
            }
        }
        out
    }

    fn scalar_ref_f32(
        lhs: &[f32],
        rhs: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; rows * cols];
        for row in 0..rows {
            for col in 0..cols {
                let mut acc = 0.0_f32;
                for kk in 0..inner {
                    acc += lhs[row * inner + kk] * rhs[kk * cols + col];
                }
                out[row * cols + col] = acc;
            }
        }
        out
    }

    #[test]
    fn matmul_nr8_f64_and_nr16_f32_match_scalar_across_tail_and_kc_boundaries() {
        let exec = ArrayExecutionOptions::default();
        for (m, k, n) in [(1, 1, 1), (3, 7, 9), (5, 19, 17), (9, 260, 21)] {
            let a64: Vec<f64> = (0..m * k)
                .map(|i| (f64::from(u8::try_from(i % 29).unwrap()) - 14.0) * 0.25)
                .collect();
            let b64: Vec<f64> = (0..k * n)
                .map(|i| (f64::from(u8::try_from(i % 23).unwrap()) - 11.0) * 0.5)
                .collect();
            let exp64 = scalar_ref_f64(&a64, &b64, m, k, n);
            let na = NativeArray::from_f64(a64, vec![m, k], None).unwrap();
            let nb = NativeArray::from_f64(b64, vec![k, n], None).unwrap();
            let out64 = matmul(na.view(), nb.view(), &exec).unwrap();
            let got64 = out64.as_arrow().as_primitive::<Float64Type>().values();
            assert_eq!(
                got64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                exp64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "f64 ({m},{k},{n})"
            );

            let a32: Vec<f32> = (0..m * k)
                .map(|i| (f32::from(u8::try_from(i % 29).unwrap()) - 14.0) * 0.25)
                .collect();
            let b32: Vec<f32> = (0..k * n)
                .map(|i| (f32::from(u8::try_from(i % 23).unwrap()) - 11.0) * 0.5)
                .collect();
            let exp32 = scalar_ref_f32(&a32, &b32, m, k, n);
            let fa = NativeArray::from_f32(a32, vec![m, k], None).unwrap();
            let fb = NativeArray::from_f32(b32, vec![k, n], None).unwrap();
            let out32 = matmul(fa.view(), fb.view(), &exec).unwrap();
            let got32 = out32.as_arrow().as_primitive::<Float32Type>().values();
            assert_eq!(
                got32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                exp32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "f32 ({m},{k},{n})"
            );
        }
    }
}
