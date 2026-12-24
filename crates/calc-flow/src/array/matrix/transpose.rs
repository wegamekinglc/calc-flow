//! Cache-tiled and multi-threaded primitive matrix transpose.

use std::sync::Arc;

use datafusion::arrow::{
    array::{PrimitiveArray, cast::AsArray},
    datatypes::ArrowPrimitiveType,
};

use super::Check;
use crate::{
    Result,
    array::{NativeArray, control, parallel},
};

const TILE: usize = 32;
const MIN_PARALLEL_LEN: usize = 131_072;
const PARALLEL_BAND_PER_LANE: usize = 262_144;

#[derive(Clone, Copy)]
struct TilePos {
    rows: usize,
    cols: usize,
    r0: usize,
    c0: usize,
    c_off: usize,
}

fn transpose_tile<T: Copy + Default>(
    src: &[T],
    dst_band: &mut [T],
    pos: TilePos,
    tile: &mut [T; TILE * TILE],
) {
    let rh = TILE.min(pos.rows - pos.r0);
    let cw = TILE.min(pos.cols - pos.c0);
    for lr in 0..rh {
        let src_row = &src[(pos.r0 + lr) * pos.cols + pos.c0..][..cw];
        for (lc, &val) in src_row.iter().enumerate() {
            tile[lc * TILE + lr] = val;
        }
    }
    for lc in 0..cw {
        let dst_row = &mut dst_band[(pos.c_off + lc) * pos.rows + pos.r0..][..rh];
        dst_row.copy_from_slice(&tile[lc * TILE..lc * TILE + rh]);
    }
}

fn transpose_col_band<T: Copy + Default>(
    src: &[T],
    dst_band: &mut [T],
    rows: usize,
    cols: usize,
    c_start: usize,
    c_count: usize,
) {
    let mut tile = [T::default(); TILE * TILE];
    for c_off in (0..c_count).step_by(TILE) {
        let c0 = c_start + c_off;
        for r0 in (0..rows).step_by(TILE) {
            let pos = TilePos {
                rows,
                cols,
                r0,
                c0,
                c_off,
            };
            transpose_tile(src, dst_band, pos, &mut tile);
        }
    }
}

fn transpose_checked_bands<T: Copy + Default>(
    src: &[T],
    dst: &mut [T],
    rows: usize,
    cols: usize,
    check: Check<'_>,
) -> Result<()> {
    let mut tile = [T::default(); TILE * TILE];
    let mut work = 0_usize;
    for c0 in (0..cols).step_by(TILE) {
        let cw = TILE.min(cols - c0);
        for r0 in (0..rows).step_by(TILE) {
            let rh = TILE.min(rows - r0);
            if work == 0 || work + rh * cw >= control::CHECK_INTERVAL {
                check()?;
                work = 0;
            }
            work += rh * cw;
            let pos = TilePos {
                rows,
                cols,
                r0,
                c0,
                c_off: c0,
            };
            transpose_tile(src, dst, pos, &mut tile);
        }
    }
    Ok(())
}

pub(super) fn transpose_primitive_dense<T: ArrowPrimitiveType>(
    input: &NativeArray,
    check: Option<Check<'_>>,
) -> Result<NativeArray>
where
    T::Native: Copy + Default + Send + Sync,
{
    let rows = input.shape()[0];
    let cols = input.shape()[1];
    let source = input.as_arrow().as_primitive::<T>().values();
    let mut values = vec![T::Native::default(); source.len()];
    let lanes = parallel::array_lanes(source.len(), MIN_PARALLEL_LEN);
    if let Some(cb) = check {
        if lanes <= 1 {
            transpose_checked_bands(source, &mut values, rows, cols, cb)?;
        } else {
            parallel::for_each_chunk_mut_checked(
                &mut values,
                lanes,
                TILE * rows,
                lanes * PARALLEL_BAND_PER_LANE,
                cb,
                |elem_start, dst_band| {
                    let c_start = elem_start / rows;
                    let c_count = dst_band.len() / rows;
                    transpose_col_band(source, dst_band, rows, cols, c_start, c_count);
                },
            )?;
        }
    } else {
        parallel::for_each_chunk_mut(&mut values, lanes, TILE * rows, |elem_start, dst_band| {
            let c_start = elem_start / rows;
            let c_count = dst_band.len() / rows;
            transpose_col_band(source, dst_band, rows, cols, c_start, c_count);
        });
    }
    NativeArray::from_arrow(
        Arc::new(PrimitiveArray::<T>::new(values.into(), None)),
        vec![cols, rows],
    )
}
