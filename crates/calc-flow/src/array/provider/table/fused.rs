//! Fused zero-pack columnar `matmul` fast path for native table-array bridges.
//!
//! When a table-array program computes `attach_columns(table, matmul(from_columns(table), rhs))`
//! on non-null floating inputs, this evaluates the matrix product directly from
//! Arrow column slices into output Arrow columns—eliminating the packed
//! `rows × K` input matrix and `rows × N` output matrix while preserving exact
//! increasing-`k` non-FMA arithmetic and multi-chunk `RecordBatch` layout.

use std::{
    collections::BTreeMap,
    ops::{Add, Mul},
    sync::Arc,
};

use datafusion::arrow::{
    array::{ArrayRef, PrimitiveArray},
    datatypes::{ArrowPrimitiveType, DataType, Field, Float32Type, Float64Type, Schema},
    record_batch::RecordBatch,
};

use super::{OutputMode, TablePlan, pack};
use crate::{
    Batch, Result,
    array::{
        FloatValues, NativeArray, invalid, parallel,
        provider::ir::{DType, Node},
    },
};

const ROW_STRIP: usize = 262_144;
const L1_TILE: usize = 1024;
const MIN_PARALLEL_OPS: usize = 524_288;

struct FusedMatmul<'a> {
    rhs_name: &'a str,
    names: &'a [String],
}

fn match_input_name<'a>(plan: &'a TablePlan, node_id: &str) -> Option<&'a str> {
    let idx = *plan.numeric.indices.get(node_id)?;
    match &plan.numeric.program.nodes[idx] {
        Node::Input { name, .. } => Some(name.as_str()),
        _ => None,
    }
}

fn match_output_matmul(plan: &TablePlan) -> Option<(&str, &str)> {
    let out_ref = plan.numeric.program.outputs.first()?;
    let out_idx = *plan.numeric.indices.get(&out_ref.node)?;
    let Node::Matmul { left, right, .. } = &plan.numeric.program.nodes[out_idx] else {
        return None;
    };
    Some((
        match_input_name(plan, left)?,
        match_input_name(plan, right)?,
    ))
}

fn match_fused_matmul(plan: &TablePlan, packing: pack::Packing) -> Option<FusedMatmul<'_>> {
    if packing.nullable || !matches!(packing.dtype, DType::Float32 | DType::Float64) {
        return None;
    }
    let OutputMode::Table(names) = &plan.output else {
        return None;
    };
    let (left_name, rhs_name) = match_output_matmul(plan)?;
    if left_name != plan.table || rhs_name == plan.table {
        return None;
    }
    Some(FusedMatmul { rhs_name, names })
}

fn extract_rhs<'a>(
    inputs: &'a BTreeMap<String, Batch>,
    rhs_name: &str,
    expected_k: usize,
    expected_n: usize,
) -> Option<&'a NativeArray> {
    let rhs = inputs
        .get(rhs_name)?
        .external_payload()
        .ok()?
        .as_any()
        .downcast_ref::<NativeArray>()?;
    if rhs.view().has_nulls() || rhs.shape() != [expected_k, expected_n] {
        return None;
    }
    Some(rhs)
}

#[inline]
fn eval_tile_columnar<T, L: Copy, R: Copy>(
    cols: &[&[L]],
    rhs: &[R],
    n_cols: usize,
    abs_start: usize,
    tile_len: usize,
    dst_cols: &mut [&mut [T]],
    tile_off: usize,
) where
    T: Copy + Default + Add<Output = T> + Mul<Output = T> + From<L> + From<R>,
{
    for (j, dst_col) in dst_cols.iter_mut().enumerate() {
        let dst = &mut dst_col[tile_off..tile_off + tile_len];
        for (k, col) in cols.iter().enumerate() {
            let weight = T::from(rhs[k * n_cols + j]);
            let src = &col[abs_start..abs_start + tile_len];
            for (acc, &x) in dst.iter_mut().zip(src) {
                *acc = *acc + T::from(x) * weight;
            }
        }
    }
}

fn eval_lane_columnar<T, L: Copy, R: Copy>(
    cols: &[&[L]],
    rhs: &[R],
    n_cols: usize,
    row_start: usize,
    lane_rows: usize,
    dst_cols: &mut [&mut [T]],
) where
    T: Copy + Default + Add<Output = T> + Mul<Output = T> + From<L> + From<R>,
{
    for tile_off in (0..lane_rows).step_by(L1_TILE) {
        let tile_len = L1_TILE.min(lane_rows - tile_off);
        eval_tile_columnar(
            cols,
            rhs,
            n_cols,
            row_start + tile_off,
            tile_len,
            dst_cols,
            tile_off,
        );
    }
}

fn split_output_strips<T>(
    outs: &mut [Vec<T>],
    strip_start: usize,
    strip_len: usize,
    chunk_rows: usize,
) -> Vec<(usize, Vec<&mut [T]>)> {
    let mut iters: Vec<_> = outs
        .iter_mut()
        .map(|col| col[strip_start..strip_start + strip_len].chunks_mut(chunk_rows))
        .collect();
    let mut lanes = Vec::new();
    let mut rel = 0_usize;
    loop {
        let mut group = Vec::with_capacity(iters.len());
        for iter in &mut iters {
            let Some(slice) = iter.next() else {
                return lanes;
            };
            group.push(slice);
        }
        let rows = group[0].len();
        lanes.push((strip_start + rel, group));
        rel += rows;
    }
}

fn eval_strip_parallel<T, L, R>(
    cols: &[&[L]],
    rhs: &[R],
    n_cols: usize,
    outs: &mut [Vec<T>],
    strip_range: std::ops::Range<usize>,
    lanes: usize,
) where
    T: Copy + Default + Add<Output = T> + Mul<Output = T> + From<L> + From<R> + Send,
    L: Copy + Sync,
    R: Copy + Sync,
{
    let strip_len = strip_range.len();
    let chunk_rows = strip_len.div_ceil(lanes).div_ceil(L1_TILE) * L1_TILE;
    let mut groups = split_output_strips(outs, strip_range.start, strip_len, chunk_rows);
    std::thread::scope(|scope| {
        let first = groups.remove(0);
        for (lane_start, mut lane_dst) in groups {
            let lane_rows = lane_dst[0].len();
            scope.spawn(move || {
                eval_lane_columnar::<T, L, R>(
                    cols,
                    rhs,
                    n_cols,
                    lane_start,
                    lane_rows,
                    &mut lane_dst,
                );
            });
        }
        let (first_start, mut first_dst) = first;
        let first_rows = first_dst[0].len();
        eval_lane_columnar::<T, L, R>(cols, rhs, n_cols, first_start, first_rows, &mut first_dst);
    });
}

fn compute_record_columns<T, L, R>(
    record: &RecordBatch,
    columns: &[usize],
    rhs: &[R],
    n_cols: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<ArrayRef>>
where
    T: ArrowPrimitiveType,
    T::Native: Copy
        + Default
        + Add<Output = T::Native>
        + Mul<Output = T::Native>
        + From<L::Native>
        + From<R>
        + Send,
    L: ArrowPrimitiveType,
    L::Native: Copy + Sync,
    R: Copy + Sync,
{
    let rows = record.num_rows();
    let cols: Vec<&[L::Native]> = columns
        .iter()
        .map(|&idx| {
            record
                .column(idx)
                .as_any()
                .downcast_ref::<PrimitiveArray<L>>()
                .expect("validated table column dtype")
                .values()
                .as_ref()
        })
        .collect();
    let mut outs: Vec<Vec<T::Native>> = (0..n_cols)
        .map(|_| vec![T::Native::default(); rows])
        .collect();
    for strip_start in (0..rows).step_by(ROW_STRIP) {
        check()?;
        let strip_len = ROW_STRIP.min(rows - strip_start);
        let ops = strip_len.saturating_mul(cols.len()).saturating_mul(n_cols);
        let lanes = parallel::array_lanes(ops, MIN_PARALLEL_OPS);
        if lanes <= 1 {
            let mut dst_refs: Vec<&mut [T::Native]> = outs
                .iter_mut()
                .map(|c| &mut c[strip_start..strip_start + strip_len])
                .collect();
            eval_lane_columnar::<T::Native, L::Native, R>(
                &cols,
                rhs,
                n_cols,
                strip_start,
                strip_len,
                &mut dst_refs,
            );
        } else {
            eval_strip_parallel::<T::Native, L::Native, R>(
                &cols,
                rhs,
                n_cols,
                &mut outs,
                strip_start..strip_start + strip_len,
                lanes,
            );
        }
    }
    Ok(outs
        .into_iter()
        .map(|buf| Arc::new(PrimitiveArray::<T>::new(buf.into(), None)) as ArrayRef)
        .collect())
}

fn dispatch_record(
    record: &RecordBatch,
    columns: &[usize],
    left_dtype: DType,
    rhs_values: FloatValues<'_>,
    n_cols: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<ArrayRef>> {
    match (left_dtype, rhs_values) {
        (DType::Float64, FloatValues::Float64(rhs)) => {
            compute_record_columns::<Float64Type, Float64Type, f64>(
                record, columns, rhs, n_cols, check,
            )
        }
        (DType::Float64, FloatValues::Float32(rhs)) => {
            compute_record_columns::<Float64Type, Float64Type, f32>(
                record, columns, rhs, n_cols, check,
            )
        }
        (DType::Float32, FloatValues::Float64(rhs)) => {
            compute_record_columns::<Float64Type, Float32Type, f64>(
                record, columns, rhs, n_cols, check,
            )
        }
        (DType::Float32, FloatValues::Float32(rhs)) => {
            compute_record_columns::<Float32Type, Float32Type, f32>(
                record, columns, rhs, n_cols, check,
            )
        }
        _ => unreachable!("matched floating table dtype"),
    }
}

fn output_data_type(left: DType, rhs: FloatValues<'_>) -> DataType {
    if matches!((left, rhs), (DType::Float32, FloatValues::Float32(_))) {
        DataType::Float32
    } else {
        DataType::Float64
    }
}

fn build_attached_schema(source: &Schema, names: &[String], out_dtype: &DataType) -> Arc<Schema> {
    let mut fields = source.fields().to_vec();
    fields.extend(
        names
            .iter()
            .map(|name| Arc::new(Field::new(name, out_dtype.clone(), true))),
    );
    Arc::new(Schema::new_with_metadata(fields, source.metadata().clone()))
}

pub(super) fn try_execute_matmul(
    plan: &TablePlan,
    inputs: &BTreeMap<String, Batch>,
    packing: pack::Packing,
    check: &mut dyn FnMut() -> Result<()>,
) -> Option<Result<BTreeMap<String, Batch>>> {
    let fused = match_fused_matmul(plan, packing)?;
    let rhs = extract_rhs(
        inputs,
        fused.rhs_name,
        plan.columns.len(),
        fused.names.len(),
    )?;
    let rhs_values = rhs.view().packed_float()?;
    #[cfg(test)]
    super::run::FUSED_MATMUL_HITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    Some(run_fused(
        plan,
        &inputs[&plan.table],
        fused.names,
        rhs_values,
        check,
    ))
}

fn run_fused(
    plan: &TablePlan,
    input: &Batch,
    names: &[String],
    rhs_values: FloatValues<'_>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<BTreeMap<String, Batch>> {
    let table = input.table_payload()?;
    let out_dtype = output_data_type(plan.dtype, rhs_values);
    let schema = build_attached_schema(table.schema(), names, &out_dtype);
    let mut records = Vec::with_capacity(table.batches().len());
    for record in table.batches() {
        check()?;
        let new_cols = dispatch_record(
            record,
            &plan.columns,
            plan.dtype,
            rhs_values,
            names.len(),
            check,
        )?;
        let mut columns = record.columns().to_vec();
        columns.extend(new_cols);
        records.push(
            RecordBatch::try_new(Arc::clone(&schema), columns)
                .map_err(|_| invalid("outputs.schema", "could not construct attached table"))?,
        );
    }
    let result = Batch::table(records, input.metadata().clone())?;
    check()?;
    let out_name = plan.numeric.program.outputs[0].name.clone();
    Ok(BTreeMap::from([(out_name, result)]))
}
