//! Fast lookup maps, periodic-cycle UTF-8 probing, and fused binary float
//! evaluation for [`super::DimensionJoin`].

use std::sync::Arc;

use ahash::RandomState;
use datafusion::arrow::{
    array::{Array, ArrayRef, Float64Array, StringArray},
    buffer::NullBuffer,
    datatypes::ArrowNativeType,
    record_batch::RecordBatch,
};
use hashbrown::HashMap;
use tokio_util::sync::CancellationToken;

use super::{DimArithOp, DimFloatExpr, apply_dim_arith};

const MIN_PERIODIC_ROWS: usize = 128;
const MAX_PERIODIC_WIDTH: usize = 4_096;

#[inline]
fn hash_u64_slot(key: u64) -> usize {
    let mixed = (key ^ (key >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    usize::try_from(mixed >> 48).unwrap_or(0)
}

/// Packs a UTF-8 slice of length `<= 7` into a non-zero `u64` key whose top
/// byte encodes `len + 1` (reserving `0` for empty hash slots).
#[inline]
pub(super) fn pack_short_bytes_at(data: &[u8], start: usize, end: usize) -> Option<u64> {
    let len = end - start;
    if len > 7 {
        return None;
    }
    let payload = if start + 8 <= data.len() {
        let raw = u64::from_le_bytes(data[start..start + 8].try_into().ok()?);
        let mask = (1_u64 << (len * 8)) - 1;
        raw & mask
    } else {
        let mut buf = [0_u8; 8];
        buf[..len].copy_from_slice(&data[start..end]);
        u64::from_le_bytes(buf)
    };
    Some(payload | (u64::try_from(len + 1).ok()? << 56))
}

#[derive(Debug)]
struct ShortDimMap {
    keys: Vec<u64>,
    rows: Vec<u32>,
    mask: usize,
}

impl ShortDimMap {
    fn with_capacity(entries: usize) -> Self {
        let cap = entries.saturating_mul(2).next_power_of_two().max(16);
        Self {
            keys: vec![0; cap],
            rows: vec![0; cap],
            mask: cap - 1,
        }
    }

    #[inline]
    fn get(&self, key: u64) -> Option<u32> {
        let mut slot = hash_u64_slot(key) & self.mask;
        loop {
            let k = self.keys[slot];
            if k == key {
                return Some(self.rows[slot]);
            }
            if k == 0 {
                return None;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn insert_unique(&mut self, key: u64, row: u32) -> bool {
        let mut slot = hash_u64_slot(key) & self.mask;
        loop {
            let k = self.keys[slot];
            if k == key {
                return false;
            }
            if k == 0 {
                self.keys[slot] = key;
                self.rows[slot] = row;
                return true;
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

/// Flat short-key open-addressed table paired with a fallback `HashMap` for
/// UTF-8 keys longer than 7 bytes.
#[derive(Debug)]
pub(super) struct Utf8DimMap {
    short: ShortDimMap,
    long: HashMap<Box<[u8]>, u32, RandomState>,
    has_long: bool,
}

impl Utf8DimMap {
    pub(super) fn build(arr: &StringArray, stop: &CancellationToken) -> Option<Self> {
        let offsets = arr.value_offsets();
        let data = arr.value_data();
        let mut short = ShortDimMap::with_capacity(arr.len());
        let mut long = HashMap::with_hasher(RandomState::new());
        for row in 0..arr.len() {
            if row.is_multiple_of(4096) && stop.is_cancelled() {
                return None;
            }
            let idx = u32::try_from(row).ok()?;
            let s = offsets[row].as_usize();
            let e = offsets[row + 1].as_usize();
            if let Some(packed) = pack_short_bytes_at(data, s, e) {
                if !short.insert_unique(packed, idx) {
                    return None;
                }
            } else if long.insert(Box::<[u8]>::from(&data[s..e]), idx).is_some() {
                return None;
            }
        }
        let has_long = !long.is_empty();
        Some(Self {
            short,
            long,
            has_long,
        })
    }

    #[inline]
    pub(super) fn get_at(&self, data: &[u8], start: usize, end: usize) -> Option<u32> {
        if let Some(packed) = pack_short_bytes_at(data, start, end) {
            return self.short.get(packed);
        }
        if self.has_long {
            return self.long.get(&data[start..end]).copied();
        }
        None
    }
}

pub(super) enum InnerProbe {
    Empty,
    PeriodicAllMatched(Vec<u32>),
    AllMatched(Vec<u32>),
    Filtered {
        left_rows: Vec<u32>,
        right_rows: Vec<u32>,
    },
}

#[inline]
fn offsets_match_shifted(actual: &[i32], expected: &[i32], delta: i32) -> bool {
    actual
        .iter()
        .zip(expected)
        .all(|(&a, &b)| a.wrapping_sub(b) == delta)
}

fn find_candidate_period(
    offsets: &[i32],
    data: &[u8],
    start: usize,
    max_w: usize,
) -> Option<usize> {
    let first_s = offsets[start].as_usize();
    let first_e = offsets[start + 1].as_usize();
    let first = &data[first_s..first_e];
    for w in 1..=max_w {
        let s = offsets[start + w].as_usize();
        let e = offsets[start + w + 1].as_usize();
        if e - s == first.len() && &data[s..e] == first {
            return Some(w);
        }
    }
    None
}

fn verify_cycle_span(
    offsets: &[i32],
    data: &[u8],
    ref_offs: &[i32],
    cycle_bytes: &[u8],
    pos: usize,
    span: usize,
) -> bool {
    let off = &offsets[pos..=pos + span];
    let delta = off[0].wrapping_sub(ref_offs[0]);
    let expected_len = (ref_offs[span] - ref_offs[0]).as_usize();
    if (off[span] - off[0]).as_usize() != expected_len {
        return false;
    }
    if !offsets_match_shifted(off, &ref_offs[..=span], delta) {
        return false;
    }
    data[off[0].as_usize()..off[span].as_usize()] == cycle_bytes[..expected_len]
}

fn verify_utf8_period(offsets: &[i32], data: &[u8], start: usize, len: usize, w: usize) -> bool {
    let ref_offs = &offsets[start..=start + w];
    let cycle_bytes = &data[ref_offs[0].as_usize()..ref_offs[w].as_usize()];
    let mut pos = start + w;
    let full_end = start + len - w;
    while pos <= full_end {
        if !verify_cycle_span(offsets, data, ref_offs, cycle_bytes, pos, w) {
            return false;
        }
        pos += w;
    }
    let rem = start + len - pos;
    rem == 0 || verify_cycle_span(offsets, data, ref_offs, cycle_bytes, pos, rem)
}

pub(super) fn detect_utf8_periodic_all_matched(
    arr: &StringArray,
    start: usize,
    len: usize,
    map: &Utf8DimMap,
) -> Option<Vec<u32>> {
    if arr.null_count() != 0 || len < MIN_PERIODIC_ROWS {
        return None;
    }
    let offsets = arr.value_offsets();
    let data = arr.value_data();
    let max_w = MAX_PERIODIC_WIDTH.min(len / 2);
    let w = find_candidate_period(offsets, data, start, max_w)?;
    if !verify_utf8_period(offsets, data, start, len, w) {
        return None;
    }
    let mut cycle = Vec::with_capacity(w);
    for row in start..start + w {
        let rr = map.get_at(data, offsets[row].as_usize(), offsets[row + 1].as_usize())?;
        cycle.push(rr);
    }
    Some(cycle)
}

pub(super) fn probe_utf8_left_fast(
    arr: &StringArray,
    start: usize,
    len: usize,
    map: &Utf8DimMap,
) -> Vec<Option<u32>> {
    let offsets = arr.value_offsets();
    let data = arr.value_data();
    let has_nulls = arr.null_count() != 0;
    (start..start + len)
        .map(|row| {
            if has_nulls && !arr.is_valid(row) {
                return None;
            }
            map.get_at(data, offsets[row].as_usize(), offsets[row + 1].as_usize())
        })
        .collect()
}

fn backfill_left_rows(start: usize, matched_len: usize, cap: usize) -> Vec<u32> {
    let mut left_rows = Vec::with_capacity(cap);
    for prev in start..start + matched_len {
        left_rows.push(u32::try_from(prev).expect("row fits u32"));
    }
    left_rows
}

fn finish_inner_probe(left_rows: Option<Vec<u32>>, right_rows: Vec<u32>) -> InnerProbe {
    if right_rows.is_empty() {
        return InnerProbe::Empty;
    }
    match left_rows {
        None => InnerProbe::AllMatched(right_rows),
        Some(left_rows) => InnerProbe::Filtered {
            left_rows,
            right_rows,
        },
    }
}

fn probe_utf8_short_no_nulls(
    offsets: &[i32],
    data: &[u8],
    start: usize,
    len: usize,
    short: &ShortDimMap,
) -> InnerProbe {
    let mut right_rows = Vec::with_capacity(len);
    for row in start..start + len {
        let s = offsets[row].as_usize();
        let e = offsets[row + 1].as_usize();
        let Some(hit) = pack_short_bytes_at(data, s, e).and_then(|k| short.get(k)) else {
            let mut left_rows = backfill_left_rows(start, right_rows.len(), len);
            for rem_row in (row + 1)..start + len {
                let rs = offsets[rem_row].as_usize();
                let re = offsets[rem_row + 1].as_usize();
                if let Some(rr) = pack_short_bytes_at(data, rs, re).and_then(|k| short.get(k)) {
                    left_rows.push(u32::try_from(rem_row).expect("row fits u32"));
                    right_rows.push(rr);
                }
            }
            return finish_inner_probe(Some(left_rows), right_rows);
        };
        right_rows.push(hit);
    }
    finish_inner_probe(None, right_rows)
}

fn probe_utf8_general(arr: &StringArray, start: usize, len: usize, map: &Utf8DimMap) -> InnerProbe {
    let offsets = arr.value_offsets();
    let data = arr.value_data();
    let has_nulls = arr.null_count() != 0;
    let mut right_rows = Vec::with_capacity(len);
    let mut left_rows: Option<Vec<u32>> = None;
    for row in start..start + len {
        let hit = if has_nulls && !arr.is_valid(row) {
            None
        } else {
            map.get_at(data, offsets[row].as_usize(), offsets[row + 1].as_usize())
        };
        if let Some(rr) = hit {
            if let Some(lr) = left_rows.as_mut() {
                lr.push(u32::try_from(row).expect("row fits u32"));
            }
            right_rows.push(rr);
        } else if left_rows.is_none() {
            left_rows = Some(backfill_left_rows(start, right_rows.len(), len));
        }
    }
    finish_inner_probe(left_rows, right_rows)
}

pub(super) fn probe_utf8_inner_fast(
    arr: &StringArray,
    start: usize,
    len: usize,
    map: &Utf8DimMap,
) -> InnerProbe {
    if let Some(cycle) = detect_utf8_periodic_all_matched(arr, start, len, map) {
        return InnerProbe::PeriodicAllMatched(cycle);
    }
    if arr.null_count() == 0 && !map.has_long {
        return probe_utf8_short_no_nulls(
            arr.value_offsets(),
            arr.value_data(),
            start,
            len,
            &map.short,
        );
    }
    probe_utf8_general(arr, start, len, map)
}

pub(super) fn probe_prim_inner_fast<K: Copy + Eq + std::hash::Hash>(
    vals: &[K],
    valid: Option<&NullBuffer>,
    start: usize,
    len: usize,
    map: &HashMap<K, u32, RandomState>,
) -> InnerProbe {
    let mut right_rows = Vec::with_capacity(len);
    let mut left_rows: Option<Vec<u32>> = None;
    for (offset, &key) in vals[start..start + len].iter().enumerate() {
        let row = start + offset;
        let hit = if valid.is_some_and(|n| !n.is_valid(row)) {
            None
        } else {
            map.get(&key).copied()
        };
        if let Some(rr) = hit {
            if let Some(lr) = left_rows.as_mut() {
                lr.push(u32::try_from(row).expect("row fits u32"));
            }
            right_rows.push(rr);
        } else if left_rows.is_none() {
            left_rows = Some(backfill_left_rows(start, right_rows.len(), len));
        }
    }
    finish_inner_probe(left_rows, right_rows)
}

pub(super) fn expand_periodic_rows(cycle: &[u32], len: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(len);
    let w = cycle.len();
    for _ in 0..(len / w) {
        out.extend_from_slice(cycle);
    }
    let rem = len % w;
    if rem > 0 {
        out.extend_from_slice(&cycle[..rem]);
    }
    out
}

#[derive(Clone, Copy)]
struct FusedBinarySpec {
    left_col: usize,
    right_col: usize,
    op: DimArithOp,
    left_first: bool,
}

fn match_fused_binary(expr: &DimFloatExpr) -> Option<FusedBinarySpec> {
    let DimFloatExpr::Binary { left, op, right } = expr else {
        return None;
    };
    match (left.as_ref(), right.as_ref()) {
        (DimFloatExpr::LeftCol(l), DimFloatExpr::RightCol(r)) => Some(FusedBinarySpec {
            left_col: *l,
            right_col: *r,
            op: *op,
            left_first: true,
        }),
        (DimFloatExpr::RightCol(r), DimFloatExpr::LeftCol(l)) => Some(FusedBinarySpec {
            left_col: *l,
            right_col: *r,
            op: *op,
            left_first: false,
        }),
        _ => None,
    }
}

fn non_null_f64_slice(batch: &RecordBatch, col: usize) -> Option<&[f64]> {
    let arr = batch.column(col).as_any().downcast_ref::<Float64Array>()?;
    (arr.null_count() == 0).then(|| arr.values().as_ref())
}

#[inline]
fn eval_pair(spec: FusedBinarySpec, l: f64, r: f64) -> f64 {
    if spec.left_first {
        apply_dim_arith(spec.op, l, r)
    } else {
        apply_dim_arith(spec.op, r, l)
    }
}

pub(super) fn try_eval_fused_periodic(
    expr: &DimFloatExpr,
    left_batch: &RecordBatch,
    right_batch: &RecordBatch,
    left_start: usize,
    len: usize,
    cycle: &[u32],
) -> Option<ArrayRef> {
    let spec = match_fused_binary(expr)?;
    let left_vals = &non_null_f64_slice(left_batch, spec.left_col)?[left_start..left_start + len];
    let right_vals = non_null_f64_slice(right_batch, spec.right_col)?;
    let w = cycle.len();
    let cycle_rhs: Vec<f64> = cycle.iter().map(|&rr| right_vals[rr as usize]).collect();
    let mut out = vec![0.0_f64; len];
    let mut src_chunks = left_vals.chunks_exact(w);
    let mut dst_chunks = out.chunks_exact_mut(w);
    for (dst, src) in dst_chunks.by_ref().zip(src_chunks.by_ref()) {
        for (d, (&l, &r)) in dst.iter_mut().zip(src.iter().zip(&cycle_rhs)) {
            *d = eval_pair(spec, l, r);
        }
    }
    for (d, (&l, &r)) in dst_chunks
        .into_remainder()
        .iter_mut()
        .zip(src_chunks.remainder().iter().zip(&cycle_rhs))
    {
        *d = eval_pair(spec, l, r);
    }
    Some(Arc::new(Float64Array::from(out)))
}

pub(super) fn try_eval_fused_contiguous(
    expr: &DimFloatExpr,
    left_batch: &RecordBatch,
    right_batch: &RecordBatch,
    left_start: usize,
    right_rows: &[u32],
) -> Option<ArrayRef> {
    let spec = match_fused_binary(expr)?;
    let left_vals =
        &non_null_f64_slice(left_batch, spec.left_col)?[left_start..left_start + right_rows.len()];
    let right_vals = non_null_f64_slice(right_batch, spec.right_col)?;
    let out: Vec<f64> = left_vals
        .iter()
        .zip(right_rows)
        .map(|(&l, &rr)| eval_pair(spec, l, right_vals[rr as usize]))
        .collect();
    Some(Arc::new(Float64Array::from(out)))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use datafusion::arrow::{
        array::{Int64Array, UInt64Array},
        compute::concat_batches,
        datatypes::{DataType, Field, Schema},
    };

    use super::*;
    use crate::{Batch, BatchMetadata, DataFusionConfig, DataFusionRuntime};

    #[test]
    fn utf8_dim_map_handles_empty_short_long_and_duplicates() {
        let stop = CancellationToken::new();
        let arr = StringArray::from(vec![
            "",
            "S0",
            "S000",
            "SEVEN77",
            "EIGHT_88",
            "LONG_KEY_123",
        ]);
        let map = Utf8DimMap::build(&arr, &stop).unwrap();
        let offsets = arr.value_offsets();
        let data = arr.value_data();
        for row in 0..arr.len() {
            assert_eq!(
                map.get_at(data, offsets[row].as_usize(), offsets[row + 1].as_usize()),
                Some(u32::try_from(row).unwrap())
            );
        }
        assert_eq!(map.get_at(b"MISSING", 0, 7), None);
        assert_eq!(map.get_at(b"MISSING_LONG", 0, 12), None);

        let dup_short = StringArray::from(vec!["S0", "S0"]);
        assert!(Utf8DimMap::build(&dup_short, &stop).is_none());
        let dup_long = StringArray::from(vec!["LONG_KEY_DUP", "LONG_KEY_DUP"]);
        assert!(Utf8DimMap::build(&dup_long, &stop).is_none());
    }

    #[test]
    fn periodic_utf8_rejects_boundary_shift_collision() {
        let stop = CancellationToken::new();
        let dim = StringArray::from(vec!["ab", "c", "a", "bc"]);
        let map = Utf8DimMap::build(&dim, &stop).unwrap();
        // Repeat ["ab", "c"] 100 times, then inject ["a", "bc"] which has the
        // exact same concatenated bytes "abc" but different string boundaries.
        let mut keys = Vec::with_capacity(202);
        for _ in 0..100 {
            keys.push("ab");
            keys.push("c");
        }
        keys.push("a");
        keys.push("bc");
        let left = StringArray::from(keys);
        assert!(detect_utf8_periodic_all_matched(&left, 0, left.len(), &map).is_none());
    }

    fn build_fast_dim_join_tables(entities: usize, rows: usize) -> BTreeMap<String, Batch> {
        let fact_schema = Arc::new(Schema::new(vec![
            Field::new("sequence", DataType::UInt64, false),
            Field::new("sym_per", DataType::Utf8, false),
            Field::new("sym_shuf", DataType::Utf8, false),
            Field::new("sym_long", DataType::Utf8, false),
            Field::new("sym_id", DataType::Int64, false),
            Field::new("price", DataType::Float64, false),
        ]));
        let dim_schema = Arc::new(Schema::new(vec![
            Field::new("sym_per", DataType::Utf8, false),
            Field::new("sym_shuf", DataType::Utf8, false),
            Field::new("sym_long", DataType::Utf8, false),
            Field::new("sym_id", DataType::Int64, false),
            Field::new("factor", DataType::Float64, false),
        ]));
        let fact_rec = RecordBatch::try_new(
            Arc::clone(&fact_schema),
            vec![
                Arc::new(UInt64Array::from_iter_values(0..rows as u64)) as ArrayRef,
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|i| format!("S{:03}", i % entities)),
                )),
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|i| format!("S{:03}", (i * 17 + 3) % (entities + 2))),
                )),
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|i| format!("LONG_TICKER_{:03}", (i * 13 + 5) % entities)),
                )),
                Arc::new(Int64Array::from_iter_values(
                    (0..rows).map(|i| i64::try_from((i * 7 + 1) % (entities + 1)).unwrap()),
                )),
                Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                    100.0 + f64::from(u32::try_from(i % 257).unwrap()) * 0.125
                }))),
            ],
        )
        .unwrap();
        let dim_rec = RecordBatch::try_new(
            Arc::clone(&dim_schema),
            vec![
                Arc::new(StringArray::from_iter_values(
                    (0..entities).map(|i| format!("S{i:03}")),
                )) as ArrayRef,
                Arc::new(StringArray::from_iter_values(
                    (0..entities).map(|i| format!("S{i:03}")),
                )),
                Arc::new(StringArray::from_iter_values(
                    (0..entities).map(|i| format!("LONG_TICKER_{i:03}")),
                )),
                Arc::new(Int64Array::from_iter_values(
                    0..i64::try_from(entities).unwrap(),
                )),
                Arc::new(Float64Array::from_iter_values(
                    (0..entities).map(|i| 1.0 + f64::from(u32::try_from(i).unwrap()) * 0.5),
                )),
            ],
        )
        .unwrap();
        BTreeMap::from([
            (
                "fact".to_owned(),
                Batch::table(vec![fact_rec], BatchMetadata::default()).unwrap(),
            ),
            (
                "dim".to_owned(),
                Batch::table(vec![dim_rec], BatchMetadata::default()).unwrap(),
            ),
        ])
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn dimension_join_periodic_shuffled_long_and_64k_match_datafusion() {
        let tables = build_fast_dim_join_tables(32, 64_000);
        let native_rt = DataFusionRuntime::with_batch_templates(
            DataFusionConfig {
                target_partitions: 4,
                enable_rolling_rewrite: true,
                ..DataFusionConfig::default()
            },
            Arc::default(),
            true,
        )
        .unwrap();
        let ref_rt = DataFusionRuntime::with_batch_templates(
            DataFusionConfig {
                target_partitions: 1,
                enable_rolling_rewrite: false,
                ..DataFusionConfig::default()
            },
            Arc::default(),
            true,
        )
        .unwrap();

        for (sql, expect_one_batch) in [
            (
                "SELECT f.sequence, f.price * d.factor AS v1, d.factor - f.price AS v2 \
                 FROM fact f INNER JOIN dim d ON f.sym_per = d.sym_per",
                true,
            ),
            (
                "SELECT f.sequence, f.price * d.factor AS v \
                 FROM fact f INNER JOIN dim d ON f.sym_shuf = d.sym_shuf",
                false,
            ),
            (
                "SELECT f.sequence, f.price + d.factor AS v \
                 FROM fact f INNER JOIN dim d ON f.sym_long = d.sym_long",
                true,
            ),
            (
                "SELECT f.sequence, f.price / d.factor AS v \
                 FROM fact f LEFT JOIN dim d ON f.sym_shuf = d.sym_shuf",
                true,
            ),
            (
                "SELECT f.sequence, f.price * d.factor AS v \
                 FROM fact f INNER JOIN dim d ON f.sym_id = d.sym_id",
                false,
            ),
        ] {
            let actual = native_rt.sql(sql, &tables, None).await.unwrap();
            let metric = native_rt.metrics().pop().unwrap();
            assert!(
                metric.physical_plan.contains("CalcFlowDimensionJoinExec"),
                "{}",
                metric.physical_plan
            );
            let p = actual.table_payload().unwrap();
            if expect_one_batch {
                assert_eq!(p.batches().len(), 4, "64k batch must emit four 16k batches");
            }
            let expected = ref_rt.sql(sql, &tables, None).await.unwrap();
            let ep = expected.table_payload().unwrap();
            let a = concat_batches(p.schema(), p.batches()).unwrap();
            let b = concat_batches(ep.schema(), ep.batches()).unwrap();
            assert_eq!(a.num_rows(), b.num_rows());
            assert_eq!(a, b, "mismatch for SQL: {sql}");
        }
    }
}
