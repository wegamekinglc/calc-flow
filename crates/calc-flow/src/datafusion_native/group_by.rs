//! Parallel chunk-local low-cardinality `GROUP BY` native executor.
//!
//! Matches single-table `GROUP BY key` queries on a single non-null `Utf8`,
//! `Int64`, or `UInt64` key with at most `4096` distinct groups and
//! `SUM`/`COUNT`/`MIN`/`MAX`/`AVG` aggregates over `Float64`/`Int64` columns.
//! Falls back cleanly to `DataFusion` when the group cap is exceeded or any key
//! is null.

use std::{cmp::Ordering, collections::BTreeMap, ops::Range, sync::Arc};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{Array, ArrayRef, Float64Array, Int64Array, StringArray, UInt64Array},
        datatypes::{DataType, Schema, SchemaRef},
        record_batch::RecordBatch,
    },
    common::{DataFusionError, Result as DataFusionResult, ScalarValue, runtime::SpawnedTask},
    functions_aggregate::{
        average::Avg,
        count::Count as CountAggregate,
        min_max::{Max, Min},
        sum::Sum,
    },
    logical_expr::{Aggregate, Expr, LogicalPlan, TableScan, expr::AggregateFunction},
    physical_plan::{
        SendableRecordBatchStream, metrics::BaselineMetrics, stream::RecordBatchStreamAdapter,
    },
};
use futures::stream;
use hashbrown::HashMap;
use tokio_util::sync::CancellationToken;

use crate::{Batch, datafusion_rolling::ordered_keys::split_ranges};

const MAX_GROUPS: usize = 4096;
const MIN_PARALLEL_ROWS: usize = 32_768;
const MAX_LANES: usize = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum KeyKind {
    Utf8,
    Int64,
    UInt64,
}

#[derive(Clone, Copy, Debug)]
enum AggOp {
    CountAll,
    CountCol(usize),
    SumF64(usize),
    SumI64(usize),
    MinF64(usize),
    MaxF64(usize),
    MinI64(usize),
    MaxI64(usize),
    AvgF64(usize),
    AvgI64(usize),
}

impl AggOp {
    fn output_type(self) -> DataType {
        match self {
            Self::CountAll
            | Self::CountCol(_)
            | Self::SumI64(_)
            | Self::MinI64(_)
            | Self::MaxI64(_) => DataType::Int64,
            Self::SumF64(_)
            | Self::MinF64(_)
            | Self::MaxF64(_)
            | Self::AvgF64(_)
            | Self::AvgI64(_) => DataType::Float64,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum OutputSource {
    Key,
    Agg(usize),
}

#[derive(Debug)]
enum GlobalKeys {
    Utf8(Vec<String>),
    Int64(Vec<i64>),
    UInt64(Vec<u64>),
}

impl GlobalKeys {
    fn len(&self) -> usize {
        match self {
            Self::Utf8(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::UInt64(v) => v.len(),
        }
    }

    fn to_array(&self) -> ArrayRef {
        match self {
            Self::Utf8(v) => Arc::new(StringArray::from_iter_values(v.iter().map(String::as_str))),
            Self::Int64(v) => Arc::new(Int64Array::from_iter_values(v.iter().copied())),
            Self::UInt64(v) => Arc::new(UInt64Array::from_iter_values(v.iter().copied())),
        }
    }
}

#[derive(Debug)]
struct ChunkPartition {
    batch_range: Range<usize>,
    local_groups: usize,
    local_ids: Vec<Vec<u16>>,
    remap: Vec<u16>,
}

#[derive(Debug)]
struct GroupByWork {
    batches: Arc<[RecordBatch]>,
    chunks: Vec<ChunkPartition>,
    global_keys: GlobalKeys,
    aggs: Vec<AggOp>,
    outputs: Vec<OutputSource>,
}

#[derive(Debug)]
pub(super) struct NativeGroupBy {
    work: Arc<GroupByWork>,
    lanes: usize,
}

#[derive(Debug)]
pub(super) struct GroupBySpec {
    key_col: usize,
    key_kind: KeyKind,
    aggs: Vec<AggOp>,
    outputs: Vec<OutputSource>,
}

fn unwrap_alias(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = &alias.expr;
    }
    expr
}

fn col_idx(name: &str, proj: Option<&[usize]>, schema: &Schema) -> Option<usize> {
    let idx = schema.index_of(name).ok()?;
    if proj.is_some_and(|p| !p.contains(&idx)) {
        return None;
    }
    Some(idx)
}

fn match_plan(logical: &LogicalPlan) -> Option<(Option<&[Expr]>, &Aggregate, &TableScan)> {
    match logical {
        LogicalPlan::Projection(proj) => {
            let LogicalPlan::Aggregate(agg) = proj.input.as_ref() else {
                return None;
            };
            let LogicalPlan::TableScan(scan) = agg.input.as_ref() else {
                return None;
            };
            Some((Some(&proj.expr), agg, scan))
        }
        LogicalPlan::Aggregate(agg) => {
            let LogicalPlan::TableScan(scan) = agg.input.as_ref() else {
                return None;
            };
            Some((None, agg, scan))
        }
        _ => None,
    }
}

fn key_kind_of(dt: &DataType) -> Option<KeyKind> {
    match dt {
        DataType::Utf8 => Some(KeyKind::Utf8),
        DataType::Int64 => Some(KeyKind::Int64),
        DataType::UInt64 => Some(KeyKind::UInt64),
        _ => None,
    }
}

fn parse_count_arg(expr: &Expr, proj: Option<&[usize]>, schema: &Schema) -> Option<AggOp> {
    match unwrap_alias(expr) {
        Expr::Literal(
            ScalarValue::Int64(Some(1))
            | ScalarValue::UInt8(Some(1))
            | ScalarValue::Int32(Some(1))
            | ScalarValue::UInt64(Some(1)),
            _,
        ) => Some(AggOp::CountAll),
        Expr::Column(c) => Some(AggOp::CountCol(col_idx(c.name(), proj, schema)?)),
        _ => None,
    }
}

fn parse_avg_col(
    c: &datafusion::common::Column,
    proj: Option<&[usize]>,
    schema: &Schema,
) -> Option<AggOp> {
    let idx = col_idx(c.name(), proj, schema)?;
    match schema.field(idx).data_type() {
        DataType::Float64 => Some(AggOp::AvgF64(idx)),
        DataType::Int64 => Some(AggOp::AvgI64(idx)),
        _ => None,
    }
}

fn parse_avg_arg(expr: &Expr, proj: Option<&[usize]>, schema: &Schema) -> Option<AggOp> {
    match unwrap_alias(expr) {
        Expr::Column(c) => parse_avg_col(c, proj, schema),
        Expr::Cast(cast) if cast.field.data_type() == &DataType::Float64 => {
            let Expr::Column(c) = unwrap_alias(&cast.expr) else {
                return None;
            };
            let idx = col_idx(c.name(), proj, schema)?;
            (schema.field(idx).data_type() == &DataType::Int64).then_some(AggOp::AvgI64(idx))
        }
        _ => None,
    }
}

fn agg_for_numeric_kind(is_sum: bool, is_max: bool, dt: &DataType, idx: usize) -> Option<AggOp> {
    match (is_sum, is_max, dt) {
        (true, _, DataType::Float64) => Some(AggOp::SumF64(idx)),
        (true, _, DataType::Int64) => Some(AggOp::SumI64(idx)),
        (false, false, DataType::Float64) => Some(AggOp::MinF64(idx)),
        (false, false, DataType::Int64) => Some(AggOp::MinI64(idx)),
        (false, true, DataType::Float64) => Some(AggOp::MaxF64(idx)),
        (false, true, DataType::Int64) => Some(AggOp::MaxI64(idx)),
        _ => None,
    }
}

fn parse_numeric_agg(
    func: &AggregateFunction,
    col_expr: &Expr,
    proj: Option<&[usize]>,
    schema: &Schema,
) -> Option<AggOp> {
    let Expr::Column(c) = unwrap_alias(col_expr) else {
        return None;
    };
    let idx = col_idx(c.name(), proj, schema)?;
    let dt = schema.field(idx).data_type();
    let inner = func.func.inner();
    if inner.downcast_ref::<Sum>().is_some() {
        return agg_for_numeric_kind(true, false, dt, idx);
    }
    if inner.downcast_ref::<Min>().is_some() {
        return agg_for_numeric_kind(false, false, dt, idx);
    }
    if inner.downcast_ref::<Max>().is_some() {
        return agg_for_numeric_kind(false, true, dt, idx);
    }
    None
}

fn is_plain_agg_params(p: &datafusion::logical_expr::expr::AggregateFunctionParams) -> bool {
    p.filter.is_none() && !p.distinct && p.order_by.is_empty() && p.null_treatment.is_none()
}

fn dispatch_agg_expr(
    func: &AggregateFunction,
    arg: &Expr,
    proj: Option<&[usize]>,
    schema: &Schema,
) -> Option<AggOp> {
    let inner = func.func.inner();
    if inner.downcast_ref::<CountAggregate>().is_some() {
        return parse_count_arg(arg, proj, schema);
    }
    if inner.downcast_ref::<Avg>().is_some() {
        return parse_avg_arg(arg, proj, schema);
    }
    parse_numeric_agg(func, arg, proj, schema)
}

fn parse_agg_expr(expr: &Expr, proj: Option<&[usize]>, schema: &Schema) -> Option<AggOp> {
    let Expr::AggregateFunction(func) = unwrap_alias(expr) else {
        return None;
    };
    if !is_plain_agg_params(&func.params) {
        return None;
    }
    let [arg] = func.params.args.as_slice() else {
        return None;
    };
    dispatch_agg_expr(func, arg, proj, schema)
}

fn project_sources(
    proj_exprs: Option<&[Expr]>,
    agg: &Aggregate,
    agg_len: usize,
) -> Option<Vec<OutputSource>> {
    let Some(exprs) = proj_exprs else {
        return Some(
            std::iter::once(OutputSource::Key)
                .chain((0..agg_len).map(OutputSource::Agg))
                .collect(),
        );
    };
    exprs
        .iter()
        .map(|expr| {
            let Expr::Column(c) = unwrap_alias(expr) else {
                return None;
            };
            let idx = agg.schema.index_of_column(c).ok()?;
            Some(if idx == 0 {
                OutputSource::Key
            } else {
                OutputSource::Agg(idx - 1)
            })
        })
        .collect()
}

fn resolve_outputs(
    proj_exprs: Option<&[Expr]>,
    agg: &Aggregate,
    key_dt: &DataType,
    aggs: &[AggOp],
    out_schema: &Schema,
) -> Option<Vec<OutputSource>> {
    let sources = project_sources(proj_exprs, agg, aggs.len())?;
    if sources.len() != out_schema.fields().len() {
        return None;
    }
    let types_match = sources
        .iter()
        .zip(out_schema.fields())
        .all(|(&src, field)| {
            let expected = match src {
                OutputSource::Key => key_dt.clone(),
                OutputSource::Agg(i) => aggs[i].output_type(),
            };
            field.data_type() == &expected
        });
    types_match.then_some(sources)
}

fn has_null_key(batches: &[RecordBatch], key_col: usize) -> bool {
    batches.iter().any(|b| b.column(key_col).null_count() != 0)
}

enum LocalKeys {
    Utf8(Vec<String>),
    Int64(Vec<i64>),
    UInt64(Vec<u64>),
}

struct ChunkKeyResult {
    keys: LocalKeys,
    local_ids: Vec<Vec<u16>>,
}

fn encode_chunk_utf8(
    batches: &[RecordBatch],
    key_col: usize,
    stop: &CancellationToken,
) -> Option<ChunkKeyResult> {
    let mut map: HashMap<&str, u16, RandomState> = HashMap::with_hasher(RandomState::new());
    let mut keys = Vec::new();
    let mut local_ids = Vec::with_capacity(batches.len());
    for batch in batches {
        if stop.is_cancelled() {
            return None;
        }
        let col = batch
            .column(key_col)
            .as_any()
            .downcast_ref::<StringArray>()?;
        let mut ids = Vec::with_capacity(col.len());
        for row in 0..col.len() {
            let s = col.value(row);
            let id = if let Some(&existing) = map.get(s) {
                existing
            } else {
                if keys.len() >= MAX_GROUPS {
                    return None;
                }
                let next = u16::try_from(keys.len()).ok()?;
                map.insert(s, next);
                keys.push(s.to_owned());
                next
            };
            ids.push(id);
        }
        local_ids.push(ids);
    }
    Some(ChunkKeyResult {
        keys: LocalKeys::Utf8(keys),
        local_ids,
    })
}

fn encode_chunk_int<K: Copy + Eq + std::hash::Hash>(
    batches: &[RecordBatch],
    stop: &CancellationToken,
    mut slice_of: impl FnMut(&RecordBatch) -> Option<&[K]>,
) -> Option<(Vec<K>, Vec<Vec<u16>>)> {
    let mut map: HashMap<K, u16, RandomState> = HashMap::with_hasher(RandomState::new());
    let mut keys = Vec::new();
    let mut local_ids = Vec::with_capacity(batches.len());
    for batch in batches {
        if stop.is_cancelled() {
            return None;
        }
        let vals = slice_of(batch)?;
        let mut ids = Vec::with_capacity(vals.len());
        for &k in vals {
            let id = if let Some(&existing) = map.get(&k) {
                existing
            } else {
                if keys.len() >= MAX_GROUPS {
                    return None;
                }
                let next = u16::try_from(keys.len()).ok()?;
                map.insert(k, next);
                keys.push(k);
                next
            };
            ids.push(id);
        }
        local_ids.push(ids);
    }
    Some((keys, local_ids))
}

fn encode_chunk(
    batches: &[RecordBatch],
    key_col: usize,
    kind: KeyKind,
    stop: &CancellationToken,
) -> Option<ChunkKeyResult> {
    match kind {
        KeyKind::Utf8 => encode_chunk_utf8(batches, key_col, stop),
        KeyKind::Int64 => {
            let (keys, local_ids) = encode_chunk_int(batches, stop, |b| {
                b.column(key_col)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .map(|a| a.values().as_ref())
            })?;
            Some(ChunkKeyResult {
                keys: LocalKeys::Int64(keys),
                local_ids,
            })
        }
        KeyKind::UInt64 => {
            let (keys, local_ids) = encode_chunk_int(batches, stop, |b| {
                b.column(key_col)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .map(|a| a.values().as_ref())
            })?;
            Some(ChunkKeyResult {
                keys: LocalKeys::UInt64(keys),
                local_ids,
            })
        }
    }
}

fn merge_utf8_keys(
    parts: Vec<(Range<usize>, ChunkKeyResult)>,
) -> Option<(GlobalKeys, Vec<ChunkPartition>)> {
    let mut map: HashMap<String, u16, RandomState> = HashMap::with_hasher(RandomState::new());
    let mut global = Vec::new();
    let mut chunks = Vec::with_capacity(parts.len());
    for (batch_range, part) in parts {
        let LocalKeys::Utf8(local_keys) = part.keys else {
            return None;
        };
        let local_groups = local_keys.len();
        let mut remap = Vec::with_capacity(local_groups);
        for key in local_keys {
            let gid = if let Some(&existing) = map.get(&key) {
                existing
            } else {
                if global.len() >= MAX_GROUPS {
                    return None;
                }
                let next = u16::try_from(global.len()).ok()?;
                map.insert(key.clone(), next);
                global.push(key);
                next
            };
            remap.push(gid);
        }
        chunks.push(ChunkPartition {
            batch_range,
            local_groups,
            local_ids: part.local_ids,
            remap,
        });
    }
    Some((GlobalKeys::Utf8(global), chunks))
}

type PrimChunkPart<K> = (Range<usize>, Vec<K>, Vec<Vec<u16>>);

fn merge_prim_keys<K: Copy + Eq + std::hash::Hash>(
    parts: Vec<PrimChunkPart<K>>,
) -> Option<(Vec<K>, Vec<ChunkPartition>)> {
    let mut map: HashMap<K, u16, RandomState> = HashMap::with_hasher(RandomState::new());
    let mut global = Vec::new();
    let mut chunks = Vec::with_capacity(parts.len());
    for (batch_range, local_keys, local_ids) in parts {
        let local_groups = local_keys.len();
        let mut remap = Vec::with_capacity(local_groups);
        for key in local_keys {
            let gid = if let Some(&existing) = map.get(&key) {
                existing
            } else {
                if global.len() >= MAX_GROUPS {
                    return None;
                }
                let next = u16::try_from(global.len()).ok()?;
                map.insert(key, next);
                global.push(key);
                next
            };
            remap.push(gid);
        }
        chunks.push(ChunkPartition {
            batch_range,
            local_groups,
            local_ids,
            remap,
        });
    }
    Some((global, chunks))
}

fn merge_i64_chunks(
    parts: Vec<(Range<usize>, ChunkKeyResult)>,
) -> Option<(GlobalKeys, Vec<ChunkPartition>)> {
    let unwrapped = parts
        .into_iter()
        .map(|(r, p)| match p.keys {
            LocalKeys::Int64(k) => Some((r, k, p.local_ids)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let (global, chunks) = merge_prim_keys(unwrapped)?;
    Some((GlobalKeys::Int64(global), chunks))
}

fn merge_u64_chunks(
    parts: Vec<(Range<usize>, ChunkKeyResult)>,
) -> Option<(GlobalKeys, Vec<ChunkPartition>)> {
    let unwrapped = parts
        .into_iter()
        .map(|(r, p)| match p.keys {
            LocalKeys::UInt64(k) => Some((r, k, p.local_ids)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let (global, chunks) = merge_prim_keys(unwrapped)?;
    Some((GlobalKeys::UInt64(global), chunks))
}

fn merge_chunk_keys(
    kind: KeyKind,
    parts: Vec<(Range<usize>, ChunkKeyResult)>,
) -> Option<(GlobalKeys, Vec<ChunkPartition>)> {
    match kind {
        KeyKind::Utf8 => merge_utf8_keys(parts),
        KeyKind::Int64 => merge_i64_chunks(parts),
        KeyKind::UInt64 => merge_u64_chunks(parts),
    }
}

enum AggState {
    Count(Vec<i64>),
    SumF64 {
        acc: Vec<(f64, bool)>,
        col: usize,
    },
    SumI64 {
        acc: Vec<(i64, bool)>,
        col: usize,
    },
    ExtF64 {
        vals: Vec<Option<f64>>,
        is_max: bool,
        col: usize,
    },
    ExtI64 {
        vals: Vec<Option<i64>>,
        is_max: bool,
        col: usize,
    },
    Avg(Vec<(f64, u64)>),
}

impl AggState {
    fn new(op: AggOp, groups: usize) -> Self {
        match op {
            AggOp::CountAll | AggOp::CountCol(_) => Self::Count(vec![0; groups]),
            AggOp::SumF64(col) => Self::SumF64 {
                acc: vec![(0.0, false); groups],
                col,
            },
            AggOp::SumI64(col) => Self::SumI64 {
                acc: vec![(0, false); groups],
                col,
            },
            AggOp::MinF64(col) | AggOp::MaxF64(col) => Self::ExtF64 {
                vals: vec![None; groups],
                is_max: matches!(op, AggOp::MaxF64(_)),
                col,
            },
            AggOp::MinI64(col) | AggOp::MaxI64(col) => Self::ExtI64 {
                vals: vec![None; groups],
                is_max: matches!(op, AggOp::MaxI64(_)),
                col,
            },
            AggOp::AvgF64(_) | AggOp::AvgI64(_) => Self::Avg(vec![(0.0, 0); groups]),
        }
    }

    fn update(&mut self, op: AggOp, batch: &RecordBatch, ids: &[u16]) {
        match self {
            Self::Count(counts) => update_count(counts, op, batch, ids),
            Self::SumF64 { acc, col } => update_sum_f64(acc, batch.column(*col).as_ref(), ids),
            Self::SumI64 { acc, col } => update_sum_i64(acc, batch.column(*col).as_ref(), ids),
            Self::ExtF64 { vals, is_max, col } => {
                update_ext_f64(vals, batch.column(*col).as_ref(), ids, *is_max);
            }
            Self::ExtI64 { vals, is_max, col } => {
                update_ext_i64(vals, batch.column(*col).as_ref(), ids, *is_max);
            }
            Self::Avg(acc) => update_avg(acc, op, batch, ids),
        }
    }

    fn merge_from(&mut self, other: &Self, remap: &[u16]) {
        match (self, other) {
            (Self::Count(dst), Self::Count(src)) => merge_counts(dst, src, remap),
            (Self::SumF64 { acc: dst, .. }, Self::SumF64 { acc: src, .. }) => {
                merge_sum_f64(dst, src, remap);
            }
            (Self::SumI64 { acc: dst, .. }, Self::SumI64 { acc: src, .. }) => {
                merge_sum_i64(dst, src, remap);
            }
            (
                Self::ExtF64 {
                    vals: dst, is_max, ..
                },
                Self::ExtF64 { vals: src, .. },
            ) => {
                merge_ext_f64(dst, src, remap, *is_max);
            }
            (
                Self::ExtI64 {
                    vals: dst, is_max, ..
                },
                Self::ExtI64 { vals: src, .. },
            ) => {
                merge_ext_i64(dst, src, remap, *is_max);
            }
            (Self::Avg(dst), Self::Avg(src)) => merge_avg(dst, src, remap),
            _ => unreachable!("matched AggState merge"),
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG converts u64 count to Float64"
    )]
    fn finish(self) -> ArrayRef {
        match self {
            Self::Count(v) => Arc::new(Int64Array::from_iter_values(v)),
            Self::SumF64 { acc, .. } => Arc::new(
                acc.into_iter()
                    .map(|(s, ok)| ok.then_some(s))
                    .collect::<Float64Array>(),
            ),
            Self::SumI64 { acc, .. } => Arc::new(
                acc.into_iter()
                    .map(|(s, ok)| ok.then_some(s))
                    .collect::<Int64Array>(),
            ),
            Self::ExtF64 { vals, .. } => Arc::new(vals.into_iter().collect::<Float64Array>()),
            Self::ExtI64 { vals, .. } => Arc::new(vals.into_iter().collect::<Int64Array>()),
            Self::Avg(v) => Arc::new(
                v.into_iter()
                    .map(|(s, c)| (c != 0).then(|| s / c as f64))
                    .collect::<Float64Array>(),
            ),
        }
    }
}

fn merge_counts(dst: &mut [i64], src: &[i64], remap: &[u16]) {
    for (l, &g) in remap.iter().enumerate() {
        dst[usize::from(g)] += src[l];
    }
}

fn update_count(counts: &mut [i64], op: AggOp, batch: &RecordBatch, ids: &[u16]) {
    match op {
        AggOp::CountAll => {
            for &g in ids {
                counts[usize::from(g)] += 1;
            }
        }
        AggOp::CountCol(col) => update_count_col(counts, batch.column(col).as_ref(), ids),
        _ => unreachable!("count op"),
    }
}

fn update_avg(acc: &mut [(f64, u64)], op: AggOp, batch: &RecordBatch, ids: &[u16]) {
    match op {
        AggOp::AvgF64(col) => update_avg_f64(acc, batch.column(col).as_ref(), ids),
        AggOp::AvgI64(col) => update_avg_i64(acc, batch.column(col).as_ref(), ids),
        _ => unreachable!("avg op"),
    }
}

fn update_count_col(counts: &mut [i64], col: &dyn Array, ids: &[u16]) {
    if col.null_count() == 0 {
        for &g in ids {
            counts[usize::from(g)] += 1;
        }
        return;
    }
    for (row, &g) in ids.iter().enumerate() {
        if col.is_valid(row) {
            counts[usize::from(g)] += 1;
        }
    }
}

fn update_sum_f64(acc: &mut [(f64, bool)], col: &dyn Array, ids: &[u16]) {
    let arr = col
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("Float64");
    let vals = arr.values();
    if arr.null_count() == 0 {
        for (row, &g) in ids.iter().enumerate() {
            let slot = &mut acc[usize::from(g)];
            slot.0 += vals[row];
            slot.1 = true;
        }
        return;
    }
    for (row, &g) in ids.iter().enumerate() {
        if arr.is_valid(row) {
            let slot = &mut acc[usize::from(g)];
            slot.0 += vals[row];
            slot.1 = true;
        }
    }
}

fn update_sum_i64(acc: &mut [(i64, bool)], col: &dyn Array, ids: &[u16]) {
    let arr = col.as_any().downcast_ref::<Int64Array>().expect("Int64");
    let vals = arr.values();
    if arr.null_count() == 0 {
        for (row, &g) in ids.iter().enumerate() {
            let slot = &mut acc[usize::from(g)];
            slot.0 = slot.0.wrapping_add(vals[row]);
            slot.1 = true;
        }
        return;
    }
    for (row, &g) in ids.iter().enumerate() {
        if arr.is_valid(row) {
            let slot = &mut acc[usize::from(g)];
            slot.0 = slot.0.wrapping_add(vals[row]);
            slot.1 = true;
        }
    }
}

fn update_ext_f64(acc: &mut [Option<f64>], col: &dyn Array, ids: &[u16], is_max: bool) {
    let arr = col
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("Float64");
    let vals = arr.values();
    let want = if is_max {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    let has_nulls = arr.null_count() != 0;
    for (row, &g) in ids.iter().enumerate() {
        if has_nulls && !arr.is_valid(row) {
            continue;
        }
        let v = vals[row];
        let slot = &mut acc[usize::from(g)];
        if slot.is_none_or(|cur| v.total_cmp(&cur) == want) {
            *slot = Some(v);
        }
    }
}

fn update_ext_i64(acc: &mut [Option<i64>], col: &dyn Array, ids: &[u16], is_max: bool) {
    let arr = col.as_any().downcast_ref::<Int64Array>().expect("Int64");
    let vals = arr.values();
    let want = if is_max {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    let has_nulls = arr.null_count() != 0;
    for (row, &g) in ids.iter().enumerate() {
        if has_nulls && !arr.is_valid(row) {
            continue;
        }
        let v = vals[row];
        let slot = &mut acc[usize::from(g)];
        if slot.is_none_or(|cur| v.cmp(&cur) == want) {
            *slot = Some(v);
        }
    }
}

fn update_avg_f64(acc: &mut [(f64, u64)], col: &dyn Array, ids: &[u16]) {
    let arr = col
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("Float64");
    let vals = arr.values();
    if arr.null_count() == 0 {
        for (row, &g) in ids.iter().enumerate() {
            let slot = &mut acc[usize::from(g)];
            slot.0 += vals[row];
            slot.1 += 1;
        }
        return;
    }
    for (row, &g) in ids.iter().enumerate() {
        if arr.is_valid(row) {
            let slot = &mut acc[usize::from(g)];
            slot.0 += vals[row];
            slot.1 += 1;
        }
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "DataFusion AVG casts Int64 input to Float64 before accumulation"
)]
fn update_avg_i64(acc: &mut [(f64, u64)], col: &dyn Array, ids: &[u16]) {
    let arr = col.as_any().downcast_ref::<Int64Array>().expect("Int64");
    let vals = arr.values();
    let has_nulls = arr.null_count() != 0;
    for (row, &g) in ids.iter().enumerate() {
        if !has_nulls || arr.is_valid(row) {
            let slot = &mut acc[usize::from(g)];
            slot.0 += vals[row] as f64;
            slot.1 += 1;
        }
    }
}

fn merge_sum_f64(dst: &mut [(f64, bool)], src: &[(f64, bool)], remap: &[u16]) {
    for (l, &g) in remap.iter().enumerate() {
        if src[l].1 {
            let slot = &mut dst[usize::from(g)];
            slot.0 += src[l].0;
            slot.1 = true;
        }
    }
}

fn merge_sum_i64(dst: &mut [(i64, bool)], src: &[(i64, bool)], remap: &[u16]) {
    for (l, &g) in remap.iter().enumerate() {
        if src[l].1 {
            let slot = &mut dst[usize::from(g)];
            slot.0 = slot.0.wrapping_add(src[l].0);
            slot.1 = true;
        }
    }
}

fn merge_ext_f64(dst: &mut [Option<f64>], src: &[Option<f64>], remap: &[u16], is_max: bool) {
    let want = if is_max {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    for (l, &g) in remap.iter().enumerate() {
        if let Some(v) = src[l] {
            let slot = &mut dst[usize::from(g)];
            if slot.is_none_or(|cur| v.total_cmp(&cur) == want) {
                *slot = Some(v);
            }
        }
    }
}

fn merge_ext_i64(dst: &mut [Option<i64>], src: &[Option<i64>], remap: &[u16], is_max: bool) {
    for (l, &g) in remap.iter().enumerate() {
        if let Some(v) = src[l] {
            let slot = &mut dst[usize::from(g)];
            let replace = match *slot {
                None => true,
                Some(cur) if is_max => v > cur,
                Some(cur) => v < cur,
            };
            if replace {
                *slot = Some(v);
            }
        }
    }
}

fn merge_avg(dst: &mut [(f64, u64)], src: &[(f64, u64)], remap: &[u16]) {
    for (l, &g) in remap.iter().enumerate() {
        if src[l].1 != 0 {
            let slot = &mut dst[usize::from(g)];
            slot.0 += src[l].0;
            slot.1 += src[l].1;
        }
    }
}

fn eval_chunk(work: &GroupByWork, chunk: &ChunkPartition) -> Vec<AggState> {
    let mut states: Vec<AggState> = work
        .aggs
        .iter()
        .map(|&op| AggState::new(op, chunk.local_groups))
        .collect();
    for (local, b_idx) in chunk.batch_range.clone().enumerate() {
        let batch = &work.batches[b_idx];
        let ids = &chunk.local_ids[local];
        for (state, &op) in states.iter_mut().zip(&work.aggs) {
            state.update(op, batch, ids);
        }
    }
    states
}

fn eval_all(work: &GroupByWork, schema: &SchemaRef) -> DataFusionResult<RecordBatch> {
    let num_groups = work.global_keys.len();
    let per_chunk: Vec<Vec<AggState>> = if work.chunks.len() <= 1 {
        work.chunks.iter().map(|c| eval_chunk(work, c)).collect()
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = work
                .chunks
                .iter()
                .map(|c| scope.spawn(move || eval_chunk(work, c)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("group_by chunk worker panicked"))
                .collect()
        })
    };
    let mut merged: Vec<AggState> = work
        .aggs
        .iter()
        .map(|&op| AggState::new(op, num_groups))
        .collect();
    for (chunk, states) in work.chunks.iter().zip(&per_chunk) {
        for (dst, src) in merged.iter_mut().zip(states) {
            dst.merge_from(src, &chunk.remap);
        }
    }
    let key_arr = work.global_keys.to_array();
    let agg_arrs: Vec<ArrayRef> = merged.into_iter().map(AggState::finish).collect();
    let columns: Vec<ArrayRef> = work
        .outputs
        .iter()
        .map(|&src| match src {
            OutputSource::Key => Arc::clone(&key_arr),
            OutputSource::Agg(i) => Arc::clone(&agg_arrs[i]),
        })
        .collect();
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

fn build_partitions(
    batches: &[RecordBatch],
    key_col: usize,
    kind: KeyKind,
    lanes: usize,
    stop: &CancellationToken,
) -> Option<(GlobalKeys, Vec<ChunkPartition>)> {
    let ranges = split_ranges(batches.len(), lanes);
    let parts: Option<Vec<_>> = if ranges.len() <= 1 {
        ranges
            .into_iter()
            .map(|r| encode_chunk(&batches[r.clone()], key_col, kind, stop).map(|res| (r, res)))
            .collect()
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = ranges
                .into_iter()
                .map(|r| {
                    let slice = &batches[r.clone()];
                    scope
                        .spawn(move || encode_chunk(slice, key_col, kind, stop).map(|res| (r, res)))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().ok().flatten())
                .collect()
        })
    };
    merge_chunk_keys(kind, parts?)
}

fn resolve_group_key(
    agg: &Aggregate,
    scan_proj: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<(usize, KeyKind)> {
    let [key_expr] = agg.group_expr.as_slice() else {
        return None;
    };
    let Expr::Column(key_c) = unwrap_alias(key_expr) else {
        return None;
    };
    let key_col = col_idx(key_c.name(), scan_proj, input_schema)?;
    let key_kind = key_kind_of(input_schema.field(key_col).data_type())?;
    Some((key_col, key_kind))
}

fn scan_table<'a>(scan: &TableScan, tables: &'a BTreeMap<String, Batch>) -> Option<&'a Batch> {
    if tables.len() != 1 || !scan.filters.is_empty() || scan.fetch.is_some() || scan.skip.is_some()
    {
        return None;
    }
    tables
        .get(scan.table_name.table())
        .filter(|t| t.num_rows() > 0)
}

impl NativeGroupBy {
    pub(super) fn spec<'a>(
        logical: &LogicalPlan,
        tables: &'a BTreeMap<String, Batch>,
        out_schema: &Schema,
    ) -> Option<(GroupBySpec, &'a Batch)> {
        let (proj_exprs, agg, scan) = match_plan(logical)?;
        let table = scan_table(scan, tables)?;
        let input_schema = table.table_payload().ok()?.schema();
        let scan_proj = scan.projection.as_deref();
        let (key_col, key_kind) = resolve_group_key(agg, scan_proj, input_schema)?;
        if agg.aggr_expr.is_empty() {
            return None;
        }
        let aggs = agg
            .aggr_expr
            .iter()
            .map(|e| parse_agg_expr(e, scan_proj, input_schema))
            .collect::<Option<Vec<_>>>()?;
        let key_dt = input_schema.field(key_col).data_type();
        let outputs = resolve_outputs(proj_exprs, agg, key_dt, &aggs, out_schema)?;
        Some((
            GroupBySpec {
                key_col,
                key_kind,
                aggs,
                outputs,
            },
            table,
        ))
    }

    pub(super) fn try_new(
        spec: GroupBySpec,
        input: &Batch,
        partitions: usize,
        stop: &CancellationToken,
    ) -> Option<Self> {
        let batches = crate::datafusion_rolling::ordered_keys::slice_batches(input, 16_384)?;
        if has_null_key(&batches, spec.key_col) {
            return None;
        }
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        let lanes = if total_rows >= MIN_PARALLEL_ROWS && batches.len() >= 2 && partitions >= 2 {
            partitions.clamp(1, MAX_LANES).min(batches.len())
        } else {
            1
        };
        let (global_keys, chunks) =
            build_partitions(&batches, spec.key_col, spec.key_kind, lanes, stop)?;
        Some(Self {
            work: Arc::new(GroupByWork {
                batches: batches.into(),
                chunks,
                global_keys,
                aggs: spec.aggs,
                outputs: spec.outputs,
            }),
            lanes,
        })
    }

    pub(super) fn parallelism(&self) -> usize {
        self.lanes
    }

    pub(super) fn execute(
        &self,
        schema: SchemaRef,
        metrics: BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let work = Arc::clone(&self.work);
        let out_schema = Arc::clone(&schema);
        let lanes = self.lanes;
        let fut = async move {
            let timer = metrics.elapsed_compute().timer();
            let batch = if lanes >= 2 {
                SpawnedTask::spawn_blocking(move || eval_all(&work, &out_schema))
                    .await
                    .map_err(|e| DataFusionError::Execution(e.to_string()))??
            } else {
                eval_all(&work, &out_schema)?
            };
            metrics.record_output(batch.num_rows());
            timer.done();
            Ok(batch)
        };
        Box::pin(RecordBatchStreamAdapter::new(schema, stream::once(fut)))
    }
}
