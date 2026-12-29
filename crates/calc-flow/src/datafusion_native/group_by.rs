//! Parallel chunk-local low-cardinality `GROUP BY` native executor.
//!
//! Matches single-table `GROUP BY key` queries on a single non-null `Utf8`,
//! `Int64`, or `UInt64` key with at most `4096` distinct groups and
//! `SUM`/`COUNT`/`MIN`/`MAX`/`AVG` aggregates over `Float64`/`Int64` columns.
//! Falls back cleanly to `DataFusion` when the group cap is exceeded or any key
//! is null.

use std::{collections::BTreeMap, sync::Arc};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{Array, ArrayRef, Float64Array, Int64Array, StringArray, UInt64Array},
        datatypes::{ArrowNativeType, DataType, Schema, SchemaRef},
        record_batch::RecordBatch,
    },
    common::{DataFusionError, Result as DataFusionResult, ScalarValue},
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

#[path = "group_by_multi.rs"]
mod multi;

pub(super) const MAX_GROUPS: usize = 4096;
const BLOCK_ROWS: usize = 4096;
const SLICE_ROWS: usize = 32_768;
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
pub(super) struct NativeGroupBy {
    batches: Vec<(Arc<[ArrayRef]>, usize)>,
    lanes: usize,
}

#[derive(Debug)]
pub(super) struct GroupBySpec(GroupBySpecInner);

#[derive(Debug)]
enum GroupBySpecInner {
    SingleFast {
        key_col: usize,
        key_kind: KeyKind,
        aggs: Vec<AggOp>,
        outputs: Vec<OutputSource>,
        fallback: multi::MultiGroupBySpec,
    },
    Multi(multi::MultiGroupBySpec),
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
        Expr::Column(c) => {
            let idx = col_idx(c.name(), proj, schema)?;
            crate::batch::supports_chunked_nulls(schema.field(idx).data_type())
                .then_some(AggOp::CountCol(idx))
        }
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

struct ShortKeyMap {
    keys: Vec<u64>,
    ids: Vec<u16>,
    mask: usize,
    len: usize,
}

#[inline]
fn hash_u64_slot(key: u64) -> usize {
    let mixed = (key ^ (key >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    usize::try_from(mixed >> 48).unwrap_or(0)
}

#[inline]
fn pack_short_bytes_at(data: &[u8], start: usize, end: usize) -> Option<u64> {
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

impl ShortKeyMap {
    fn new() -> Self {
        Self {
            keys: vec![0; 256],
            ids: vec![0; 256],
            mask: 255,
            len: 0,
        }
    }

    #[inline]
    fn get(&self, key: u64) -> Option<u16> {
        let mut slot = hash_u64_slot(key) & self.mask;
        loop {
            let k = self.keys[slot];
            if k == key {
                return Some(self.ids[slot]);
            }
            if k == 0 {
                return None;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn insert(&mut self, key: u64, id: u16) {
        if (self.len + 1) * 2 > self.keys.len() {
            self.grow();
        }
        let mut slot = hash_u64_slot(key) & self.mask;
        while self.keys[slot] != 0 {
            slot = (slot + 1) & self.mask;
        }
        self.keys[slot] = key;
        self.ids[slot] = id;
        self.len += 1;
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_keys = vec![0_u64; new_cap];
        let mut new_ids = vec![0_u16; new_cap];
        for (&k, &id) in self.keys.iter().zip(&self.ids) {
            if k != 0 {
                let mut slot = hash_u64_slot(k) & new_mask;
                while new_keys[slot] != 0 {
                    slot = (slot + 1) & new_mask;
                }
                new_keys[slot] = k;
                new_ids[slot] = id;
            }
        }
        self.keys = new_keys;
        self.ids = new_ids;
        self.mask = new_mask;
    }
}

struct Utf8KeyMaps<'a> {
    short: ShortKeyMap,
    long: HashMap<&'a [u8], u16, RandomState>,
}

impl Utf8KeyMaps<'_> {
    fn new() -> Self {
        Self {
            short: ShortKeyMap::new(),
            long: HashMap::with_hasher(RandomState::new()),
        }
    }
}

struct F64BundlePlan {
    col: usize,
    need_sum: bool,
    need_min: bool,
    need_max: bool,
}

#[derive(Clone, Copy)]
enum AggBinding {
    RowCount,
    BundleSum(usize),
    BundleMin(usize),
    BundleMax(usize),
    BundleAvg(usize),
    Direct(usize),
}

struct LanePlan {
    bundles: Vec<F64BundlePlan>,
    direct_ops: Vec<AggOp>,
    bindings: Vec<AggBinding>,
}

struct F64BundleState {
    col: usize,
    need_sum: bool,
    need_min: bool,
    need_max: bool,
    sums: Vec<f64>,
    mins: Vec<u64>,
    maxs: Vec<u64>,
}

impl F64BundleState {
    fn new(plan: &F64BundlePlan, groups: usize) -> Self {
        Self {
            col: plan.col,
            need_sum: plan.need_sum,
            need_min: plan.need_min,
            need_max: plan.need_max,
            sums: if plan.need_sum {
                vec![0.0; groups]
            } else {
                Vec::new()
            },
            mins: if plan.need_min {
                vec![u64::MAX; groups]
            } else {
                Vec::new()
            },
            maxs: if plan.need_max {
                vec![0; groups]
            } else {
                Vec::new()
            },
        }
    }

    fn push_group(&mut self) {
        if self.need_sum {
            self.sums.push(0.0);
        }
        if self.need_min {
            self.mins.push(u64::MAX);
        }
        if self.need_max {
            self.maxs.push(0);
        }
    }

    fn update_slice(&mut self, batch: &RecordBatch, start: usize, ids: &[u16]) {
        let arr = batch
            .column(self.col)
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("Float64");
        let vals = &arr.values()[start..start + ids.len()];
        match (self.need_sum, self.need_min, self.need_max) {
            (true, true, true) => {
                update_f64_sum_minmax(&mut self.sums, &mut self.mins, &mut self.maxs, vals, ids);
            }
            (false, true, true) => update_f64_minmax(&mut self.mins, &mut self.maxs, vals, ids),
            (true, false, false) => update_f64_sum_only(&mut self.sums, vals, ids),
            _ => self.update_separate(vals, ids),
        }
    }

    fn update_separate(&mut self, vals: &[f64], ids: &[u16]) {
        if self.need_sum {
            update_f64_sum_only(&mut self.sums, vals, ids);
        }
        if self.need_min {
            update_ext_f64_dense(&mut self.mins, vals, ids, false);
        }
        if self.need_max {
            update_ext_f64_dense(&mut self.maxs, vals, ids, true);
        }
    }

    fn merge_from(&mut self, other: &Self, remap: &[u16]) {
        if self.need_sum {
            for (l, &g) in remap.iter().enumerate() {
                self.sums[usize::from(g)] += other.sums[l];
            }
        }
        if self.need_min {
            for (l, &g) in remap.iter().enumerate() {
                let idx = usize::from(g);
                self.mins[idx] = self.mins[idx].min(other.mins[l]);
            }
        }
        if self.need_max {
            for (l, &g) in remap.iter().enumerate() {
                let idx = usize::from(g);
                self.maxs[idx] = self.maxs[idx].max(other.maxs[l]);
            }
        }
    }
}

fn update_f64_sum_only(sums: &mut [f64], vals: &[f64], ids: &[u16]) {
    for (&g, &v) in ids.iter().zip(vals) {
        sums[usize::from(g)] += v;
    }
}

fn update_f64_minmax(mins: &mut [u64], maxs: &mut [u64], vals: &[f64], ids: &[u16]) {
    for (&g, &v) in ids.iter().zip(vals) {
        let idx = usize::from(g);
        let k = f64_total_key(v);
        mins[idx] = mins[idx].min(k);
        maxs[idx] = maxs[idx].max(k);
    }
}

fn update_f64_sum_minmax(
    sums: &mut [f64],
    mins: &mut [u64],
    maxs: &mut [u64],
    vals: &[f64],
    ids: &[u16],
) {
    for (&g, &v) in ids.iter().zip(vals) {
        let idx = usize::from(g);
        sums[idx] += v;
        let k = f64_total_key(v);
        mins[idx] = mins[idx].min(k);
        maxs[idx] = maxs[idx].max(k);
    }
}

struct LaneAcc {
    row_counts: Vec<i64>,
    bundles: Vec<F64BundleState>,
    states: Vec<AggState>,
}

impl LaneAcc {
    fn new_empty(plan: &LanePlan, batches: &[RecordBatch]) -> Self {
        Self {
            row_counts: Vec::new(),
            bundles: plan
                .bundles
                .iter()
                .map(|bp| F64BundleState::new(bp, 0))
                .collect(),
            states: plan
                .direct_ops
                .iter()
                .map(|&op| AggState::new_for_lane(op, batches))
                .collect(),
        }
    }

    fn new_merged(plan: &LanePlan, groups: usize) -> Self {
        Self {
            row_counts: vec![0; groups],
            bundles: plan
                .bundles
                .iter()
                .map(|bp| F64BundleState::new(bp, groups))
                .collect(),
            states: plan
                .direct_ops
                .iter()
                .map(|&op| AggState::new(op, groups))
                .collect(),
        }
    }

    fn push_group(&mut self) {
        self.row_counts.push(0);
        for bundle in &mut self.bundles {
            bundle.push_group();
        }
        for state in &mut self.states {
            state.push_group();
        }
    }

    fn update_slice(&mut self, plan: &LanePlan, batch: &RecordBatch, start: usize, ids: &[u16]) {
        for bundle in &mut self.bundles {
            bundle.update_slice(batch, start, ids);
        }
        for (state, &op) in self.states.iter_mut().zip(&plan.direct_ops) {
            state.update_slice(op, batch, start, ids);
        }
    }

    fn merge_from(&mut self, other: &Self, remap: &[u16]) {
        merge_counts(&mut self.row_counts, &other.row_counts, remap);
        for (dst, src) in self.bundles.iter_mut().zip(&other.bundles) {
            dst.merge_from(src, remap);
        }
        for (dst, src) in self.states.iter_mut().zip(&other.states) {
            dst.merge_from(src, remap);
        }
    }
}

struct LaneResult {
    keys: LocalKeys,
    acc: LaneAcc,
}

fn find_or_add_bundle(bundles: &mut Vec<F64BundlePlan>, col: usize) -> usize {
    if let Some(pos) = bundles.iter().position(|b| b.col == col) {
        return pos;
    }
    bundles.push(F64BundlePlan {
        col,
        need_sum: false,
        need_min: false,
        need_max: false,
    });
    bundles.len() - 1
}

const fn dense_f64_col(op: AggOp) -> Option<(usize, u8)> {
    match op {
        AggOp::SumF64(c) => Some((c, 0)),
        AggOp::MinF64(c) => Some((c, 1)),
        AggOp::MaxF64(c) => Some((c, 2)),
        AggOp::AvgF64(c) => Some((c, 3)),
        _ => None,
    }
}

fn try_bind_dense_f64(
    op: AggOp,
    batches: &[RecordBatch],
    bundles: &mut Vec<F64BundlePlan>,
) -> Option<AggBinding> {
    let (col, kind) = dense_f64_col(op)?;
    if col_has_any_null(batches, col) {
        return None;
    }
    let idx = find_or_add_bundle(bundles, col);
    let b = &mut bundles[idx];
    match kind {
        0 => {
            b.need_sum = true;
            Some(AggBinding::BundleSum(idx))
        }
        1 => {
            b.need_min = true;
            Some(AggBinding::BundleMin(idx))
        }
        2 => {
            b.need_max = true;
            Some(AggBinding::BundleMax(idx))
        }
        _ => {
            b.need_sum = true;
            Some(AggBinding::BundleAvg(idx))
        }
    }
}

fn bind_one_agg(
    op: AggOp,
    batches: &[RecordBatch],
    bundles: &mut Vec<F64BundlePlan>,
    direct_ops: &mut Vec<AggOp>,
) -> AggBinding {
    if matches!(op, AggOp::CountAll) {
        return AggBinding::RowCount;
    }
    if let AggOp::CountCol(c) = op
        && !col_has_any_null(batches, c)
    {
        return AggBinding::RowCount;
    }
    if let Some(bound) = try_bind_dense_f64(op, batches, bundles) {
        return bound;
    }
    let idx = direct_ops.len();
    direct_ops.push(op);
    AggBinding::Direct(idx)
}

fn build_lane_plan(batches: &[RecordBatch], aggs: &[AggOp]) -> LanePlan {
    let mut bundles = Vec::new();
    let mut direct_ops = Vec::new();
    let mut bindings = Vec::with_capacity(aggs.len());
    for &op in aggs {
        bindings.push(bind_one_agg(op, batches, &mut bundles, &mut direct_ops));
    }
    LanePlan {
        bundles,
        direct_ops,
        bindings,
    }
}

fn intern_utf8_long<'a>(
    bytes: &'a [u8],
    map: &mut HashMap<&'a [u8], u16, RandomState>,
    keys: &mut Vec<String>,
    acc: &mut LaneAcc,
) -> Option<u16> {
    if let Some(&existing) = map.get(bytes) {
        return Some(existing);
    }
    if keys.len() >= MAX_GROUPS {
        return None;
    }
    let next = u16::try_from(keys.len()).ok()?;
    map.insert(bytes, next);
    let text = std::str::from_utf8(bytes).ok()?;
    keys.push(text.to_owned());
    acc.push_group();
    Some(next)
}

fn intern_utf8_short(
    packed: u64,
    bytes: &[u8],
    short: &mut ShortKeyMap,
    keys: &mut Vec<String>,
    acc: &mut LaneAcc,
) -> Option<u16> {
    if keys.len() >= MAX_GROUPS {
        return None;
    }
    let next = u16::try_from(keys.len()).ok()?;
    short.insert(packed, next);
    let text = std::str::from_utf8(bytes).ok()?;
    keys.push(text.to_owned());
    acc.push_group();
    Some(next)
}

fn encode_utf8_block<'a>(
    offsets: &[i32],
    data: &'a [u8],
    start: usize,
    block: &mut [u16],
    maps: &mut Utf8KeyMaps<'a>,
    keys: &mut Vec<String>,
    acc: &mut LaneAcc,
) -> Option<()> {
    for (i, slot) in block.iter_mut().enumerate() {
        let r = start + i;
        let s = offsets[r].as_usize();
        let e = offsets[r + 1].as_usize();
        let id = if let Some(packed) = pack_short_bytes_at(data, s, e) {
            if let Some(hit) = maps.short.get(packed) {
                hit
            } else {
                intern_utf8_short(packed, &data[s..e], &mut maps.short, keys, acc)?
            }
        } else {
            intern_utf8_long(&data[s..e], &mut maps.long, keys, acc)?
        };
        acc.row_counts[usize::from(id)] += 1;
        *slot = id;
    }
    Some(())
}

fn eval_lane_utf8(
    batches: &[RecordBatch],
    key_col: usize,
    plan: &LanePlan,
    stop: &CancellationToken,
) -> Option<LaneResult> {
    let mut maps = Utf8KeyMaps::new();
    let mut keys = Vec::new();
    let mut acc = LaneAcc::new_empty(plan, batches);
    let mut block_ids = [0_u16; BLOCK_ROWS];
    for batch in batches {
        if stop.is_cancelled() {
            return None;
        }
        let col = batch
            .column(key_col)
            .as_any()
            .downcast_ref::<StringArray>()?;
        let (offsets, data, rows) = (col.value_offsets(), col.value_data(), col.len());
        for start in (0..rows).step_by(BLOCK_ROWS) {
            let len = BLOCK_ROWS.min(rows - start);
            encode_utf8_block(
                offsets,
                data,
                start,
                &mut block_ids[..len],
                &mut maps,
                &mut keys,
                &mut acc,
            )?;
            acc.update_slice(plan, batch, start, &block_ids[..len]);
        }
    }
    Some(LaneResult {
        keys: LocalKeys::Utf8(keys),
        acc,
    })
}

fn intern_prim_key<K: Copy + Eq + std::hash::Hash>(
    key: K,
    map: &mut HashMap<K, u16, RandomState>,
    keys: &mut Vec<K>,
    acc: &mut LaneAcc,
) -> Option<u16> {
    if let Some(&existing) = map.get(&key) {
        return Some(existing);
    }
    if keys.len() >= MAX_GROUPS {
        return None;
    }
    let next = u16::try_from(keys.len()).ok()?;
    map.insert(key, next);
    keys.push(key);
    acc.push_group();
    Some(next)
}

fn encode_prim_block<K: Copy + Eq + std::hash::Hash>(
    vals: &[K],
    block: &mut [u16],
    map: &mut HashMap<K, u16, RandomState>,
    keys: &mut Vec<K>,
    acc: &mut LaneAcc,
) -> Option<()> {
    for (slot, &k) in block.iter_mut().zip(vals) {
        let id = intern_prim_key(k, map, keys, acc)?;
        acc.row_counts[usize::from(id)] += 1;
        *slot = id;
    }
    Some(())
}

fn eval_lane_int<K: Copy + Eq + std::hash::Hash>(
    batches: &[RecordBatch],
    plan: &LanePlan,
    stop: &CancellationToken,
    mut slice_of: impl FnMut(&RecordBatch) -> Option<&[K]>,
) -> Option<(Vec<K>, LaneAcc)> {
    let mut map: HashMap<K, u16, RandomState> = HashMap::with_hasher(RandomState::new());
    let mut keys = Vec::new();
    let mut acc = LaneAcc::new_empty(plan, batches);
    let mut block_ids = [0_u16; BLOCK_ROWS];
    for batch in batches {
        if stop.is_cancelled() {
            return None;
        }
        let vals = slice_of(batch)?;
        let rows = vals.len();
        for start in (0..rows).step_by(BLOCK_ROWS) {
            let len = BLOCK_ROWS.min(rows - start);
            encode_prim_block(
                &vals[start..start + len],
                &mut block_ids[..len],
                &mut map,
                &mut keys,
                &mut acc,
            )?;
            acc.update_slice(plan, batch, start, &block_ids[..len]);
        }
    }
    Some((keys, acc))
}

fn eval_lane(
    batches: &[RecordBatch],
    key_col: usize,
    kind: KeyKind,
    plan: &LanePlan,
    stop: &CancellationToken,
) -> Option<LaneResult> {
    match kind {
        KeyKind::Utf8 => eval_lane_utf8(batches, key_col, plan, stop),
        KeyKind::Int64 => {
            let (keys, acc) = eval_lane_int(batches, plan, stop, |b| {
                b.column(key_col)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .map(|a| a.values().as_ref())
            })?;
            Some(LaneResult {
                keys: LocalKeys::Int64(keys),
                acc,
            })
        }
        KeyKind::UInt64 => {
            let (keys, acc) = eval_lane_int(batches, plan, stop, |b| {
                b.column(key_col)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .map(|a| a.values().as_ref())
            })?;
            Some(LaneResult {
                keys: LocalKeys::UInt64(keys),
                acc,
            })
        }
    }
}

type RemappedLanes = Vec<(Vec<u16>, LaneAcc)>;

fn merge_utf8_lanes(parts: Vec<LaneResult>) -> Option<(GlobalKeys, RemappedLanes)> {
    let mut map: HashMap<String, u16, RandomState> = HashMap::with_hasher(RandomState::new());
    let mut global = Vec::new();
    let mut remapped = Vec::with_capacity(parts.len());
    for part in parts {
        let LocalKeys::Utf8(local_keys) = part.keys else {
            return None;
        };
        let mut remap = Vec::with_capacity(local_keys.len());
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
        remapped.push((remap, part.acc));
    }
    Some((GlobalKeys::Utf8(global), remapped))
}

fn merge_prim_lanes<K: Copy + Eq + std::hash::Hash>(
    parts: Vec<(Vec<K>, LaneAcc)>,
) -> Option<(Vec<K>, RemappedLanes)> {
    let mut map: HashMap<K, u16, RandomState> = HashMap::with_hasher(RandomState::new());
    let mut global = Vec::new();
    let mut remapped = Vec::with_capacity(parts.len());
    for (local_keys, acc) in parts {
        let mut remap = Vec::with_capacity(local_keys.len());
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
        remapped.push((remap, acc));
    }
    Some((global, remapped))
}

fn merge_i64_lanes(parts: Vec<LaneResult>) -> Option<(GlobalKeys, RemappedLanes)> {
    let unwrapped = parts
        .into_iter()
        .map(|p| match p.keys {
            LocalKeys::Int64(k) => Some((k, p.acc)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let (global, remapped) = merge_prim_lanes(unwrapped)?;
    Some((GlobalKeys::Int64(global), remapped))
}

fn merge_u64_lanes(parts: Vec<LaneResult>) -> Option<(GlobalKeys, RemappedLanes)> {
    let unwrapped = parts
        .into_iter()
        .map(|p| match p.keys {
            LocalKeys::UInt64(k) => Some((k, p.acc)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let (global, remapped) = merge_prim_lanes(unwrapped)?;
    Some((GlobalKeys::UInt64(global), remapped))
}

fn merge_lane_keys(kind: KeyKind, parts: Vec<LaneResult>) -> Option<(GlobalKeys, RemappedLanes)> {
    match kind {
        KeyKind::Utf8 => merge_utf8_lanes(parts),
        KeyKind::Int64 => merge_i64_lanes(parts),
        KeyKind::UInt64 => merge_u64_lanes(parts),
    }
}

#[inline]
fn f64_total_key(v: f64) -> u64 {
    let bits = v.to_bits();
    let mask = (bits.cast_signed() >> 63).cast_unsigned() | (1_u64 << 63);
    bits ^ mask
}

#[inline]
fn f64_from_total_key(key: u64) -> f64 {
    let mask = ((!key).cast_signed() >> 63).cast_unsigned() | (1_u64 << 63);
    f64::from_bits(key ^ mask)
}

fn col_has_any_null(batches: &[RecordBatch], col: usize) -> bool {
    batches.iter().any(|b| b.column(col).is_nullable())
}

enum AggState {
    Count(Vec<i64>),
    SumF64 {
        sums: Vec<f64>,
        seen: Option<Vec<u8>>,
        col: usize,
    },
    SumI64 {
        sums: Vec<i64>,
        seen: Option<Vec<u8>>,
        col: usize,
    },
    ExtF64 {
        keys: Vec<u64>,
        seen: Option<Vec<u8>>,
        is_max: bool,
        col: usize,
    },
    ExtI64 {
        vals: Vec<i64>,
        seen: Option<Vec<u8>>,
        is_max: bool,
        col: usize,
    },
    Avg {
        sums: Vec<f64>,
        counts: Vec<u64>,
    },
}

const fn ext_f64_sentinel(is_max: bool) -> u64 {
    if is_max { 0 } else { u64::MAX }
}

const fn ext_i64_sentinel(is_max: bool) -> i64 {
    if is_max { i64::MIN } else { i64::MAX }
}

fn push_seen_slot(seen: &mut Option<Vec<u8>>) {
    if let Some(s) = seen {
        s.push(0);
    }
}

impl AggState {
    fn new(op: AggOp, groups: usize) -> Self {
        match op {
            AggOp::CountAll | AggOp::CountCol(_) => Self::Count(vec![0; groups]),
            AggOp::SumF64(col) => Self::SumF64 {
                sums: vec![0.0; groups],
                seen: Some(vec![0; groups]),
                col,
            },
            AggOp::SumI64(col) => Self::SumI64 {
                sums: vec![0; groups],
                seen: Some(vec![0; groups]),
                col,
            },
            AggOp::MinF64(col) | AggOp::MaxF64(col) => {
                let is_max = matches!(op, AggOp::MaxF64(_));
                Self::ExtF64 {
                    keys: vec![ext_f64_sentinel(is_max); groups],
                    seen: Some(vec![0; groups]),
                    is_max,
                    col,
                }
            }
            AggOp::MinI64(col) | AggOp::MaxI64(col) => {
                let is_max = matches!(op, AggOp::MaxI64(_));
                Self::ExtI64 {
                    vals: vec![ext_i64_sentinel(is_max); groups],
                    seen: Some(vec![0; groups]),
                    is_max,
                    col,
                }
            }
            AggOp::AvgF64(_) | AggOp::AvgI64(_) => Self::Avg {
                sums: vec![0.0; groups],
                counts: vec![0; groups],
            },
        }
    }

    fn new_for_lane(op: AggOp, batches: &[RecordBatch]) -> Self {
        match op {
            AggOp::CountAll | AggOp::CountCol(_) => Self::Count(Vec::new()),
            AggOp::SumF64(col) => Self::SumF64 {
                sums: Vec::new(),
                seen: col_has_any_null(batches, col).then(Vec::new),
                col,
            },
            AggOp::SumI64(col) => Self::SumI64 {
                sums: Vec::new(),
                seen: col_has_any_null(batches, col).then(Vec::new),
                col,
            },
            AggOp::MinF64(col) | AggOp::MaxF64(col) => Self::ExtF64 {
                keys: Vec::new(),
                seen: col_has_any_null(batches, col).then(Vec::new),
                is_max: matches!(op, AggOp::MaxF64(_)),
                col,
            },
            AggOp::MinI64(col) | AggOp::MaxI64(col) => Self::ExtI64 {
                vals: Vec::new(),
                seen: col_has_any_null(batches, col).then(Vec::new),
                is_max: matches!(op, AggOp::MaxI64(_)),
                col,
            },
            AggOp::AvgF64(_) | AggOp::AvgI64(_) => Self::Avg {
                sums: Vec::new(),
                counts: Vec::new(),
            },
        }
    }

    fn push_group(&mut self) {
        match self {
            Self::Count(v) => v.push(0),
            Self::SumF64 { sums, seen, .. } => {
                sums.push(0.0);
                push_seen_slot(seen);
            }
            Self::SumI64 { sums, seen, .. } => {
                sums.push(0);
                push_seen_slot(seen);
            }
            Self::ExtF64 {
                keys, seen, is_max, ..
            } => {
                keys.push(ext_f64_sentinel(*is_max));
                push_seen_slot(seen);
            }
            Self::ExtI64 {
                vals, seen, is_max, ..
            } => {
                vals.push(ext_i64_sentinel(*is_max));
                push_seen_slot(seen);
            }
            Self::Avg { sums, counts } => {
                sums.push(0.0);
                counts.push(0);
            }
        }
    }

    fn update_slice(&mut self, op: AggOp, batch: &RecordBatch, start: usize, ids: &[u16]) {
        match self {
            Self::Count(counts) => update_count(counts, op, batch, start, ids),
            Self::SumF64 { sums, seen, col } => {
                update_sum_f64(
                    sums,
                    seen.as_deref_mut(),
                    batch.column(*col).as_ref(),
                    start,
                    ids,
                );
            }
            Self::SumI64 { sums, seen, col } => {
                update_sum_i64(
                    sums,
                    seen.as_deref_mut(),
                    batch.column(*col).as_ref(),
                    start,
                    ids,
                );
            }
            Self::ExtF64 {
                keys,
                seen,
                is_max,
                col,
            } => {
                update_ext_f64(
                    keys,
                    seen.as_deref_mut(),
                    batch.column(*col).as_ref(),
                    start,
                    ids,
                    *is_max,
                );
            }
            Self::ExtI64 {
                vals,
                seen,
                is_max,
                col,
            } => {
                update_ext_i64(
                    vals,
                    seen.as_deref_mut(),
                    batch.column(*col).as_ref(),
                    start,
                    ids,
                    *is_max,
                );
            }
            Self::Avg { sums, counts } => update_avg(sums, counts, op, batch, start, ids),
        }
    }

    fn merge_from(&mut self, other: &Self, remap: &[u16]) {
        match (self, other) {
            (Self::Count(dst), Self::Count(src)) => merge_counts(dst, src, remap),
            (
                Self::SumF64 {
                    sums: ds,
                    seen: Some(dseen),
                    ..
                },
                Self::SumF64 {
                    sums: ss,
                    seen: sseen,
                    ..
                },
            ) => merge_sum_f64(ds, dseen, ss, sseen.as_deref(), remap),
            (
                Self::SumI64 {
                    sums: ds,
                    seen: Some(dseen),
                    ..
                },
                Self::SumI64 {
                    sums: ss,
                    seen: sseen,
                    ..
                },
            ) => merge_sum_i64(ds, dseen, ss, sseen.as_deref(), remap),
            (
                Self::ExtF64 {
                    keys: dk,
                    seen: Some(dseen),
                    is_max,
                    ..
                },
                Self::ExtF64 {
                    keys: sk,
                    seen: sseen,
                    ..
                },
            ) => merge_ext_f64(dk, dseen, sk, sseen.as_deref(), remap, *is_max),
            (
                Self::ExtI64 {
                    vals: dv,
                    seen: Some(dseen),
                    is_max,
                    ..
                },
                Self::ExtI64 {
                    vals: sv,
                    seen: sseen,
                    ..
                },
            ) => merge_ext_i64(dv, dseen, sv, sseen.as_deref(), remap, *is_max),
            (
                Self::Avg {
                    sums: ds,
                    counts: dc,
                },
                Self::Avg {
                    sums: ss,
                    counts: sc,
                },
            ) => merge_avg(ds, dc, ss, sc, remap),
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
            Self::SumF64 { sums, seen, .. } => finish_sum_f64(sums, seen),
            Self::SumI64 { sums, seen, .. } => finish_sum_i64(sums, seen),
            Self::ExtF64 { keys, seen, .. } => finish_ext_f64(keys, seen),
            Self::ExtI64 { vals, seen, .. } => finish_ext_i64(vals, seen),
            Self::Avg { sums, counts } => Arc::new(
                sums.into_iter()
                    .zip(counts)
                    .map(|(s, c)| (c != 0).then(|| s / c as f64))
                    .collect::<Float64Array>(),
            ),
        }
    }
}

fn finish_sum_f64(sums: Vec<f64>, seen: Option<Vec<u8>>) -> ArrayRef {
    match seen {
        None => Arc::new(Float64Array::from(sums)),
        Some(flags) => Arc::new(
            sums.into_iter()
                .zip(flags)
                .map(|(s, ok)| (ok != 0).then_some(s))
                .collect::<Float64Array>(),
        ),
    }
}

fn finish_sum_i64(sums: Vec<i64>, seen: Option<Vec<u8>>) -> ArrayRef {
    match seen {
        None => Arc::new(Int64Array::from(sums)),
        Some(flags) => Arc::new(
            sums.into_iter()
                .zip(flags)
                .map(|(s, ok)| (ok != 0).then_some(s))
                .collect::<Int64Array>(),
        ),
    }
}

fn finish_ext_f64(keys: Vec<u64>, seen: Option<Vec<u8>>) -> ArrayRef {
    match seen {
        None => Arc::new(Float64Array::from_iter_values(
            keys.into_iter().map(f64_from_total_key),
        )),
        Some(flags) => Arc::new(
            keys.into_iter()
                .zip(flags)
                .map(|(k, ok)| (ok != 0).then(|| f64_from_total_key(k)))
                .collect::<Float64Array>(),
        ),
    }
}

fn finish_ext_i64(vals: Vec<i64>, seen: Option<Vec<u8>>) -> ArrayRef {
    match seen {
        None => Arc::new(Int64Array::from(vals)),
        Some(flags) => Arc::new(
            vals.into_iter()
                .zip(flags)
                .map(|(v, ok)| (ok != 0).then_some(v))
                .collect::<Int64Array>(),
        ),
    }
}

fn merge_counts(dst: &mut [i64], src: &[i64], remap: &[u16]) {
    for (l, &g) in remap.iter().enumerate() {
        dst[usize::from(g)] += src[l];
    }
}

fn update_count(counts: &mut [i64], op: AggOp, batch: &RecordBatch, start: usize, ids: &[u16]) {
    match op {
        AggOp::CountAll => {
            for &g in ids {
                counts[usize::from(g)] += 1;
            }
        }
        AggOp::CountCol(col) => update_count_col(counts, batch.column(col).as_ref(), start, ids),
        _ => unreachable!("count op"),
    }
}

fn update_avg(
    sums: &mut [f64],
    counts: &mut [u64],
    op: AggOp,
    batch: &RecordBatch,
    start: usize,
    ids: &[u16],
) {
    match op {
        AggOp::AvgF64(col) => update_avg_f64(sums, counts, batch.column(col).as_ref(), start, ids),
        AggOp::AvgI64(col) => update_avg_i64(sums, counts, batch.column(col).as_ref(), start, ids),
        _ => unreachable!("avg op"),
    }
}

fn update_count_col(counts: &mut [i64], col: &dyn Array, start: usize, ids: &[u16]) {
    if let Some(validity) = crate::batch::chunk_nulls(col, start, ids.len()) {
        for (i, &g) in ids.iter().enumerate() {
            counts[usize::from(g)] += i64::from(validity.is_valid(i));
        }
    } else {
        for &g in ids {
            counts[usize::from(g)] += 1;
        }
    }
}

fn update_sum_f64(
    sums: &mut [f64],
    seen: Option<&mut [u8]>,
    col: &dyn Array,
    start: usize,
    ids: &[u16],
) {
    let arr = col
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("Float64");
    let vals = &arr.values()[start..start + ids.len()];
    let Some(flags) = seen else {
        for (&g, &v) in ids.iter().zip(vals) {
            sums[usize::from(g)] += v;
        }
        return;
    };
    let has_nulls = arr.null_count() != 0;
    for (i, (&g, &v)) in ids.iter().zip(vals).enumerate() {
        if !has_nulls || arr.is_valid(start + i) {
            let idx = usize::from(g);
            sums[idx] += v;
            flags[idx] = 1;
        }
    }
}

fn update_sum_i64(
    sums: &mut [i64],
    seen: Option<&mut [u8]>,
    col: &dyn Array,
    start: usize,
    ids: &[u16],
) {
    let arr = col.as_any().downcast_ref::<Int64Array>().expect("Int64");
    let vals = &arr.values()[start..start + ids.len()];
    let Some(flags) = seen else {
        for (&g, &v) in ids.iter().zip(vals) {
            let slot = &mut sums[usize::from(g)];
            *slot = slot.wrapping_add(v);
        }
        return;
    };
    let has_nulls = arr.null_count() != 0;
    for (i, (&g, &v)) in ids.iter().zip(vals).enumerate() {
        if !has_nulls || arr.is_valid(start + i) {
            let idx = usize::from(g);
            sums[idx] = sums[idx].wrapping_add(v);
            flags[idx] = 1;
        }
    }
}

fn update_ext_f64_dense(keys: &mut [u64], vals: &[f64], ids: &[u16], is_max: bool) {
    if is_max {
        for (&g, &v) in ids.iter().zip(vals) {
            let slot = &mut keys[usize::from(g)];
            *slot = (*slot).max(f64_total_key(v));
        }
    } else {
        for (&g, &v) in ids.iter().zip(vals) {
            let slot = &mut keys[usize::from(g)];
            *slot = (*slot).min(f64_total_key(v));
        }
    }
}

fn update_ext_f64(
    keys: &mut [u64],
    seen: Option<&mut [u8]>,
    col: &dyn Array,
    start: usize,
    ids: &[u16],
    is_max: bool,
) {
    let arr = col
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("Float64");
    let vals = &arr.values()[start..start + ids.len()];
    let Some(flags) = seen else {
        update_ext_f64_dense(keys, vals, ids, is_max);
        return;
    };
    let has_nulls = arr.null_count() != 0;
    for (i, (&g, &v)) in ids.iter().zip(vals).enumerate() {
        if !has_nulls || arr.is_valid(start + i) {
            let idx = usize::from(g);
            let k = f64_total_key(v);
            keys[idx] = if is_max {
                keys[idx].max(k)
            } else {
                keys[idx].min(k)
            };
            flags[idx] = 1;
        }
    }
}

fn update_ext_i64_dense(acc: &mut [i64], vals: &[i64], ids: &[u16], is_max: bool) {
    if is_max {
        for (&g, &v) in ids.iter().zip(vals) {
            let slot = &mut acc[usize::from(g)];
            *slot = (*slot).max(v);
        }
    } else {
        for (&g, &v) in ids.iter().zip(vals) {
            let slot = &mut acc[usize::from(g)];
            *slot = (*slot).min(v);
        }
    }
}

fn update_ext_i64(
    acc: &mut [i64],
    seen: Option<&mut [u8]>,
    col: &dyn Array,
    start: usize,
    ids: &[u16],
    is_max: bool,
) {
    let arr = col.as_any().downcast_ref::<Int64Array>().expect("Int64");
    let vals = &arr.values()[start..start + ids.len()];
    let Some(flags) = seen else {
        update_ext_i64_dense(acc, vals, ids, is_max);
        return;
    };
    let has_nulls = arr.null_count() != 0;
    for (i, (&g, &v)) in ids.iter().zip(vals).enumerate() {
        if !has_nulls || arr.is_valid(start + i) {
            let idx = usize::from(g);
            acc[idx] = if is_max {
                acc[idx].max(v)
            } else {
                acc[idx].min(v)
            };
            flags[idx] = 1;
        }
    }
}

fn update_avg_f64(
    sums: &mut [f64],
    counts: &mut [u64],
    col: &dyn Array,
    start: usize,
    ids: &[u16],
) {
    let arr = col
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("Float64");
    let vals = &arr.values()[start..start + ids.len()];
    if arr.null_count() == 0 {
        for (&g, &v) in ids.iter().zip(vals) {
            let idx = usize::from(g);
            sums[idx] += v;
            counts[idx] += 1;
        }
        return;
    }
    for (i, (&g, &v)) in ids.iter().zip(vals).enumerate() {
        if arr.is_valid(start + i) {
            let idx = usize::from(g);
            sums[idx] += v;
            counts[idx] += 1;
        }
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "DataFusion AVG casts Int64 input to Float64 before accumulation"
)]
fn update_avg_i64(
    sums: &mut [f64],
    counts: &mut [u64],
    col: &dyn Array,
    start: usize,
    ids: &[u16],
) {
    let arr = col.as_any().downcast_ref::<Int64Array>().expect("Int64");
    let vals = &arr.values()[start..start + ids.len()];
    if arr.null_count() == 0 {
        for (&g, &v) in ids.iter().zip(vals) {
            let idx = usize::from(g);
            sums[idx] += v as f64;
            counts[idx] += 1;
        }
        return;
    }
    for (i, (&g, &v)) in ids.iter().zip(vals).enumerate() {
        if arr.is_valid(start + i) {
            let idx = usize::from(g);
            sums[idx] += v as f64;
            counts[idx] += 1;
        }
    }
}

fn merge_sum_f64(
    ds: &mut [f64],
    dseen: &mut [u8],
    ss: &[f64],
    sseen: Option<&[u8]>,
    remap: &[u16],
) {
    for (l, &g) in remap.iter().enumerate() {
        if sseen.is_none_or(|f| f[l] != 0) {
            let idx = usize::from(g);
            ds[idx] += ss[l];
            dseen[idx] = 1;
        }
    }
}

fn merge_sum_i64(
    ds: &mut [i64],
    dseen: &mut [u8],
    ss: &[i64],
    sseen: Option<&[u8]>,
    remap: &[u16],
) {
    for (l, &g) in remap.iter().enumerate() {
        if sseen.is_none_or(|f| f[l] != 0) {
            let idx = usize::from(g);
            ds[idx] = ds[idx].wrapping_add(ss[l]);
            dseen[idx] = 1;
        }
    }
}

fn merge_ext_f64(
    dk: &mut [u64],
    dseen: &mut [u8],
    sk: &[u64],
    sseen: Option<&[u8]>,
    remap: &[u16],
    is_max: bool,
) {
    for (l, &g) in remap.iter().enumerate() {
        if sseen.is_none_or(|f| f[l] != 0) {
            let idx = usize::from(g);
            dk[idx] = if dseen[idx] == 0 {
                sk[l]
            } else if is_max {
                dk[idx].max(sk[l])
            } else {
                dk[idx].min(sk[l])
            };
            dseen[idx] = 1;
        }
    }
}

fn merge_ext_i64(
    dv: &mut [i64],
    dseen: &mut [u8],
    sv: &[i64],
    sseen: Option<&[u8]>,
    remap: &[u16],
    is_max: bool,
) {
    for (l, &g) in remap.iter().enumerate() {
        if sseen.is_none_or(|f| f[l] != 0) {
            let idx = usize::from(g);
            dv[idx] = if dseen[idx] == 0 {
                sv[l]
            } else if is_max {
                dv[idx].max(sv[l])
            } else {
                dv[idx].min(sv[l])
            };
            dseen[idx] = 1;
        }
    }
}

fn merge_avg(ds: &mut [f64], dc: &mut [u64], ss: &[f64], sc: &[u64], remap: &[u16]) {
    for (l, &g) in remap.iter().enumerate() {
        if sc[l] != 0 {
            let idx = usize::from(g);
            ds[idx] += ss[l];
            dc[idx] += sc[l];
        }
    }
}

fn run_fused_lanes(
    batches: &[RecordBatch],
    key_col: usize,
    key_kind: KeyKind,
    plan: &LanePlan,
    lanes: usize,
    stop: &CancellationToken,
) -> Option<Vec<LaneResult>> {
    let ranges = split_ranges(batches.len(), lanes);
    if ranges.len() <= 1 {
        return ranges
            .into_iter()
            .map(|r| eval_lane(&batches[r], key_col, key_kind, plan, stop))
            .collect();
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .into_iter()
            .map(|r| {
                let slice = &batches[r];
                scope.spawn(move || eval_lane(slice, key_col, key_kind, plan, stop))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().ok().flatten())
            .collect()
    })
}

#[allow(
    clippy::cast_precision_loss,
    reason = "DataFusion AVG converts i64 group row count to Float64"
)]
fn finalize_binding(
    binding: AggBinding,
    row_count_arr: &ArrayRef,
    row_counts: &[i64],
    bundles: &[F64BundleState],
    direct_arrs: &[ArrayRef],
) -> ArrayRef {
    match binding {
        AggBinding::RowCount => Arc::clone(row_count_arr),
        AggBinding::BundleSum(i) => Arc::new(Float64Array::from(bundles[i].sums.clone())),
        AggBinding::BundleMin(i) => Arc::new(Float64Array::from_iter_values(
            bundles[i].mins.iter().copied().map(f64_from_total_key),
        )),
        AggBinding::BundleMax(i) => Arc::new(Float64Array::from_iter_values(
            bundles[i].maxs.iter().copied().map(f64_from_total_key),
        )),
        AggBinding::BundleAvg(i) => Arc::new(Float64Array::from_iter_values(
            bundles[i]
                .sums
                .iter()
                .zip(row_counts)
                .map(|(&s, &c)| s / c as f64),
        )),
        AggBinding::Direct(i) => Arc::clone(&direct_arrs[i]),
    }
}

fn finalize_columns(
    global_keys: &GlobalKeys,
    acc: LaneAcc,
    plan: &LanePlan,
    outputs: &[OutputSource],
) -> (Arc<[ArrayRef]>, usize) {
    let key_arr = global_keys.to_array();
    let row_count_arr: ArrayRef = Arc::new(Int64Array::from(acc.row_counts.clone()));
    let direct_arrs: Vec<ArrayRef> = acc.states.into_iter().map(AggState::finish).collect();
    let agg_arrs: Vec<ArrayRef> = plan
        .bindings
        .iter()
        .map(|&b| {
            finalize_binding(
                b,
                &row_count_arr,
                &acc.row_counts,
                &acc.bundles,
                &direct_arrs,
            )
        })
        .collect();
    let columns: Vec<ArrayRef> = outputs
        .iter()
        .map(|&src| match src {
            OutputSource::Key => Arc::clone(&key_arr),
            OutputSource::Agg(i) => Arc::clone(&agg_arrs[i]),
        })
        .collect();
    (columns.into(), global_keys.len())
}

fn finish_fused(
    key_kind: KeyKind,
    outputs: &[OutputSource],
    plan: &LanePlan,
    mut parts: Vec<LaneResult>,
) -> Option<(Arc<[ArrayRef]>, usize)> {
    if parts.len() == 1 {
        let only = parts.pop()?;
        let global = match only.keys {
            LocalKeys::Utf8(k) => GlobalKeys::Utf8(k),
            LocalKeys::Int64(k) => GlobalKeys::Int64(k),
            LocalKeys::UInt64(k) => GlobalKeys::UInt64(k),
        };
        return Some(finalize_columns(&global, only.acc, plan, outputs));
    }
    let (global_keys, remapped) = merge_lane_keys(key_kind, parts)?;
    let mut merged = LaneAcc::new_merged(plan, global_keys.len());
    for (remap, acc) in &remapped {
        merged.merge_from(acc, remap);
    }
    Some(finalize_columns(&global_keys, merged, plan, outputs))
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
        if let Some((proj_exprs, agg, scan)) = match_plan(logical)
            && let Some(table) = scan_table(scan, tables)
            && let Ok(payload) = table.table_payload()
        {
            let input_schema = payload.schema();
            let scan_proj = scan.projection.as_deref();
            if let Some((key_col, key_kind)) = resolve_group_key(agg, scan_proj, input_schema)
                && !agg.aggr_expr.is_empty()
                && let Some(aggs) = agg
                    .aggr_expr
                    .iter()
                    .map(|e| parse_agg_expr(e, scan_proj, input_schema))
                    .collect::<Option<Vec<_>>>()
            {
                let key_dt = input_schema.field(key_col).data_type();
                if let Some(outputs) = resolve_outputs(proj_exprs, agg, key_dt, &aggs, out_schema) {
                    let key_expr = match key_kind {
                        KeyKind::Utf8 => multi::KeyExpr::Utf8(key_col),
                        KeyKind::Int64 => multi::KeyExpr::Int64(key_col),
                        KeyKind::UInt64 => multi::KeyExpr::UInt64(key_col),
                    };
                    let multi_outputs = outputs
                        .iter()
                        .map(|&o| match o {
                            OutputSource::Key => multi::MultiOutputSource::Key(0),
                            OutputSource::Agg(i) => multi::MultiOutputSource::Agg(i),
                        })
                        .collect();
                    let fallback = multi::MultiGroupBySpec {
                        keys: vec![key_expr],
                        aggs: aggs.clone(),
                        outputs: multi_outputs,
                        filter: None,
                    };
                    return Some((
                        GroupBySpec(GroupBySpecInner::SingleFast {
                            key_col,
                            key_kind,
                            aggs,
                            outputs,
                            fallback,
                        }),
                        table,
                    ));
                }
            }
        }
        let (multi_spec, table) = multi::match_multi_spec(logical, tables, out_schema)?;
        Some((GroupBySpec(GroupBySpecInner::Multi(multi_spec)), table))
    }

    pub(super) fn try_new(
        spec: &GroupBySpec,
        input: &Batch,
        partitions: usize,
        stop: &CancellationToken,
    ) -> Option<Self> {
        match &spec.0 {
            GroupBySpecInner::SingleFast {
                key_col,
                key_kind,
                aggs,
                outputs,
                fallback,
            } => {
                let batches =
                    crate::datafusion_rolling::ordered_keys::slice_batches(input, SLICE_ROWS)?;
                if !has_null_key(&batches, *key_col) {
                    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
                    let lanes =
                        if total_rows >= MIN_PARALLEL_ROWS && batches.len() >= 2 && partitions >= 2
                        {
                            partitions.clamp(1, MAX_LANES).min(batches.len())
                        } else {
                            1
                        };
                    let plan = build_lane_plan(&batches, aggs);
                    if let Some(parts) =
                        run_fused_lanes(&batches, *key_col, *key_kind, &plan, lanes, stop)
                        && let Some((columns, num_rows)) =
                            finish_fused(*key_kind, outputs, &plan, parts)
                    {
                        return Some(Self {
                            batches: vec![(columns, num_rows)],
                            lanes,
                        });
                    }
                }
                let (batches, lanes) =
                    multi::execute_multi_group_by(fallback, input, partitions, stop)?;
                Some(Self { batches, lanes })
            }
            GroupBySpecInner::Multi(multi_spec) => {
                let (batches, lanes) =
                    multi::execute_multi_group_by(multi_spec, input, partitions, stop)?;
                Some(Self { batches, lanes })
            }
        }
    }

    pub(super) fn parallelism(&self) -> usize {
        self.lanes
    }

    pub(super) fn execute(
        &self,
        schema: SchemaRef,
        metrics: &BaselineMetrics,
    ) -> SendableRecordBatchStream {
        let timer = metrics.elapsed_compute().timer();
        let mut results: Vec<DataFusionResult<RecordBatch>> =
            Vec::with_capacity(self.batches.len().max(1));
        for (cols, rows) in &self.batches {
            if *rows == 0 && self.batches.len() > 1 {
                continue;
            }
            let res = RecordBatch::try_new(Arc::clone(&schema), cols.to_vec())
                .map_err(DataFusionError::from);
            if res.is_ok() {
                metrics.record_output(*rows);
            }
            results.push(res);
        }
        if results.is_empty() {
            results.push(Ok(RecordBatch::new_empty(Arc::clone(&schema))));
        }
        timer.done();
        Box::pin(RecordBatchStreamAdapter::new(schema, stream::iter(results)))
    }
}
