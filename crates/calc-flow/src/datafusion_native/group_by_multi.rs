//! Multi-key, `date_bin`, filtered, nullable-key, and high-cardinality (`> 4096`)
//! native `GROUP BY` execution, including a zero-merge monotonic `date_bin` fast path.

use std::{ops::Range, sync::Arc};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, Float64Array, Int64Array, StringArray, StringBuilder,
            TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
            TimestampSecondArray, UInt64Array,
        },
        buffer::{Buffer, OffsetBuffer, ScalarBuffer},
        datatypes::{ArrowNativeType, DataType, Schema, TimeUnit},
        record_batch::RecordBatch,
    },
    common::ScalarValue,
    logical_expr::{Aggregate, Expr, LogicalPlan, TableScan},
};
use hashbrown::{HashMap, HashSet};
use tokio_util::sync::CancellationToken;

use crate::{
    Batch,
    operator::expression::native_batch::{eval::eval_filter_selection, ir::BoolExpr},
};

use super::super::projection::parse::parse_filters;

use super::{
    AggOp, MAX_LANES, MIN_PARALLEL_ROWS, SLICE_ROWS, ShortKeyMap, col_idx, f64_from_total_key,
    f64_total_key, pack_short_bytes_at, parse_agg_expr, unwrap_alias,
};

const MAX_WIDE_GROUPS: usize = 1_048_576;
const MAX_MONOTONIC_ENTITIES: usize = 65_535;
const MONOTONIC_MIN_PARALLEL_ROWS: usize = 32_768;

#[cfg(test)]
pub(super) static PERIODIC_DATE_BIN_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[derive(Clone, Debug)]
pub(super) enum KeyExpr {
    Utf8(usize),
    Int64(usize),
    UInt64(usize),
    Timestamp {
        col: usize,
        unit: TimeUnit,
        out_type: DataType,
    },
    DateBin {
        col: usize,
        unit: TimeUnit,
        stride: i64,
        origin: i64,
        out_type: DataType,
    },
}

impl KeyExpr {
    pub(super) fn output_type(&self) -> DataType {
        match self {
            Self::Utf8(_) => DataType::Utf8,
            Self::Int64(_) => DataType::Int64,
            Self::UInt64(_) => DataType::UInt64,
            Self::Timestamp { out_type, .. } | Self::DateBin { out_type, .. } => out_type.clone(),
        }
    }

    pub(super) const fn source_col(&self) -> usize {
        match *self {
            Self::Utf8(c)
            | Self::Int64(c)
            | Self::UInt64(c)
            | Self::Timestamp { col: c, .. }
            | Self::DateBin { col: c, .. } => c,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum MultiOutputSource {
    Key(usize),
    Agg(usize),
}

#[derive(Debug)]
pub(super) struct MultiGroupBySpec {
    pub(super) keys: Vec<KeyExpr>,
    pub(super) aggs: Vec<AggOp>,
    pub(super) outputs: Vec<MultiOutputSource>,
    pub(super) filter: Option<BoolExpr>,
}

struct MatchedAggPlan<'a> {
    outer_proj: Option<&'a [Expr]>,
    agg: &'a Aggregate,
    inner_proj: Option<(&'a [Expr], &'a datafusion::common::DFSchemaRef)>,
    filters: Vec<&'a Expr>,
    scan: &'a TableScan,
}

fn match_extended_plan(logical: &LogicalPlan) -> Option<MatchedAggPlan<'_>> {
    let (outer_proj, cur) = match logical {
        LogicalPlan::Projection(p) => (Some(p.expr.as_slice()), p.input.as_ref()),
        other => (None, other),
    };
    let LogicalPlan::Aggregate(agg) = cur else {
        return None;
    };
    let (inner_proj, mut below) = match agg.input.as_ref() {
        LogicalPlan::Projection(p) => (Some((p.expr.as_slice(), &p.schema)), p.input.as_ref()),
        other => (None, other),
    };
    let mut filters = Vec::new();
    while let LogicalPlan::Filter(f) = below {
        filters.push(&f.predicate);
        below = f.input.as_ref();
    }
    let LogicalPlan::TableScan(scan) = below else {
        return None;
    };
    if scan.fetch.is_some() || scan.skip.is_some() {
        return None;
    }
    filters.extend(scan.filters.iter());
    Some(MatchedAggPlan {
        outer_proj,
        agg,
        inner_proj,
        filters,
        scan,
    })
}

fn resolve_through_inner<'a>(
    expr: &'a Expr,
    inner_proj: Option<(&'a [Expr], &'a datafusion::common::DFSchemaRef)>,
) -> &'a Expr {
    let unwrapped = unwrap_alias(expr);
    if let (Expr::Column(c), Some((proj_exprs, proj_schema))) = (unwrapped, inner_proj)
        && let Ok(idx) = proj_schema.index_of_column(c)
        && let Some(resolved) = proj_exprs.get(idx)
    {
        return unwrap_alias(resolved);
    }
    unwrapped
}

fn step_ts_cast(expr: &Expr) -> Option<&Expr> {
    match unwrap_alias(expr) {
        Expr::Cast(cast) if matches!(cast.field.data_type(), DataType::Timestamp(..)) => {
            Some(&cast.expr)
        }
        Expr::TryCast(cast) if matches!(cast.field.data_type(), DataType::Timestamp(..)) => {
            Some(&cast.expr)
        }
        Expr::ScalarFunction(func)
            if func.name().eq_ignore_ascii_case("arrow_cast") && func.args.len() == 2 =>
        {
            Some(&func.args[0])
        }
        _ => None,
    }
}

fn unwrap_ts_cast(mut expr: &Expr) -> &Expr {
    while let Some(inner) = step_ts_cast(expr) {
        expr = inner;
    }
    unwrap_alias(expr)
}

fn nanos_to_unit(nanos: i128, unit: TimeUnit) -> Option<i64> {
    let divisor: i128 = match unit {
        TimeUnit::Nanosecond => 1,
        TimeUnit::Microsecond => 1_000,
        TimeUnit::Millisecond => 1_000_000,
        TimeUnit::Second => 1_000_000_000,
    };
    if nanos <= 0 || nanos % divisor != 0 {
        return None;
    }
    i64::try_from(nanos / divisor).ok()
}

fn unwrap_any_cast(mut expr: &Expr) -> &Expr {
    loop {
        expr = unwrap_alias(expr);
        match expr {
            Expr::Cast(cast) => expr = &cast.expr,
            Expr::TryCast(cast) => expr = &cast.expr,
            _ => return expr,
        }
    }
}

fn days_and_nanos_stride(days: i32, nanos: i128, unit: TimeUnit) -> Option<i64> {
    let total = i128::from(days)
        .checked_mul(86_400_000_000_000)?
        .checked_add(nanos)?;
    nanos_to_unit(total, unit)
}

fn interval_stride(expr: &Expr, unit: TimeUnit) -> Option<i64> {
    match unwrap_any_cast(expr) {
        Expr::Literal(ScalarValue::IntervalMonthDayNano(Some(iv)), _) if iv.months == 0 => {
            days_and_nanos_stride(iv.days, i128::from(iv.nanoseconds), unit)
        }
        Expr::Literal(ScalarValue::IntervalDayTime(Some(iv)), _) => {
            let nanos = i128::from(iv.milliseconds).checked_mul(1_000_000)?;
            days_and_nanos_stride(iv.days, nanos, unit)
        }
        _ => None,
    }
}

const fn time_unit_scale(unit: TimeUnit) -> i128 {
    match unit {
        TimeUnit::Second => 1_000_000_000,
        TimeUnit::Millisecond => 1_000_000,
        TimeUnit::Microsecond => 1_000,
        TimeUnit::Nanosecond => 1,
    }
}

const fn extract_scalar_ts(val: &ScalarValue) -> Option<(i64, TimeUnit)> {
    match *val {
        ScalarValue::TimestampSecond(Some(v), _) => Some((v, TimeUnit::Second)),
        ScalarValue::TimestampMillisecond(Some(v), _) => Some((v, TimeUnit::Millisecond)),
        ScalarValue::TimestampMicrosecond(Some(v), _) => Some((v, TimeUnit::Microsecond)),
        ScalarValue::TimestampNanosecond(Some(v), _) => Some((v, TimeUnit::Nanosecond)),
        _ => None,
    }
}

fn scalar_ts_in_unit(val: &ScalarValue, target: TimeUnit) -> Option<i64> {
    let (raw, src_unit) = extract_scalar_ts(val)?;
    if src_unit == target {
        return Some(raw);
    }
    let nanos = i128::from(raw).checked_mul(time_unit_scale(src_unit))?;
    let div = time_unit_scale(target);
    (nanos % div == 0)
        .then(|| i64::try_from(nanos / div).ok())
        .flatten()
}

fn parse_origin(expr: &Expr, unit: TimeUnit) -> Option<i64> {
    let expr = unwrap_ts_cast(expr);
    let Expr::Literal(val, _) = expr else {
        return None;
    };
    if let Some(ts) = scalar_ts_in_unit(val, unit) {
        return Some(ts);
    }
    if let ScalarValue::Utf8(Some(text)) | ScalarValue::LargeUtf8(Some(text)) = val {
        let trimmed = text.trim();
        if matches!(
            trimmed,
            "1970-01-01 00:00:00"
                | "1970-01-01T00:00:00"
                | "1970-01-01 00:00:00Z"
                | "1970-01-01T00:00:00Z"
                | "1970-01-01 00:00:00+00:00"
                | "1970-01-01T00:00:00+00:00"
        ) {
            return Some(0);
        }
    }
    None
}

fn resolve_date_bin_ts_col(
    arg: &Expr,
    scan_proj: Option<&[usize]>,
    input_schema: &Schema,
    out_unit: TimeUnit,
) -> Option<usize> {
    let Expr::Column(ts_col) = unwrap_ts_cast(arg) else {
        return None;
    };
    let col = col_idx(ts_col.name(), scan_proj, input_schema)?;
    matches!(input_schema.field(col).data_type(), DataType::Timestamp(u, _) if *u == out_unit)
        .then_some(col)
}

fn unwrap_date_bin_func(expr: &Expr) -> Option<&datafusion::logical_expr::expr::ScalarFunction> {
    let Expr::ScalarFunction(func) = unwrap_ts_cast(expr) else {
        return None;
    };
    (func.name().eq_ignore_ascii_case("date_bin") && (2..=3).contains(&func.args.len()))
        .then_some(func)
}

fn parse_date_bin(
    expr: &Expr,
    scan_proj: Option<&[usize]>,
    input_schema: &Schema,
    out_type: &DataType,
) -> Option<KeyExpr> {
    let DataType::Timestamp(out_unit, _) = *out_type else {
        return None;
    };
    let func = unwrap_date_bin_func(expr)?;
    let col = resolve_date_bin_ts_col(&func.args[1], scan_proj, input_schema, out_unit)?;
    let stride = interval_stride(&func.args[0], out_unit)?;
    let origin = match func.args.get(2) {
        None => 0,
        Some(orig_expr) => parse_origin(orig_expr, out_unit)?,
    };
    Some(KeyExpr::DateBin {
        col,
        unit: out_unit,
        stride,
        origin,
        out_type: out_type.clone(),
    })
}

fn parse_column_key(col: usize, dt: &DataType, agg_field_type: &DataType) -> Option<KeyExpr> {
    match dt {
        DataType::Utf8 => Some(KeyExpr::Utf8(col)),
        DataType::Int64 => Some(KeyExpr::Int64(col)),
        DataType::UInt64 => Some(KeyExpr::UInt64(col)),
        DataType::Timestamp(unit, _) if matches!(agg_field_type, DataType::Timestamp(u, _) if u == unit) => {
            Some(KeyExpr::Timestamp {
                col,
                unit: *unit,
                out_type: agg_field_type.clone(),
            })
        }
        _ => None,
    }
}

fn parse_key_expr(
    expr: &Expr,
    scan_proj: Option<&[usize]>,
    input_schema: &Schema,
    agg_field_type: &DataType,
) -> Option<KeyExpr> {
    if let Expr::Column(c) = unwrap_alias(expr) {
        let col = col_idx(c.name(), scan_proj, input_schema)?;
        return parse_column_key(col, input_schema.field(col).data_type(), agg_field_type);
    }
    parse_date_bin(expr, scan_proj, input_schema, agg_field_type)
}

fn match_outer_proj_source(
    expr: &Expr,
    agg: &Aggregate,
    key_count: usize,
) -> Option<MultiOutputSource> {
    let unwrapped = unwrap_ts_cast(expr);
    if let Expr::Column(c) = unwrapped
        && let Ok(idx) = agg.schema.index_of_column(c)
    {
        return Some(if idx < key_count {
            MultiOutputSource::Key(idx)
        } else {
            MultiOutputSource::Agg(idx - key_count)
        });
    }
    if let Some(idx) = agg
        .schema
        .index_of_column_by_name(None, &unwrap_alias(expr).schema_name().to_string())
    {
        return Some(if idx < key_count {
            MultiOutputSource::Key(idx)
        } else {
            MultiOutputSource::Agg(idx - key_count)
        });
    }
    if let Some(pos) = agg
        .group_expr
        .iter()
        .position(|g| unwrap_ts_cast(g) == unwrapped)
    {
        return Some(MultiOutputSource::Key(pos));
    }
    if let Some(pos) = agg
        .aggr_expr
        .iter()
        .position(|a| unwrap_alias(a) == unwrap_alias(expr))
    {
        return Some(MultiOutputSource::Agg(pos));
    }
    None
}

fn validate_multi_output_field(
    src: MultiOutputSource,
    field_dt: &DataType,
    keys: &mut [KeyExpr],
    aggs: &[AggOp],
) -> bool {
    match src {
        MultiOutputSource::Key(i) => {
            if let KeyExpr::DateBin { unit, out_type, .. } = &mut keys[i]
                && let DataType::Timestamp(out_u, _) = field_dt
                && out_u == unit
            {
                *out_type = field_dt.clone();
            }
            field_dt == &keys[i].output_type()
        }
        MultiOutputSource::Agg(i) => field_dt == &aggs[i].output_type(),
    }
}

fn resolve_multi_outputs(
    outer_proj: Option<&[Expr]>,
    agg: &Aggregate,
    keys: &mut [KeyExpr],
    aggs: &[AggOp],
    out_schema: &Schema,
) -> Option<Vec<MultiOutputSource>> {
    let key_count = keys.len();
    let sources: Vec<MultiOutputSource> = match outer_proj {
        None => (0..key_count)
            .map(MultiOutputSource::Key)
            .chain((0..aggs.len()).map(MultiOutputSource::Agg))
            .collect(),
        Some(exprs) => exprs
            .iter()
            .map(|e| match_outer_proj_source(e, agg, key_count))
            .collect::<Option<Vec<_>>>()?,
    };
    if sources.len() != out_schema.fields().len() {
        return None;
    }
    for (&src, field) in sources.iter().zip(out_schema.fields()) {
        if !validate_multi_output_field(src, field.data_type(), keys, aggs) {
            return None;
        }
    }
    Some(sources)
}

fn effective_key_field_type<'a>(field_dt: &'a DataType, out_schema: &'a Schema) -> &'a DataType {
    if !matches!(field_dt, DataType::Timestamp(..)) {
        return field_dt;
    }
    out_schema
        .fields()
        .iter()
        .find(|f| matches!(f.data_type(), DataType::Timestamp(..)))
        .map_or(field_dt, |f| f.data_type())
}

fn parse_multi_keys(
    matched: &MatchedAggPlan<'_>,
    scan_proj: Option<&[usize]>,
    input_schema: &Schema,
    out_schema: &Schema,
) -> Option<Vec<KeyExpr>> {
    let mut keys = Vec::with_capacity(matched.agg.group_expr.len());
    for (i, gexpr) in matched.agg.group_expr.iter().enumerate() {
        let resolved = resolve_through_inner(gexpr, matched.inner_proj);
        let field_dt = matched.agg.schema.field(i).data_type();
        let effective_dt = effective_key_field_type(field_dt, out_schema);
        keys.push(parse_key_expr(
            resolved,
            scan_proj,
            input_schema,
            effective_dt,
        )?);
    }
    Some(keys)
}

fn parse_multi_aggs(
    matched: &MatchedAggPlan<'_>,
    scan_proj: Option<&[usize]>,
    input_schema: &Schema,
) -> Option<Vec<AggOp>> {
    matched
        .agg
        .aggr_expr
        .iter()
        .map(|aexpr| {
            let resolved = resolve_agg_through_inner(aexpr, matched.inner_proj);
            parse_agg_expr(&resolved, scan_proj, input_schema)
        })
        .collect()
}

fn match_multi_input<'a, 'b>(
    logical: &'a LogicalPlan,
    tables: &'b std::collections::BTreeMap<String, Batch>,
) -> Option<(MatchedAggPlan<'a>, &'b Batch, &'b Schema)> {
    if tables.len() != 1 {
        return None;
    }
    let matched = match_extended_plan(logical)?;
    let table = tables
        .get(matched.scan.table_name.table())
        .filter(|t| t.num_rows() > 0)?;
    let input_schema = table.table_payload().ok()?.schema();
    if !(1..=2).contains(&matched.agg.group_expr.len()) || matched.agg.aggr_expr.is_empty() {
        return None;
    }
    Some((matched, table, input_schema))
}

pub(super) fn match_multi_spec<'a>(
    logical: &LogicalPlan,
    tables: &'a std::collections::BTreeMap<String, Batch>,
    out_schema: &Schema,
) -> Option<(MultiGroupBySpec, &'a Batch)> {
    let (matched, table, input_schema) = match_multi_input(logical, tables)?;
    let scan_proj = matched.scan.projection.as_deref();
    let filter = parse_filters(&matched.filters, scan_proj, input_schema).ok()?;
    let mut keys = parse_multi_keys(&matched, scan_proj, input_schema, out_schema)?;
    let aggs = parse_multi_aggs(&matched, scan_proj, input_schema)?;
    let outputs = resolve_multi_outputs(
        matched.outer_proj,
        matched.agg,
        &mut keys,
        &aggs,
        out_schema,
    )?;
    Some((
        MultiGroupBySpec {
            keys,
            aggs,
            outputs,
            filter,
        },
        table,
    ))
}

fn resolve_agg_through_inner(
    expr: &Expr,
    inner_proj: Option<(&[Expr], &datafusion::common::DFSchemaRef)>,
) -> Expr {
    let Some((proj_exprs, proj_schema)) = inner_proj else {
        return expr.clone();
    };
    let Expr::AggregateFunction(func) = unwrap_alias(expr) else {
        return expr.clone();
    };
    let mut cloned = func.clone();
    for arg in &mut cloned.params.args {
        if let Expr::Column(c) = unwrap_alias(arg)
            && let Ok(idx) = proj_schema.index_of_column(c)
            && let Some(resolved) = proj_exprs.get(idx)
        {
            *arg = unwrap_alias(resolved).clone();
        }
    }
    Expr::AggregateFunction(cloned)
}

// ---------- Timestamp & DateBin Helpers ----------

#[inline]
fn date_bin_value(ts: i64, stride: i64, origin: i64) -> Option<i64> {
    let diff = ts.checked_sub(origin)?;
    let q = diff.div_euclid(stride);
    origin.checked_add(q.checked_mul(stride)?)
}

#[inline]
fn ts_slice(batch: &RecordBatch, col: usize, unit: TimeUnit) -> Option<&[i64]> {
    let any = batch.column(col).as_any();
    match unit {
        TimeUnit::Second => any
            .downcast_ref::<TimestampSecondArray>()
            .map(|a| a.values().as_ref()),
        TimeUnit::Millisecond => any
            .downcast_ref::<TimestampMillisecondArray>()
            .map(|a| a.values().as_ref()),
        TimeUnit::Microsecond => any
            .downcast_ref::<TimestampMicrosecondArray>()
            .map(|a| a.values().as_ref()),
        TimeUnit::Nanosecond => any
            .downcast_ref::<TimestampNanosecondArray>()
            .map(|a| a.values().as_ref()),
    }
}

fn build_ts_array(vals: Vec<i64>, nulls: Option<Vec<bool>>, out_type: &DataType) -> ArrayRef {
    let DataType::Timestamp(unit, tz) = out_type else {
        unreachable!("timestamp output type")
    };
    let null_buf = nulls.map(|v| {
        let mut b = datafusion::arrow::array::BooleanBufferBuilder::new(v.len());
        for ok in v {
            b.append(ok);
        }
        datafusion::arrow::buffer::NullBuffer::new(b.finish())
    });
    let scalar = ScalarBuffer::from(vals);
    match unit {
        TimeUnit::Second => {
            Arc::new(TimestampSecondArray::new(scalar, null_buf).with_timezone_opt(tz.clone()))
        }
        TimeUnit::Millisecond => {
            Arc::new(TimestampMillisecondArray::new(scalar, null_buf).with_timezone_opt(tz.clone()))
        }
        TimeUnit::Microsecond => {
            Arc::new(TimestampMicrosecondArray::new(scalar, null_buf).with_timezone_opt(tz.clone()))
        }
        TimeUnit::Nanosecond => {
            Arc::new(TimestampNanosecondArray::new(scalar, null_buf).with_timezone_opt(tz.clone()))
        }
    }
}

// ---------- Monotonic Zero-Merge (Entity, DateBin) Fast Path ----------

struct MonotonicDateBin<'a> {
    entity_key_idx: usize,
    entity_col: usize,
    ts_col: usize,
    unit: TimeUnit,
    stride: i64,
    origin: i64,
    bin_out_type: &'a DataType,
}

fn extract_monotonic_utf8_date_bin(spec: &MultiGroupBySpec) -> Option<MonotonicDateBin<'_>> {
    if spec.filter.is_some() || spec.keys.len() != 2 {
        return None;
    }
    match (&spec.keys[0], &spec.keys[1]) {
        (
            KeyExpr::Utf8(entity_col),
            KeyExpr::DateBin {
                col: ts_col,
                unit,
                stride,
                origin,
                out_type: bin_out_type,
            },
        ) => Some(MonotonicDateBin {
            entity_key_idx: 0,
            entity_col: *entity_col,
            ts_col: *ts_col,
            unit: *unit,
            stride: *stride,
            origin: *origin,
            bin_out_type,
        }),
        (
            KeyExpr::DateBin {
                col: ts_col,
                unit,
                stride,
                origin,
                out_type: bin_out_type,
            },
            KeyExpr::Utf8(entity_col),
        ) => Some(MonotonicDateBin {
            entity_key_idx: 1,
            entity_col: *entity_col,
            ts_col: *ts_col,
            unit: *unit,
            stride: *stride,
            origin: *origin,
            bin_out_type,
        }),
        _ => None,
    }
}

fn check_monotonic_batch(
    batch: &RecordBatch,
    cfg: &MonotonicDateBin<'_>,
    prev_last: i64,
) -> Option<(i64, i64)> {
    if batch.column(cfg.entity_col).null_count() != 0 || batch.column(cfg.ts_col).null_count() != 0
    {
        return None;
    }
    let ts = ts_slice(batch, cfg.ts_col, cfg.unit)?;
    if ts[0] < prev_last || !ts.is_sorted() {
        return None;
    }
    Some((ts[0], *ts.last()?))
}

enum SliceMonotonic {
    Empty,
    Range(i64, i64),
    Invalid,
}

fn check_monotonic_slice(batches: &[RecordBatch], cfg: &MonotonicDateBin<'_>) -> SliceMonotonic {
    let mut first_ts = None;
    let mut prev_last = i64::MIN;
    for b in batches {
        if b.num_rows() == 0 {
            continue;
        }
        let Some((first, last)) = check_monotonic_batch(b, cfg, prev_last) else {
            return SliceMonotonic::Invalid;
        };
        first_ts.get_or_insert(first);
        prev_last = last;
    }
    first_ts.map_or(SliceMonotonic::Empty, |first| {
        SliceMonotonic::Range(first, prev_last)
    })
}

fn merge_monotonic_parts(parts: Vec<SliceMonotonic>) -> Option<(i64, i64)> {
    let mut first_ts = None;
    let mut prev_last = i64::MIN;
    for part in parts {
        let SliceMonotonic::Range(first, last) = part else {
            if matches!(part, SliceMonotonic::Invalid) {
                return None;
            }
            continue;
        };
        if first < prev_last {
            return None;
        }
        first_ts.get_or_insert(first);
        prev_last = last;
    }
    Some((first_ts?, prev_last))
}

const MONOTONIC_PAR_MIN_ROWS: usize = 256_000;

fn verify_monotonic_range(
    batches: &[RecordBatch],
    cfg: &MonotonicDateBin<'_>,
    lanes: usize,
) -> Option<(i64, i64)> {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if lanes <= 1 || batches.len() < 2 || total_rows < MONOTONIC_PAR_MIN_ROWS {
        return match check_monotonic_slice(batches, cfg) {
            SliceMonotonic::Range(first, last) => Some((first, last)),
            SliceMonotonic::Empty | SliceMonotonic::Invalid => None,
        };
    }
    let ranges = crate::datafusion_rolling::ordered_keys::split_ranges(batches.len(), lanes);
    let parts = std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .into_iter()
            .map(|r| {
                let slice = &batches[r];
                scope.spawn(move || check_monotonic_slice(slice, cfg))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().ok())
            .collect::<Option<Vec<_>>>()
    })?;
    merge_monotonic_parts(parts)
}

fn detect_monotonic_utf8_date_bin<'a>(
    spec: &'a MultiGroupBySpec,
    batches: &[RecordBatch],
    lanes: usize,
) -> Option<MonotonicDateBin<'a>> {
    let cfg = extract_monotonic_utf8_date_bin(spec)?;
    let (first_ts, last_ts) = verify_monotonic_range(batches, &cfg, lanes)?;
    date_bin_value(first_ts, cfg.stride, cfg.origin)?;
    date_bin_value(last_ts, cfg.stride, cfg.origin)?.checked_add(cfg.stride)?;
    Some(cfg)
}

fn bin_at_global_row(
    batches: &[RecordBatch],
    prefix: &[usize],
    cfg: &MonotonicDateBin<'_>,
    global_row: usize,
) -> i64 {
    let bi = prefix.partition_point(|&p| p <= global_row) - 1;
    let local = global_row - prefix[bi];
    let ts = ts_slice(&batches[bi], cfg.ts_col, cfg.unit).unwrap()[local];
    date_bin_value(ts, cfg.stride, cfg.origin).unwrap()
}

fn next_bin_boundary(
    batches: &[RecordBatch],
    prefix: &[usize],
    cfg: &MonotonicDateBin<'_>,
    target: usize,
    total_rows: usize,
) -> usize {
    let start_bin = bin_at_global_row(batches, prefix, cfg, target);
    let mut lo = target;
    let mut hi = total_rows;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if bin_at_global_row(batches, prefix, cfg, mid) == start_bin {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

fn compute_bin_cuts(
    batches: &[RecordBatch],
    prefix: &[usize],
    cfg: &MonotonicDateBin<'_>,
    lanes: usize,
    total_rows: usize,
) -> Vec<usize> {
    let mut cuts = vec![0_usize];
    for lane in 1..lanes {
        let target = (lane * total_rows) / lanes;
        let prev = *cuts.last().unwrap();
        if target <= prev || target >= total_rows {
            continue;
        }
        let next = next_bin_boundary(batches, prefix, cfg, target, total_rows);
        if next > prev && next < total_rows {
            cuts.push(next);
        }
    }
    cuts.push(total_rows);
    cuts
}

fn slice_parts_for_cut(
    prefix: &[usize],
    start_g: usize,
    end_g: usize,
) -> Vec<(usize, Range<usize>)> {
    let mut parts = Vec::new();
    for bi in 0..(prefix.len() - 1) {
        let b_start = prefix[bi];
        let lo = start_g.max(b_start);
        let hi = end_g.min(prefix[bi + 1]);
        if lo < hi {
            parts.push((bi, (lo - b_start)..(hi - b_start)));
        }
    }
    parts
}

/// Computes `(batch_idx, row_in_batch)` slice boundaries aligned to `date_bin`
/// transitions so NO two lanes ever overlap on any `(entity, bin)` group!
fn plan_bin_disjoint_slices(
    batches: &[RecordBatch],
    cfg: &MonotonicDateBin<'_>,
    lanes: usize,
) -> Vec<Vec<(usize, Range<usize>)>> {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if lanes <= 1 || total_rows < MONOTONIC_MIN_PARALLEL_ROWS {
        return vec![
            batches
                .iter()
                .enumerate()
                .filter(|(_, b)| b.num_rows() > 0)
                .map(|(i, b)| (i, 0..b.num_rows()))
                .collect(),
        ];
    }
    let mut prefix = Vec::with_capacity(batches.len() + 1);
    prefix.push(0_usize);
    for b in batches {
        prefix.push(prefix.last().unwrap() + b.num_rows());
    }
    let cuts = compute_bin_cuts(batches, &prefix, cfg, lanes, total_rows);
    cuts.windows(2)
        .map(|win| slice_parts_for_cut(&prefix, win[0], win[1]))
        .filter(|parts| !parts.is_empty())
        .collect()
}

struct WindowAggScratch {
    ops: Vec<AggOp>,
    // Per-entity active slot accumulators (cleared on flush only for touched entities).
    f64_sums: Vec<Vec<f64>>,
    i64_sums: Vec<Vec<i64>>,
    counts: Vec<Vec<i64>>,
    f64_exts: Vec<Vec<u64>>,
    i64_exts: Vec<Vec<i64>>,
    seen: Vec<Vec<u8>>,
    // Flushed group outputs.
    out_f64: Vec<Vec<f64>>,
    out_i64: Vec<Vec<i64>>,
    out_nulls: Vec<Option<Vec<bool>>>,
    out_len: usize,
}

impl WindowAggScratch {
    fn new(ops: &[AggOp]) -> Self {
        let k = ops.len();
        Self {
            ops: ops.to_vec(),
            f64_sums: vec![Vec::new(); k],
            i64_sums: vec![Vec::new(); k],
            counts: vec![Vec::new(); k],
            f64_exts: vec![Vec::new(); k],
            i64_exts: vec![Vec::new(); k],
            seen: vec![Vec::new(); k],
            out_f64: vec![Vec::new(); k],
            out_i64: vec![Vec::new(); k],
            out_nulls: vec![None; k],
            out_len: 0,
        }
    }

    fn push_entity_op(&mut self, i: usize, op: AggOp) {
        match op {
            AggOp::SumF64(_) => {
                self.f64_sums[i].push(0.0);
                self.seen[i].push(0);
            }
            AggOp::AvgF64(_) | AggOp::AvgI64(_) => {
                self.f64_sums[i].push(0.0);
                self.counts[i].push(0);
            }
            AggOp::SumI64(_) => {
                self.i64_sums[i].push(0);
                self.seen[i].push(0);
            }
            AggOp::CountAll | AggOp::CountCol(_) => self.counts[i].push(0),
            AggOp::MinF64(_) | AggOp::MaxF64(_) => {
                let init = if matches!(op, AggOp::MaxF64(_)) {
                    0
                } else {
                    u64::MAX
                };
                self.f64_exts[i].push(init);
                self.seen[i].push(0);
            }
            AggOp::MinI64(_) | AggOp::MaxI64(_) => {
                let init = if matches!(op, AggOp::MaxI64(_)) {
                    i64::MIN
                } else {
                    i64::MAX
                };
                self.i64_exts[i].push(init);
                self.seen[i].push(0);
            }
        }
    }

    fn push_entity(&mut self) {
        for i in 0..self.ops.len() {
            let op = self.ops[i];
            self.push_entity_op(i, op);
        }
    }

    #[inline]
    fn update_row(&mut self, entity_id: usize, batch: &RecordBatch, row: usize) {
        for i in 0..self.ops.len() {
            let op = self.ops[i];
            self.update_op(i, op, entity_id, batch, row);
        }
    }

    #[inline]
    fn update_f64_col(&mut self, i: usize, op: AggOp, eid: usize, col: &ArrayRef, row: usize) {
        let arr = col
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("Float64");
        if arr.null_count() == 0 || arr.is_valid(row) {
            self.update_f64_op(i, op, eid, arr.value(row));
        }
    }

    #[inline]
    fn update_i64_col(&mut self, i: usize, op: AggOp, eid: usize, col: &ArrayRef, row: usize) {
        let arr = col.as_any().downcast_ref::<Int64Array>().expect("Int64");
        if arr.null_count() == 0 || arr.is_valid(row) {
            self.update_i64_op(i, op, eid, arr.value(row));
        }
    }

    #[inline]
    fn update_op(&mut self, i: usize, op: AggOp, eid: usize, batch: &RecordBatch, row: usize) {
        match op {
            AggOp::CountAll => self.counts[i][eid] += 1,
            AggOp::CountCol(c) => {
                if batch.column(c).is_valid(row) {
                    self.counts[i][eid] += 1;
                }
            }
            AggOp::SumF64(c) | AggOp::MinF64(c) | AggOp::MaxF64(c) | AggOp::AvgF64(c) => {
                self.update_f64_col(i, op, eid, batch.column(c), row);
            }
            AggOp::SumI64(c) | AggOp::MinI64(c) | AggOp::MaxI64(c) | AggOp::AvgI64(c) => {
                self.update_i64_col(i, op, eid, batch.column(c), row);
            }
        }
    }

    #[inline]
    fn update_f64_op(&mut self, i: usize, op: AggOp, eid: usize, val: f64) {
        match op {
            AggOp::SumF64(_) => {
                self.f64_sums[i][eid] += val;
                self.seen[i][eid] = 1;
            }
            AggOp::MinF64(_) => {
                self.f64_exts[i][eid] = self.f64_exts[i][eid].min(f64_total_key(val));
                self.seen[i][eid] = 1;
            }
            AggOp::MaxF64(_) => {
                self.f64_exts[i][eid] = self.f64_exts[i][eid].max(f64_total_key(val));
                self.seen[i][eid] = 1;
            }
            AggOp::AvgF64(_) => {
                self.f64_sums[i][eid] += val;
                self.counts[i][eid] += 1;
            }
            _ => unreachable!("f64 op"),
        }
    }

    #[inline]
    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG casts Int64 to f64"
    )]
    fn update_i64_op(&mut self, i: usize, op: AggOp, eid: usize, val: i64) {
        match op {
            AggOp::SumI64(_) => {
                self.i64_sums[i][eid] = self.i64_sums[i][eid].wrapping_add(val);
                self.seen[i][eid] = 1;
            }
            AggOp::MinI64(_) => {
                self.i64_exts[i][eid] = self.i64_exts[i][eid].min(val);
                self.seen[i][eid] = 1;
            }
            AggOp::MaxI64(_) => {
                self.i64_exts[i][eid] = self.i64_exts[i][eid].max(val);
                self.seen[i][eid] = 1;
            }
            AggOp::AvgI64(_) => {
                self.f64_sums[i][eid] += val as f64;
                self.counts[i][eid] += 1;
            }
            _ => unreachable!("i64 op"),
        }
    }

    #[inline]
    fn flush_ext_f64(&mut self, i: usize, e: usize, is_max: bool) {
        let ok = self.seen[i][e] != 0;
        self.push_null_flag(i, ok);
        self.out_f64[i].push(f64_from_total_key(self.f64_exts[i][e]));
        self.f64_exts[i][e] = if is_max { 0 } else { u64::MAX };
        self.seen[i][e] = 0;
    }

    #[inline]
    fn flush_ext_i64(&mut self, i: usize, e: usize, is_max: bool) {
        let ok = self.seen[i][e] != 0;
        self.push_null_flag(i, ok);
        self.out_i64[i].push(self.i64_exts[i][e]);
        self.i64_exts[i][e] = if is_max { i64::MIN } else { i64::MAX };
        self.seen[i][e] = 0;
    }

    #[inline]
    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG divides sum by i64 count as f64"
    )]
    fn flush_avg(&mut self, i: usize, e: usize) {
        let c = self.counts[i][e];
        let ok = c != 0;
        self.push_null_flag(i, ok);
        self.out_f64[i].push(if ok {
            self.f64_sums[i][e] / (c as f64)
        } else {
            0.0
        });
        self.f64_sums[i][e] = 0.0;
        self.counts[i][e] = 0;
    }

    #[inline]
    fn flush_entity_op(&mut self, i: usize, e: usize) {
        match self.ops[i] {
            AggOp::CountAll | AggOp::CountCol(_) => {
                self.out_i64[i].push(self.counts[i][e]);
                self.counts[i][e] = 0;
            }
            AggOp::SumF64(_) => {
                let ok = self.seen[i][e] != 0;
                self.push_null_flag(i, ok);
                self.out_f64[i].push(self.f64_sums[i][e]);
                self.f64_sums[i][e] = 0.0;
                self.seen[i][e] = 0;
            }
            AggOp::SumI64(_) => {
                let ok = self.seen[i][e] != 0;
                self.push_null_flag(i, ok);
                self.out_i64[i].push(self.i64_sums[i][e]);
                self.i64_sums[i][e] = 0;
                self.seen[i][e] = 0;
            }
            AggOp::MinF64(_) => self.flush_ext_f64(i, e, false),
            AggOp::MaxF64(_) => self.flush_ext_f64(i, e, true),
            AggOp::MinI64(_) => self.flush_ext_i64(i, e, false),
            AggOp::MaxI64(_) => self.flush_ext_i64(i, e, true),
            AggOp::AvgF64(_) | AggOp::AvgI64(_) => self.flush_avg(i, e),
        }
    }

    fn flush_active(&mut self, active: &[u16]) {
        for &eid in active {
            let e = usize::from(eid);
            for i in 0..self.ops.len() {
                self.flush_entity_op(i, e);
            }
            self.out_len += 1;
        }
    }

    #[inline]
    fn push_null_flag(&mut self, agg_idx: usize, valid: bool) {
        if let Some(flags) = &mut self.out_nulls[agg_idx] {
            flags.push(valid);
        } else if !valid {
            let mut flags = vec![true; self.out_len];
            flags.push(false);
            self.out_nulls[agg_idx] = Some(flags);
        }
    }

    fn finish(self) -> Vec<ArrayRef> {
        self.ops
            .iter()
            .enumerate()
            .map(|(i, &op)| {
                let nulls = self.out_nulls[i].as_ref().map(|v| {
                    let mut b = datafusion::arrow::array::BooleanBufferBuilder::new(v.len());
                    for &ok in v {
                        b.append(ok);
                    }
                    datafusion::arrow::buffer::NullBuffer::new(b.finish())
                });
                match op.output_type() {
                    DataType::Float64 => Arc::new(Float64Array::new(
                        ScalarBuffer::from(self.out_f64[i].clone()),
                        nulls,
                    )) as ArrayRef,
                    _ => Arc::new(Int64Array::new(
                        ScalarBuffer::from(self.out_i64[i].clone()),
                        nulls,
                    )) as ArrayRef,
                }
            })
            .collect()
    }
}

fn build_utf8_from_ids(ids: &[u16], dict: &[String]) -> ArrayRef {
    let bytes: usize = ids.iter().map(|&id| dict[usize::from(id)].len()).sum();
    let mut builder = StringBuilder::with_capacity(ids.len(), bytes);
    for &id in ids {
        builder.append_value(&dict[usize::from(id)]);
    }
    Arc::new(builder.finish())
}

type LaneOutput = (Arc<[ArrayRef]>, usize);
type MultiGroupByOutput = (Vec<LaneOutput>, usize);

struct MonotonicEntityDict {
    short: ShortKeyMap,
    long: HashMap<Box<[u8]>, u16, RandomState>,
    dict: Vec<String>,
    marks: Vec<u32>,
}

impl MonotonicEntityDict {
    fn new() -> Self {
        Self {
            short: ShortKeyMap::new(),
            long: HashMap::with_hasher(RandomState::new()),
            dict: Vec::new(),
            marks: Vec::new(),
        }
    }

    #[inline]
    fn allocate_entity(&mut self, slice: &[u8]) -> Option<u16> {
        if self.dict.len() >= MAX_MONOTONIC_ENTITIES {
            return None;
        }
        let id = u16::try_from(self.dict.len()).ok()?;
        let text = std::str::from_utf8(slice).ok()?;
        self.dict.push(text.to_owned());
        self.marks.push(0);
        Some(id)
    }

    #[inline]
    fn intern_short(&mut self, packed: u64, slice: &[u8]) -> Option<(u16, bool)> {
        if let Some(hit) = self.short.get(packed) {
            return Some((hit, false));
        }
        let id = self.allocate_entity(slice)?;
        self.short.insert(packed, id);
        Some((id, true))
    }

    #[inline]
    fn intern_long(&mut self, slice: &[u8]) -> Option<(u16, bool)> {
        if let Some(&hit) = self.long.get(slice) {
            return Some((hit, false));
        }
        let id = self.allocate_entity(slice)?;
        self.long.insert(slice.into(), id);
        Some((id, true))
    }

    #[inline]
    fn intern(&mut self, data: &[u8], start: usize, end: usize) -> Option<(u16, bool)> {
        let slice = &data[start..end];
        if let Some(packed) = pack_short_bytes_at(data, start, end) {
            return self.intern_short(packed, slice);
        }
        self.intern_long(slice)
    }
}

struct MonotonicSingleSumState {
    entities: MonotonicEntityDict,
    sums: Vec<f64>,
    active: Vec<u16>,
    epoch: u32,
    out_sym_ids: Vec<u16>,
    out_bins: Vec<i64>,
    out_vals: Vec<f64>,
    cur_bin: i64,
    next_bin: i64,
    has_bin: bool,
}

impl MonotonicSingleSumState {
    fn new() -> Self {
        Self {
            entities: MonotonicEntityDict::new(),
            sums: Vec::new(),
            active: Vec::new(),
            epoch: 1,
            out_sym_ids: Vec::new(),
            out_bins: Vec::new(),
            out_vals: Vec::new(),
            cur_bin: i64::MIN,
            next_bin: i64::MIN,
            has_bin: false,
        }
    }

    #[inline]
    fn flush_current_bin(&mut self) {
        for &eid in &self.active {
            let e = usize::from(eid);
            self.out_sym_ids.push(eid);
            self.out_bins.push(self.cur_bin);
            self.out_vals.push(self.sums[e]);
            self.sums[e] = 0.0;
        }
        self.active.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.entities.marks.fill(0);
            self.epoch = 1;
        }
    }

    #[inline]
    fn advance_bin(&mut self, t: i64, cfg: &MonotonicDateBin<'_>) -> Option<()> {
        if self.has_bin {
            self.flush_current_bin();
        }
        self.cur_bin = date_bin_value(t, cfg.stride, cfg.origin)?;
        self.next_bin = self.cur_bin.checked_add(cfg.stride)?;
        self.has_bin = true;
        Some(())
    }

    #[inline]
    fn push_row(
        &mut self,
        t: i64,
        data: &[u8],
        start: usize,
        end: usize,
        val: f64,
        cfg: &MonotonicDateBin<'_>,
    ) -> Option<()> {
        if !self.has_bin || t >= self.next_bin {
            self.advance_bin(t, cfg)?;
        }
        let (eid, inserted) = self.entities.intern(data, start, end)?;
        if inserted {
            self.sums.push(0.0);
        }
        let idx = usize::from(eid);
        if self.entities.marks[idx] != self.epoch {
            self.entities.marks[idx] = self.epoch;
            self.active.push(eid);
        }
        self.sums[idx] += val;
        Some(())
    }

    #[inline]
    fn process_batch_range(
        &mut self,
        batch: &RecordBatch,
        range: Range<usize>,
        cfg: &MonotonicDateBin<'_>,
        val_col: usize,
    ) -> Option<()> {
        let ts = ts_slice(batch, cfg.ts_col, cfg.unit)?;
        let symbols = batch
            .column(cfg.entity_col)
            .as_any()
            .downcast_ref::<StringArray>()?;
        let vals = batch
            .column(val_col)
            .as_any()
            .downcast_ref::<Float64Array>()?
            .values();
        let offsets = symbols.value_offsets();
        let data = symbols.value_data();
        for r in range {
            self.push_row(
                ts[r],
                data,
                offsets[r].as_usize(),
                offsets[r + 1].as_usize(),
                vals[r],
                cfg,
            )?;
        }
        Some(())
    }

    fn finish(mut self, cfg: &MonotonicDateBin<'_>, outputs: &[MultiOutputSource]) -> LaneOutput {
        if self.has_bin {
            self.flush_current_bin();
        }
        let count = self.out_sym_ids.len();
        let sym_arr = build_utf8_from_ids(&self.out_sym_ids, &self.entities.dict);
        let bin_arr = build_ts_array(self.out_bins, None, cfg.bin_out_type);
        let agg_arr: ArrayRef = Arc::new(Float64Array::from(self.out_vals));
        let cols: Vec<ArrayRef> = outputs
            .iter()
            .map(|&src| match src {
                MultiOutputSource::Key(k) if k == cfg.entity_key_idx => Arc::clone(&sym_arr),
                MultiOutputSource::Key(_) => Arc::clone(&bin_arr),
                MultiOutputSource::Agg(_) => Arc::clone(&agg_arr),
            })
            .collect();
        (cols.into(), count)
    }
}

/// Specialized fast loop for the hot single-non-null `SUM(f64)` `window_sum` case:
/// zero virtual dispatch, zero bounds checks, zero division inside bins!
fn run_monotonic_lane_single_sum_f64(
    batches: &[RecordBatch],
    parts: &[(usize, Range<usize>)],
    cfg: &MonotonicDateBin<'_>,
    val_col: usize,
    outputs: &[MultiOutputSource],
    stop: &CancellationToken,
) -> Option<LaneOutput> {
    let mut state = MonotonicSingleSumState::new();
    for (bi, range) in parts {
        if stop.is_cancelled() {
            return None;
        }
        state.process_batch_range(&batches[*bi], range.clone(), cfg, val_col)?;
    }
    Some(state.finish(cfg, outputs))
}

struct MonotonicGeneralState {
    entities: MonotonicEntityDict,
    active: Vec<u16>,
    epoch: u32,
    scratch: WindowAggScratch,
    out_sym_ids: Vec<u16>,
    out_bins: Vec<i64>,
    cur_bin: i64,
    next_bin: i64,
    has_bin: bool,
}

impl MonotonicGeneralState {
    fn new(aggs: &[AggOp]) -> Self {
        Self {
            entities: MonotonicEntityDict::new(),
            active: Vec::new(),
            epoch: 1,
            scratch: WindowAggScratch::new(aggs),
            out_sym_ids: Vec::new(),
            out_bins: Vec::new(),
            cur_bin: i64::MIN,
            next_bin: i64::MIN,
            has_bin: false,
        }
    }

    #[inline]
    fn flush_current_bin(&mut self) {
        for &eid in &self.active {
            self.out_sym_ids.push(eid);
            self.out_bins.push(self.cur_bin);
        }
        self.scratch.flush_active(&self.active);
        self.active.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.entities.marks.fill(0);
            self.epoch = 1;
        }
    }

    #[inline]
    fn advance_bin(&mut self, t: i64, cfg: &MonotonicDateBin<'_>) -> Option<()> {
        if self.has_bin {
            self.flush_current_bin();
        }
        self.cur_bin = date_bin_value(t, cfg.stride, cfg.origin)?;
        self.next_bin = self.cur_bin.checked_add(cfg.stride)?;
        self.has_bin = true;
        Some(())
    }

    #[inline]
    fn push_row(
        &mut self,
        t: i64,
        batch: &RecordBatch,
        row: usize,
        symbols: &StringArray,
        cfg: &MonotonicDateBin<'_>,
    ) -> Option<()> {
        if !self.has_bin || t >= self.next_bin {
            self.advance_bin(t, cfg)?;
        }
        let offsets = symbols.value_offsets();
        let (eid, inserted) = self.entities.intern(
            symbols.value_data(),
            offsets[row].as_usize(),
            offsets[row + 1].as_usize(),
        )?;
        if inserted {
            self.scratch.push_entity();
        }
        let idx = usize::from(eid);
        if self.entities.marks[idx] != self.epoch {
            self.entities.marks[idx] = self.epoch;
            self.active.push(eid);
        }
        self.scratch.update_row(idx, batch, row);
        Some(())
    }

    #[inline]
    fn process_batch_range(
        &mut self,
        batch: &RecordBatch,
        range: Range<usize>,
        cfg: &MonotonicDateBin<'_>,
    ) -> Option<()> {
        let ts = ts_slice(batch, cfg.ts_col, cfg.unit)?;
        let symbols = batch
            .column(cfg.entity_col)
            .as_any()
            .downcast_ref::<StringArray>()?;
        for r in range {
            self.push_row(ts[r], batch, r, symbols, cfg)?;
        }
        Some(())
    }

    fn finish(mut self, cfg: &MonotonicDateBin<'_>, outputs: &[MultiOutputSource]) -> LaneOutput {
        if self.has_bin {
            self.flush_current_bin();
        }
        let count = self.out_sym_ids.len();
        let sym_arr = build_utf8_from_ids(&self.out_sym_ids, &self.entities.dict);
        let bin_arr = build_ts_array(self.out_bins, None, cfg.bin_out_type);
        let agg_arrs = self.scratch.finish();
        let cols: Vec<ArrayRef> = outputs
            .iter()
            .map(|&src| match src {
                MultiOutputSource::Key(k) if k == cfg.entity_key_idx => Arc::clone(&sym_arr),
                MultiOutputSource::Key(_) => Arc::clone(&bin_arr),
                MultiOutputSource::Agg(a) => Arc::clone(&agg_arrs[a]),
            })
            .collect();
        (cols.into(), count)
    }
}

fn run_monotonic_lane_general(
    batches: &[RecordBatch],
    parts: &[(usize, Range<usize>)],
    cfg: &MonotonicDateBin<'_>,
    spec: &MultiGroupBySpec,
    stop: &CancellationToken,
) -> Option<LaneOutput> {
    let mut state = MonotonicGeneralState::new(&spec.aggs);
    for (bi, range) in parts {
        if stop.is_cancelled() {
            return None;
        }
        state.process_batch_range(&batches[*bi], range.clone(), cfg)?;
    }
    Some(state.finish(cfg, &spec.outputs))
}

const PERIODIC_MAX_ENTITIES: usize = 4096;

struct Utf8PeriodTemplate {
    width: usize,
    bytes: Box<[u8]>,
    offsets: Box<[i32]>,
}

#[allow(
    clippy::needless_bitwise_bool,
    reason = "branchless chunk checks enable SIMD vectorization across offsets"
)]
fn relative_offsets_match(raw: &[i32], expected: &[i32], base: i32) -> bool {
    let (r_chunks, r_tail) = raw.as_chunks::<8>();
    let (e_chunks, e_tail) = expected.as_chunks::<8>();
    for (rc, ec) in r_chunks.iter().zip(e_chunks) {
        let ok = (rc[0] - base == ec[0])
            & (rc[1] - base == ec[1])
            & (rc[2] - base == ec[2])
            & (rc[3] - base == ec[3])
            & (rc[4] - base == ec[4])
            & (rc[5] - base == ec[5])
            & (rc[6] - base == ec[6])
            & (rc[7] - base == ec[7]);
        if !ok {
            return false;
        }
    }
    r_tail
        .iter()
        .zip(e_tail)
        .all(|(&actual, &exp)| actual - base == exp)
}

impl Utf8PeriodTemplate {
    fn detect(batches: &[RecordBatch], col: usize) -> Option<Self> {
        let first_batch = batches.iter().find(|b| b.num_rows() > 0)?;
        let arr = first_batch
            .column(col)
            .as_any()
            .downcast_ref::<StringArray>()?;
        if arr.null_count() != 0 || arr.is_empty() {
            return None;
        }
        let width = detect_utf8_period_width(arr)?;
        let raw = &arr.value_offsets()[..=width];
        let base = raw[0];
        let end = raw[width];
        let bytes: Box<[u8]> = arr.value_data()[base.as_usize()..end.as_usize()].into();
        let offsets: Box<[i32]> = raw.iter().map(|&o| o - base).collect();
        Some(Self {
            width,
            bytes,
            offsets,
        })
    }

    #[inline]
    fn matches(&self, arr: &StringArray, row: usize) -> bool {
        let raw = &arr.value_offsets()[row..=row + self.width];
        let base = raw[0];
        let end = raw[self.width];
        let len = end - base;
        if len.as_usize() != self.bytes.len() {
            return false;
        }
        let data = &arr.value_data()[base.as_usize()..end.as_usize()];
        data == self.bytes.as_ref() && relative_offsets_match(raw, &self.offsets, base)
    }

    fn build_repeated(&self, bins: usize) -> Option<ArrayRef> {
        let total_rows = bins.checked_mul(self.width)?;
        let total_bytes = bins.checked_mul(self.bytes.len())?;
        let _ = i32::try_from(total_bytes).ok()?;
        let mut data = Vec::with_capacity(total_bytes);
        let mut offsets = Vec::with_capacity(total_rows + 1);
        offsets.push(0_i32);
        let stride_bytes = i32::try_from(self.bytes.len()).ok()?;
        let mut base = 0_i32;
        for _ in 0..bins {
            data.extend_from_slice(&self.bytes);
            offsets.extend(self.offsets[1..].iter().map(|&o| base + o));
            base += stride_bytes;
        }
        Some(Arc::new(StringArray::new(
            OffsetBuffer::new(ScalarBuffer::from(offsets)),
            Buffer::from_vec(data),
            None,
        )))
    }
}

fn detect_utf8_period_width(arr: &StringArray) -> Option<usize> {
    let limit = arr.len().min(PERIODIC_MAX_ENTITIES);
    let first = arr.value(0);
    let mut seen: HashSet<&str, RandomState> = HashSet::with_hasher(RandomState::new());
    seen.insert(first);
    for idx in 1..limit {
        let key = arr.value(idx);
        if !seen.insert(key) {
            return (key == first).then_some(idx);
        }
    }
    (arr.len() <= PERIODIC_MAX_ENTITIES).then_some(arr.len())
}

struct PeriodicSingleSumState {
    sums: Vec<f64>,
    out_bins: Vec<i64>,
    out_vals: Vec<f64>,
    bin_count: usize,
    cur_bin: i64,
    next_bin: i64,
    has_bin: bool,
}

impl PeriodicSingleSumState {
    fn new(width: usize) -> Self {
        let init_cap = width.saturating_mul(64);
        Self {
            sums: vec![0.0; width],
            out_bins: Vec::with_capacity(init_cap),
            out_vals: Vec::with_capacity(init_cap),
            bin_count: 0,
            cur_bin: i64::MIN,
            next_bin: i64::MIN,
            has_bin: false,
        }
    }

    #[inline]
    fn flush_bin(&mut self) {
        let width = self.sums.len();
        self.out_vals.extend_from_slice(&self.sums);
        self.sums.fill(0.0);
        self.out_bins
            .resize(self.out_bins.len() + width, self.cur_bin);
        self.bin_count += 1;
    }

    #[inline]
    fn step_tick(
        &mut self,
        t_first: i64,
        t_last: i64,
        tick_vals: &[f64],
        cfg: &MonotonicDateBin<'_>,
    ) -> Option<()> {
        if !self.has_bin || t_first >= self.next_bin {
            if self.has_bin {
                self.flush_bin();
            }
            self.cur_bin = date_bin_value(t_first, cfg.stride, cfg.origin)?;
            self.next_bin = self.cur_bin.checked_add(cfg.stride)?;
            self.has_bin = true;
        }
        if t_last >= self.next_bin {
            return None;
        }
        for (dst, &v) in self.sums.iter_mut().zip(tick_vals) {
            *dst += v;
        }
        Some(())
    }

    fn process_slice(
        &mut self,
        batch: &RecordBatch,
        range: Range<usize>,
        cfg: &MonotonicDateBin<'_>,
        val_col: usize,
        template: &Utf8PeriodTemplate,
    ) -> Option<()> {
        let width = template.width;
        if !range.len().is_multiple_of(width) {
            return None;
        }
        let ts = ts_slice(batch, cfg.ts_col, cfg.unit)?;
        let symbols = batch
            .column(cfg.entity_col)
            .as_any()
            .downcast_ref::<StringArray>()?;
        let vals = batch
            .column(val_col)
            .as_any()
            .downcast_ref::<Float64Array>()?
            .values();
        for r in range.step_by(width) {
            if !template.matches(symbols, r) {
                return None;
            }
            self.step_tick(ts[r], ts[r + width - 1], &vals[r..r + width], cfg)?;
        }
        Some(())
    }

    fn finish(
        mut self,
        cfg: &MonotonicDateBin<'_>,
        template: &Utf8PeriodTemplate,
        outputs: &[MultiOutputSource],
    ) -> Option<LaneOutput> {
        if self.has_bin {
            self.flush_bin();
        }
        let sym_arr = template.build_repeated(self.bin_count)?;
        let count = self.out_vals.len();
        let bin_arr = build_ts_array(self.out_bins, None, cfg.bin_out_type);
        let agg_arr: ArrayRef = Arc::new(Float64Array::from(self.out_vals));
        let cols: Vec<ArrayRef> = outputs
            .iter()
            .map(|&src| match src {
                MultiOutputSource::Key(k) if k == cfg.entity_key_idx => Arc::clone(&sym_arr),
                MultiOutputSource::Key(_) => Arc::clone(&bin_arr),
                MultiOutputSource::Agg(_) => Arc::clone(&agg_arr),
            })
            .collect();
        Some((cols.into(), count))
    }
}

fn try_run_periodic_lane_single_sum_f64(
    batches: &[RecordBatch],
    parts: &[(usize, Range<usize>)],
    cfg: &MonotonicDateBin<'_>,
    val_col: usize,
    template: &Utf8PeriodTemplate,
    outputs: &[MultiOutputSource],
    stop: &CancellationToken,
) -> Option<LaneOutput> {
    let mut state = PeriodicSingleSumState::new(template.width);
    for (bi, range) in parts {
        if stop.is_cancelled() {
            return None;
        }
        state.process_slice(&batches[*bi], range.clone(), cfg, val_col, template)?;
    }
    let out = state.finish(cfg, template, outputs)?;
    #[cfg(test)]
    PERIODIC_DATE_BIN_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(out)
}

fn run_monotonic_lane(
    spec: &MultiGroupBySpec,
    batches: &[RecordBatch],
    parts: &[(usize, Range<usize>)],
    cfg: &MonotonicDateBin<'_>,
    single_dense_sum: Option<usize>,
    periodic: Option<&Utf8PeriodTemplate>,
    stop: &CancellationToken,
) -> Option<LaneOutput> {
    let Some(val_col) = single_dense_sum else {
        return run_monotonic_lane_general(batches, parts, cfg, spec, stop);
    };
    if let Some(tpl) = periodic
        && let Some(hit) = try_run_periodic_lane_single_sum_f64(
            batches,
            parts,
            cfg,
            val_col,
            tpl,
            &spec.outputs,
            stop,
        )
    {
        return Some(hit);
    }
    run_monotonic_lane_single_sum_f64(batches, parts, cfg, val_col, &spec.outputs, stop)
}

fn try_run_monotonic_date_bin(
    spec: &MultiGroupBySpec,
    batches: &[RecordBatch],
    partitions: usize,
    stop: &CancellationToken,
) -> Option<MultiGroupByOutput> {
    let lanes = partitions.clamp(1, MAX_LANES);
    let cfg = detect_monotonic_utf8_date_bin(spec, batches, lanes)?;
    let lane_parts = plan_bin_disjoint_slices(batches, &cfg, lanes);
    let actual_lanes = lane_parts.len().max(1);
    let single_dense_sum = match spec.aggs.as_slice() {
        [AggOp::SumF64(col)] if batches.iter().all(|b| b.column(*col).null_count() == 0) => {
            Some(*col)
        }
        _ => None,
    };
    let periodic =
        single_dense_sum.and_then(|_| Utf8PeriodTemplate::detect(batches, cfg.entity_col));
    let run_one = |parts: &[(usize, Range<usize>)]| {
        run_monotonic_lane(
            spec,
            batches,
            parts,
            &cfg,
            single_dense_sum,
            periodic.as_ref(),
            stop,
        )
    };
    let results = if lane_parts.len() <= 1 {
        lane_parts
            .iter()
            .map(|p| run_one(p))
            .collect::<Option<Vec<_>>>()?
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = lane_parts
                .iter()
                .map(|p| scope.spawn(|| run_one(p)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().ok().flatten())
                .collect::<Option<Vec<_>>>()
        })?
    };
    Some((results, actual_lanes))
}

// ---------- General Wide/Nullable/Filtered/Multi-Key Hash GroupBy ----------

#[derive(Clone, Eq, PartialEq, Hash)]
enum ScalarKey {
    Null,
    Utf8(Box<str>),
    I64(i64),
    U64(u64),
}

#[derive(Clone, Eq, PartialEq, Hash)]
enum CompositeKey {
    One(ScalarKey),
    Two(ScalarKey, ScalarKey),
}

enum WideAgg {
    Count(Vec<i64>),
    SumF64 {
        sums: Vec<f64>,
        seen: Vec<u8>,
    },
    SumI64 {
        sums: Vec<i64>,
        seen: Vec<u8>,
    },
    ExtF64 {
        keys: Vec<u64>,
        seen: Vec<u8>,
        is_max: bool,
    },
    ExtI64 {
        vals: Vec<i64>,
        seen: Vec<u8>,
        is_max: bool,
    },
    Avg {
        sums: Vec<f64>,
        counts: Vec<u64>,
    },
}

impl WideAgg {
    fn new(op: AggOp) -> Self {
        match op {
            AggOp::CountAll | AggOp::CountCol(_) => Self::Count(Vec::new()),
            AggOp::SumF64(_) => Self::SumF64 {
                sums: Vec::new(),
                seen: Vec::new(),
            },
            AggOp::SumI64(_) => Self::SumI64 {
                sums: Vec::new(),
                seen: Vec::new(),
            },
            AggOp::MinF64(_) | AggOp::MaxF64(_) => Self::ExtF64 {
                keys: Vec::new(),
                seen: Vec::new(),
                is_max: matches!(op, AggOp::MaxF64(_)),
            },
            AggOp::MinI64(_) | AggOp::MaxI64(_) => Self::ExtI64 {
                vals: Vec::new(),
                seen: Vec::new(),
                is_max: matches!(op, AggOp::MaxI64(_)),
            },
            AggOp::AvgF64(_) | AggOp::AvgI64(_) => Self::Avg {
                sums: Vec::new(),
                counts: Vec::new(),
            },
        }
    }

    fn with_len(op: AggOp, n: usize) -> Self {
        match op {
            AggOp::CountAll | AggOp::CountCol(_) => Self::Count(vec![0; n]),
            AggOp::SumF64(_) => Self::SumF64 {
                sums: vec![0.0; n],
                seen: vec![0; n],
            },
            AggOp::SumI64(_) => Self::SumI64 {
                sums: vec![0; n],
                seen: vec![0; n],
            },
            AggOp::MinF64(_) | AggOp::MaxF64(_) => {
                let is_max = matches!(op, AggOp::MaxF64(_));
                Self::ExtF64 {
                    keys: vec![if is_max { 0 } else { u64::MAX }; n],
                    seen: vec![0; n],
                    is_max,
                }
            }
            AggOp::MinI64(_) | AggOp::MaxI64(_) => {
                let is_max = matches!(op, AggOp::MaxI64(_));
                Self::ExtI64 {
                    vals: vec![if is_max { i64::MIN } else { i64::MAX }; n],
                    seen: vec![0; n],
                    is_max,
                }
            }
            AggOp::AvgF64(_) | AggOp::AvgI64(_) => Self::Avg {
                sums: vec![0.0; n],
                counts: vec![0; n],
            },
        }
    }

    fn push_group(&mut self) {
        match self {
            Self::Count(v) => v.push(0),
            Self::SumF64 { sums, seen } => {
                sums.push(0.0);
                seen.push(0);
            }
            Self::SumI64 { sums, seen } => {
                sums.push(0);
                seen.push(0);
            }
            Self::ExtF64 { keys, seen, is_max } => {
                keys.push(if *is_max { 0 } else { u64::MAX });
                seen.push(0);
            }
            Self::ExtI64 { vals, seen, is_max } => {
                vals.push(if *is_max { i64::MIN } else { i64::MAX });
                seen.push(0);
            }
            Self::Avg { sums, counts } => {
                sums.push(0.0);
                counts.push(0);
            }
        }
    }

    #[inline]
    fn update_count_col(c: &mut [i64], arr: &ArrayRef, rows: &[usize], ids: &[u32]) {
        if arr.null_count() == 0 {
            for &g in ids {
                c[g as usize] += 1;
            }
            return;
        }
        for (&r, &g) in rows.iter().zip(ids) {
            if arr.is_valid(r) {
                c[g as usize] += 1;
            }
        }
    }

    fn update_rows(&mut self, op: AggOp, batch: &RecordBatch, rows: &[usize], ids: &[u32]) {
        match op {
            AggOp::CountAll => {
                let Self::Count(c) = self else {
                    unreachable!("matched WideAgg op");
                };
                for &g in ids {
                    c[g as usize] += 1;
                }
            }
            AggOp::CountCol(col) => {
                let Self::Count(c) = self else {
                    unreachable!("matched WideAgg op");
                };
                Self::update_count_col(c, batch.column(col), rows, ids);
            }
            AggOp::SumF64(col) | AggOp::MinF64(col) | AggOp::MaxF64(col) | AggOp::AvgF64(col) => {
                self.update_f64_rows(batch, col, rows, ids);
            }
            AggOp::SumI64(col) | AggOp::MinI64(col) | AggOp::MaxI64(col) | AggOp::AvgI64(col) => {
                self.update_i64_rows(batch, col, rows, ids);
            }
        }
    }

    #[inline]
    fn update_f64_sum(
        sums: &mut [f64],
        seen: &mut [u8],
        arr: &Float64Array,
        rows: &[usize],
        ids: &[u32],
    ) {
        let vals = arr.values();
        let has_null = arr.null_count() != 0;
        for (&r, &g) in rows.iter().zip(ids) {
            if !has_null || arr.is_valid(r) {
                let idx = g as usize;
                sums[idx] += vals[r];
                seen[idx] = 1;
            }
        }
    }

    #[inline]
    fn update_f64_ext(
        keys: &mut [u64],
        seen: &mut [u8],
        is_max: bool,
        arr: &Float64Array,
        rows: &[usize],
        ids: &[u32],
    ) {
        let vals = arr.values();
        let has_null = arr.null_count() != 0;
        for (&r, &g) in rows.iter().zip(ids) {
            if !has_null || arr.is_valid(r) {
                let idx = g as usize;
                let k = f64_total_key(vals[r]);
                keys[idx] = if is_max {
                    keys[idx].max(k)
                } else {
                    keys[idx].min(k)
                };
                seen[idx] = 1;
            }
        }
    }

    #[inline]
    fn update_f64_avg(
        sums: &mut [f64],
        counts: &mut [u64],
        arr: &Float64Array,
        rows: &[usize],
        ids: &[u32],
    ) {
        let vals = arr.values();
        let has_null = arr.null_count() != 0;
        for (&r, &g) in rows.iter().zip(ids) {
            if !has_null || arr.is_valid(r) {
                let idx = g as usize;
                sums[idx] += vals[r];
                counts[idx] += 1;
            }
        }
    }

    fn update_f64_rows(&mut self, batch: &RecordBatch, col: usize, rows: &[usize], ids: &[u32]) {
        let arr = batch
            .column(col)
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("Float64");
        match self {
            Self::SumF64 { sums, seen } => Self::update_f64_sum(sums, seen, arr, rows, ids),
            Self::ExtF64 { keys, seen, is_max } => {
                Self::update_f64_ext(keys, seen, *is_max, arr, rows, ids);
            }
            Self::Avg { sums, counts } => Self::update_f64_avg(sums, counts, arr, rows, ids),
            _ => unreachable!("f64 WideAgg"),
        }
    }

    #[inline]
    fn update_i64_sum(
        sums: &mut [i64],
        seen: &mut [u8],
        arr: &Int64Array,
        rows: &[usize],
        ids: &[u32],
    ) {
        let vals = arr.values();
        let has_null = arr.null_count() != 0;
        for (&r, &g) in rows.iter().zip(ids) {
            if !has_null || arr.is_valid(r) {
                let idx = g as usize;
                sums[idx] = sums[idx].wrapping_add(vals[r]);
                seen[idx] = 1;
            }
        }
    }

    #[inline]
    fn update_i64_ext(
        dst: &mut [i64],
        seen: &mut [u8],
        is_max: bool,
        arr: &Int64Array,
        rows: &[usize],
        ids: &[u32],
    ) {
        let vals = arr.values();
        let has_null = arr.null_count() != 0;
        for (&r, &g) in rows.iter().zip(ids) {
            if !has_null || arr.is_valid(r) {
                let idx = g as usize;
                dst[idx] = if is_max {
                    dst[idx].max(vals[r])
                } else {
                    dst[idx].min(vals[r])
                };
                seen[idx] = 1;
            }
        }
    }

    #[inline]
    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG casts Int64 to f64"
    )]
    fn update_i64_avg(
        sums: &mut [f64],
        counts: &mut [u64],
        arr: &Int64Array,
        rows: &[usize],
        ids: &[u32],
    ) {
        let vals = arr.values();
        let has_null = arr.null_count() != 0;
        for (&r, &g) in rows.iter().zip(ids) {
            if !has_null || arr.is_valid(r) {
                let idx = g as usize;
                sums[idx] += vals[r] as f64;
                counts[idx] += 1;
            }
        }
    }

    fn update_i64_rows(&mut self, batch: &RecordBatch, col: usize, rows: &[usize], ids: &[u32]) {
        let arr = batch
            .column(col)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64");
        match self {
            Self::SumI64 { sums, seen } => Self::update_i64_sum(sums, seen, arr, rows, ids),
            Self::ExtI64 { vals, seen, is_max } => {
                Self::update_i64_ext(vals, seen, *is_max, arr, rows, ids);
            }
            Self::Avg { sums, counts } => Self::update_i64_avg(sums, counts, arr, rows, ids),
            _ => unreachable!("i64 WideAgg"),
        }
    }

    #[inline]
    fn merge_sum_f64(ds: &mut [f64], df: &mut [u8], ss: &[f64], sf: &[u8], remap: &[u32]) {
        for (l, &g) in remap.iter().enumerate() {
            if sf[l] != 0 {
                let idx = g as usize;
                ds[idx] += ss[l];
                df[idx] = 1;
            }
        }
    }

    #[inline]
    fn merge_sum_i64(ds: &mut [i64], df: &mut [u8], ss: &[i64], sf: &[u8], remap: &[u32]) {
        for (l, &g) in remap.iter().enumerate() {
            if sf[l] != 0 {
                let idx = g as usize;
                ds[idx] = ds[idx].wrapping_add(ss[l]);
                df[idx] = 1;
            }
        }
    }

    #[inline]
    fn merge_ext<T: Copy + Ord>(
        dst: &mut [T],
        df: &mut [u8],
        is_max: bool,
        src: &[T],
        sf: &[u8],
        remap: &[u32],
    ) {
        for (l, &g) in remap.iter().enumerate() {
            if sf[l] != 0 {
                let idx = g as usize;
                dst[idx] = if df[idx] == 0 {
                    src[l]
                } else if is_max {
                    dst[idx].max(src[l])
                } else {
                    dst[idx].min(src[l])
                };
                df[idx] = 1;
            }
        }
    }

    #[inline]
    fn merge_avg(ds: &mut [f64], dc: &mut [u64], ss: &[f64], sc: &[u64], remap: &[u32]) {
        for (l, &g) in remap.iter().enumerate() {
            if sc[l] != 0 {
                let idx = g as usize;
                ds[idx] += ss[l];
                dc[idx] += sc[l];
            }
        }
    }

    fn merge_from(&mut self, other: &Self, remap: &[u32]) {
        match (self, other) {
            (Self::Count(d), Self::Count(s)) => {
                for (l, &g) in remap.iter().enumerate() {
                    d[g as usize] += s[l];
                }
            }
            (Self::SumF64 { sums: ds, seen: df }, Self::SumF64 { sums: ss, seen: sf }) => {
                Self::merge_sum_f64(ds, df, ss, sf, remap);
            }
            (Self::SumI64 { sums: ds, seen: df }, Self::SumI64 { sums: ss, seen: sf }) => {
                Self::merge_sum_i64(ds, df, ss, sf, remap);
            }
            (
                Self::ExtF64 {
                    keys: dk,
                    seen: df,
                    is_max,
                },
                Self::ExtF64 {
                    keys: sk, seen: sf, ..
                },
            ) => Self::merge_ext(dk, df, *is_max, sk, sf, remap),
            (
                Self::ExtI64 {
                    vals: dv,
                    seen: df,
                    is_max,
                },
                Self::ExtI64 {
                    vals: sv, seen: sf, ..
                },
            ) => Self::merge_ext(dv, df, *is_max, sv, sf, remap),
            (
                Self::Avg {
                    sums: ds,
                    counts: dc,
                },
                Self::Avg {
                    sums: ss,
                    counts: sc,
                },
            ) => Self::merge_avg(ds, dc, ss, sc, remap),
            _ => unreachable!("matched WideAgg merge"),
        }
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "DataFusion AVG divides sum by u64 count as f64"
    )]
    fn finish(self) -> ArrayRef {
        match self {
            Self::Count(v) => Arc::new(Int64Array::from(v)),
            Self::SumF64 { sums, seen } => Arc::new(
                sums.into_iter()
                    .zip(seen)
                    .map(|(v, ok)| (ok != 0).then_some(v))
                    .collect::<Float64Array>(),
            ),
            Self::SumI64 { sums, seen } => Arc::new(
                sums.into_iter()
                    .zip(seen)
                    .map(|(v, ok)| (ok != 0).then_some(v))
                    .collect::<Int64Array>(),
            ),
            Self::ExtF64 { keys, seen, .. } => Arc::new(
                keys.into_iter()
                    .zip(seen)
                    .map(|(k, ok)| (ok != 0).then(|| f64_from_total_key(k)))
                    .collect::<Float64Array>(),
            ),
            Self::ExtI64 { vals, seen, .. } => Arc::new(
                vals.into_iter()
                    .zip(seen)
                    .map(|(v, ok)| (ok != 0).then_some(v))
                    .collect::<Int64Array>(),
            ),
            Self::Avg { sums, counts } => Arc::new(
                sums.into_iter()
                    .zip(counts)
                    .map(|(s, c)| (c != 0).then(|| s / c as f64))
                    .collect::<Float64Array>(),
            ),
        }
    }
}

fn read_temporal_key(key: &KeyExpr, batch: &RecordBatch, row: usize) -> Option<ScalarKey> {
    match key {
        KeyExpr::Timestamp { col: c, unit, .. } => {
            Some(ScalarKey::I64(ts_slice(batch, *c, *unit)?[row]))
        }
        KeyExpr::DateBin {
            col: c,
            unit,
            stride,
            origin,
            ..
        } => {
            let t = ts_slice(batch, *c, *unit)?[row];
            Some(ScalarKey::I64(date_bin_value(t, *stride, *origin)?))
        }
        _ => None,
    }
}

fn read_non_null_key(
    key: &KeyExpr,
    col: &ArrayRef,
    batch: &RecordBatch,
    row: usize,
) -> Option<ScalarKey> {
    match key {
        KeyExpr::Utf8(_) => Some(ScalarKey::Utf8(
            col.as_any()
                .downcast_ref::<StringArray>()?
                .value(row)
                .into(),
        )),
        KeyExpr::Int64(_) => Some(ScalarKey::I64(
            col.as_any().downcast_ref::<Int64Array>()?.value(row),
        )),
        KeyExpr::UInt64(_) => Some(ScalarKey::U64(
            col.as_any().downcast_ref::<UInt64Array>()?.value(row),
        )),
        other => read_temporal_key(other, batch, row),
    }
}

fn read_scalar_key(key: &KeyExpr, batch: &RecordBatch, row: usize) -> Option<ScalarKey> {
    let col = batch.column(key.source_col());
    if col.is_null(row) {
        return Some(ScalarKey::Null);
    }
    read_non_null_key(key, col, batch, row)
}

fn read_composite_key(keys: &[KeyExpr], batch: &RecordBatch, row: usize) -> Option<CompositeKey> {
    if keys.len() == 1 {
        return Some(CompositeKey::One(read_scalar_key(&keys[0], batch, row)?));
    }
    Some(CompositeKey::Two(
        read_scalar_key(&keys[0], batch, row)?,
        read_scalar_key(&keys[1], batch, row)?,
    ))
}

fn collect_wide_rows(
    batch: &RecordBatch,
    filter: Option<&BoolExpr>,
    rows_buf: &mut Vec<usize>,
) -> Option<bool> {
    rows_buf.clear();
    let n = batch.num_rows();
    if n == 0 {
        return Some(false);
    }
    if let Some(pred) = filter {
        let sel = eval_filter_selection(pred, batch, &(0..n)).ok()?;
        if sel.is_empty() {
            return Some(false);
        }
        rows_buf.extend_from_slice(&sel.indices);
    } else {
        rows_buf.extend(0..n);
    }
    Some(true)
}

fn intern_wide_key(
    map: &mut HashMap<CompositeKey, u32, RandomState>,
    keys: &mut Vec<CompositeKey>,
    aggs: &mut [WideAgg],
    ck: CompositeKey,
) -> Option<u32> {
    if let Some(&existing) = map.get(&ck) {
        return Some(existing);
    }
    if keys.len() >= MAX_WIDE_GROUPS {
        return None;
    }
    let next = u32::try_from(keys.len()).ok()?;
    map.insert(ck.clone(), next);
    keys.push(ck);
    for a in aggs {
        a.push_group();
    }
    Some(next)
}

struct WideLaneState {
    map: HashMap<CompositeKey, u32, RandomState>,
    keys: Vec<CompositeKey>,
    aggs: Vec<WideAgg>,
    rows_buf: Vec<usize>,
    ids_buf: Vec<u32>,
}

impl WideLaneState {
    fn new(ops: &[AggOp]) -> Self {
        Self {
            map: HashMap::with_hasher(RandomState::new()),
            keys: Vec::new(),
            aggs: ops.iter().map(|&op| WideAgg::new(op)).collect(),
            rows_buf: Vec::new(),
            ids_buf: Vec::new(),
        }
    }

    fn process_batch(&mut self, batch: &RecordBatch, spec: &MultiGroupBySpec) -> Option<()> {
        if !collect_wide_rows(batch, spec.filter.as_ref(), &mut self.rows_buf)? {
            return Some(());
        }
        self.ids_buf.clear();
        self.ids_buf.reserve(self.rows_buf.len());
        for &r in &self.rows_buf {
            let ck = read_composite_key(&spec.keys, batch, r)?;
            let gid = intern_wide_key(&mut self.map, &mut self.keys, &mut self.aggs, ck)?;
            self.ids_buf.push(gid);
        }
        for (a, &op) in self.aggs.iter_mut().zip(&spec.aggs) {
            a.update_rows(op, batch, &self.rows_buf, &self.ids_buf);
        }
        Some(())
    }
}

fn eval_wide_lane(
    batches: &[RecordBatch],
    spec: &MultiGroupBySpec,
    stop: &CancellationToken,
) -> Option<(Vec<CompositeKey>, Vec<WideAgg>)> {
    let mut state = WideLaneState::new(&spec.aggs);
    for batch in batches {
        if stop.is_cancelled() {
            return None;
        }
        state.process_batch(batch, spec)?;
    }
    Some((state.keys, state.aggs))
}

fn build_ts_key_array<'a>(
    vals: impl Iterator<Item = &'a ScalarKey>,
    out_type: &DataType,
) -> ArrayRef {
    let mut raw = Vec::new();
    let mut valid = Vec::new();
    let mut any_null = false;
    for k in vals {
        if let ScalarKey::I64(v) = k {
            raw.push(*v);
            valid.push(true);
        } else {
            raw.push(0);
            valid.push(false);
            any_null = true;
        }
    }
    build_ts_array(raw, any_null.then_some(valid), out_type)
}

fn build_key_array<'a>(spec_key: &KeyExpr, vals: impl Iterator<Item = &'a ScalarKey>) -> ArrayRef {
    match spec_key {
        KeyExpr::Utf8(_) => {
            let arr: StringArray = vals
                .map(|k| match k {
                    ScalarKey::Utf8(s) => Some(s.as_ref()),
                    _ => None,
                })
                .collect();
            Arc::new(arr)
        }
        KeyExpr::Int64(_) => {
            let arr: Int64Array = vals
                .map(|k| match k {
                    ScalarKey::I64(v) => Some(*v),
                    _ => None,
                })
                .collect();
            Arc::new(arr)
        }
        KeyExpr::UInt64(_) => {
            let arr: UInt64Array = vals
                .map(|k| match k {
                    ScalarKey::U64(v) => Some(*v),
                    _ => None,
                })
                .collect();
            Arc::new(arr)
        }
        KeyExpr::Timestamp { out_type, .. } | KeyExpr::DateBin { out_type, .. } => {
            build_ts_key_array(vals, out_type)
        }
    }
}

fn finalize_wide(
    spec: &MultiGroupBySpec,
    global_keys: &[CompositeKey],
    aggs: Vec<WideAgg>,
) -> LaneOutput {
    let key_arrs: Vec<ArrayRef> = if spec.keys.len() == 1 {
        vec![build_key_array(
            &spec.keys[0],
            global_keys.iter().map(|ck| match ck {
                CompositeKey::One(k) | CompositeKey::Two(k, _) => k,
            }),
        )]
    } else {
        vec![
            build_key_array(
                &spec.keys[0],
                global_keys.iter().map(|ck| match ck {
                    CompositeKey::Two(k0, _) | CompositeKey::One(k0) => k0,
                }),
            ),
            build_key_array(
                &spec.keys[1],
                global_keys.iter().map(|ck| match ck {
                    CompositeKey::Two(_, k1) => k1,
                    CompositeKey::One(k0) => k0,
                }),
            ),
        ]
    };
    let agg_arrs: Vec<ArrayRef> = aggs.into_iter().map(WideAgg::finish).collect();
    let cols: Vec<ArrayRef> = spec
        .outputs
        .iter()
        .map(|&src| match src {
            MultiOutputSource::Key(i) => Arc::clone(&key_arrs[i]),
            MultiOutputSource::Agg(i) => Arc::clone(&agg_arrs[i]),
        })
        .collect();
    (cols.into(), global_keys.len())
}

fn wide_lane_count(batches: &[RecordBatch], partitions: usize) -> usize {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows >= MIN_PARALLEL_ROWS && batches.len() >= 2 && partitions >= 2 {
        partitions.clamp(1, MAX_LANES).min(batches.len())
    } else {
        1
    }
}

fn run_wide_lanes(
    batches: &[RecordBatch],
    spec: &MultiGroupBySpec,
    lanes: usize,
    stop: &CancellationToken,
) -> Option<Vec<(Vec<CompositeKey>, Vec<WideAgg>)>> {
    let ranges = crate::datafusion_rolling::ordered_keys::split_ranges(batches.len(), lanes);
    if ranges.len() <= 1 {
        return ranges
            .into_iter()
            .map(|r| eval_wide_lane(&batches[r], spec, stop))
            .collect();
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .into_iter()
            .map(|r| {
                let slice = &batches[r];
                scope.spawn(move || eval_wide_lane(slice, spec, stop))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().ok().flatten())
            .collect()
    })
}

fn remap_wide_keys(
    local_keys: Vec<CompositeKey>,
    global_map: &mut HashMap<CompositeKey, u32, RandomState>,
    global_keys: &mut Vec<CompositeKey>,
) -> Option<Vec<u32>> {
    let mut remap = Vec::with_capacity(local_keys.len());
    for ck in local_keys {
        let gid = if let Some(&existing) = global_map.get(&ck) {
            existing
        } else {
            if global_keys.len() >= MAX_WIDE_GROUPS {
                return None;
            }
            let next = u32::try_from(global_keys.len()).ok()?;
            global_map.insert(ck.clone(), next);
            global_keys.push(ck);
            next
        };
        remap.push(gid);
    }
    Some(remap)
}

fn merge_wide_parts(
    parts: Vec<(Vec<CompositeKey>, Vec<WideAgg>)>,
    spec: &MultiGroupBySpec,
) -> Option<(Vec<CompositeKey>, Vec<WideAgg>)> {
    let mut global_map: HashMap<CompositeKey, u32, RandomState> =
        HashMap::with_hasher(RandomState::new());
    let mut global_keys = Vec::<CompositeKey>::new();
    let mut remapped = Vec::with_capacity(parts.len());
    for (local_keys, local_aggs) in parts {
        let remap = remap_wide_keys(local_keys, &mut global_map, &mut global_keys)?;
        remapped.push((remap, local_aggs));
    }
    let mut merged: Vec<WideAgg> = spec
        .aggs
        .iter()
        .map(|&op| WideAgg::with_len(op, global_keys.len()))
        .collect();
    for (remap, local_aggs) in &remapped {
        for (dst, src) in merged.iter_mut().zip(local_aggs) {
            dst.merge_from(src, remap);
        }
    }
    Some((global_keys, merged))
}

pub(super) fn execute_multi_group_by(
    spec: &MultiGroupBySpec,
    input: &Batch,
    partitions: usize,
    stop: &CancellationToken,
) -> Option<MultiGroupByOutput> {
    let raw_batches = input.table_payload().ok()?.batches();
    if let Some(fast) = try_run_monotonic_date_bin(spec, raw_batches, partitions, stop) {
        return Some(fast);
    }
    let batches = crate::datafusion_rolling::ordered_keys::slice_batches(input, SLICE_ROWS)?;
    let lanes = wide_lane_count(&batches, partitions);
    let mut parts = run_wide_lanes(&batches, spec, lanes, stop)?;
    if parts.len() == 1 {
        let (keys, aggs) = parts.pop()?;
        return Some((vec![finalize_wide(spec, &keys, aggs)], 1));
    }
    let (global_keys, merged) = merge_wide_parts(parts, spec)?;
    Some((vec![finalize_wide(spec, &global_keys, merged)], lanes))
}

#[cfg(test)]
#[path = "group_by_multi_tests.rs"]
mod tests;
