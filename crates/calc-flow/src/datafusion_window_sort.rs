//! Logical optimizer rule that reorders stacked compatible `Window` operators
//! so the strictest prefix ordering runs innermost and shares one `SortExec`.

use std::{collections::HashMap, sync::Arc};

use datafusion::{
    common::{
        Column, DFSchema, DFSchemaRef, Result, TableReference,
        tree_node::{Transformed, TreeNode},
    },
    logical_expr::{
        Expr, LogicalPlan, Projection, SubqueryAlias, Window,
        expr::{Alias, Sort, WindowFunction},
    },
    optimizer::{OptimizerConfig, OptimizerRule, optimizer::ApplyOrder},
};

/// Reorders independent stacked `LogicalPlan::Window` nodes sharing a
/// `partition_by` when the outer window's `order_by` strictly extends the inner
/// window's `order_by`, allowing physical planning to execute a single sort.
#[derive(Debug)]
pub(crate) struct SharedWindowSortRule;

impl OptimizerRule for SharedWindowSortRule {
    fn name(&self) -> &'static str {
        "calc_flow_shared_window_sort"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let LogicalPlan::Window(outer) = plan else {
            return Ok(Transformed::no(plan));
        };
        match try_push_outer_window(&outer)? {
            Some(rewritten) => Ok(Transformed::yes(rewritten)),
            None => Ok(Transformed::no(LogicalPlan::Window(outer))),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct WindowSortKey {
    partition_by: Vec<Expr>,
    order_by: Vec<Sort>,
}

impl WindowSortKey {
    fn strictly_refines(&self, coarser: &Self) -> bool {
        self.partition_by == coarser.partition_by
            && self.order_by.len() > coarser.order_by.len()
            && self.order_by[..coarser.order_by.len()] == coarser.order_by[..]
    }
}

enum WrapperLayer {
    SubqueryAlias(TableReference),
    Projection { exprs: Vec<Expr> },
}

fn try_push_outer_window(outer: &Window) -> Result<Option<LogicalPlan>> {
    if uniform_window_key(&outer.window_expr).is_none() {
        return Ok(None);
    }
    let (layers, col_map, first_window) = peel_passthrough_layers(&outer.input);
    let Some(first_window) = first_window else {
        return Ok(None);
    };
    let windows = collect_window_chain(first_window);
    let Some(rewritten_outer) = rewrite_window_exprs(&outer.window_expr, &col_map)? else {
        return Ok(None);
    };
    let Some(outer_key) = uniform_window_key(&rewritten_outer) else {
        return Ok(None);
    };
    let depth = compatible_push_depth(&windows, &rewritten_outer, &outer_key);
    if depth == 0 {
        return Ok(None);
    }
    rebuild_swapped_plan(outer, &layers, &windows[..depth], rewritten_outer)
}

fn uniform_window_key(exprs: &[Expr]) -> Option<WindowSortKey> {
    let first = window_function_of(exprs.first()?)?;
    if first.params.partition_by.is_empty() && first.params.order_by.is_empty() {
        return None;
    }
    let key = WindowSortKey {
        partition_by: first.params.partition_by.clone(),
        order_by: first.params.order_by.clone(),
    };
    let all_match = exprs[1..].iter().all(|expr| {
        window_function_of(expr).is_some_and(|wf| {
            wf.params.partition_by == key.partition_by && wf.params.order_by == key.order_by
        })
    });
    all_match.then_some(key)
}

fn window_function_of(expr: &Expr) -> Option<&WindowFunction> {
    match expr {
        Expr::WindowFunction(wf) => Some(wf),
        Expr::Alias(alias) => window_function_of(alias.expr.as_ref()),
        _ => None,
    }
}

fn peel_passthrough_layers(
    mut current: &Arc<LogicalPlan>,
) -> (Vec<WrapperLayer>, HashMap<Column, Column>, Option<&Window>) {
    let mut layers = Vec::new();
    let mut maps: Vec<HashMap<Column, Column>> = Vec::new();
    loop {
        match current.as_ref() {
            LogicalPlan::Window(window) => {
                let composed = compose_column_maps(&maps);
                return (layers, composed, Some(window));
            }
            LogicalPlan::SubqueryAlias(alias) => {
                maps.push(alias_column_map(alias));
                layers.push(WrapperLayer::SubqueryAlias(alias.alias.clone()));
                current = &alias.input;
            }
            LogicalPlan::Projection(proj) => {
                maps.push(projection_column_map(proj));
                layers.push(WrapperLayer::Projection {
                    exprs: proj.expr.clone(),
                });
                current = &proj.input;
            }
            _ => return (Vec::new(), HashMap::new(), None),
        }
    }
}

fn alias_column_map(alias: &SubqueryAlias) -> HashMap<Column, Column> {
    let mut map = HashMap::new();
    for ((out_qual, out_field), (in_qual, in_field)) in
        alias.schema.iter().zip(alias.input.schema().iter())
    {
        let target = Column::new(in_qual.cloned(), in_field.name());
        map.insert(
            Column::new(out_qual.cloned(), out_field.name()),
            target.clone(),
        );
        map.insert(Column::new_unqualified(out_field.name()), target);
    }
    map
}

fn projection_column_map(proj: &Projection) -> HashMap<Column, Column> {
    let mut map = HashMap::new();
    for (expr, (out_qual, out_field)) in proj.expr.iter().zip(proj.schema.iter()) {
        let Some(source) = passthrough_column(expr) else {
            continue;
        };
        map.insert(
            Column::new(out_qual.cloned(), out_field.name()),
            source.clone(),
        );
        map.insert(Column::new_unqualified(out_field.name()), source);
    }
    map
}

fn passthrough_column(expr: &Expr) -> Option<Column> {
    match expr {
        Expr::Column(col) => Some(col.clone()),
        Expr::Alias(Alias { expr, .. }) => passthrough_column(expr.as_ref()),
        _ => None,
    }
}

fn compose_column_maps(maps: &[HashMap<Column, Column>]) -> HashMap<Column, Column> {
    let Some((first, rest)) = maps.split_first() else {
        return HashMap::new();
    };
    let mut composed = HashMap::with_capacity(first.len());
    for (key, start) in first {
        if let Some(resolved) = follow_column_chain(start, rest) {
            composed.insert(key.clone(), resolved);
        }
    }
    composed
}

fn follow_column_chain(start: &Column, rest: &[HashMap<Column, Column>]) -> Option<Column> {
    let mut cur = start.clone();
    for step in rest {
        cur = lookup_column(step, &cur)?.clone();
    }
    Some(cur)
}

fn lookup_column<'a>(map: &'a HashMap<Column, Column>, col: &Column) -> Option<&'a Column> {
    map.get(col)
        .or_else(|| map.get(&Column::new_unqualified(col.name())))
}

fn collect_window_chain(first: &Window) -> Vec<&Window> {
    let mut chain = vec![first];
    let mut current = first;
    while let LogicalPlan::Window(next) = current.input.as_ref() {
        chain.push(next);
        current = next;
    }
    chain
}

fn rewrite_window_exprs(
    exprs: &[Expr],
    col_map: &HashMap<Column, Column>,
) -> Result<Option<Vec<Expr>>> {
    if col_map.is_empty() {
        return Ok(Some(exprs.to_vec()));
    }
    let mut out = Vec::with_capacity(exprs.len());
    for expr in exprs {
        let mut missing = false;
        let transformed = expr.clone().transform_up(|node| match node {
            Expr::Column(col) => {
                if let Some(mapped) = lookup_column(col_map, &col) {
                    Ok(Transformed::yes(Expr::Column(mapped.clone())))
                } else {
                    missing = true;
                    Ok(Transformed::no(Expr::Column(col)))
                }
            }
            other => Ok(Transformed::no(other)),
        })?;
        if missing {
            return Ok(None);
        }
        out.push(transformed.data);
    }
    Ok(Some(out))
}

fn compatible_push_depth(
    windows: &[&Window],
    outer_exprs: &[Expr],
    outer_key: &WindowSortKey,
) -> usize {
    let mut depth = 0_usize;
    for window in windows {
        let Some(inner_key) = uniform_window_key(&window.window_expr) else {
            break;
        };
        if !outer_key.strictly_refines(&inner_key)
            || !all_columns_in_schema(outer_exprs, window.input.schema())
        {
            break;
        }
        depth += 1;
    }
    depth
}

fn all_columns_in_schema(exprs: &[Expr], schema: &DFSchema) -> bool {
    exprs
        .iter()
        .all(|expr| expr.column_refs().iter().all(|col| schema.has_column(col)))
}

fn rebuild_swapped_plan(
    outer: &Window,
    layers: &[WrapperLayer],
    windows: &[&Window],
    rewritten_outer: Vec<Expr>,
) -> Result<Option<LogicalPlan>> {
    let pushed_count = rewritten_outer.len();
    let base_input = Arc::clone(&windows[windows.len() - 1].input);
    let pushed = LogicalPlan::Window(Window::try_new(rewritten_outer, base_input)?);
    let mut pushed_cols = trailing_columns(pushed.schema(), pushed_count);
    let mut current = pushed;
    for window in windows.iter().rev() {
        current = LogicalPlan::Window(Window::try_new(
            window.window_expr.clone(),
            Arc::new(current),
        )?);
    }
    for layer in layers.iter().rev() {
        current = reapply_layer(layer, current, &mut pushed_cols)?;
    }
    let final_plan = align_output_schema(outer, current, &pushed_cols)?;
    if final_plan.schema().as_arrow() != outer.schema.as_arrow() {
        return Ok(None);
    }
    Ok(Some(final_plan))
}

fn trailing_columns(schema: &DFSchemaRef, count: usize) -> Vec<Column> {
    let total = schema.fields().len();
    let start = total - count;
    (start..total)
        .map(|idx| Column::from(schema.qualified_field(idx)))
        .collect()
}

fn reapply_layer(
    layer: &WrapperLayer,
    input: LogicalPlan,
    pushed_cols: &mut Vec<Column>,
) -> Result<LogicalPlan> {
    match layer {
        WrapperLayer::Projection { exprs } => {
            let mut extended = exprs.clone();
            extended.extend(pushed_cols.iter().cloned().map(Expr::Column));
            let proj = Projection::try_new(extended, Arc::new(input))?;
            *pushed_cols = trailing_columns(&proj.schema, pushed_cols.len());
            Ok(LogicalPlan::Projection(proj))
        }
        WrapperLayer::SubqueryAlias(alias) => {
            let wrapped = SubqueryAlias::try_new(Arc::new(input), alias.clone())?;
            *pushed_cols = trailing_columns(&wrapped.schema, pushed_cols.len());
            Ok(LogicalPlan::SubqueryAlias(wrapped))
        }
    }
}

fn align_output_schema(
    outer: &Window,
    current: LogicalPlan,
    pushed_cols: &[Column],
) -> Result<LogicalPlan> {
    let input_len = outer.input.schema().fields().len();
    let mut exprs = Vec::with_capacity(outer.schema.fields().len());
    for idx in 0..input_len {
        let (in_qual, in_field) = current.schema().qualified_field(idx);
        let (orig_qual, orig_field) = outer.schema.qualified_field(idx);
        let col_expr = Expr::Column(Column::new(in_qual.cloned(), in_field.name()));
        if in_qual == orig_qual && in_field.name() == orig_field.name() {
            exprs.push(col_expr);
        } else {
            exprs.push(col_expr.alias_qualified(orig_qual.cloned(), orig_field.name()));
        }
    }
    for (offset, pushed_col) in pushed_cols.iter().enumerate() {
        let (orig_qual, orig_field) = outer.schema.qualified_field(input_len + offset);
        let col_expr = Expr::Column(pushed_col.clone());
        if pushed_col.relation.as_ref() == orig_qual && pushed_col.name == *orig_field.name() {
            exprs.push(col_expr);
        } else {
            exprs.push(col_expr.alias_qualified(orig_qual.cloned(), orig_field.name()));
        }
    }
    Ok(LogicalPlan::Projection(Projection::try_new(
        exprs,
        Arc::new(current),
    )?))
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc};

    use datafusion::arrow::{
        array::{ArrayRef, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
        compute::concat_batches,
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };

    use crate::{Batch, BatchMetadata, DataFusionConfig, DataFusionRuntime};

    fn window_input() -> Batch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("sym", DataType::Utf8, false),
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("seq", DataType::UInt64, false),
            Field::new("x", DataType::Float64, false),
        ]));
        let syms = ["b", "a", "b", "a", "a", "b", "a", "b"];
        let ts = [200, 100, 100, 200, 100, 200, 300, 300];
        let seq = [7_u64, 2, 1, 5, 0, 4, 6, 3];
        let xs = [8.0, 2.0, 4.0, 6.0, 1.0, 10.0, 12.0, 14.0];
        let rec = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from_iter_values(syms)) as ArrayRef,
                Arc::new(TimestampMicrosecondArray::from_iter_values(ts).with_timezone("UTC")),
                Arc::new(UInt64Array::from_iter_values(seq)),
                Arc::new(Float64Array::from_iter_values(xs)),
            ],
        )
        .unwrap();
        Batch::table(vec![rec], BatchMetadata::default()).unwrap()
    }

    async fn run_sql(
        sql: &str,
        partitions: usize,
        rewrite: bool,
    ) -> (RecordBatch, crate::DataFusionQueryMetric) {
        let cfg = DataFusionConfig {
            target_partitions: partitions,
            min_rows_per_partition: 1,
            enable_rolling_rewrite: rewrite,
            ..DataFusionConfig::default()
        };
        let rt = DataFusionRuntime::new(cfg).unwrap();
        let tables = BTreeMap::from([("input".to_owned(), window_input())]);
        let out = rt.sql(sql, &tables, None).await.unwrap();
        let payload = out.table_payload().unwrap();
        let combined = concat_batches(payload.schema(), payload.batches()).unwrap();
        (combined, rt.metrics().pop().unwrap())
    }

    #[tokio::test]
    async fn cte_stacked_prefix_windows_share_one_sort_and_rewrite_rolling() {
        let sql = "WITH base AS ( \
            SELECT sym, ts, seq, x, \
                AVG(x) OVER (PARTITION BY sym) AS part_avg, \
                SUM(x) OVER (PARTITION BY sym ORDER BY ts) AS run_sum \
            FROM input \
        ) \
        SELECT sym, ts, seq, part_avg, run_sum, \
            AVG(x) OVER (PARTITION BY sym ORDER BY ts, seq ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg3 \
        FROM base ORDER BY sym, ts, seq";
        let (actual, metric) = run_sql(sql, 2, true).await;
        let (expected, _) = run_sql(sql, 1, false).await;
        assert_eq!(metric.sort_operator_count, 1, "{}", metric.physical_plan);
        assert_eq!(metric.rolling_rewritten_windows, 1);
        assert!(metric.physical_plan.contains("CalcFlowRollingExec"));
        assert_eq!(actual, expected);
    }

    #[tokio::test]
    async fn dependent_outer_window_and_incompatible_order_preserve_exact_results() {
        let dep_sql = "WITH base AS ( \
            SELECT sym, ts, seq, SUM(x) OVER (PARTITION BY sym ORDER BY ts) AS run_sum FROM input \
        ) \
        SELECT sym, ts, seq, \
            AVG(run_sum) OVER (PARTITION BY sym ORDER BY ts, seq ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS smoothed \
        FROM base ORDER BY sym, ts, seq";
        let (dep_actual, dep_metric) = run_sql(dep_sql, 1, true).await;
        let (dep_expected, _) = run_sql(dep_sql, 1, false).await;
        assert_eq!(dep_actual, dep_expected);
        assert_eq!(dep_metric.rolling_rewritten_windows, 1);

        let desc_sql = "WITH base AS ( \
            SELECT sym, ts, seq, x, SUM(x) OVER (PARTITION BY sym ORDER BY ts DESC) AS desc_sum FROM input \
        ) \
        SELECT sym, ts, seq, desc_sum, \
            AVG(x) OVER (PARTITION BY sym ORDER BY ts ASC, seq ASC ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS asc_avg \
        FROM base ORDER BY sym, ts, seq";
        let (desc_actual, desc_metric) = run_sql(desc_sql, 1, true).await;
        let (desc_expected, _) = run_sql(desc_sql, 1, false).await;
        assert_eq!(desc_actual, desc_expected);
        assert!(desc_metric.sort_operator_count >= 2);
    }
}
