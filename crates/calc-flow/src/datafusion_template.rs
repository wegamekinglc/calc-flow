//! Reusable physical plans for repeated read-only queries.
//!
//! Stream operators and repeated batch runs execute the same read-only query
//! over every batch. When the planned physical tree contains only
//! data-independent operators over in-memory scans of the registered tables,
//! and every function is immutable, the plan is kept as a template. Later
//! runs with the same query text, aliases, exact schemas, and partition count
//! bind their rows into the cached tree instead of registering tables and
//! planning again. Finite SQL queries bind rows into a fresh plan tree with
//! fresh execution metrics. Eligible single-table stream expressions and
//! row-local stream SQL compile the template into immutable steps with
//! filtering state owned by each evaluation.

use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

use datafusion::{
    arrow::{datatypes::SchemaRef, record_batch::RecordBatch},
    common::tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    datasource::{
        memory::{DataSourceExec, MemorySourceConfig},
        source::DataSource,
    },
    error::{DataFusionError, Result as DataFusionResult},
    logical_expr::{Expr, LogicalPlan, Operator, Volatility},
    physical_expr::{
        LexOrdering,
        expressions::{BinaryExpr, Column, Literal},
    },
    physical_plan::{
        ExecutionPlan,
        aggregates::AggregateExec,
        coalesce_partitions::CoalescePartitionsExec,
        filter::FilterExec,
        projection::ProjectionExec,
        repartition::RepartitionExec,
        sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
        union::{InterleaveExec, UnionExec},
    },
};
use parking_lot::Mutex;

use crate::{
    Batch,
    datafusion::{native::NativeTemplate, split_record_batches},
};

mod compiled;
#[cfg(test)]
pub(crate) use compiled::check_arrow_error_envelope;
pub(crate) use compiled::{CompiledExpression, CompiledExpressionState};

/// Bounded so a runtime planning many distinct queries keeps constant memory.
const MAX_TEMPLATES: usize = 8;

/// One cached physical plan, its input identity, and diagnostic plan text.
pub(crate) struct QueryTemplate {
    query: String,
    /// Registered aliases with their exact schemas, in alias order.
    inputs: Vec<(String, SchemaRef)>,
    partitions: usize,
    /// The alias and partition count of each in-memory scan, in plan
    /// traversal order.
    scans: Vec<(String, usize)>,
    plan: TemplatePlan,
    stream_topk: Option<StreamTopK>,
    pub(crate) logical_plan: String,
    pub(crate) physical_plan_text: String,
    compiled: OnceLock<Option<Arc<CompiledExpression>>>,
}

enum TemplatePlan {
    Physical(Arc<dyn ExecutionPlan>),
    Native(NativeTemplate),
}

impl QueryTemplate {
    pub(crate) fn is_direct_scan(&self) -> bool {
        self.stream_topk.is_none()
            && matches!(&self.plan, TemplatePlan::Physical(plan) if direct_scan(plan.as_ref()))
    }

    /// Compiled row-local steps for a single-table template, when eligible.
    pub(crate) fn compiled_expression(&self) -> Option<Arc<CompiledExpression>> {
        if self.inputs.len() != 1 || self.stream_topk.is_some() {
            return None;
        }
        let TemplatePlan::Physical(plan) = &self.plan else {
            return None;
        };
        self.compiled
            .get_or_init(|| CompiledExpression::try_new(plan).map(Arc::new))
            .clone()
    }

    fn rebind_scans(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        tables: &BTreeMap<String, Batch>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let mut scans = self.scans.iter();
        let bound = Arc::clone(plan)
            .transform_up(|node| {
                if memory_scan(node.as_ref()).is_none() {
                    return Ok(Transformed::no(node));
                }
                let scan = scans.next().ok_or_else(|| {
                    DataFusionError::Internal("reusable query template scan count changed".into())
                })?;
                let table = tables
                    .get(scan.0.as_str())
                    .and_then(|batch| batch.table_payload().ok())
                    .ok_or_else(|| {
                        DataFusionError::Internal(format!(
                            "reusable query template input {} is not a registered table",
                            scan.0
                        ))
                    })?;
                rebind_scan(node, table.batches(), scan.1)
            })?
            .data;
        Ok(bound)
    }

    /// A native plan can decline a new batch even when its schema matches.
    /// Return a cache miss so the normal planner can choose a different route.
    pub(crate) fn bind(
        &self,
        tables: &BTreeMap<String, Batch>,
        allow_group_by: bool,
        batch_size: usize,
    ) -> DataFusionResult<Option<Arc<dyn ExecutionPlan>>> {
        let bound = match &self.plan {
            TemplatePlan::Physical(plan) => self.rebind_scans(plan, tables)?,
            TemplatePlan::Native(plan) => return Ok(plan.bind(tables, allow_group_by, batch_size)),
        };
        if let Some(sort) = &self.stream_topk {
            // The cutoff, metrics and execution state belong to this input only.
            return Ok(Some(Arc::new(
                SortExec::new(sort.order.clone(), bound).with_fetch(Some(sort.fetch)),
            )));
        }
        Ok(Some(bound))
    }

    fn matches(&self, query: &str, tables: &BTreeMap<String, Batch>, partitions: usize) -> bool {
        self.query == query
            && self.partitions == partitions
            && self.inputs.len() == tables.len()
            && self
                .inputs
                .iter()
                .zip(tables)
                .all(|((alias, schema), (name, batch))| {
                    alias == name
                        && batch
                            .table_payload()
                            .is_ok_and(|table| table.schema() == schema)
                })
    }
}

/// Planned query parts from which a template may be captured.
pub(crate) struct TemplateCandidate<'a> {
    pub(crate) allow_stream_topk: bool,
    pub(crate) query: &'a str,
    pub(crate) tables: &'a BTreeMap<String, Batch>,
    pub(crate) partitions: usize,
    pub(crate) logical: &'a LogicalPlan,
    pub(crate) physical: &'a Arc<dyn ExecutionPlan>,
    pub(crate) logical_plan: &'a str,
    pub(crate) physical_plan_text: &'a str,
}

/// Runtime-owned, bounded least-recently-used template cache.
#[derive(Default)]
pub(crate) struct QueryTemplates {
    entries: Mutex<Vec<Arc<QueryTemplate>>>,
    // Only empty output storage is shared. Templates never retain input or result rows.
    pub(crate) window_buffers: OnceLock<crate::runtime::streaming::morsel_pool::WindowBuffers>,
}

impl QueryTemplates {
    /// Finds the template planned for these aliases, schemas, and partitions.
    pub(crate) fn find(
        &self,
        query: &str,
        tables: &BTreeMap<String, Batch>,
        partitions: usize,
    ) -> Option<Arc<QueryTemplate>> {
        let mut entries = self.entries.lock();
        let position = entries
            .iter()
            .position(|template| template.matches(query, tables, partitions))?;
        let template = entries.remove(position);
        let result = Arc::clone(&template);
        entries.push(template);
        Some(result)
    }

    /// Captures an eligible plan; ineligible plans are ignored.
    pub(crate) fn capture(&self, candidate: &TemplateCandidate<'_>) {
        let Some(template) = template_for(candidate) else {
            return;
        };
        let mut entries = self.entries.lock();
        // A fallback after a declined native bind can produce a more general
        // template for the same key. Keep one route for repeated inputs.
        entries.retain(|entry| {
            !entry.matches(candidate.query, candidate.tables, candidate.partitions)
        });
        if entries.len() >= MAX_TEMPLATES {
            entries.remove(0);
        }
        entries.push(Arc::new(template));
    }
}

#[cfg(test)]
impl QueryTemplates {
    /// Rows held by cached scans; templates never retain input rows.
    pub(crate) fn retained_rows(&self) -> usize {
        self.entries
            .lock()
            .iter()
            .filter_map(|template| {
                let mut rows = 0;
                let TemplatePlan::Physical(plan) = &template.plan else {
                    return None;
                };
                Arc::clone(plan)
                    .apply(|node| {
                        if let Some(scan) = memory_scan(node.as_ref()) {
                            rows += scan
                                .partitions()
                                .iter()
                                .flatten()
                                .map(RecordBatch::num_rows)
                                .sum::<usize>();
                        }
                        Ok(TreeNodeRecursion::Continue)
                    })
                    .ok()
                    .map(|_| rows)
            })
            .sum()
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.lock().len()
    }
}

/// Only immutable column ordering and the limit survive between batches.
/// A fetched sort itself owns mutable pruning bounds and cannot be rebound.
struct StreamTopK {
    order: LexOrdering,
    fetch: usize,
}

impl StreamTopK {
    fn from_sort(sort: &SortExec) -> Option<Self> {
        let fetch = sort.fetch()?;
        if sort.preserve_partitioning()
            || !sort
                .expr()
                .iter()
                .all(|key| key.expr.downcast_ref::<Column>().is_some())
        {
            return None;
        }
        Some(Self {
            order: sort.expr().clone(),
            fetch,
        })
    }
}

pub(crate) fn direct_scan(input: &dyn ExecutionPlan) -> bool {
    memory_scan(input).is_some_and(|scan| scan.partitions().len() == 1 && scan.fetch().is_none())
}

// A pushed dynamic filter must never survive the sort that produced it.
// Only a plain comparison with literal and column leaves is independent
// of the previous batch. Rebinding its scan rebuilds the FilterExec.
fn static_topk_input(input: &dyn ExecutionPlan) -> bool {
    let Some(filter) = input.downcast_ref::<FilterExec>() else {
        return direct_scan(input);
    };
    let Some(comparison) = filter.predicate().downcast_ref::<BinaryExpr>() else {
        return false;
    };
    direct_scan(filter.input().as_ref())
        && comparison.left().downcast_ref::<Column>().is_some()
        && comparison.right().downcast_ref::<Literal>().is_some()
        && matches!(
            comparison.op(),
            Operator::Eq
                | Operator::NotEq
                | Operator::Lt
                | Operator::LtEq
                | Operator::Gt
                | Operator::GtEq
        )
}

fn stream_topk<'a>(
    candidate: &TemplateCandidate<'a>,
) -> Option<(&'a Arc<dyn ExecutionPlan>, StreamTopK)> {
    if !candidate.allow_stream_topk || candidate.partitions != 1 || candidate.tables.len() != 1 {
        return None;
    }
    let sort = candidate.physical.downcast_ref::<SortExec>()?;
    if !static_topk_input(sort.input().as_ref()) {
        return None;
    }
    Some((sort.input(), StreamTopK::from_sort(sort)?))
}

fn template_for(candidate: &TemplateCandidate<'_>) -> Option<QueryTemplate> {
    let inputs = candidate
        .tables
        .iter()
        .map(|(alias, batch)| {
            let schema = Arc::clone(batch.table_payload().ok()?.schema());
            Some((alias.clone(), schema))
        })
        .collect::<Option<Vec<_>>>()?;
    let (source, stream_topk) = match stream_topk(candidate) {
        Some((input, sort)) => (input, Some(sort)),
        None => (candidate.physical, None),
    };
    if !only_immutable_functions(candidate.logical) {
        return None;
    }
    let (plan, scans) = if let Some(native) =
        NativeTemplate::capture(source.as_ref(), candidate.logical, candidate.tables)
    {
        (TemplatePlan::Native(native), Vec::new())
    } else {
        if !reusable_tree(source.as_ref()) {
            return None;
        }
        let scans = scan_bindings(source, candidate.tables)?;
        // Empty scans keep the cached tree from retaining the first input rows.
        let plan = Arc::clone(source)
            .transform_up(|node| {
                let partitions =
                    memory_scan(node.as_ref()).map_or(1, |scan| scan.partitions().len().max(1));
                rebind_scan(node, &[], partitions)
            })
            .ok()?
            .data;
        (TemplatePlan::Physical(plan), scans)
    };
    Some(QueryTemplate {
        query: candidate.query.to_owned(),
        inputs,
        partitions: candidate.partitions,
        scans,
        plan,
        stream_topk,
        logical_plan: candidate.logical_plan.to_owned(),
        physical_plan_text: candidate.physical_plan_text.to_owned(),
        compiled: OnceLock::new(),
    })
}

/// Stable and volatile functions may be folded against planning-time state,
/// so a plan containing one is never reused.
fn only_immutable_functions(plan: &LogicalPlan) -> bool {
    let mut immutable = true;
    let _ = plan.apply_with_subqueries(|node| {
        node.apply_expressions(|expression| {
            expression.apply(|expr| {
                if mutable_function(expr) {
                    immutable = false;
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    });
    immutable
}

/// Registered scalar UDFs are `Expr::ScalarFunction` and aggregates are
/// `Expr::AggregateFunction` in `DataFusion` 55. Any expression kind outside
/// the known data-independent set is treated as mutable.
fn mutable_function(expr: &Expr) -> bool {
    match expr {
        Expr::ScalarFunction(function) => {
            function.func.signature().volatility != Volatility::Immutable
        }
        Expr::AggregateFunction(function) => {
            function.func.signature().volatility != Volatility::Immutable
        }
        _ => !row_local_expression(expr),
    }
}

fn row_local_expression(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Alias(_)
            | Expr::Column(_)
            | Expr::Literal(..)
            | Expr::BinaryExpr(_)
            | Expr::Not(_)
            | Expr::IsNotNull(_)
            | Expr::IsNull(_)
            | Expr::IsTrue(_)
            | Expr::IsFalse(_)
            | Expr::IsUnknown(_)
            | Expr::IsNotTrue(_)
            | Expr::IsNotFalse(_)
            | Expr::IsNotUnknown(_)
            | Expr::Negative(_)
            | Expr::Between(_)
            | Expr::Case(_)
            | Expr::Cast(_)
            | Expr::TryCast(_)
            | Expr::InList(_)
            | Expr::Like(_)
            | Expr::SimilarTo(_)
    )
}

/// Accepts only data-independent operators whose leaves are in-memory scans
/// without scan orderings. Operators carrying a fetch limit are rejected:
/// `DataFusion` 55 gives top-k sorts and limited aggregates dynamic filters
/// whose pruning bounds are updated by execution and shared through
/// `with_new_children`, so a bound tree would prune later rows against the
/// bounds of an earlier run.
fn reusable_tree(plan: &dyn ExecutionPlan) -> bool {
    if let Some(scan) = memory_scan(plan) {
        return scan.sort_information().is_empty();
    }
    let children = plan.children();
    plan.fetch().is_none()
        && data_independent_operator(plan)
        && !children.is_empty()
        && children.iter().all(|child| reusable_tree(child.as_ref()))
}

/// Operators whose planned state depends only on the query and session
/// configuration, never on the rows registered when the plan was captured.
/// Joins stay excluded because their build side is chosen from statistics.
fn data_independent_operator(plan: &dyn ExecutionPlan) -> bool {
    const OPERATORS: [fn(&dyn ExecutionPlan) -> bool; 9] = [
        is_operator::<ProjectionExec>,
        is_operator::<FilterExec>,
        is_operator::<AggregateExec>,
        is_operator::<UnionExec>,
        is_operator::<InterleaveExec>,
        is_operator::<CoalescePartitionsExec>,
        is_operator::<RepartitionExec>,
        is_operator::<SortExec>,
        is_operator::<SortPreservingMergeExec>,
    ];
    OPERATORS.iter().any(|is_operator| is_operator(plan))
}

fn is_operator<T: ExecutionPlan>(plan: &dyn ExecutionPlan) -> bool {
    plan.downcast_ref::<T>().is_some()
}

/// Attributes each in-memory scan, in plan traversal order, to the registered
/// alias whose rows it reads, with the scan's partition count. A scan that
/// does not read exactly one alias's rows makes the plan ineligible.
fn scan_bindings(
    plan: &Arc<dyn ExecutionPlan>,
    tables: &BTreeMap<String, Batch>,
) -> Option<Vec<(String, usize)>> {
    let mut bindings = Vec::new();
    let mut attributable = true;
    let _ = plan.apply(|node| {
        let Some(scan) = memory_scan(node.as_ref()) else {
            return Ok(TreeNodeRecursion::Continue);
        };
        let Some(alias) = scan_alias(scan, tables) else {
            attributable = false;
            return Ok(TreeNodeRecursion::Stop);
        };
        bindings.push((alias, scan.partitions().len().max(1)));
        Ok(TreeNodeRecursion::Continue)
    });
    attributable.then_some(bindings)
}

/// Registered rows reach the scan as shared Arrow arrays, so the first column
/// of every batch identifies the alias without comparing values. A scan whose
/// batches carry no columns is attributed by its unique schema and row layout
/// instead. All of a scan's batches must be the registered batches of exactly
/// one alias, in the same order.
fn scan_alias(scan: &MemorySourceConfig, tables: &BTreeMap<String, Batch>) -> Option<String> {
    let batches = scan.partitions().iter().flatten().collect::<Vec<_>>();
    if batches.is_empty() {
        return None;
    }
    let mut matches = tables.iter().filter(|(_, batch)| {
        batch.table_payload().is_ok_and(|table| {
            *table.schema() == scan.original_schema()
                && table.batches().len() == batches.len()
                && table
                    .batches()
                    .iter()
                    .zip(&batches)
                    .all(|(registered, scanned)| same_batch(registered, scanned))
        })
    });
    let (alias, _) = matches.next()?;
    matches.next().is_none().then(|| alias.clone())
}

/// Batches with columns are the same when they share their first array;
/// column-less batches can only be compared by row count.
fn same_batch(registered: &RecordBatch, scanned: &RecordBatch) -> bool {
    match (registered.columns().first(), scanned.columns().first()) {
        (Some(registered), Some(scanned)) => Arc::ptr_eq(registered, scanned),
        (None, None) => registered.num_rows() == scanned.num_rows(),
        _ => false,
    }
}

fn memory_scan(plan: &dyn ExecutionPlan) -> Option<&MemorySourceConfig> {
    plan.downcast_ref::<DataSourceExec>()?
        .data_source()
        .downcast_ref::<MemorySourceConfig>()
}

fn rebind_scan(
    node: Arc<dyn ExecutionPlan>,
    batches: &[RecordBatch],
    partitions: usize,
) -> DataFusionResult<Transformed<Arc<dyn ExecutionPlan>>> {
    let Some(scan) = memory_scan(node.as_ref()) else {
        return Ok(Transformed::no(node));
    };
    if !scan.sort_information().is_empty() {
        return Err(DataFusionError::Internal(
            "reusable query templates never carry scan orderings".into(),
        ));
    }
    let source = MemorySourceConfig::try_new(
        &split_record_batches(batches, partitions.max(1)),
        scan.original_schema(),
        scan.projection().clone(),
    )?
    .with_show_sizes(scan.show_sizes())
    .with_limit(scan.fetch());
    Ok(Transformed::yes(DataSourceExec::from_data_source(source)))
}
