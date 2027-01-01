//! Read-only SQL relations composable with typed `DataFrame` declarations.

mod asof_join;
mod distinct;
mod order;
mod over;
#[doc(hidden)]
pub use asof_join::{AsofJoinQuery, asof_join_query};
#[doc(hidden)]
pub use distinct::{DistinctQuery, distinct_query};
pub(crate) use distinct::{window_time_column, window_time_from_columns};
#[doc(hidden)]
pub use order::{OrderQuery, order_query};
#[doc(hidden)]
pub use over::{OverQuery, over_query};
mod inner_join;
pub use inner_join::JoinOutputOrdering;
#[doc(hidden)]
pub use inner_join::{InnerJoinQuery, inner_join_query};
mod union;
mod window;
#[doc(hidden)]
pub use union::{UnionArm, UnionArmQuery, UnionPlan, plan_union_all, union_all_queries};
#[doc(hidden)]
pub use window::{EventWindowQuery, event_window_query, sql_passthrough_columns};

use crate::{
    Result, TableExpr,
    dataframe::{Relation, RelationKind, digest, invalid},
    expression::{ValidatedQuery, parse_select_query},
};
use datafusion::sql::sqlparser::ast::{Query, Statement};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

fn query(parsed: &ValidatedQuery) -> Option<&Query> {
    match parsed.sql_statement()? {
        Statement::Query(query) => Some(query),
        _ => None,
    }
}

fn probe<T>(
    text: &str,
    aliases: &[String],
    recognize: impl FnOnce(&Query, &[String]) -> Result<Option<T>>,
) -> Result<Option<T>> {
    let parsed =
        parse_select_query(text).map_err(|error| invalid("sql.query", "invalid_literal", error))?;
    match query(&parsed) {
        Some(query) => recognize(query, aliases),
        None => Ok(None),
    }
}

/// Preserve which dialect claimed a query, including rejected declarations.
#[doc(hidden)]
pub enum NativeQuery {
    Over(Result<OverQuery>),
    Order(Result<OrderQuery>),
    Distinct(Result<DistinctQuery>),
    AsofJoin(Result<AsofJoinQuery>),
    InnerJoin(Result<InnerJoinQuery>),
    EventWindow(Result<EventWindowQuery>),
}

/// Both frontends try the same recognizers in diagnostic priority order.
/// An invalid statement belongs to the first probe, as before.
#[doc(hidden)]
pub fn native_query(text: &str, aliases: &[String]) -> Option<NativeQuery> {
    let parsed = match parse_select_query(text) {
        Ok(parsed) => parsed,
        Err(error) => {
            return Some(NativeQuery::Over(Err(invalid(
                "sql.query",
                "invalid_literal",
                error,
            ))));
        }
    };
    let query = query(&parsed)?;
    over::recognize(query, aliases)
        .transpose()
        .map(NativeQuery::Over)
        .or_else(|| {
            order::recognize(query, aliases)
                .transpose()
                .map(NativeQuery::Order)
        })
        .or_else(|| {
            distinct::recognize(query, aliases)
                .transpose()
                .map(NativeQuery::Distinct)
        })
        .or_else(|| {
            asof_join::recognize(query, aliases)
                .transpose()
                .map(NativeQuery::AsofJoin)
        })
        .or_else(|| {
            inner_join::recognize(query, aliases)
                .transpose()
                .map(NativeQuery::InnerJoin)
        })
        .or_else(|| {
            window::recognize(query, aliases)
                .transpose()
                .map(NativeQuery::EventWindow)
        })
}

fn native_relation(plan: NativeQuery, tables: &BTreeMap<String, TableExpr>) -> Result<TableExpr> {
    match plan {
        NativeQuery::Over(plan) => {
            let plan = plan?;
            tables[&plan.alias].over_relation(plan.expressions, plan.spec, true)
        }
        NativeQuery::Order(plan) => {
            let plan = plan?;
            tables[&plan.alias].order_relation(plan.by, plan.fetch, plan.spec, true)
        }
        NativeQuery::Distinct(plan) => {
            let plan = plan?;
            tables[&plan.alias].distinct_sql_relation(plan.columns, plan.spec)
        }
        NativeQuery::AsofJoin(plan) => {
            let plan = plan?;
            Ok(tables[&plan.left_alias].asof_join_relation(
                &tables[&plan.right_alias],
                plan.spec,
                true,
            ))
        }
        NativeQuery::InnerJoin(plan) => {
            let plan = plan?;
            tables[&plan.left_alias].interval_join_relation(
                &tables[&plan.right_alias],
                plan.spec,
                plan.output_ordering,
                true,
            )
        }
        NativeQuery::EventWindow(plan) => {
            let plan = plan?;
            tables[&plan.alias].window_relation(plan.spec, true)
        }
    }
}

/// Declares one read-only SELECT/CTE with explicit, uniquely normalized aliases.
///
/// # Errors
/// Rejects empty tables, malformed aliases, case-fold collisions and invalid SQL.
pub fn sql(query: &str, tables: BTreeMap<String, TableExpr>) -> Result<TableExpr> {
    if tables.is_empty() {
        return Err(invalid(
            "sql.tables",
            "invalid_literal",
            "at least one table alias is required",
        ));
    }
    let mut aliases = BTreeSet::new();
    for name in tables.keys() {
        crate::Port::new(name, crate::BatchKind::Table, true, None)
            .map_err(|error| invalid(&format!("sql.tables.{name}"), "invalid_literal", error))?;
        if !aliases.insert(name.to_ascii_lowercase()) {
            return Err(invalid(
                &format!("sql.tables.{name}"),
                "duplicate_name",
                "normalized SQL aliases must be unique",
            ));
        }
    }
    // Ports and aliases are valid above. The probe also validates ordinary SQL.
    let names = tables.keys().cloned().collect::<Vec<_>>();
    if let Some(plan) = native_query(query, &names) {
        return native_relation(plan, &tables);
    }
    let id = digest(&json!([
        "sql",
        query,
        tables
            .iter()
            .map(|(alias, table)| (alias, &table.0.id))
            .collect::<Vec<_>>()
    ]));
    Ok(TableExpr(Arc::new(Relation {
        id,
        kind: RelationKind::Sql {
            query: query.into(),
            tables,
        },
    })))
}
