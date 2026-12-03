use std::borrow::Cow;

use datafusion::{
    arrow::datatypes::DataType,
    sql::sqlparser::ast::{
        Expr, Function, FunctionArg, FunctionArgExpr, FunctionArguments, GroupByExpr, Ident,
        Select, SelectItem, Statement,
    },
};
use serde::{Deserialize, de::IgnoredAny};

use super::SqlOperator;
use crate::{
    OperatorStateSnapshot, Result,
    expression::{plain_select, projection_expression, simple_aggregate_function},
    state::v4::compact_sql::{CompactSqlCapture, CompactSqlPageLayout},
};

impl SqlOperator {
    pub(crate) fn supports_compact_page_checkpoint(&self) -> bool {
        if self.replacement.is_some() || !self.aggregate_output.is_snapshot() {
            return false;
        }
        let [input] = self.input_ports.as_slice() else {
            return false;
        };
        let Some(schema) = input.schema() else {
            return false;
        };
        let Some((key, value)) = compact_page_columns(self) else {
            return false;
        };
        [(key, false), (value, true)]
            .into_iter()
            .all(|(column, nullable)| {
                schema
                    .field_with_name(&column_name(column))
                    .is_ok_and(|field| {
                        field.data_type() == &DataType::Int64 && field.is_nullable() == nullable
                    })
            })
    }

    pub(crate) fn capture_compact_pages(
        &self,
        snapshot: &OperatorStateSnapshot,
    ) -> Result<Option<CompactSqlCapture>> {
        if !self.supports_compact_page_checkpoint()
            || self
                .incremental
                .as_ref()
                .is_none_or(|incremental| !incremental.inline_integer_sum())
        {
            return Ok(None);
        }
        self.compact
            .as_ref()
            .and_then(|state| state.capture.as_ref())
            .map(|capture| CompactSqlCapture::new(snapshot, capture.page_layout()))
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::{CompactSqlPageLayout, OperatorStateSnapshot, SqlOperator};

    #[test]
    fn native_sql_pages_must_match_the_compact_log_generations() {
        let mut snapshot = OperatorStateSnapshot::default();
        snapshot.segments.insert(
            "control".into(),
            crate::StateSegment::new(
                br#"{"state_layout":3,"group_log":{"base_generation":7,"generation":8,"frames":[{}]}}"#
                    .to_vec(),
            ),
        );
        let layout = CompactSqlPageLayout {
            base_generation: 7,
            frame_count: 1,
        };
        SqlOperator::validate_compact_page_layout(&snapshot, layout).unwrap();
        for different in [
            CompactSqlPageLayout {
                base_generation: 6,
                ..layout
            },
            CompactSqlPageLayout {
                frame_count: 0,
                ..layout
            },
        ] {
            assert!(SqlOperator::validate_compact_page_layout(&snapshot, different).is_err());
        }
    }
}

fn compact_page_columns(operator: &SqlOperator) -> Option<(&Ident, &Ident)> {
    let Statement::Query(query) = operator.validated.sql_statement()? else {
        return None;
    };
    let select = plain_select(query)?;
    let (key, aggregate) = grouped_page_projection(select)?;
    let value = projection_expression(aggregate).and_then(direct_sum_operand)?;
    Some((key, value))
}

fn grouped_page_projection(select: &Select) -> Option<(&Ident, &SelectItem)> {
    let group = direct_group_key(select)?;
    let [key, aggregate] = select.projection.as_slice() else {
        return None;
    };
    let Expr::Identifier(key) = projection_expression(key)? else {
        return None;
    };
    (column_name(group) == column_name(key)).then_some((key, aggregate))
}

fn column_name(identifier: &Ident) -> Cow<'_, str> {
    if identifier.quote_style.is_none()
        && identifier
            .value
            .bytes()
            .any(|byte| byte.is_ascii_uppercase())
    {
        Cow::Owned(identifier.value.to_ascii_lowercase())
    } else {
        Cow::Borrowed(&identifier.value)
    }
}

fn direct_group_key(select: &Select) -> Option<&Ident> {
    match &select.group_by {
        GroupByExpr::Expressions(groups, modifiers) if modifiers.is_empty() => {
            match groups.as_slice() {
                [Expr::Identifier(group)] => Some(group),
                _ => None,
            }
        }
        _ => None,
    }
}

fn direct_sum_operand(expression: &Expr) -> Option<&Ident> {
    let Expr::Function(function) = expression else {
        return None;
    };
    if !plain_sum(function) {
        return None;
    }
    let FunctionArguments::List(arguments) = &function.args else {
        return None;
    };
    if arguments.duplicate_treatment.is_some() || !arguments.clauses.is_empty() {
        return None;
    }
    let [FunctionArg::Unnamed(FunctionArgExpr::Expr(Expr::Identifier(operand)))] =
        arguments.args.as_slice()
    else {
        return None;
    };
    Some(operand)
}

fn plain_sum(function: &Function) -> bool {
    function.name.to_string().eq_ignore_ascii_case("sum")
        && simple_aggregate_function(function)
        && function.null_treatment.is_none()
        && !function.uses_odbc_syntax
        && matches!(function.parameters, FunctionArguments::None)
}

#[derive(Deserialize)]
struct PagedControl {
    state_layout: u32,
    group_log: PagedLog,
}

#[derive(Deserialize)]
struct PagedLog {
    base_generation: u64,
    generation: u64,
    frames: Vec<IgnoredAny>,
}

impl SqlOperator {
    pub(crate) fn validate_compact_page_layout(
        snapshot: &OperatorStateSnapshot,
        layout: CompactSqlPageLayout,
    ) -> Result<()> {
        let mismatch = || {
            super::super::sql_state_error("native SQL page generations differ from the compact log")
        };
        let segment = snapshot.segments.get("control").ok_or_else(mismatch)?;
        let control: PagedControl =
            serde_json::from_slice(segment.bytes()).map_err(|_| mismatch())?;
        let log = control.group_log;
        if control.state_layout != 3
            || log.base_generation != layout.base_generation
            || log.frames.len() != layout.frame_count
            || log.generation.checked_sub(log.base_generation)
                != u64::try_from(layout.frame_count).ok()
        {
            return Err(mismatch());
        }
        Ok(())
    }
}
