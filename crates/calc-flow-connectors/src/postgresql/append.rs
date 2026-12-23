//! Bounded prepared statements for ordinary append writes.

use std::fmt::Write as _;

use arrow::record_batch::RecordBatch;
use calc_flow::{CalcFlowError, JsonMap, Result};
use tokio_postgres::{Statement, Transaction, types::ToSql};

use crate::database_types::{PgValue, cell_value};
use crate::options::u64_option;

use super::{PgSinkMode, fail};

const OPTION: &str = "append_statement_rows";
const MAX_STATEMENT_ROWS: u64 = 1024;
const MAX_PARAMETERS: usize = u16::MAX as usize;
const GROUP_VALUE_BYTES: usize = 8 * 1024 * 1024;

pub(super) fn statement_rows(options: &JsonMap, mode: PgSinkMode) -> Result<usize> {
    let Some(rows) = u64_option(options, OPTION)? else {
        return Ok(1);
    };
    if mode != PgSinkMode::Append {
        return Err(CalcFlowError::InvalidArgument {
            field: OPTION.into(),
            message: "this option requires append mode".into(),
        });
    }
    usize::try_from(rows)
        .ok()
        .filter(|_| (1..=MAX_STATEMENT_ROWS).contains(&rows))
        .ok_or_else(|| CalcFlowError::InvalidArgument {
            field: OPTION.into(),
            message: format!("expected an integer from 1 through {MAX_STATEMENT_ROWS}"),
        })
}

fn bounded_statement_rows(width: usize, configured_rows: usize) -> usize {
    configured_rows.min(MAX_PARAMETERS / width)
}

fn value_bytes(value: &PgValue) -> usize {
    let heap_bytes = match value {
        PgValue::Text(text) => text.len(),
        PgValue::Bytes(bytes) => bytes.len(),
        _ => 0,
    };
    size_of::<PgValue>().saturating_add(heap_bytes)
}

fn insert_sql(table: &str, names: &[String], rows: usize) -> String {
    let mut sql = format!("INSERT INTO {table} ({}) VALUES ", names.join(", "));
    let mut parameter = 1;
    for row in 0..rows {
        if row > 0 {
            sql.push_str(", ");
        }
        sql.push('(');
        for column in 0..names.len() {
            if column > 0 {
                sql.push_str(", ");
            }
            write!(sql, "${parameter}").expect("writing to a string cannot fail");
            parameter += 1;
        }
        sql.push(')');
    }
    sql
}

pub(super) async fn write_prepared_rows(
    transaction: &Transaction<'_>,
    table: &str,
    names: &[String],
    rows: &[Vec<PgValue>],
    configured_rows: usize,
) -> Result<()> {
    if rows.is_empty() {
        return Ok(());
    }
    let width = names.len();
    if width == 0 {
        return Err(fail(
            "commit",
            "transactional insert requires at least one column",
        ));
    }
    let rows_per_statement = bounded_statement_rows(width, configured_rows);
    if rows_per_statement == 0 {
        return Err(fail(
            "commit",
            "column count exceeds the PostgreSQL parameter limit",
        ));
    }
    let mut prepared: Option<(usize, Statement)> = None;
    for chunk in rows.chunks(rows_per_statement) {
        let statement = match &mut prepared {
            Some((previous_rows, statement)) if *previous_rows == chunk.len() => &*statement,
            _ => {
                let sql = insert_sql(table, names, chunk.len());
                let statement = transaction
                    .prepare(&sql)
                    .await
                    .map_err(|error| fail("commit", &error.to_string()))?;
                &prepared.insert((chunk.len(), statement)).1
            }
        };
        let params = chunk
            .iter()
            .flat_map(|row| row.iter())
            .map(|value| value as &(dyn ToSql + Sync))
            .collect::<Vec<_>>();
        transaction
            .execute_raw(statement, params)
            .await
            .map_err(|error| fail("commit", &error.to_string()))?;
    }
    Ok(())
}

async fn insert_group(
    transaction: &Transaction<'_>,
    table: &str,
    names: &[String],
    values: &[PgValue],
    prepared: &mut Option<(usize, Statement)>,
) -> Result<()> {
    let rows = values.len() / names.len();
    let statement = match prepared {
        Some((previous_rows, statement)) if *previous_rows == rows => statement,
        _ => {
            let sql = insert_sql(table, names, rows);
            let statement = transaction
                .prepare(&sql)
                .await
                .map_err(|error| fail("write", &error.to_string()))?;
            &prepared.insert((rows, statement)).1
        }
    };
    let params = values.iter().map(|value| value as &(dyn ToSql + Sync));
    transaction
        .execute_raw(statement, params)
        .await
        .map_err(|error| fail("write", &error.to_string()))?;
    Ok(())
}

fn needs_flush(group: &[PgValue], max_values: usize, total_bytes: usize) -> bool {
    !group.is_empty() && (group.len() == max_values || total_bytes > GROUP_VALUE_BYTES)
}

fn fill_row(record: &RecordBatch, row_index: usize, row: &mut Vec<PgValue>) -> Result<usize> {
    row.clear();
    let mut row_bytes = 0usize;
    for column in record.columns() {
        let cell = cell_value(column, row_index)?;
        row_bytes = row_bytes.saturating_add(value_bytes(&cell));
        row.push(cell);
    }
    Ok(row_bytes)
}

pub(super) async fn write_groups(
    transaction: &Transaction<'_>,
    table: &str,
    names: &[String],
    records: &[RecordBatch],
    configured_rows: usize,
) -> Result<()> {
    let width = names.len();
    let rows_per_statement = bounded_statement_rows(width, configured_rows);
    if rows_per_statement == 0 {
        return Err(fail(
            "write",
            "column count exceeds the PostgreSQL parameter limit",
        ));
    }
    let max_values = width * rows_per_statement;
    let mut group = Vec::with_capacity(max_values.min(4096));
    let mut row = Vec::with_capacity(width);
    let mut group_bytes: usize = 0;
    let mut prepared = None;
    for record in records {
        for row_index in 0..record.num_rows() {
            let row_bytes = fill_row(record, row_index, &mut row)?;
            if needs_flush(&group, max_values, group_bytes.saturating_add(row_bytes)) {
                insert_group(transaction, table, names, &group, &mut prepared).await?;
                group.clear();
                group_bytes = 0;
            }
            group.append(&mut row);
            group_bytes = group_bytes.saturating_add(row_bytes);
        }
    }
    if group.is_empty() {
        Ok(())
    } else {
        insert_group(transaction, table, names, &group, &mut prepared).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_row_bind_placeholders_and_protocol_width_are_bounded() {
        assert_eq!(
            insert_sql("orders", &["id".into(), "label".into()], 2),
            "INSERT INTO orders (id, label) VALUES ($1, $2), ($3, $4)"
        );
        assert_eq!(bounded_statement_rows(1600, 1024), 40);
        assert_eq!(bounded_statement_rows(2, 256), 256);
    }

    #[test]
    fn grouping_size_is_explicit_and_append_only() {
        assert_eq!(
            statement_rows(&JsonMap::new(), PgSinkMode::Append).unwrap(),
            1
        );
        for value in [
            serde_json::json!(0),
            serde_json::json!(1025),
            serde_json::json!("8"),
        ] {
            let options = JsonMap::from([(OPTION.into(), value)]);
            assert!(statement_rows(&options, PgSinkMode::Append).is_err());
        }
        let options = JsonMap::from([(OPTION.into(), serde_json::json!(256))]);
        assert_eq!(statement_rows(&options, PgSinkMode::Append).unwrap(), 256);
        assert!(statement_rows(&options, PgSinkMode::Upsert).is_err());
        assert!(statement_rows(&options, PgSinkMode::Transactional).is_err());
    }
}
