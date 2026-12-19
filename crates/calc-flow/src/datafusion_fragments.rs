//! Read-only join inputs that project each fragment before building the scan.
use super::{Batch, ValidatedQuery};
use crate::TableBatch;
use datafusion::{
    arrow::{
        datatypes::SchemaRef,
        record_batch::{RecordBatch, RecordBatchOptions},
    },
    catalog::{Session, TableProvider},
    datasource::memory::{DataSourceExec, MemorySourceConfig},
    error::Result,
    logical_expr::{Expr, TableType},
    physical_plan::ExecutionPlan,
    sql::sqlparser::ast::{SetExpr, Statement},
};
use std::{collections::BTreeMap, sync::Arc};

pub(super) fn direct_join(query: &ValidatedQuery, tables: &BTreeMap<String, Batch>) -> bool {
    if tables.len() < 2 {
        return false;
    }
    let Some(Statement::Query(query)) = query.sql_statement() else {
        return false;
    };
    let SetExpr::Select(select) = query.body.as_ref() else {
        return false;
    };
    select.from.iter().any(|source| !source.joins.is_empty())
        && tables.values().any(|batch| {
            batch
                .table_payload()
                .is_ok_and(|table| table.batches().len() > 1)
        })
}

#[derive(Debug)]
pub(super) struct FragmentedInput(pub(super) TableBatch);

#[async_trait::async_trait]
impl TableProvider for FragmentedInput {
    fn schema(&self) -> SchemaRef {
        Arc::clone(self.0.schema())
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (schema, records) = self.project(projection)?;
        if state.config_options().explain.show_sizes {
            return Ok(MemorySourceConfig::try_new_from_batches(schema, records)?);
        }
        let source = MemorySourceConfig::try_new(&[records], schema, None)?.with_show_sizes(false);
        Ok(DataSourceExec::from_data_source(source))
    }
}

impl FragmentedInput {
    fn project(&self, projection: Option<&[usize]>) -> Result<(SchemaRef, Vec<RecordBatch>)> {
        let Some(indices) = projection else {
            return Ok((self.schema(), self.0.batches().to_vec()));
        };
        // Validate the ordinals once. All fragments have this exact schema.
        let schema = Arc::new(self.0.schema().project(indices)?);
        let records = self
            .0
            .batches()
            .iter()
            .map(|record| {
                let columns = indices
                    .iter()
                    .map(|&i| Arc::clone(record.column(i)))
                    .collect();
                // The original batch can legally alias fields within nested arrays.
                let options = RecordBatchOptions::new()
                    .with_match_field_names(false)
                    .with_row_count(Some(record.num_rows()));
                RecordBatch::try_new_with_options(Arc::clone(&schema), columns, &options)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok((schema, records))
    }
}
