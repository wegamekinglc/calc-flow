//! Owned sort work never captures raw ingress or caller schema owners.
use super::{
    BoundedOrderOperator, SortKey, SortTies, gather, owned, parallel_sort, workspace_bound,
};
use crate::Batch;
use crate::runtime::streaming::{
    morsel_pool::{ManagedMorsel, MorselCost, MorselLease, execute_managed},
    stop::GatherStop,
};
use crate::{Result, RunContext, StreamOperatorContext};
#[cfg(test)]
use datafusion::arrow::compute::{
    LexicographicalComparator, SortColumn, SortOptions, lexsort_to_indices,
};
use datafusion::{
    arrow::record_batch::RecordBatch,
    execution::memory_pool::{MemoryPool, MemoryReservation},
};
use std::sync::Arc;

pub(super) struct FinalWork {
    history: owned::OwnedBatch,
    by: Vec<SortKey>,
    ties: SortTies,
    offset: u64,
    fetch: Option<u64>,
    columns: Vec<String>,
    analytic: Option<crate::operator::over::Declaration>,
    threads: usize,
    pool: Arc<dyn MemoryPool>,
    _workspace: MemoryReservation,
    _declaration: Arc<MemoryReservation>,
    control: Option<MemoryReservation>,
}

struct FinalOutput {
    batch: owned::OwnedBatch,
    _control: MemoryReservation,
}
impl FinalWork {
    fn sort_and_gather(
        &self,
        table: &crate::TableBatch,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<RecordBatch> {
        let start = usize::try_from(self.offset).map_err(owned::error)?;
        let fetch = self
            .fetch
            .map(|k| usize::try_from(k).map_err(owned::error))
            .transpose()?;
        let keys = parallel_sort::resolve_keys(table.schema(), &self.by, &self.ties);
        let locs = parallel_sort::sort_multi_batch_locs(
            table.batches(),
            &keys,
            start,
            fetch,
            self.threads,
            check,
        )?;
        let input_cols: Vec<usize> = (0..table.schema().fields().len()).collect();
        let fresh_schema = owned::fresh_schema(table.schema());
        gather::gather_batch_parallel(
            table.batches(),
            &input_cols,
            &fresh_schema,
            &locs,
            self.threads,
            check,
        )
    }

    fn execute(&self, check: &(dyn Fn() -> Result<()> + Sync)) -> Result<owned::OwnedBatch> {
        let pool: Arc<dyn MemoryPool> = self.pool.clone();
        check()?;
        let table = self.history.batch.table_payload()?;
        let sorted = self.sort_and_gather(table, check)?;
        let batch = match &self.analytic {
            Some(declaration) => {
                crate::operator::over::evaluate_record(sorted, declaration, self.threads, check)?
            }
            None => Batch::table(vec![sorted], crate::BatchMetadata::default())?,
        };
        owned::adopt_detached(batch, &self.columns, &pool, check)
    }
    #[cfg(test)]
    fn sorted_indices(&self, input: &RecordBatch) -> Result<datafusion::arrow::array::UInt32Array> {
        let mut keys = self
            .by
            .iter()
            .map(|key| SortColumn {
                values: input.column_by_name(key.column()).unwrap().clone(),
                options: Some(SortOptions {
                    descending: key.direction() == crate::SortDirection::Descending,
                    nulls_first: key.nulls() == crate::NullPlacement::First,
                }),
            })
            .collect::<Vec<_>>();
        if let SortTies::Sequence { columns } = &self.ties {
            keys.extend(columns.iter().map(|name| SortColumn {
                values: input.column_by_name(name).unwrap().clone(),
                options: Some(SortOptions {
                    descending: false,
                    nulls_first: false,
                }),
            }));
        }
        let n = input.num_rows();
        let start = usize::try_from(self.offset).map_err(owned::error)?.min(n);
        let count = self
            .fetch
            .map_or(n - start, |k| usize::try_from(k).unwrap().min(n - start));
        let end = start + count;
        let limit = if self.fetch.is_some() {
            small_top_k_limit(&keys, n, end)?
        } else {
            None
        };
        let indices = lexsort_to_indices(&keys, limit).map_err(owned::error)?;
        Ok(indices.slice(start, count))
    }
}
impl FinalWork {
    fn run(self, stop: &GatherStop) -> Result<owned::OwnedBatch> {
        self.execute(&|| stop.check())
    }

    fn run_morsel(self, lease: &MorselLease) -> Result<FinalOutput> {
        let batch = self.execute(&|| lease.check())?;
        Ok(FinalOutput {
            batch,
            _control: self.control.expect("stream final work has control credit"),
        })
    }
}
impl BoundedOrderOperator {
    pub(super) fn final_work(
        &self,
        history: owned::OwnedBatch,
        pool: Arc<dyn MemoryPool>,
        declaration: Arc<MemoryReservation>,
    ) -> Result<FinalWork> {
        let base = workspace_bound(&history, self.by.len() + self.columns.len())?;
        let extra = self
            .analytic
            .as_ref()
            .map(|d| crate::operator::over::workspace_bound(&history, d))
            .transpose()?
            .unwrap_or(0);
        let workspace = owned::reserve(&pool, owned::add(base, extra)?, "sort workspace/output")?;
        let threads = match self.config.parallelism_mode {
            crate::DataFusionParallelismMode::Fixed => self.config.target_partitions.max(1),
            _ => self.config.max_partitions.max(1),
        };
        Ok(FinalWork {
            history,
            by: self.by.clone(),
            ties: self.spec.ties().clone(),
            offset: self.spec.offset(),
            fetch: self.fetch,
            columns: self.output[0]
                .schema()
                .unwrap()
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect(),
            analytic: self.analytic.clone(),
            threads,
            pool,
            _workspace: workspace,
            _declaration: declaration,
            control: None,
        })
    }
    fn work_failure(&self, error: crate::CalcFlowError) -> crate::CalcFlowError {
        let budget = matches!(
            &error,
            crate::CalcFlowError::InvalidArgument { field, .. }
                if matches!(field.as_str(), "morsel.rows" | "morsel.bytes" | "morsel.count")
        );
        if !budget {
            return error;
        }
        if self.is_over() {
            crate::CalcFlowError::OperatorReason {
                node_id: self.name.to_string(),
                reason_code: crate::StreamingFailureReason::StateBudgetExceeded,
                message: format!(
                    "state_budget_exceeded: copy_visible_v2 analytic worker morsel admission; required allocation rejected, limit={} bytes: {error}",
                    self.spec.state_budget().max_bytes()
                ),
            }
        } else {
            owned::error("sort worker admission exceeds runtime budget")
        }
    }
    pub(super) async fn finalize_finite(
        &self,
        history: owned::OwnedBatch,
        pool: Arc<dyn MemoryPool>,
        declaration: Arc<MemoryReservation>,
        run: &RunContext,
    ) -> Result<owned::OwnedBatch> {
        run.check_cancelled()?;
        let work = self.final_work(history, pool, declaration)?;
        let stop = GatherStop::from_run(run);
        let output = tokio::task::spawn_blocking(move || work.run(&stop))
            .await
            .map_err(|e| crate::CalcFlowError::Internal {
                message: format!("bounded ordering worker: {e}"),
            })??;
        run.check_cancelled()?;
        Ok(output)
    }
    pub(super) async fn finalize_stream(
        &self,
        history: owned::OwnedBatch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<owned::OwnedBatch> {
        context.check_cancelled()?;
        let mut work = self.final_work(history, self.pool.clone(), self.declaration.clone())?;
        let role = if self.is_over() {
            "analytic worker control"
        } else {
            "sort worker control"
        };
        let credit = owned::reserve(&work.pool, 1024, role)?;
        let cost = MorselCost {
            rows: work
                .history
                .batch
                .table_payload()?
                .batches()
                .iter()
                .map(RecordBatch::num_rows)
                .sum(),
            scratch_bytes: 0,
            output_bytes: credit.size(),
        };
        work.control = Some(credit);
        let output = execute_managed(
            context.job(),
            &self.name,
            context.task_id(),
            ManagedMorsel::new(work, cost, FinalWork::run_morsel),
            |error| self.work_failure(error),
        )
        .await?;
        context.check_cancelled()?;
        Ok(output.batch)
    }
}

#[cfg(test)]
fn small_top_k_limit(keys: &[SortColumn], rows: usize, end: usize) -> Result<Option<usize>> {
    // Use Arrow's bounded heap only for a small prefix with multiple sort keys.
    if keys.len() < 2 || end == 0 || end > 64.min(rows / 10) {
        return Ok(None);
    }

    // An existing descending run is cheap for the full sort. Avoid making each
    // row replace the heap root when even the first 16 comparisons go backwards.
    let compare = LexicographicalComparator::try_new(keys).map_err(owned::error)?;
    let reverse = (1..rows.min(17)).all(|row| compare.compare(row, row - 1).is_lt());
    Ok((!reverse).then_some(end))
}

pub(super) fn validate_string_capacity(
    dtype: &datafusion::arrow::datatypes::DataType,
    bytes: usize,
) -> Result<()> {
    use datafusion::arrow::datatypes::DataType;
    let limit = match dtype {
        DataType::Utf8 => 2_147_483_647_u64,
        DataType::LargeUtf8 => i64::MAX.unsigned_abs(),
        _ => return Ok(()),
    };
    if !u64::try_from(bytes).is_ok_and(|value| value <= limit) {
        return Err(crate::dataframe::invalid(
            "sort.workspace.string_capacity",
            "input_normalization_unsupported",
            "concatenated string offsets exceed their checked capacity",
        ));
    }
    Ok(())
}
pub(super) fn validate_concat(history: &owned::OwnedBatch) -> Result<()> {
    use datafusion::arrow::{
        array::{LargeStringArray, StringArray},
        datatypes::DataType,
    };
    let table = history.batch.table_payload()?;
    for (index, field) in table.schema().fields().iter().enumerate() {
        let dtype = field.data_type();
        if !matches!(dtype, DataType::Utf8 | DataType::LargeUtf8) {
            continue;
        }
        let bytes = table.batches().iter().try_fold(0, |total, record| {
            let array = record.column(index);
            let length = if dtype == &DataType::Utf8 {
                array
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap()
                    .value_data()
                    .len()
            } else {
                array
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .unwrap()
                    .value_data()
                    .len()
            };
            owned::add(total, length)
        })?;
        validate_string_capacity(dtype, bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BoundedOrderOperator, NullPlacement, SortDirection, SortSpec, StateBudget};
    use datafusion::arrow::{
        array::{Int64Array, UInt64Array},
        datatypes::{DataType, Field, Schema},
    };

    #[test]
    fn test_small_top_k_uses_bounded_sort_indices_after_offset() {
        const ROWS: usize = 32_768;
        const OFFSET: usize = 7;
        const FETCH: usize = 19;
        let schema = Arc::new(Schema::new(vec![
            Field::new("score", DataType::Int64, true),
            Field::new("sequence", DataType::UInt64, false),
        ]));
        let scores = (0..ROWS)
            .map(|row| (row % 13 != 0).then(|| i64::try_from((row * 89) % 71).unwrap()))
            .collect::<Vec<_>>();
        let sequence = (0..u64::try_from(ROWS).unwrap()).rev().collect::<Vec<_>>();
        let record = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(scores.clone())),
                Arc::new(UInt64Array::from(sequence.clone())),
            ],
        )
        .unwrap();
        let mut expected = (0..ROWS).collect::<Vec<_>>();
        expected.sort_by_key(|row| (scores[*row].is_none(), scores[*row], sequence[*row]));
        let operator = BoundedOrderOperator::new(
            "order",
            schema,
            vec![SortKey::new("score", SortDirection::Ascending, NullPlacement::Last).unwrap()],
            Some(u64::try_from(FETCH).unwrap()),
            SortSpec::bounded_source(
                StateBudget::new(u64::try_from(ROWS).unwrap(), 64 << 20).unwrap(),
            )
            .unwrap()
            .with_sequence_by(vec!["sequence".into()])
            .unwrap()
            .with_offset(u64::try_from(OFFSET).unwrap())
            .unwrap(),
        )
        .unwrap();
        let pool: Arc<dyn MemoryPool> = operator.pool.clone();
        let input = Batch::table(vec![record.clone()], crate::BatchMetadata::default()).unwrap();
        let history = owned::normalize(&input, &operator.columns, &pool, None, &|| Ok(())).unwrap();
        let work = operator
            .final_work(history, pool, operator.declaration.clone())
            .unwrap();

        let used = allocation_counter::measure(|| {
            let actual = work.sorted_indices(&record).unwrap();
            assert_eq!(actual.len(), FETCH);
            for (actual, expected) in actual
                .values()
                .iter()
                .zip(&expected[OFFSET..OFFSET + FETCH])
            {
                assert_eq!(usize::try_from(*actual).unwrap(), *expected);
            }
        });
        assert!(
            used.bytes_total < 16_384,
            "bounded top-k allocated {} bytes for {FETCH} matches",
            used.bytes_total
        );
    }

    #[test]
    fn test_reverse_top_k_keeps_the_full_sort_at_the_heap_limit() {
        let mut keys = [
            SortColumn {
                values: Arc::new(Int64Array::from_iter_values((0..1024).map(|row| row / 64))),
                options: Some(SortOptions {
                    descending: true,
                    nulls_first: false,
                }),
            },
            SortColumn {
                values: Arc::new(UInt64Array::from_iter_values((0..1024).rev())),
                options: None,
            },
        ];
        assert_eq!(small_top_k_limit(&keys, 1024, 64).unwrap(), None);
        keys[0].options = None;
        keys[1].values = Arc::new(UInt64Array::from_iter_values(0..1024));
        assert_eq!(small_top_k_limit(&keys, 1024, 64).unwrap(), Some(64));
        assert_eq!(small_top_k_limit(&keys, 1024, 65).unwrap(), None);
    }
}
