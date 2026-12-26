use super::{BoundedOrderOperator, SortTies, owned, workspace_bound};
use crate::{Result, dataframe::invalid};
use datafusion::{
    arrow::{
        array::{Array, PrimitiveArray},
        compute::{
            LexicographicalComparator, SortColumn, SortOptions, concat_batches, lexsort_to_indices,
        },
        datatypes::{ArrowPrimitiveType, DataType, Field, Int64Type, SchemaRef, UInt64Type},
    },
    execution::memory_pool::{MemoryPool, MemoryReservation},
};
use std::sync::Arc;

#[cfg(test)]
thread_local! {
    pub(super) static SEQUENCE_SORTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Clone, Copy)]
pub(super) enum SequenceFrontier {
    Disabled,
    Signed(Option<i64>),
    Unsigned(Option<u64>),
}

impl SequenceFrontier {
    pub(super) fn for_stream(operator: &BoundedOrderOperator) -> Self {
        let SortTies::Sequence { columns } = operator.spec.ties() else {
            return Self::Disabled;
        };
        let [column] = columns.as_slice() else {
            return Self::Disabled;
        };
        let schema = operator.input[0].schema().unwrap();
        match schema.field_with_name(column).map(Field::data_type) {
            Ok(DataType::Int64) => Self::Signed(None),
            Ok(DataType::UInt64) => Self::Unsigned(None),
            _ => Self::Disabled,
        }
    }

    fn prove_tail(
        self,
        history: &[Arc<owned::OwnedBatch>],
        columns: &[String],
        rows: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Option<Self>> {
        let ([column], Some(tail)) = (columns, history.last()) else {
            return Ok(None);
        };
        if u32::try_from(rows).is_err() {
            return Ok(None);
        }
        match self {
            Self::Disabled => Ok(None),
            Self::Signed(last) => {
                scan_monotone::<Int64Type>(tail, column, last, Self::Signed, check)
            }
            Self::Unsigned(last) => {
                scan_monotone::<UInt64Type>(tail, column, last, Self::Unsigned, check)
            }
        }
    }
}

fn scan_monotone<T: ArrowPrimitiveType>(
    tail: &owned::OwnedBatch,
    column: &str,
    mut last: Option<T::Native>,
    finish: impl FnOnce(Option<T::Native>) -> SequenceFrontier,
    check: &dyn Fn() -> Result<()>,
) -> Result<Option<SequenceFrontier>>
where
    T::Native: Ord,
{
    for record in tail.batch.table_payload()?.batches() {
        let Some(values) = record
            .column_by_name(column)
            .and_then(|array| array.as_any().downcast_ref::<PrimitiveArray<T>>())
            .filter(|values| values.null_count() == 0)
        else {
            return Ok(None);
        };
        for (row, value) in values.values().iter().copied().enumerate() {
            owned::check_row(row, check)?;
            if last.is_some_and(|previous| value <= previous) {
                return Ok(None);
            }
            last = Some(value);
        }
    }
    check().map(|()| Some(finish(last)))
}

pub(super) fn validate_schema(
    schema: &SchemaRef,
    by: &[super::SortKey],
    spec: &super::SortSpec,
) -> Result<()> {
    let SortTies::Sequence { columns } = spec.ties() else {
        return Ok(());
    };
    for (i, name) in columns.iter().enumerate() {
        let path = format!("sort.spec.ties.columns[{i}]");
        let field = schema.field_with_name(name).map_err(|_| {
            invalid(
                &path,
                "unresolved_type",
                "sequence requires an existing input field",
            )
        })?;
        if by.iter().any(|key| key.column() == name) {
            return Err(invalid(
                &path,
                "duplicate_name",
                "sequence must not overlap primary sort keys",
            ));
        }
        if field.is_nullable() {
            return Err(invalid(
                &path,
                "ordering_required",
                "sequence requires non-NULL fields, unique over the whole H",
            ));
        }
        if !matches!(
            field.data_type(),
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Utf8
                | DataType::LargeUtf8
        ) {
            return Err(invalid(
                &path,
                "unsupported_type",
                "sequence requires integer or Utf8/LargeUtf8 fields",
            ));
        }
    }
    Ok(())
}
impl BoundedOrderOperator {
    pub(super) fn validate_sequence(
        &self,
        history: &owned::OwnedBatch,
        pool: &Arc<dyn MemoryPool>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        let SortTies::Sequence { columns } = self.spec.ties() else {
            return Ok(());
        };
        let _credit = reserve_sequence_workspace(history, columns.len(), pool)?;
        check()?;
        validate_combined_sequence(history, columns, check)
    }
    pub(super) fn validate_candidate(
        &self,
        history: &[Arc<owned::OwnedBatch>],
        frontier: SequenceFrontier,
        pool: &Arc<dyn MemoryPool>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<SequenceFrontier> {
        let SortTies::Sequence { columns } = self.spec.ties() else {
            return Ok(SequenceFrontier::Disabled);
        };
        let combined = owned::combine(
            history,
            self.input[0].schema().unwrap(),
            &self.columns,
            pool,
            check,
        )?;
        let _credit = reserve_sequence_workspace(&combined, columns.len(), pool)?;
        check()?;
        // A strictly increasing tail above the committed frontier cannot duplicate history.
        if let Some(next) =
            frontier.prove_tail(history, columns, combined.batch.num_rows(), check)?
        {
            return Ok(next);
        }
        validate_combined_sequence(&combined, columns, check)?;
        Ok(SequenceFrontier::Disabled)
    }
}

fn reserve_sequence_workspace(
    history: &owned::OwnedBatch,
    keys: usize,
    pool: &Arc<dyn MemoryPool>,
) -> Result<MemoryReservation> {
    owned::reserve(
        pool,
        workspace_bound(history, keys)?,
        "sequence validation workspace",
    )
}

fn validate_combined_sequence(
    history: &owned::OwnedBatch,
    columns: &[String],
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    let table = history.batch.table_payload()?;
    if let [col_name] = columns
        && let Some(res) = try_validate_single_sequence_fast(table.batches(), col_name, check)
    {
        return res;
    }
    let input = concat_batches(table.schema(), table.batches()).map_err(owned::error)?;
    let keys = sequence_keys(&input, columns)?;
    validate_unique(&keys, check)
}

fn try_validate_single_sequence_fast(
    batches: &[datafusion::arrow::record_batch::RecordBatch],
    col_name: &str,
    check: &dyn Fn() -> Result<()>,
) -> Option<Result<()>> {
    let first = batches.first()?;
    let idx = first.schema().index_of(col_name).ok()?;
    match first.column(idx).data_type() {
        DataType::Int64 => Some(check_unique_int::<Int64Type>(batches, idx, check)),
        DataType::UInt64 => Some(check_unique_int::<UInt64Type>(batches, idx, check)),
        _ => None,
    }
}

fn check_unique_int<T: ArrowPrimitiveType>(
    batches: &[datafusion::arrow::record_batch::RecordBatch],
    idx: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<()>
where
    T::Native: Eq + std::hash::Hash + Copy + Ord,
{
    #[cfg(test)]
    SEQUENCE_SORTS.set(SEQUENCE_SORTS.get() + 1);
    let total_rows: usize = batches
        .iter()
        .map(datafusion::arrow::record_batch::RecordBatch::num_rows)
        .sum();
    // Fast O(N) strictly-increasing check (zero hash allocations when ordered!).
    if check_strictly_increasing_all::<T>(batches, idx, check)? {
        return Ok(());
    }
    let mut seen: hashbrown::HashSet<T::Native, ahash::RandomState> =
        hashbrown::HashSet::with_capacity_and_hasher(total_rows, ahash::RandomState::default());
    for batch in batches {
        let arr = batch
            .column(idx)
            .as_any()
            .downcast_ref::<PrimitiveArray<T>>()
            .unwrap();
        insert_unique_int_array(arr, &mut seen, check)?;
    }
    check()
}

fn insert_unique_int_array<T: ArrowPrimitiveType>(
    arr: &PrimitiveArray<T>,
    seen: &mut hashbrown::HashSet<T::Native, ahash::RandomState>,
    check: &dyn Fn() -> Result<()>,
) -> Result<()>
where
    T::Native: Eq + std::hash::Hash + Copy,
{
    if arr.null_count() != 0 {
        return Err(invalid(
            "sort.spec.ties",
            "ordering_required",
            "sequence must be non-NULL and unique over the whole H",
        ));
    }
    for (row, &val) in arr.values().iter().enumerate() {
        owned::check_row(row, check)?;
        if !seen.insert(val) {
            return Err(invalid(
                "sort.spec.ties",
                "ordering_required",
                "sequence tuple must be unique over the whole H; candidate not committed",
            ));
        }
    }
    Ok(())
}

fn check_strictly_increasing_all<T: ArrowPrimitiveType>(
    batches: &[datafusion::arrow::record_batch::RecordBatch],
    idx: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<bool>
where
    T::Native: Ord + Copy,
{
    let mut prev: Option<T::Native> = None;
    for batch in batches {
        let arr = batch
            .column(idx)
            .as_any()
            .downcast_ref::<PrimitiveArray<T>>()
            .unwrap();
        if arr.null_count() != 0 {
            return Err(invalid(
                "sort.spec.ties",
                "ordering_required",
                "sequence must be non-NULL and unique over the whole H",
            ));
        }
        for (row, &val) in arr.values().iter().enumerate() {
            owned::check_row(row, check)?;
            if prev.is_some_and(|p| val <= p) {
                return Ok(false);
            }
            prev = Some(val);
        }
    }
    Ok(true)
}

fn sequence_keys(
    input: &datafusion::arrow::record_batch::RecordBatch,
    columns: &[String],
) -> Result<Vec<SortColumn>> {
    let mut keys = Vec::with_capacity(columns.len());
    for name in columns {
        let values = input.column_by_name(name).unwrap();
        if values.null_count() != 0 {
            return Err(invalid(
                "sort.spec.ties",
                "ordering_required",
                "sequence must be non-NULL and unique over the whole H",
            ));
        }
        keys.push(SortColumn {
            values: values.clone(),
            options: Some(SortOptions {
                descending: false,
                nulls_first: false,
            }),
        });
    }
    Ok(keys)
}
fn validate_unique(keys: &[SortColumn], check: &dyn Fn() -> Result<()>) -> Result<()> {
    #[cfg(test)]
    SEQUENCE_SORTS.set(SEQUENCE_SORTS.get() + 1);
    let indices = lexsort_to_indices(keys, None).map_err(owned::error)?;
    let compare = LexicographicalComparator::try_new(keys).map_err(owned::error)?;
    for pair in indices.values().windows(2) {
        owned::check_row(pair[0] as usize, check)?;
        if compare.compare(pair[0] as usize, pair[1] as usize).is_eq() {
            return Err(invalid(
                "sort.spec.ties",
                "ordering_required",
                "sequence tuple must be unique over the whole H; candidate not committed",
            ));
        }
    }
    check()
}
