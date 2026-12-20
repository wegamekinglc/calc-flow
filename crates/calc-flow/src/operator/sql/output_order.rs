use super::{
    Arc, ExecutionProps, LogicalPlan, MemoryReservation, PhysicalExpr, RecordBatch, Result,
    SchemaRef, StreamOperatorContext, checked_bytes, create_physical_expr, df_error,
    ensure_reservation,
};
use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion::{
    arrow::{
        array::{Array, GenericStringArray, OffsetSizeTrait, UInt32Array},
        compute::{
            SortColumn, SortOptions, concat, concat_batches, interleave, lexsort_to_indices, take,
        },
        datatypes::DataType,
    },
    logical_expr::{FetchType, Projection, SkipType, Sort},
};

use crate::{
    CalcFlowError,
    runtime::streaming::morsel_pool::{ManagedMorsel, MorselCost, MorselLease, execute_managed},
};

use super::native_expression::{NativeAggregateInput, describe_input, expression_work};

#[cfg(test)]
#[path = "output_order/tests.rs"]
mod tests;

struct Shape<'a> {
    projection: &'a Projection,
    sort: Option<&'a Sort>,
    skip: usize,
    fetch: Option<usize>,
    limited: bool,
}

fn shape(mut plan: &LogicalPlan) -> Option<Shape<'_>> {
    let mut skip = 0;
    let mut fetch = None;
    let mut limited = false;
    if let LogicalPlan::Limit(limit) = plan {
        let SkipType::Literal(value) = limit.get_skip_type().ok()? else {
            return None;
        };
        let FetchType::Literal(count) = limit.get_fetch_type().ok()? else {
            return None;
        };
        skip = value;
        fetch = count;
        limited = true;
        plan = &limit.input;
    }
    let sort = if let LogicalPlan::Sort(sort) = plan {
        plan = &sort.input;
        Some(sort)
    } else {
        None
    };
    let LogicalPlan::Projection(projection) = plan else {
        return None;
    };
    Some(Shape {
        projection,
        sort,
        skip,
        fetch,
        limited,
    })
}

pub(super) fn projection(plan: &LogicalPlan) -> Option<&Projection> {
    shape(plan).map(|shape| shape.projection)
}

pub(super) fn work_nodes(plan: &LogicalPlan) -> Option<usize> {
    let shape = shape(plan)?;
    shape.sort.into_iter().flat_map(|sort| &sort.expr).try_fold(
        usize::from(shape.limited),
        |total, expression| {
            total.checked_add(expression_work(&expression.expr, &shape.projection.schema)?)
        },
    )
}

#[derive(Clone)]
struct Key {
    expression: Arc<dyn PhysicalExpr>,
    options: SortOptions,
}

pub(super) struct OutputOrder {
    keys: Vec<Key>,
    skip: usize,
    fetch: Option<usize>,
}

pub(super) enum OrderPlan {
    Identity,
    Ordered(OutputOrder),
}

pub(in crate::operator::sql) struct OrderDescriptor {
    pub keys: Vec<(NativeAggregateInput, bool, bool)>,
    pub skip: usize,
    pub fetch: Option<usize>,
}

impl OutputOrder {
    pub(super) fn project_after_limit(&self) -> bool {
        self.keys.is_empty()
    }

    pub(super) fn bind(plan: &LogicalPlan, _name: &str) -> Option<OrderPlan> {
        let shape = shape(plan)?;
        if !shape.limited && shape.sort.is_none() {
            return Some(OrderPlan::Identity);
        }
        let props = ExecutionProps::new();
        let keys = shape
            .sort
            .into_iter()
            .flat_map(|sort| &sort.expr)
            .map(|sort| {
                expression_work(&sort.expr, &shape.projection.schema)?;
                Some(Key {
                    expression: create_physical_expr(
                        &sort.expr,
                        &shape.projection.schema,
                        &props,
                        &PhysicalPlanningContext::default(),
                    )
                    .ok()?,
                    options: SortOptions {
                        descending: !sort.asc,
                        nulls_first: sort.nulls_first,
                    },
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let sort_fetch = shape
            .sort
            .and_then(|sort| sort.fetch)
            .map(|fetch| fetch.saturating_sub(shape.skip));
        let fetch = match (shape.fetch, sort_fetch) {
            (Some(outer), Some(inner)) => Some(outer.min(inner)),
            (Some(fetch), None) | (None, Some(fetch)) => Some(fetch),
            (None, None) => None,
        };
        Some(OrderPlan::Ordered(Self {
            keys,
            skip: shape.skip,
            fetch,
        }))
    }

    pub(super) fn descriptor(&self, schema: &SchemaRef, name: &str) -> Result<OrderDescriptor> {
        let keys = self
            .keys
            .iter()
            .map(|key| {
                Ok((
                    describe_input(key.expression.as_ref(), schema, 0, name)?,
                    key.options.descending,
                    key.options.nulls_first,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(OrderDescriptor {
            keys,
            skip: self.skip,
            fetch: self.fetch,
        })
    }

    pub(super) async fn apply(
        &self,
        records: Vec<RecordBatch>,
        reservation: &MemoryReservation,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Vec<RecordBatch>> {
        if self.keys.is_empty() {
            return Ok(clip(records, self.skip, self.fetch));
        }
        let credit = self.reserve_sort(&records, reservation, name)?;
        let schema = records
            .first()
            .ok_or_else(|| df_error(name, "SQL ordered snapshot is absent"))?
            .schema();
        let work = SortWork {
            records,
            keys: self.keys.clone(),
            schema,
            skip: self.skip,
            fetch: self.fetch,
            name: name.to_owned(),
            credit,
        };
        self.execute_sort(work, context, name).await
    }

    async fn execute_sort(
        &self,
        work: SortWork,
        context: &StreamOperatorContext<'_>,
        name: &str,
    ) -> Result<Vec<RecordBatch>> {
        let cost = MorselCost {
            rows: work.records.iter().map(RecordBatch::num_rows).sum(),
            scratch_bytes: 0,
            output_bytes: work.credit.size(),
        };
        let output = execute_managed(
            context.job(),
            name,
            context.task_id(),
            ManagedMorsel::new(work, cost, SortWork::run),
            |error| match error {
                CalcFlowError::InvalidArgument { ref field, .. }
                    if matches!(
                        field.as_str(),
                        "morsel.rows" | "morsel.bytes" | "morsel.count"
                    ) =>
                {
                    df_error(name, error)
                }
                error => error,
            },
        )
        .await?;
        context.check_cancelled()?;
        Ok(output.records)
    }
    fn reserve_sort(
        &self,
        records: &[RecordBatch],
        reservation: &MemoryReservation,
        name: &str,
    ) -> Result<MemoryReservation> {
        let width = checked_bytes(0, [(self.keys.len(), 256)], name)?;
        let bytes = records.iter().try_fold(8192, |bytes, record| {
            checked_bytes(
                bytes,
                [
                    (record.get_array_memory_size(), 4),
                    (record.num_rows(), width),
                    (1, 512),
                ],
                name,
            )
        })?;
        let credit = reservation.new_empty();
        ensure_reservation(&credit, bytes, name)?;
        Ok(credit)
    }
}

fn clip(records: Vec<RecordBatch>, mut skip: usize, fetch: Option<usize>) -> Vec<RecordBatch> {
    let mut left = fetch.unwrap_or(usize::MAX);
    records
        .into_iter()
        .filter_map(|record| {
            let start = skip.min(record.num_rows());
            skip -= start;
            let count = left.min(record.num_rows() - start);
            left -= count;
            (count != 0).then(|| record.slice(start, count))
        })
        .collect()
}

struct SortWork {
    records: Vec<RecordBatch>,
    keys: Vec<Key>,
    schema: SchemaRef,
    skip: usize,
    fetch: Option<usize>,
    name: String,
    credit: MemoryReservation,
}

struct SortOutput {
    records: Vec<RecordBatch>,
    _credit: MemoryReservation,
}

impl SortWork {
    fn run(self, lease: &MorselLease) -> Result<SortOutput> {
        lease.check()?;
        let columns = if let Some(index) = self.topk_key() {
            self.topk_columns(index, lease)?
        } else {
            let input = concat_batches(&self.schema, &self.records)
                .map_err(|error| df_error(&self.name, error))?;
            let keys = self.sort_keys(&input, lease)?;
            let indices = self.sorted_indices(&keys)?;
            self.sorted_columns(&input, &indices, lease)?
        };
        lease.check()?;
        let records = vec![
            RecordBatch::try_new(self.schema, columns)
                .map_err(|error| df_error(&self.name, error))?,
        ];
        Ok(SortOutput {
            records,
            _credit: self.credit,
        })
    }
}

impl SortWork {
    fn sorted_indices(&self, keys: &[SortColumn]) -> Result<UInt32Array> {
        let limit = self.fetch.map(|fetch| self.skip.saturating_add(fetch));
        let indices =
            lexsort_to_indices(keys, limit).map_err(|error| df_error(&self.name, error))?;
        let start = self.skip.min(indices.len());
        Ok(indices.slice(start, indices.len() - start))
    }

    fn sort_keys(&self, input: &RecordBatch, lease: &MorselLease) -> Result<Vec<SortColumn>> {
        self.keys
            .iter()
            .map(|key| {
                lease.check()?;
                let values = key
                    .expression
                    .evaluate(input)
                    .and_then(|value| value.into_array(input.num_rows()))
                    .map_err(|error| df_error(&self.name, error))?;
                Ok(SortColumn {
                    values,
                    options: Some(key.options),
                })
            })
            .collect::<Result<Vec<_>>>()
    }

    fn sorted_columns(
        &self,
        input: &RecordBatch,
        indices: &UInt32Array,
        lease: &MorselLease,
    ) -> Result<Vec<datafusion::arrow::array::ArrayRef>> {
        input
            .columns()
            .iter()
            .map(|column| {
                lease.check()?;
                take(column.as_ref(), indices, None).map_err(|error| df_error(&self.name, error))
            })
            .collect::<Result<Vec<_>>>()
    }
}

impl SortWork {
    fn topk_key(&self) -> Option<usize> {
        let limit = self.skip.checked_add(self.fetch?)?;
        let index = self.direct_primitive_key()?;
        // For narrow payloads the position pairs alone could exceed the
        // savings from avoiding concatenation.
        let has_strings = self
            .schema
            .fields()
            .iter()
            .any(|field| matches!(field.data_type(), DataType::Utf8 | DataType::LargeUtf8));
        if !has_strings || !self.small_prefix(limit) {
            return None;
        }
        self.schema
            .fields()
            .iter()
            .enumerate()
            .all(|(i, field)| i == index || self.can_interleave(i, field.data_type()))
            .then_some(index)
    }

    fn direct_primitive_key(&self) -> Option<usize> {
        let [key] = self.keys.as_slice() else {
            return None;
        };
        let index = key.expression.downcast_ref::<super::Column>()?.index();
        let field = self.schema.fields().get(index)?;
        field.data_type().is_primitive().then_some(index)
    }

    fn small_prefix(&self, limit: usize) -> bool {
        if self.records.len() < 2 || self.schema.fields().len() < 2 {
            return false;
        }
        let rows = self.records.iter().try_fold(0_usize, |rows, record| {
            if record.schema_ref() != &self.schema {
                return None;
            }
            rows.checked_add(record.num_rows())
        });
        // Keep the extra batch lookups to a small fraction of the sort input.
        rows.is_some_and(|rows| u32::try_from(rows).is_ok() && limit <= rows / 10)
    }

    fn can_interleave(&self, index: usize, data_type: &DataType) -> bool {
        // Interleave can retain bytes behind nulls that take would drop.
        if self
            .records
            .iter()
            .any(|r| r.column(index).null_count() != 0)
        {
            return false;
        }
        match data_type {
            DataType::Utf8 => self.offsets_fit::<i32>(index),
            DataType::LargeUtf8 => self.offsets_fit::<i64>(index),
            _ => data_type.is_primitive() || *data_type == DataType::Boolean,
        }
    }

    // Preserve any offset overflow error that concatenating the full payload would report.
    fn offsets_fit<O: OffsetSizeTrait>(&self, index: usize) -> bool {
        self.records
            .iter()
            .try_fold(0_usize, |bytes, record| {
                let array = record
                    .column(index)
                    .as_any()
                    .downcast_ref::<GenericStringArray<O>>()?;
                let offsets = array.value_offsets();
                bytes.checked_add(offsets[array.len()].as_usize() - offsets[0].as_usize())
            })
            .and_then(O::from_usize)
            .is_some()
    }

    fn column_parts(&self, index: usize) -> Vec<&dyn Array> {
        self.records
            .iter()
            .map(|record| record.column(index).as_ref())
            .collect()
    }

    fn topk_columns(
        &self,
        index: usize,
        lease: &MorselLease,
    ) -> Result<Vec<datafusion::arrow::array::ArrayRef>> {
        let key = SortColumn {
            values: concat(&self.column_parts(index))
                .map_err(|error| df_error(&self.name, error))?,
            options: Some(self.keys[0].options),
        };
        lease.check()?;
        let indices = self.sorted_indices(std::slice::from_ref(&key))?;
        let positions = self.row_positions(&indices);
        (0..self.schema.fields().len())
            .map(|i| {
                lease.check()?;
                let output = if i == index {
                    take(key.values.as_ref(), &indices, None)
                } else {
                    interleave(&self.column_parts(i), &positions)
                };
                output.map_err(|error| df_error(&self.name, error))
            })
            .collect()
    }

    fn row_positions(&self, indices: &UInt32Array) -> Vec<(usize, usize)> {
        let mut next = 0;
        let starts = self
            .records
            .iter()
            .map(|record| {
                let start = next;
                next += record.num_rows();
                start
            })
            .collect::<Vec<_>>();
        indices
            .values()
            .iter()
            .map(|&index| {
                let row = index as usize;
                // The last matching start skips any empty batches at this boundary.
                let batch = starts.partition_point(|&start| start <= row) - 1;
                (batch, row - starts[batch])
            })
            .collect()
    }
}
