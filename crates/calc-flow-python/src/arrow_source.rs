//! Materialized Arrow input: import once, then poll without the Python source bridge.

use calc_flow::{
    Batch, BatchMetadata, CalcFlowError, Cursor, EdgeBudget, JsonMap, NativeWatermarkCapability,
    ReplayPositioning, Result, SourceCapabilities, SourceDeliveryCapability, SourceEvent,
    SourceSchema, StreamSource,
};
use datafusion::arrow::{
    array::AsArray,
    compute::cast,
    datatypes::{
        DataType, Int64Type, SchemaRef, TimeUnit, TimestampMicrosecondType,
        TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType,
    },
    record_batch::RecordBatch,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::batch::PyBatch;

mod ticks;

/// A reusable immutable descriptor. Each runner owns an independent native cursor.
#[pyclass(name = "_ArrowSource", frozen, module = "calc_flow._native")]
pub(crate) struct PyArrowSource {
    batch: Batch,
    budget: EdgeBudget,
    ordered_column: Option<String>,
    ticks: Option<ticks::Cuts>,
}

#[pymethods]
impl PyArrowSource {
    #[new]
    #[pyo3(signature = (batch, max_rows, max_bytes, ordered_column=None))]
    fn new(
        batch: &Bound<'_, PyBatch>,
        max_rows: usize,
        max_bytes: usize,
        ordered_column: Option<String>,
    ) -> PyResult<Self> {
        let batch = batch.borrow().clone_inner()?;
        batch.table_payload().map_err(crate::error::to_py_err)?;
        let budget = EdgeBudget::new(max_rows, max_bytes).map_err(crate::error::to_py_err)?;
        Ok(Self {
            batch,
            budget,
            ordered_column,
            ticks: None,
        })
    }

    #[staticmethod]
    fn _complete_ticks(
        batch: &Bound<'_, PyBatch>,
        max_rows: usize,
        max_bytes: usize,
        event_time: &str,
    ) -> PyResult<Self> {
        let mut source = Self::new(batch, max_rows, max_bytes, None)?;
        let cuts = batch
            .py()
            .detach(|| ticks::plan(&source.batch, event_time, source.budget))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        source.ticks = Some(cuts);
        Ok(source)
    }
}

impl PyArrowSource {
    pub(crate) fn source(&self) -> Result<ArrowSource> {
        let table = self.batch.table_payload()?;
        Ok(ArrowSource {
            records: table.batches().to_vec().into_iter(),
            current: None,
            schema: table.schema().clone(),
            metadata: self.batch.metadata().clone(),
            budget: self.budget,
            ordered_column: self.ordered_column.clone(),
            last_time: None,
            position: 0,
            ticks: self.ticks.clone(),
            watermark: None,
        })
    }
}

pub(crate) struct ArrowSource {
    records: std::vec::IntoIter<RecordBatch>,
    current: Option<RecordBatch>,
    schema: SchemaRef,
    metadata: BatchMetadata,
    budget: EdgeBudget,
    ordered_column: Option<String>,
    last_time: Option<i64>,
    position: u128,
    ticks: Option<ticks::Cuts>,
    watermark: Option<calc_flow::EventTime>,
}

fn invalid(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}

fn check_nondecreasing(
    values: &[i64],
    previous: Option<i64>,
) -> std::result::Result<Option<i64>, &'static str> {
    if previous
        .zip(values.first().copied())
        .is_some_and(|(last, first)| last > first)
        || !values.is_sorted()
    {
        return Err(
            "expected nondecreasing event time; select an explicit watermark policy for out-of-order input",
        );
    }
    Ok(values.last().copied().or(previous))
}

fn last_ordered_time(
    batch: &Batch,
    column: &str,
    mut previous: Option<i64>,
) -> std::result::Result<Option<i64>, &'static str> {
    let table = batch.table_payload().map_err(|_| "expected table batch")?;
    let index = table
        .schema()
        .index_of(column)
        .map_err(|_| "missing event time column")?;
    let columns = table.batches().iter().map(|record| record.column(index));
    if columns.clone().any(|column| column.null_count() != 0) {
        return Err("expected non-null event time");
    }
    for column in columns {
        previous = match column.data_type() {
            DataType::Timestamp(TimeUnit::Microsecond, _) => check_nondecreasing(
                column.as_primitive::<TimestampMicrosecondType>().values(),
                previous,
            )?,
            DataType::Timestamp(TimeUnit::Nanosecond, _) => check_nondecreasing(
                column.as_primitive::<TimestampNanosecondType>().values(),
                previous,
            )?,
            DataType::Timestamp(TimeUnit::Millisecond, _) => check_nondecreasing(
                column.as_primitive::<TimestampMillisecondType>().values(),
                previous,
            )?,
            DataType::Timestamp(TimeUnit::Second, _) => check_nondecreasing(
                column.as_primitive::<TimestampSecondType>().values(),
                previous,
            )?,
            _ => {
                let integers =
                    cast(column, &DataType::Int64).map_err(|_| "expected timestamp column")?;
                check_nondecreasing(integers.as_primitive::<Int64Type>().values(), previous)?
            }
        };
    }
    Ok(previous)
}

#[pyfunction]
#[pyo3(signature = (batch, column, previous))]
pub(crate) fn _ordered_event_time(
    batch: &PyBatch,
    column: &str,
    previous: Option<i64>,
) -> PyResult<Option<i64>> {
    last_ordered_time(&batch.clone_inner()?, column, previous).map_err(PyValueError::new_err)
}

// Visible Arrow slice charges are monotone for a fixed starting row.
fn fitting_prefix_rows(
    upper: usize,
    budget: usize,
    cost: impl Fn(usize) -> Result<usize>,
) -> Result<usize> {
    if upper == 0 || cost(upper)? <= budget {
        return Ok(upper);
    }
    let (mut low, mut high) = (0, upper - 1);
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        if cost(middle)? <= budget {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    Ok(low)
}

impl ArrowSource {
    fn slice(&self, record: &RecordBatch, rows: usize) -> Result<Batch> {
        Batch::table(vec![record.slice(0, rows)], self.metadata.clone())
    }

    fn bounded_batch(&self, record: &RecordBatch) -> Result<Batch> {
        let rows = record.num_rows().min(self.budget.max_rows);
        let batch = self.slice(record, rows)?;
        if batch.estimated_bytes()? <= self.budget.max_bytes {
            return Ok(batch);
        }
        let rows = fitting_prefix_rows(rows - 1, self.budget.max_bytes, |length| {
            self.slice(record, length)?.estimated_bytes()
        })?;
        if rows == 0 {
            return Err(invalid(
                "source.arrow.max_bytes",
                "one row exceeds the source byte budget",
            ));
        }
        self.slice(record, rows)
    }

    fn tick_batch(&mut self, mut remaining: usize) -> Result<Batch> {
        let mut parts = Vec::new();
        while remaining > 0 {
            let record = self
                .current
                .take()
                .or_else(|| self.records.next())
                .ok_or_else(|| invalid("source.complete_ticks", "invalid planned length"))?;
            let rows = record.num_rows();
            if rows > remaining {
                parts.push(record.slice(0, remaining));
                self.current = Some(record.slice(remaining, rows - remaining));
                break;
            }
            if rows != 0 {
                parts.push(record);
                remaining -= rows;
            }
        }
        Batch::table(parts, self.metadata.clone())
    }

    fn validate_time(&mut self, batch: &Batch) -> Result<()> {
        let Some(column) = &self.ordered_column else {
            return Ok(());
        };
        self.last_time = last_ordered_time(batch, column, self.last_time)
            .map_err(|message| invalid("source.arrow.event_time", message))?;
        Ok(())
    }
}

#[async_trait::async_trait]
impl StreamSource for ArrowSource {
    fn boundedness(&self) -> calc_flow::SourceBoundedness {
        calc_flow::SourceBoundedness::Bounded
    }
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::Unsupported,
            delivery: SourceDeliveryCapability::Lossy,
            max_batch_rows: self.budget.max_rows,
            max_batch_bytes: self.budget.max_bytes,
            schema: SourceSchema::Exact(self.schema.clone()),
            native_watermarks: if self.ticks.is_some() {
                NativeWatermarkCapability::EmitsNative
            } else {
                NativeWatermarkCapability::NeverEmits
            },
        }
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        if cursor.is_some() {
            return Err(invalid(
                "source.arrow.cursor",
                "materialized input does not support replay",
            ));
        }
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if let Some(watermark) = self.watermark.take() {
            return Ok(Some(SourceEvent::Watermark(watermark)));
        }
        let batch = if let Some(cuts) = &self.ticks {
            let index = usize::try_from(self.position).expect("one cut per nonempty batch");
            let Some(&(rows, time)) = cuts.get(index) else {
                return Ok(None);
            };
            self.watermark = Some(time);
            self.tick_batch(rows)?
        } else {
            let Some(record) = self.current.take().or_else(|| self.records.next()) else {
                return Ok(None);
            };
            let batch = self.bounded_batch(&record)?;
            self.validate_time(&batch)?;
            let rows = batch.num_rows();
            if rows < record.num_rows() {
                self.current = Some(record.slice(rows, record.num_rows() - rows));
            }
            batch
        };
        self.position += 1;
        Ok(Some(SourceEvent::Data {
            batch,
            cursor: Cursor::unbound(self.position.to_be_bytes().to_vec(), JsonMap::new())?,
        }))
    }

    async fn close(&mut self) -> Result<()> {
        self.current = None;
        self.watermark = None;
        self.ticks = None;
        self.records = Vec::new().into_iter();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::{
        array::{ArrayRef, Int64Array},
        datatypes::{Field, Schema},
    };

    use super::*;

    #[tokio::test]
    async fn close_releases_unread_and_partial_arrow_owners_and_rejects_replay() {
        let values: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
        let schema = Arc::new(
            Schema::new(vec![
                Field::new("value", DataType::Int64, false).with_metadata(
                    std::collections::HashMap::from([("unit".into(), "count".into())]),
                ),
            ])
            .with_metadata(std::collections::HashMap::from([(
                "origin".into(),
                "caller".into(),
            )])),
        );
        let record = RecordBatch::try_new(schema, vec![values.clone()]).unwrap();
        let metadata = BatchMetadata::new("caller", 17, JsonMap::new()).unwrap();
        let descriptor = PyArrowSource {
            batch: Batch::table(vec![record.clone(), record], metadata.clone()).unwrap(),
            budget: EdgeBudget::new(1, 1024).unwrap(),
            ordered_column: None,
            ticks: None,
        };
        let mut source = descriptor.source().unwrap();
        drop(descriptor);
        let cursor = Cursor::unbound(vec![1], JsonMap::new()).unwrap();
        assert!(source.open(Some(cursor)).await.is_err());
        source.open(None).await.unwrap();
        let Some(SourceEvent::Data { batch, .. }) = source.next().await.unwrap() else {
            panic!("expected first slice");
        };
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.metadata(), &metadata);
        assert_eq!(batch.table_payload().unwrap().schema(), &source.schema);
        drop(batch);
        assert!(Arc::strong_count(&values) > 1);
        source.close().await.unwrap();
        source.close().await.unwrap();
        assert_eq!(Arc::strong_count(&values), 1);
        assert!(source.next().await.unwrap().is_none());
    }

    #[test]
    fn last_ordered_time_covers_all_timestamp_units_slices_and_rejections() {
        use datafusion::arrow::array::{
            TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
            TimestampSecondArray,
        };

        let make_batch = |dtype: DataType, array: ArrayRef| {
            let schema = Arc::new(Schema::new(vec![Field::new("ts", dtype, true)]));
            let record = RecordBatch::try_new(schema, vec![array]).unwrap();
            Batch::table(vec![record], BatchMetadata::default()).unwrap()
        };

        let units: Vec<(DataType, ArrayRef)> = vec![
            (
                DataType::Timestamp(TimeUnit::Second, Some("UTC".into())),
                Arc::new(TimestampSecondArray::from(vec![1, 2, 2, 5]).with_timezone("UTC")),
            ),
            (
                DataType::Timestamp(TimeUnit::Millisecond, None),
                Arc::new(TimestampMillisecondArray::from(vec![1, 2, 2, 5])),
            ),
            (
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                Arc::new(TimestampMicrosecondArray::from(vec![1, 2, 2, 5]).with_timezone("UTC")),
            ),
            (
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                Arc::new(TimestampNanosecondArray::from(vec![1, 2, 2, 5])),
            ),
            (
                DataType::Int64,
                Arc::new(Int64Array::from(vec![1, 2, 2, 5])),
            ),
        ];

        for (dtype, array) in units {
            let full = make_batch(dtype.clone(), array.clone());
            assert_eq!(last_ordered_time(&full, "ts", None), Ok(Some(5)));
            assert_eq!(last_ordered_time(&full, "ts", Some(1)), Ok(Some(5)));
            assert!(last_ordered_time(&full, "ts", Some(2)).is_err());

            // Sliced RecordBatch respects offset and length.
            let sliced_record = full.table_payload().unwrap().batches()[0].slice(1, 2);
            let sliced = Batch::table(vec![sliced_record], BatchMetadata::default()).unwrap();
            assert_eq!(last_ordered_time(&sliced, "ts", Some(2)), Ok(Some(2)));

            // Empty RecordBatch preserves previous timestamp.
            let empty_record = full.table_payload().unwrap().batches()[0].slice(0, 0);
            let empty = Batch::table(vec![empty_record], BatchMetadata::default()).unwrap();
            assert_eq!(last_ordered_time(&empty, "ts", Some(42)), Ok(Some(42)));
        }

        let decreasing = make_batch(
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            Arc::new(TimestampMicrosecondArray::from(vec![3, 2]).with_timezone("UTC")),
        );
        assert!(last_ordered_time(&decreasing, "ts", None).is_err());

        let with_null = make_batch(
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            Arc::new(TimestampMicrosecondArray::from(vec![Some(1), None]).with_timezone("UTC")),
        );
        assert_eq!(
            last_ordered_time(&with_null, "ts", None),
            Err("expected non-null event time")
        );

        let struct_fields = datafusion::arrow::datatypes::Fields::from(vec![Field::new(
            "inner",
            DataType::Int64,
            false,
        )]);
        let struct_batch = make_batch(
            DataType::Struct(struct_fields.clone()),
            Arc::new(
                datafusion::arrow::array::StructArray::try_new(
                    struct_fields,
                    vec![Arc::new(Int64Array::from(vec![1])) as ArrayRef],
                    None,
                )
                .unwrap(),
            ),
        );
        assert_eq!(
            last_ordered_time(&struct_batch, "ts", None),
            Err("expected timestamp column")
        );
    }
}
