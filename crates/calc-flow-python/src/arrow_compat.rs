use std::{collections::BTreeMap, sync::Arc};

use arrow_array::{ffi::FFI_ArrowArray, ffi_stream::RecordBatchStreamReader};
use arrow_pyarrow::{FromPyArrow, IntoPyArrow, Table, ToPyArrow};
use datafusion::arrow::{
    array::{Array, ArrayData, ArrayRef, StructArray, make_array},
    datatypes::{DataType, Field, Schema, SchemaRef},
    record_batch::{RecordBatch, RecordBatchReader},
};
use parking_lot::Mutex;
use pyo3::{
    PyTraverseError, PyVisit,
    exceptions::{PyTypeError, PyValueError},
    intern,
    prelude::*,
    sync::PyOnceLock,
    types::{PyList, PyModule, PyString},
};

// Retain the resolved callable so arrow-pyarrow only sees one lookup on the producer.
#[pyclass(frozen)]
struct ArrowCapsuleExport(Py<PyAny>);

#[pymethods]
impl ArrowCapsuleExport {
    fn __arrow_c_stream__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.0.call0(py)
    }

    fn __arrow_c_schema__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.0.call0(py)
    }
}

pub(crate) fn supports_capsules(py: Python<'_>) -> PyResult<bool> {
    static SUPPORTS_CAPSULES: PyOnceLock<bool> = PyOnceLock::new();
    SUPPORTS_CAPSULES
        .get_or_try_init(py, || {
            let arrow = py.import(intern!(py, "pyarrow"))?;
            arrow
                .getattr(intern!(py, "Table"))?
                .hasattr(intern!(py, "__arrow_c_stream__"))
        })
        .copied()
}

pub(crate) fn import_table(value: &Bound<'_, PyAny>) -> PyResult<(Vec<RecordBatch>, SchemaRef)> {
    let py = value.py();
    if let Some(export) = value.getattr_opt(intern!(py, "__arrow_c_stream__"))? {
        let export = Bound::new(py, ArrowCapsuleExport(export.unbind()))?;
        return collect_reader(export.as_any());
    }
    import_legacy_table(value)
}

fn table_type_error() -> PyErr {
    PyTypeError::new_err("table must implement the Arrow C stream interface")
}

fn import_legacy_table(value: &Bound<'_, PyAny>) -> PyResult<(Vec<RecordBatch>, SchemaRef)> {
    let py = value.py();
    if supports_capsules(py)? {
        return Err(table_type_error());
    }
    let arrow = py.import(intern!(py, "pyarrow"))?;
    if is_pyarrow_instance(value, &arrow, intern!(py, "Table"))? {
        let reader = value.call_method0(intern!(py, "to_reader"))?;
        return collect_reader(&reader);
    }
    import_legacy_records(value, &arrow)
}

fn import_legacy_records(
    value: &Bound<'_, PyAny>,
    arrow: &Bound<'_, PyModule>,
) -> PyResult<(Vec<RecordBatch>, SchemaRef)> {
    let py = value.py();
    if is_pyarrow_instance(value, arrow, intern!(py, "RecordBatchReader"))? {
        return collect_reader(value);
    }
    if !is_pyarrow_instance(value, arrow, intern!(py, "RecordBatch"))? {
        return Err(table_type_error());
    }
    let batch = RecordBatch::from_pyarrow_bound(value)?;
    let schema = batch.schema();
    Ok((vec![batch], schema))
}

fn collect_reader(value: &Bound<'_, PyAny>) -> PyResult<(Vec<RecordBatch>, SchemaRef)> {
    let reader = RecordBatchStreamReader::from_pyarrow_bound(value)?;
    let schema = reader.schema();
    let batches = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| PyTypeError::new_err(error.to_string()))?;
    Table::try_new(batches, schema)
        .map(Table::into_inner)
        .map_err(|error| PyTypeError::new_err(error.to_string()))
}

pub(crate) fn same_ffi_schema(left: &SchemaRef, right: &SchemaRef) -> bool {
    if Arc::ptr_eq(left, right) {
        return true;
    }
    left.metadata() == right.metadata()
        && left.fields().len() == right.fields().len()
        && left
            .fields()
            .iter()
            .zip(right.fields().iter())
            .all(|(l, r)| same_ffi_field(l, r))
}

fn same_ffi_field(left: &Field, right: &Field) -> bool {
    left.name() == right.name()
        && left.is_nullable() == right.is_nullable()
        && left.metadata() == right.metadata()
        && left.dict_is_ordered() == right.dict_is_ordered()
        && same_ffi_data_type(left.data_type(), right.data_type())
}

fn same_ffi_data_type(left: &DataType, right: &DataType) -> bool {
    match (left, right) {
        (DataType::List(l), DataType::List(r))
        | (DataType::LargeList(l), DataType::LargeList(r))
        | (DataType::ListView(l), DataType::ListView(r))
        | (DataType::LargeListView(l), DataType::LargeListView(r)) => same_ffi_field(l, r),
        (DataType::Map(l, ls), DataType::Map(r, rs)) => ls == rs && same_ffi_field(l, r),
        (DataType::FixedSizeList(l, ls), DataType::FixedSizeList(r, rs)) => {
            ls == rs && same_ffi_field(l, r)
        }
        (DataType::Struct(l), DataType::Struct(r)) => {
            l.len() == r.len() && l.iter().zip(r.iter()).all(|(a, b)| same_ffi_field(a, b))
        }
        (DataType::Union(l, lm), DataType::Union(r, rm)) => {
            lm == rm
                && l.len() == r.len()
                && l.iter()
                    .zip(r.iter())
                    .all(|((lt, lf), (rt, rf))| lt == rt && same_ffi_field(lf, rf))
        }
        (DataType::RunEndEncoded(lr, lv), DataType::RunEndEncoded(rr, rv)) => {
            same_ffi_field(lr, rr) && same_ffi_field(lv, rv)
        }
        (DataType::Dictionary(lk, lv), DataType::Dictionary(rk, rv)) => {
            lk == rk && same_ffi_data_type(lv, rv)
        }
        _ => left == right,
    }
}

#[derive(Default)]
struct SchemaCacheState {
    closed: bool,
    single: Option<(String, SchemaRef, Py<PyAny>)>,
    named: BTreeMap<String, (SchemaRef, Py<PyAny>)>,
}

/// Caches exported `PyArrow` `Schema` objects keyed by output name to avoid
/// rebuilding FFI schemas on repeated batches with unchanged Arrow schemas.
///
/// The internal mutex is a pure leaf lock: Python calls and `Py<PyAny>` drops
/// always happen outside the lock to avoid GC reentrancy and GIL-order deadlocks.
#[derive(Default)]
pub(crate) struct OutputSchemaCache(Mutex<SchemaCacheState>);

impl OutputSchemaCache {
    pub(crate) fn get_or_export(
        &self,
        py: Python<'_>,
        name: &str,
        schema: &SchemaRef,
    ) -> PyResult<Py<PyAny>> {
        {
            let guard = self.0.lock();
            if guard.closed {
                drop(guard);
                return Ok(schema.to_pyarrow(py)?.unbind());
            }
            if guard.named.is_empty() {
                if let Some((cached_name, cached_ref, cached_py)) = &guard.single
                    && cached_name == name
                    && same_ffi_schema(cached_ref, schema)
                {
                    return Ok(cached_py.clone_ref(py));
                }
            } else if let Some((cached_ref, cached_py)) = guard.named.get(name)
                && same_ffi_schema(cached_ref, schema)
            {
                return Ok(cached_py.clone_ref(py));
            }
        }
        let exported = schema.to_pyarrow(py)?.unbind();
        let displaced = {
            let mut guard = self.0.lock();
            if guard.closed {
                None
            } else if guard.named.is_empty() {
                match &guard.single {
                    Some((cached_name, _, _)) if cached_name == name => guard
                        .single
                        .replace((name.to_owned(), Arc::clone(schema), exported.clone_ref(py)))
                        .map(|(_, _, old)| old),
                    None => {
                        guard.single =
                            Some((name.to_owned(), Arc::clone(schema), exported.clone_ref(py)));
                        None
                    }
                    Some(_) => {
                        if let Some((prev_name, prev_ref, prev_py)) = guard.single.take() {
                            guard.named.insert(prev_name, (prev_ref, prev_py));
                        }
                        guard
                            .named
                            .insert(
                                name.to_owned(),
                                (Arc::clone(schema), exported.clone_ref(py)),
                            )
                            .map(|(_, old)| old)
                    }
                }
            } else {
                guard
                    .named
                    .insert(
                        name.to_owned(),
                        (Arc::clone(schema), exported.clone_ref(py)),
                    )
                    .map(|(_, old)| old)
            }
        };
        drop(displaced);
        Ok(exported)
    }

    pub(crate) fn clear(&self) {
        let (single, named) = {
            let mut guard = self.0.lock();
            (guard.single.take(), std::mem::take(&mut guard.named))
        };
        drop(single);
        drop(named);
    }

    pub(crate) fn close(&self) {
        let (single, named) = {
            let mut guard = self.0.lock();
            guard.closed = true;
            (guard.single.take(), std::mem::take(&mut guard.named))
        };
        drop(single);
        drop(named);
    }

    pub(crate) fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        let guard = self.0.lock();
        if let Some((_, _, schema)) = guard.single.as_ref() {
            visit.call(schema)?;
        }
        for (_, schema) in guard.named.values() {
            visit.call(schema)?;
        }
        Ok(())
    }
}

pub(crate) fn record_batch_import_c(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static RECORD_BATCH_IMPORT_C: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    RECORD_BATCH_IMPORT_C
        .get_or_try_init(py, || {
            Ok::<Py<PyAny>, PyErr>(
                py.import(intern!(py, "pyarrow"))?
                    .getattr(intern!(py, "RecordBatch"))?
                    .getattr(intern!(py, "_import_from_c"))?
                    .unbind(),
            )
        })
        .map(|obj| obj.bind(py))
}

pub(crate) fn table_from_batches(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    static TABLE_FROM_BATCHES: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    TABLE_FROM_BATCHES
        .get_or_try_init(py, || {
            Ok::<Py<PyAny>, PyErr>(
                py.import(intern!(py, "pyarrow"))?
                    .getattr(intern!(py, "Table"))?
                    .getattr(intern!(py, "from_batches"))?
                    .unbind(),
            )
        })
        .map(|obj| obj.bind(py))
}

pub(crate) fn append_record_batches(
    py: Python<'_>,
    cache: Option<&OutputSchemaCache>,
    name: &str,
    batches: &[RecordBatch],
    records: &Bound<'_, PyList>,
) -> PyResult<Option<(SchemaRef, Py<PyAny>, bool)>> {
    let Some(first) = batches.first() else {
        return Ok(None);
    };
    let importer = record_batch_import_c(py)?;
    let first_ref = first.schema_ref();
    let first_pa = match cache {
        Some(cache) => cache.get_or_export(py, name, first_ref)?,
        None => first_ref.to_pyarrow(py)?.unbind(),
    };
    let mut uniform_schema = true;
    for record in batches {
        let record_ref = record.schema_ref();
        let pa_schema = if same_ffi_schema(record_ref, first_ref) {
            first_pa.bind(py).clone()
        } else {
            uniform_schema = false;
            match cache {
                Some(cache) => cache.get_or_export(py, name, record_ref)?.into_bound(py),
                None => record_ref.to_pyarrow(py)?,
            }
        };
        let mut ffi_array = FFI_ArrowArray::new(&StructArray::from(record.clone()).into());
        let array_ptr = std::ptr::from_mut(&mut ffi_array).expose_provenance();
        records.append(importer.call1((array_ptr, pa_schema))?)?;
    }
    Ok(Some((Arc::clone(first_ref), first_pa, uniform_schema)))
}

pub(crate) fn export_table_with_cache<'py>(
    py: Python<'py>,
    cache: &OutputSchemaCache,
    name: &str,
    schema: &SchemaRef,
    batches: &[RecordBatch],
) -> PyResult<Bound<'py, PyAny>> {
    let from_batches = table_from_batches(py)?;
    let records = PyList::empty(py);
    match append_record_batches(py, Some(cache), name, batches, &records)? {
        Some((_, pa_schema, true)) => from_batches.call1((records, pa_schema.bind(py))),
        Some((_, _, false)) => from_batches.call1((records,)),
        None => {
            let pa_schema = cache.get_or_export(py, name, schema)?;
            from_batches.call1((records, pa_schema.bind(py)))
        }
    }
}

pub(crate) fn export_table(
    py: Python<'_>,
    reader: Box<dyn RecordBatchReader + Send>,
) -> PyResult<Bound<'_, PyAny>> {
    let reader = reader.into_pyarrow(py)?;
    if supports_capsules(py)? {
        py.import(intern!(py, "pyarrow"))?
            .getattr(intern!(py, "table"))?
            .call1((reader,))
    } else {
        reader.call_method0(intern!(py, "read_all"))
    }
}

pub(crate) fn is_arrow_stream(
    value: &Bound<'_, PyAny>,
    arrow: &Bound<'_, PyModule>,
) -> PyResult<bool> {
    let py = value.py();
    if value.hasattr(intern!(py, "__arrow_c_stream__"))? {
        Ok(true)
    } else if supports_capsules(py)? {
        Ok(false)
    } else {
        is_legacy_arrow_stream(value, arrow)
    }
}

fn is_legacy_arrow_stream(value: &Bound<'_, PyAny>, arrow: &Bound<'_, PyModule>) -> PyResult<bool> {
    for name in ["ChunkedArray", "Table", "RecordBatch", "RecordBatchReader"] {
        if is_pyarrow_instance(value, arrow, name)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn is_pyarrow_instance<'py>(
    value: &Bound<'py, PyAny>,
    arrow: &Bound<'py, PyModule>,
    name: impl IntoPyObject<'py, Target = PyString>,
) -> PyResult<bool> {
    value.is_instance(&arrow.getattr(name)?)
}

pub(crate) fn import_array(value: &Bound<'_, PyAny>) -> PyResult<ArrayRef> {
    import_array_data(value).map(make_array)
}

pub(crate) fn import_array_data(value: &Bound<'_, PyAny>) -> PyResult<ArrayData> {
    ArrayData::from_pyarrow_bound(value)
}

pub(crate) fn export_array(py: Python<'_>, array: &dyn Array) -> PyResult<Py<PyAny>> {
    export_array_data(py, &array.to_data())
}

pub(crate) fn export_array_data(py: Python<'_>, data: &ArrayData) -> PyResult<Py<PyAny>> {
    data.to_pyarrow(py).map(Bound::unbind)
}

pub(crate) fn import_data_type(value: &Bound<'_, PyAny>) -> PyResult<DataType> {
    DataType::from_pyarrow_bound(value)
}

pub(crate) fn export_data_type<'py>(
    py: Python<'py>,
    dtype: &DataType,
) -> PyResult<Bound<'py, PyAny>> {
    dtype.to_pyarrow(py)
}

pub(crate) struct ArrowSchema(pub(crate) SchemaRef);

impl<'py> FromPyObject<'_, 'py> for ArrowSchema {
    type Error = PyErr;

    fn extract(value: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let py = value.py();
        let schema = if supports_capsules(py)? {
            let export = value
                .getattr_opt(intern!(py, "__arrow_c_schema__"))?
                .ok_or_else(|| PyValueError::new_err("schema must implement __arrow_c_schema__"))?;
            let export = Bound::new(py, ArrowCapsuleExport(export.unbind()))?;
            Schema::from_pyarrow_bound(export.as_any())?
        } else {
            Schema::from_pyarrow_bound(&value)?
        };
        Ok(Self(Arc::new(schema)))
    }
}

impl ArrowSchema {
    pub(crate) fn into_inner(self) -> SchemaRef {
        self.0
    }

    pub(crate) fn into_pyarrow(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        self.0.to_pyarrow(py)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use datafusion::arrow::array::Int64Array;

    use super::*;

    #[test]
    fn output_schema_cache_reuses_identical_and_invalidates_on_dict_order_or_metadata() {
        Python::initialize();
        Python::attach(|py| {
            let cache = OutputSchemaCache::default();
            let base_field = Field::new(
                "label",
                DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
                true,
            )
            .with_dict_is_ordered(false)
            .with_metadata(HashMap::from([("unit".into(), "code".into())]));
            let schema_a = Arc::new(
                Schema::new(vec![base_field.clone()])
                    .with_metadata(HashMap::from([("owner".into(), "s1".into())])),
            );
            let schema_a_copy = Arc::new(
                Schema::new(vec![base_field.clone()])
                    .with_metadata(HashMap::from([("owner".into(), "s1".into())])),
            );
            let schema_ordered = Arc::new(
                Schema::new(vec![base_field.clone().with_dict_is_ordered(true)])
                    .with_metadata(HashMap::from([("owner".into(), "s1".into())])),
            );
            let schema_meta = Arc::new(
                Schema::new(vec![base_field])
                    .with_metadata(HashMap::from([("owner".into(), "s2".into())])),
            );

            // Confirm why same_ffi_schema is necessary: arrow-schema PartialEq ignores dict_is_ordered.
            assert_eq!(schema_a, schema_ordered);
            assert!(!same_ffi_schema(&schema_a, &schema_ordered));

            let exported_first = cache.get_or_export(py, "out", &schema_a).unwrap();
            let exported_same_arc = cache.get_or_export(py, "out", &schema_a).unwrap();
            let exported_same_val = cache.get_or_export(py, "out", &schema_a_copy).unwrap();
            assert!(exported_first.bind(py).is(exported_same_arc.bind(py)));
            assert!(exported_first.bind(py).is(exported_same_val.bind(py)));

            let exported_ordered = cache.get_or_export(py, "out", &schema_ordered).unwrap();
            assert!(!exported_first.bind(py).is(exported_ordered.bind(py)));
            let is_ordered: bool = exported_ordered
                .bind(py)
                .call_method1("field", (0,))
                .unwrap()
                .getattr("type")
                .unwrap()
                .getattr("ordered")
                .unwrap()
                .extract()
                .unwrap();
            assert!(is_ordered);

            let exported_meta = cache.get_or_export(py, "out", &schema_meta).unwrap();
            assert!(!exported_ordered.bind(py).is(exported_meta.bind(py)));

            // Promote from single slot to named map when a second output name arrives.
            let exported_second = cache.get_or_export(py, "other", &schema_a).unwrap();
            let exported_second_hit = cache.get_or_export(py, "other", &schema_a).unwrap();
            assert!(exported_second.bind(py).is(exported_second_hit.bind(py)));
            let exported_first_still_cached = cache.get_or_export(py, "out", &schema_meta).unwrap();
            assert!(
                exported_meta
                    .bind(py)
                    .is(exported_first_still_cached.bind(py))
            );

            // Empty batches preserve exact schema and metadata via export_table_with_cache.
            let empty_table =
                export_table_with_cache(py, &cache, "empty", &schema_meta, &[]).unwrap();
            let num_rows: usize = empty_table.getattr("num_rows").unwrap().extract().unwrap();
            assert_eq!(num_rows, 0);
            let actual_schema = empty_table.getattr("schema").unwrap();
            let expected_schema = cache.get_or_export(py, "empty", &schema_meta).unwrap();
            let equal: bool = actual_schema
                .call_method("equals", (expected_schema.bind(py),), None)
                .unwrap()
                .extract()
                .unwrap();
            assert!(equal);

            // Non-empty single batch exports values and exact schema.
            let simple_schema =
                Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
            let record = RecordBatch::try_new(
                Arc::clone(&simple_schema),
                vec![Arc::new(Int64Array::from(vec![10, 20]))],
            )
            .unwrap();
            let table =
                export_table_with_cache(py, &cache, "simple", &simple_schema, &[record]).unwrap();
            let rows: usize = table.getattr("num_rows").unwrap().extract().unwrap();
            assert_eq!(rows, 2);

            cache.clear();
            let exported_after_clear = cache.get_or_export(py, "out", &schema_meta).unwrap();
            assert!(!exported_meta.bind(py).is(exported_after_clear.bind(py)));

            // Once closed, exports still succeed but are not retained in the cache.
            cache.close();
            let post_close_a = cache.get_or_export(py, "out", &schema_meta).unwrap();
            let post_close_b = cache.get_or_export(py, "out", &schema_meta).unwrap();
            assert!(!post_close_a.bind(py).is(post_close_b.bind(py)));
        });
    }

    #[test]
    fn same_ffi_schema_detects_nested_dict_order_metadata_and_map_sorting() {
        use datafusion::arrow::datatypes::{Fields, UnionFields, UnionMode};

        let dict_field = |ordered: bool, meta: (&str, &str)| {
            Arc::new(
                Field::new(
                    "d",
                    DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
                    true,
                )
                .with_dict_is_ordered(ordered)
                .with_metadata(HashMap::from([(meta.0.into(), meta.1.into())])),
            )
        };

        // Nested Struct containing a dictionary field with differing dict_is_ordered.
        let s1 = Arc::new(Schema::new(vec![Field::new(
            "st",
            DataType::Struct(Fields::from(vec![dict_field(false, ("k", "1"))])),
            true,
        )]));
        let s2 = Arc::new(Schema::new(vec![Field::new(
            "st",
            DataType::Struct(Fields::from(vec![dict_field(true, ("k", "1"))])),
            true,
        )]));
        assert_eq!(s1, s2);
        assert!(!same_ffi_schema(&s1, &s2));

        // Nested List containing a dictionary element with differing dict_is_ordered.
        let l1 = Arc::new(Schema::new(vec![Field::new(
            "ls",
            DataType::List(dict_field(false, ("k", "1"))),
            true,
        )]));
        let l2 = Arc::new(Schema::new(vec![Field::new(
            "ls",
            DataType::List(dict_field(true, ("k", "1"))),
            true,
        )]));
        assert_eq!(l1, l2);
        assert!(!same_ffi_schema(&l1, &l2));

        // Map keys_sorted difference and nested entry metadata difference.
        let map_entries = |ordered: bool| {
            Arc::new(Field::new(
                "entries",
                DataType::Struct(Fields::from(vec![
                    Arc::new(Field::new("keys", DataType::Utf8, false)),
                    dict_field(ordered, ("k", "1")),
                ])),
                false,
            ))
        };
        let m1 = Arc::new(Schema::new(vec![Field::new(
            "mp",
            DataType::Map(map_entries(false), false),
            true,
        )]));
        let m2 = Arc::new(Schema::new(vec![Field::new(
            "mp",
            DataType::Map(map_entries(false), true),
            true,
        )]));
        let m3 = Arc::new(Schema::new(vec![Field::new(
            "mp",
            DataType::Map(map_entries(true), false),
            true,
        )]));
        assert!(!same_ffi_schema(&m1, &m2));
        assert!(!same_ffi_schema(&m1, &m3));

        // Union containing a dictionary variant with differing dict_is_ordered.
        let u1 = Arc::new(Schema::new(vec![Field::new(
            "un",
            DataType::Union(
                UnionFields::try_new(vec![0], vec![dict_field(false, ("k", "1"))]).unwrap(),
                UnionMode::Sparse,
            ),
            true,
        )]));
        let u2 = Arc::new(Schema::new(vec![Field::new(
            "un",
            DataType::Union(
                UnionFields::try_new(vec![0], vec![dict_field(true, ("k", "1"))]).unwrap(),
                UnionMode::Sparse,
            ),
            true,
        )]));
        assert!(!same_ffi_schema(&u1, &u2));
    }

    #[test]
    fn export_table_with_cache_handles_multi_batch_and_zero_column_batches() {
        Python::initialize();
        Python::attach(|py| {
            let cache = OutputSchemaCache::default();
            let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
            let r1 = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(vec![1, 2]))],
            )
            .unwrap();
            let r2 = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from(vec![3]))],
            )
            .unwrap();
            let table = export_table_with_cache(py, &cache, "multi", &schema, &[r1, r2]).unwrap();
            let rows: usize = table.getattr("num_rows").unwrap().extract().unwrap();
            assert_eq!(rows, 3);

            // Zero-column non-zero-row batch preserves row count.
            let empty_schema = Arc::new(Schema::empty());
            let zero_col = RecordBatch::try_new_with_options(
                Arc::clone(&empty_schema),
                vec![],
                &datafusion::arrow::record_batch::RecordBatchOptions::new().with_row_count(Some(4)),
            )
            .unwrap();
            let ztable =
                export_table_with_cache(py, &cache, "zero", &empty_schema, &[zero_col]).unwrap();
            let zrows: usize = ztable.getattr("num_rows").unwrap().extract().unwrap();
            let zcols: usize = ztable.getattr("num_columns").unwrap().extract().unwrap();
            assert_eq!((zrows, zcols), (4, 0));
        });
    }
}
