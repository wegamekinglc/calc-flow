use std::{collections::BTreeMap, sync::Arc};

use arrow_array::{
    ffi::FFI_ArrowArray,
    ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader},
};
use arrow_pyarrow::{FromPyArrow, IntoPyArrow, Table, ToPyArrow};
use datafusion::arrow::{
    array::{Array, ArrayData, ArrayRef, StructArray, make_array},
    datatypes::{DataType, Field, Fields, Schema, SchemaRef, UnionFields},
    record_batch::{RecordBatch, RecordBatchIterator, RecordBatchReader},
};
use parking_lot::Mutex;
use pyo3::{
    PyTraverseError, PyVisit,
    exceptions::{PyTypeError, PyValueError},
    intern,
    prelude::*,
    sync::PyOnceLock,
    types::{PyCapsule, PyCapsuleMethods, PyList, PyModule, PyString},
};

const ENCODED_METADATA_MARKER: &str = "calc-flow:pyarrow-metadata:hex-v1";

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

struct PyArrowTypes {
    arrow: Py<PyModule>,
    table: Py<PyAny>,
    record_batch: Py<PyAny>,
    reader: Py<PyAny>,
}

fn pyarrow_types(py: Python<'_>) -> PyResult<&'static PyArrowTypes> {
    static TYPES: PyOnceLock<PyArrowTypes> = PyOnceLock::new();
    TYPES.get_or_try_init(py, || {
        let arrow = py.import(intern!(py, "pyarrow"))?;
        Ok(PyArrowTypes {
            table: arrow.getattr(intern!(py, "Table"))?.unbind(),
            record_batch: arrow.getattr(intern!(py, "RecordBatch"))?.unbind(),
            reader: arrow.getattr(intern!(py, "RecordBatchReader"))?.unbind(),
            arrow: arrow.unbind(),
        })
    })
}

pub(crate) fn supports_capsules(py: Python<'_>) -> PyResult<bool> {
    static SUPPORTS_CAPSULES: PyOnceLock<bool> = PyOnceLock::new();
    SUPPORTS_CAPSULES
        .get_or_try_init(py, || {
            pyarrow_types(py)?
                .table
                .bind(py)
                .hasattr(intern!(py, "__arrow_c_stream__"))
        })
        .copied()
}

pub(crate) fn import_table(value: &Bound<'_, PyAny>) -> PyResult<(Vec<RecordBatch>, SchemaRef)> {
    if let Some(table) = materialize_generic_stream(value)? {
        return import_table(&table);
    }
    match import_table_once(value) {
        Ok((batches, schema)) if schema_has_reserved_metadata(&schema) => {
            let table = Table::try_new(batches, schema)
                .map_err(|error| PyTypeError::new_err(error.to_string()))?
                .into_pyarrow(value.py())?;
            let encoded = metadata_helper(value.py(), "_encode_arrow_value", &table)?;
            import_table_once(&encoded)
        }
        Err(error)
            if error
                .to_string()
                .to_ascii_lowercase()
                .contains("invalid utf-8") =>
        {
            let encoded = metadata_helper(value.py(), "_encode_arrow_value", value)?;
            import_table_once(&encoded)
        }
        result => result,
    }
}

fn is_pyarrow_table_input(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = value.py();
    let types = pyarrow_types(py)?;
    Ok(value.is_instance(types.table.bind(py))?
        || value.is_instance(types.record_batch.bind(py))?
        || value.is_instance(types.reader.bind(py))?)
}

fn materialize_arrow_capsule<'py>(export: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = export.py();
    let types = pyarrow_types(py)?;
    let capsule = export.call0()?.cast_into::<PyCapsule>()?;
    let pointer = capsule.pointer_checked(Some(c"arrow_array_stream"))?;
    types
        .reader
        .bind(py)
        .call_method1(intern!(py, "_import_from_c"), (pointer.as_ptr() as usize,))?
        .call_method0(intern!(py, "read_all"))
}

fn is_repeatable_arrow_producer(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if is_pyarrow_table_input(value)? {
        return Ok(true);
    }
    let Ok(module) = value.get_type().module() else {
        return Ok(false);
    };
    let Ok(name) = module.to_str() else {
        return Ok(false);
    };
    Ok(name == "polars"
        || name.starts_with("polars.")
        || name == "arro3"
        || name.starts_with("arro3.")
        || name == "duckdb"
        || name.starts_with("duckdb."))
}

fn has_clean_arrow_c_schema(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = value.py();
    let Some(schema_export) = value.getattr_opt(intern!(py, "__arrow_c_schema__"))? else {
        return Ok(false);
    };
    let wrapper = Bound::new(py, ArrowCapsuleExport(schema_export.unbind()))?;
    match Schema::from_pyarrow_bound(wrapper.as_any()) {
        Ok(schema) => Ok(!schema_has_reserved_metadata(&schema)),
        Err(error)
            if error
                .to_string()
                .to_ascii_lowercase()
                .contains("invalid utf-8") =>
        {
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

fn materialize_generic_stream<'py>(
    value: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let py = value.py();
    if is_repeatable_arrow_producer(value)? {
        return Ok(None);
    }
    let Some(export) = value.getattr_opt(intern!(py, "__arrow_c_stream__"))? else {
        return Ok(None);
    };
    if has_clean_arrow_c_schema(value)? {
        return Ok(None);
    }
    materialize_arrow_capsule(&export).map(Some)
}

fn import_table_once(value: &Bound<'_, PyAny>) -> PyResult<(Vec<RecordBatch>, SchemaRef)> {
    let py = value.py();
    if let Some(export) = value.getattr_opt(intern!(py, "__arrow_c_stream__"))? {
        let export = Bound::new(py, ArrowCapsuleExport(export.unbind()))?;
        return collect_reader(export.as_any());
    }
    import_legacy_table(value)
}

fn schema_has_reserved_metadata(schema: &Schema) -> bool {
    schema.metadata().contains_key(ENCODED_METADATA_MARKER)
        || schema
            .fields()
            .iter()
            .any(|field| field_has_reserved_metadata(field))
}

fn field_has_reserved_metadata(field: &Field) -> bool {
    field.metadata().contains_key(ENCODED_METADATA_MARKER)
        || data_type_has_reserved_metadata(field.data_type())
}

fn data_type_has_reserved_metadata(data_type: &DataType) -> bool {
    match data_type {
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => field_has_reserved_metadata(field),
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| field_has_reserved_metadata(field)),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, field)| field_has_reserved_metadata(field)),
        _ => remaining_data_type_has_reserved_metadata(data_type),
    }
}

fn remaining_data_type_has_reserved_metadata(data_type: &DataType) -> bool {
    match data_type {
        DataType::Dictionary(_, values) => data_type_has_reserved_metadata(values),
        DataType::RunEndEncoded(ends, values) => [ends, values]
            .into_iter()
            .any(|field| field_has_reserved_metadata(field)),
        _ => false,
    }
}

fn metadata_helper<'py>(
    py: Python<'py>,
    name: &str,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    py.import("calc_flow._arrow_metadata")?
        .getattr(name)?
        .call1((value,))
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
    let batches = PyList::new(py, [value])?;
    let table = arrow
        .getattr(intern!(py, "Table"))?
        .call_method1(intern!(py, "from_batches"), (batches,))?;
    let reader = table.call_method0(intern!(py, "to_reader"))?;
    collect_reader(&reader)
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
    left.metadata() == right.metadata() && same_ffi_fields(left.fields(), right.fields())
}

fn same_ffi_fields(left: &Fields, right: &Fields) -> bool {
    left.len() == right.len() && left.iter().zip(right).all(|(l, r)| same_ffi_field(l, r))
}

fn same_ffi_union_fields(left: &UnionFields, right: &UnionFields) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right.iter())
            .all(|((lt, lf), (rt, rf))| lt == rt && same_ffi_field(lf, rf))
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
        _ => same_ffi_composite_or_scalar(left, right),
    }
}

fn same_ffi_composite_or_scalar(left: &DataType, right: &DataType) -> bool {
    match (left, right) {
        (DataType::Struct(l), DataType::Struct(r)) => same_ffi_fields(l, r),
        (DataType::Union(l, lm), DataType::Union(r, rm)) => lm == rm && same_ffi_union_fields(l, r),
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
    named: BTreeMap<String, (SchemaRef, Py<PyAny>)>,
}

/// Caches exported `PyArrow` `Schema` objects keyed by output name to avoid
/// rebuilding FFI schemas on repeated batches with unchanged Arrow schemas.
///
/// The internal mutex is a pure leaf lock: Python calls and `Py<PyAny>` drops
/// always happen outside the lock to avoid GC reentrancy and GIL-order deadlocks.
#[derive(Default)]
pub(crate) struct OutputSchemaCache(Mutex<SchemaCacheState>);

fn field_uses_extension_registry(field: &Field) -> bool {
    field.extension_type_name().is_some() || type_uses_extension_registry(field.data_type())
}

fn type_uses_extension_registry(data_type: &DataType) -> bool {
    match data_type {
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => field_uses_extension_registry(field),
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| field_uses_extension_registry(field)),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, field)| field_uses_extension_registry(field)),
        DataType::Dictionary(_, values) => type_uses_extension_registry(values),
        DataType::RunEndEncoded(ends, values) => {
            field_uses_extension_registry(ends) || field_uses_extension_registry(values)
        }
        _ => false,
    }
}

fn schema_uses_extension_registry(schema: &Schema) -> bool {
    schema.metadata().contains_key("ARROW:extension:name")
        || schema
            .fields()
            .iter()
            .any(|field| field_uses_extension_registry(field))
}

impl OutputSchemaCache {
    pub(crate) fn get_or_export(
        &self,
        py: Python<'_>,
        name: &str,
        schema: &SchemaRef,
    ) -> PyResult<Py<PyAny>> {
        {
            let guard = self.0.lock();
            if let Some((cached_ref, cached_py)) = guard.named.get(name)
                && same_ffi_schema(cached_ref, schema)
            {
                return Ok(cached_py.clone_ref(py));
            }
        }
        let restore_metadata = schema.metadata().contains_key(ENCODED_METADATA_MARKER);
        let exported = schema.to_pyarrow(py)?;
        let exported = if restore_metadata {
            metadata_helper(py, "_decode_arrow_schema", &exported)?
        } else {
            exported
        };
        let exported = exported.unbind();
        // Python resolves extension metadata through its mutable type registry.
        if restore_metadata || schema_uses_extension_registry(schema) {
            return Ok(exported);
        }
        let displaced = {
            let mut guard = self.0.lock();
            if guard.closed {
                None
            } else {
                guard.named.insert(
                    name.to_owned(),
                    (Arc::clone(schema), exported.clone_ref(py)),
                )
            }
        };
        drop(displaced);
        Ok(exported)
    }

    pub(crate) fn clear(&self) {
        let named = std::mem::take(&mut self.0.lock().named);
        drop(named);
    }

    pub(crate) fn close(&self) {
        let named = {
            let mut guard = self.0.lock();
            guard.closed = true;
            std::mem::take(&mut guard.named)
        };
        drop(named);
    }

    pub(crate) fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        let guard = self.0.lock();
        for (_, schema) in guard.named.values() {
            visit.call(schema)?;
        }
        Ok(())
    }
}

fn record_batch_import_c(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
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
    cache: &OutputSchemaCache,
    name: &str,
    batches: &[RecordBatch],
    records: &Bound<'_, PyList>,
) -> PyResult<()> {
    let Some(first) = batches.first() else {
        return Ok(());
    };
    let importer = record_batch_import_c(py)?;
    let first_ref = first.schema_ref();
    let first_pa = cache.get_or_export(py, name, first_ref)?.into_bound(py);
    for record in batches {
        let record_ref = record.schema_ref();
        let pa_schema = if same_ffi_schema(record_ref, first_ref) {
            first_pa.clone()
        } else {
            cache.get_or_export(py, name, record_ref)?.into_bound(py)
        };
        append_record(importer, record, &pa_schema, records)?;
    }
    Ok(())
}

fn append_record(
    importer: &Bound<'_, PyAny>,
    record: &RecordBatch,
    schema: &Bound<'_, PyAny>,
    records: &Bound<'_, PyList>,
) -> PyResult<()> {
    let mut ffi_array = FFI_ArrowArray::new(&StructArray::from(record.clone()).into());
    let array_ptr = std::ptr::from_mut(&mut ffi_array).expose_provenance();
    records.append(importer.call1((array_ptr, schema))?)
}

// Hand the owned reader to pyarrow.table in a single C stream. An intermediate
// PyArrow RecordBatchReader would export it back to C for a second import.
#[pyclass]
struct ArrowTableStream(Option<Py<PyCapsule>>);

#[pymethods]
impl ArrowTableStream {
    #[pyo3(signature = (_requested_schema=None, /))]
    fn __arrow_c_stream__(
        &mut self,
        _requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyCapsule>> {
        self.0
            .take()
            .ok_or_else(|| PyValueError::new_err("Arrow stream already consumed"))
    }
}

fn export_capsule_table(
    py: Python<'_>,
    reader: Box<dyn RecordBatchReader + Send>,
) -> PyResult<Bound<'_, PyAny>> {
    let stream = FFI_ArrowArrayStream::new(reader);
    let capsule = PyCapsule::new_with_value(py, stream, c"arrow_array_stream")?;
    pyarrow_types(py)?
        .arrow
        .bind(py)
        .getattr(intern!(py, "table"))?
        .call1((ArrowTableStream(Some(capsule.unbind())),))
}

pub(crate) fn export_batch_table_cached(
    py: Python<'_>,
    cache: &OutputSchemaCache,
    name: &str,
    batch: &calc_flow::Batch,
) -> PyResult<Py<PyAny>> {
    let table = batch
        .table_payload()
        .map_err(|_| PyTypeError::new_err("array batches do not contain a PyArrow table"))?;
    let schema = table.schema();
    if schema_has_encoded_metadata(schema) {
        let batches: Vec<_> = table.batches().to_vec();
        let reader: Box<dyn RecordBatchReader + Send> = Box::new(RecordBatchIterator::new(
            batches.into_iter().map(Ok),
            Arc::clone(schema),
        ));
        return export_table(py, reader).map(Bound::unbind);
    }
    if table.batches().is_empty() {
        let pa_schema = cache.get_or_export(py, name, schema)?.into_bound(py);
        let empty = PyList::empty(py);
        return table_from_batches(py)?
            .call1((empty, pa_schema))
            .map(Bound::unbind);
    }
    let records = PyList::empty(py);
    append_record_batches(py, cache, name, table.batches(), &records)?;
    table_from_batches(py)?.call1((records,)).map(Bound::unbind)
}

pub(crate) fn export_table(
    py: Python<'_>,
    reader: Box<dyn RecordBatchReader + Send>,
) -> PyResult<Bound<'_, PyAny>> {
    let restore_metadata = reader
        .schema()
        .metadata()
        .contains_key(ENCODED_METADATA_MARKER);
    let table = if supports_capsules(py)? {
        export_capsule_table(py, reader)?
    } else {
        reader
            .into_pyarrow(py)?
            .call_method0(intern!(py, "read_all"))?
    };
    if restore_metadata {
        metadata_helper(py, "_decode_arrow_value", &table)
    } else {
        Ok(table)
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

pub(crate) fn schema_has_encoded_metadata(schema: &Schema) -> bool {
    schema.metadata().contains_key(ENCODED_METADATA_MARKER)
}

pub(crate) fn export_schema<'py>(
    py: Python<'py>,
    schema: &SchemaRef,
) -> PyResult<Bound<'py, PyAny>> {
    let exported = schema.to_pyarrow(py)?;
    if schema_has_encoded_metadata(schema) {
        metadata_helper(py, "_decode_arrow_schema", &exported)
    } else {
        Ok(exported)
    }
}

impl ArrowSchema {
    pub(crate) fn into_inner(self) -> SchemaRef {
        self.0
    }

    pub(crate) fn into_pyarrow(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        export_schema(py, &self.0)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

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

            // A second output preserves the first output’s cached schema.
            let exported_second = cache.get_or_export(py, "other", &schema_a).unwrap();
            let exported_second_hit = cache.get_or_export(py, "other", &schema_a).unwrap();
            assert!(exported_second.bind(py).is(exported_second_hit.bind(py)));
            let exported_first_still_cached = cache.get_or_export(py, "out", &schema_meta).unwrap();
            assert!(
                exported_meta
                    .bind(py)
                    .is(exported_first_still_cached.bind(py))
            );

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
    fn extension_metadata_at_the_root_or_inside_run_ends_bypasses_the_cache() {
        let metadata = HashMap::from([(
            "ARROW:extension:name".into(),
            "calc_flow.test.registry".into(),
        )]);
        let ends = Field::new("run_ends", DataType::Int16, false).with_metadata(metadata.clone());
        let values = Field::new("values", DataType::Int64, true);
        let encoded = DataType::RunEndEncoded(Arc::new(ends), Arc::new(values));
        let dictionary = DataType::Dictionary(Box::new(DataType::Int8), Box::new(encoded.clone()));
        let schemas = [
            Schema::empty().with_metadata(metadata),
            Schema::new(vec![Field::new("encoded", encoded, true)]),
            Schema::new(vec![Field::new("dictionary", dictionary, true)]),
        ];
        Python::initialize();
        Python::attach(|py| {
            let cache = OutputSchemaCache::default();
            for schema in schemas.map(Arc::new) {
                let first = cache.get_or_export(py, "out", &schema).unwrap();
                let second = cache.get_or_export(py, "out", &schema).unwrap();
                assert!(!first.bind(py).is(second.bind(py)), "{schema:?}");
            }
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
    fn p9_s35_zero_copy_c_stream_with_schema_skips_pyarrow_table_roundtrip() {
        Python::initialize();
        Python::attach(|py| {
            let locals = pyo3::types::PyDict::new(py);
            let setup = cr#"import pyarrow as pa
table = pa.table({"x": pa.array([10, 20, 30], type=pa.int64())})

class ZeroCopyProducer:
    def __init__(self, source):
        self.source = source
        self.schema_calls = 0
        self.stream_calls = 0

    def __arrow_c_schema__(self):
        self.schema_calls += 1
        return self.source.schema.__arrow_c_schema__()

    def __arrow_c_stream__(self, requested_schema=None):
        self.stream_calls += 1
        return self.source.__arrow_c_stream__(requested_schema)

class PolarsLikeFrame:
    __module__ = "polars.dataframe.frame"

    def __init__(self, source):
        self.source = source
        self.stream_calls = 0

    def __arrow_c_stream__(self, requested_schema=None):
        self.stream_calls += 1
        return self.source.__arrow_c_stream__(requested_schema)

producer = ZeroCopyProducer(table)
polars_like = PolarsLikeFrame(table)
"#;
            py.run(setup, Some(&locals), None).unwrap();
            let producer = locals.get_item("producer").unwrap().unwrap();
            assert!(
                materialize_generic_stream(&producer).unwrap().is_none(),
                "clean __arrow_c_schema__ + __arrow_c_stream__ must skip intermediate PyArrow Table materialization"
            );
            let (batches, schema) = import_table(&producer).unwrap();
            assert_eq!(schema.fields().len(), 1);
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
            let stream_calls: usize = producer.getattr("stream_calls").unwrap().extract().unwrap();
            assert_eq!(stream_calls, 1);

            let polars_like = locals.get_item("polars_like").unwrap().unwrap();
            assert!(
                materialize_generic_stream(&polars_like).unwrap().is_none(),
                "repeatable polars-module producers must skip intermediate PyArrow Table materialization"
            );
            let (batches, _) = import_table(&polars_like).unwrap();
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
            let polars_calls: usize = polars_like
                .getattr("stream_calls")
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(polars_calls, 1);
        });
    }
}
