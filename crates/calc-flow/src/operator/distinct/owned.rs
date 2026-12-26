//! Only this module can mint the owned-batch provenance used by DISTINCT.
use crate::{Batch, BatchMetadata, DistinctHistory, EventTime, Result, dataframe::invalid};
use datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, BooleanArray, GenericStringArray, LargeStringArray, OffsetSizeTrait,
            PrimitiveArray, StringArray, TimestampMicrosecondArray, TimestampMillisecondArray,
        },
        buffer::{BooleanBuffer, MutableBuffer, NullBuffer, OffsetBuffer, ScalarBuffer},
        datatypes::{
            DataType, Date32Type, Date64Type, Field, Int8Type, Int16Type, Int32Type, Int64Type,
            Metadata, Schema, SchemaRef, TimeUnit, TimestampMicrosecondType,
            TimestampMillisecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
        },
        record_batch::RecordBatch,
    },
    execution::memory_pool::{MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation},
};
use std::{collections::BTreeSet, sync::Arc};

mod indexed;
mod packed;
pub(super) use indexed::{INDEX_PROBE_ROWS, IndexedHistory};
pub(super) use packed::PackedTail;

#[cfg(test)]
mod tests;

const RECORD_DESCRIPTOR_BYTES: usize = 256;
const COLUMN_DESCRIPTOR_BYTES: usize = 256;

pub(in crate::operator) struct OwnedBatch {
    pub(in crate::operator) batch: Batch,
    data_lease: MemoryReservation,
    metadata_lease: MemoryReservation,
}
impl OwnedBatch {
    pub(in crate::operator) fn charge(&self) -> usize {
        self.data_lease.size() + self.metadata_lease.size()
    }
}

pub(in crate::operator) fn combine(
    history: &[Arc<OwnedBatch>],
    schema: &SchemaRef,
    columns: &[String],
    pool: &Arc<dyn MemoryPool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<OwnedBatch> {
    combine_with_tail(history, None, schema, columns, pool, check)
}

pub(super) fn combine_with_tail(
    history: &[Arc<OwnedBatch>],
    tail: Option<&OwnedBatch>,
    schema: &SchemaRef,
    columns: &[String],
    pool: &Arc<dyn MemoryPool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<OwnedBatch> {
    let history = history.iter().map(Arc::as_ref).chain(tail);
    let latest = history.clone().next_back().map(|h| h.batch.metadata());
    let lease = reserve(
        pool,
        combined_bound(history.clone(), columns.len(), latest.is_none())?,
        "combined query input",
    )?;
    let metadata = reserve_combined_metadata(latest, pool)?;
    let records = combined_records(history, schema, check)?;
    let batch = Batch::table(records, latest.cloned().unwrap_or_default())?;
    if latest.is_none() {
        return normalize(&batch, columns, pool, None, check);
    }
    Ok(OwnedBatch {
        batch,
        data_lease: lease,
        metadata_lease: metadata,
    })
}
fn combined_bound<'a>(
    mut history: impl Iterator<Item = &'a OwnedBatch>,
    columns: usize,
    empty: bool,
) -> Result<usize> {
    let empty_records = if empty { mul(columns, 512)? } else { 0 };
    history.try_fold(add(4096, empty_records)?, |n, h| add(n, h.charge()))
}

fn reserve_combined_metadata(
    latest: Option<&BatchMetadata>,
    pool: &Arc<dyn MemoryPool>,
) -> Result<MemoryReservation> {
    match latest {
        Some(value) => super::super::sql::metadata::reserve_with(
            value,
            "distinct combined metadata",
            reserve(pool, 0, "combined metadata")?,
        ),
        None => reserve(pool, 4096, "combined metadata"),
    }
}

fn combined_records<'a>(
    history: impl Iterator<Item = &'a OwnedBatch> + Clone,
    schema: &SchemaRef,
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<RecordBatch>> {
    let count = history
        .clone()
        .try_fold(0, |n, h| add(n, h.batch.table_payload()?.batches().len()))?;
    let mut records = Vec::with_capacity(count.max(1));
    for h in history {
        check()?;
        records.extend_from_slice(h.batch.table_payload()?.batches());
    }
    if records.is_empty() {
        #[cfg(test)]
        tests::before_target_allocation();
        records.push(RecordBatch::new_empty(schema.clone()));
    }
    Ok(records)
}

pub(in crate::operator) fn projected_schema(
    schema: &SchemaRef,
    columns: &[String],
) -> Result<SchemaRef> {
    schema_projection(schema, columns, false)
}
pub(in crate::operator) fn order_schema(
    schema: &SchemaRef,
    columns: &[String],
) -> Result<SchemaRef> {
    schema_projection(schema, columns, true)
}
fn schema_projection(schema: &SchemaRef, columns: &[String], allow_ms: bool) -> Result<SchemaRef> {
    if columns.is_empty() {
        return Err(invalid(
            "distinct.columns",
            "invalid_literal",
            "provide at least one key",
        ));
    }
    let mut seen = BTreeSet::new();
    let fields = columns.iter().enumerate().map(|(i, name)| {
        let path = format!("distinct.columns[{i}]");
        if !seen.insert(name) { return Err(invalid(&path, "duplicate_name", name)); }
        let field = schema.field_with_name(name).map_err(|_| invalid(&path, "unresolved_type", format!("unknown key {name:?}")))?;
        if !(key_type(field.data_type()) || allow_ms && matches!(field.data_type(),DataType::Timestamp(TimeUnit::Millisecond,None))) { return Err(invalid(&path, "unsupported_type", format!("keys require Boolean, integers, Utf8/LargeUtf8, dates or timestamp[us] naive/UTC; found {}", field.data_type()))); }
        Ok(field.clone().with_data_type(own_dtype(field.data_type())))
    }).collect::<Result<Vec<_>>>()?;
    Ok(Arc::new(Schema::new_with_metadata(
        fields,
        schema.metadata().clone(),
    )))
}

pub(in crate::operator) fn normalize(
    raw: &Batch,
    columns: &[String],
    pool: &Arc<dyn MemoryPool>,
    domain: Option<&DistinctHistory>,
    check: &dyn Fn() -> Result<()>,
) -> Result<OwnedBatch> {
    let counts = counts(raw, domain, check)?;
    normalize_with_counts(raw, columns, pool, domain, &counts, check)
}

fn is_all_selected(domain: Option<&DistinctHistory>) -> bool {
    !matches!(domain, Some(DistinctHistory::ClosedWindow { .. }))
}

/// Adopts an already-detached `Batch` whose buffers have `strong_count == 1`
/// and whose schema/metadata are owned, reserving the exact `OwnedBatch` leases
/// without an extra full-table copy.
pub(in crate::operator) fn adopt_detached(
    batch: Batch,
    columns: &[String],
    pool: &Arc<dyn MemoryPool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<OwnedBatch> {
    check()?;
    let counts: Vec<usize> = batch
        .table_payload()?
        .batches()
        .iter()
        .map(RecordBatch::num_rows)
        .collect();
    let (data, metadata) = normalization_leases(&batch, columns, pool, None, &counts, check)?;
    validate_backing(&batch, data.size())?;
    check()?;
    Ok(OwnedBatch {
        batch,
        data_lease: data,
        metadata_lease: metadata,
    })
}

fn detached_col_bound(
    schema: &SchemaRef,
    name: &str,
    rows: usize,
    str_bytes: usize,
    has_null: bool,
) -> Result<usize> {
    let field = schema.field_with_name(name).map_err(error)?;
    let val_bytes = detached_value_bytes(field.data_type(), rows, str_bytes)?;
    let parts = [
        COLUMN_DESCRIPTOR_BYTES,
        align(val_bytes)?,
        offset_bytes(field.data_type(), rows)?,
        null_bytes(rows, has_null)?,
    ];
    parts.into_iter().try_fold(0, add)
}

/// Reserves output leases for a detached batch of `rows` rows before allocating
/// output schema/arrays, matching `normalize`'s prepaid layout contract.
pub(in crate::operator) fn reserve_detached_output(
    schema: &SchemaRef,
    columns: &[String],
    rows: usize,
    string_bytes_per_col: &[usize],
    has_null_per_col: &[bool],
    metadata: &BatchMetadata,
    pool: &Arc<dyn MemoryPool>,
) -> Result<(MemoryReservation, MemoryReservation)> {
    let fields = columns
        .iter()
        .map(|name| schema.field_with_name(name).map_err(error));
    let mut bound = add(column_schema_bound(fields)?, RECORD_DESCRIPTOR_BYTES)?;
    for (idx, name) in columns.iter().enumerate() {
        let col = detached_col_bound(
            schema,
            name,
            rows,
            string_bytes_per_col[idx],
            has_null_per_col[idx],
        )?;
        bound = add(bound, col)?;
    }
    let data = reserve(pool, bound, "normalization/schema")?;
    let meta_lease = reserve_copy_metadata(metadata, pool)?;
    Ok((data, meta_lease))
}

fn detached_value_bytes(dtype: &DataType, rows: usize, str_bytes: usize) -> Result<usize> {
    match dtype {
        DataType::Utf8 | DataType::LargeUtf8 => Ok(str_bytes),
        DataType::Boolean => Ok(rows.div_ceil(8)),
        other => mul(
            rows,
            other
                .primitive_width()
                .ok_or_else(|| error("input_normalization_unsupported"))?,
        ),
    }
}

pub(in crate::operator) fn finish_adopted_output(
    batch: Batch,
    data_lease: MemoryReservation,
    metadata_lease: MemoryReservation,
) -> Result<OwnedBatch> {
    validate_backing(&batch, data_lease.size())?;
    Ok(OwnedBatch {
        batch,
        data_lease,
        metadata_lease,
    })
}

pub(in crate::operator) fn record_target_allocation() {
    #[cfg(test)]
    tests::before_target_allocation();
}

pub(in crate::operator) fn normalize_with_counts(
    raw: &Batch,
    columns: &[String],
    pool: &Arc<dyn MemoryPool>,
    domain: Option<&DistinctHistory>,
    counts: &[usize],
    check: &dyn Fn() -> Result<()>,
) -> Result<OwnedBatch> {
    check()?;
    let table = raw.table_payload()?;
    if counts.len() != table.batches().len() {
        return Err(error("normalization count mismatch"));
    }
    let (data, metadata) = normalization_leases(raw, columns, pool, domain, counts, check)?;
    let batch = copy_table(raw, columns, domain, counts, check)?;
    validate_backing(&batch, data.size())?;
    check()?;
    Ok(OwnedBatch {
        batch,
        data_lease: data,
        metadata_lease: metadata,
    })
}
fn normalization_leases(
    raw: &Batch,
    columns: &[String],
    pool: &Arc<dyn MemoryPool>,
    domain: Option<&DistinctHistory>,
    counts: &[usize],
    check: &dyn Fn() -> Result<()>,
) -> Result<(MemoryReservation, MemoryReservation)> {
    let table = raw.table_payload()?;
    let fields = columns
        .iter()
        .map(|name| table.schema().field_with_name(name).map_err(error));
    let bound = table
        .batches()
        .iter()
        .zip(counts)
        .try_fold(column_schema_bound(fields)?, |n, (r, count)| {
            add(n, record_bound(r, *count, columns, domain, check)?)
        })?;
    let data = reserve(pool, bound, "normalization/schema")?;
    let metadata = reserve_copy_metadata(raw.metadata(), pool)?;
    Ok((data, metadata))
}
fn reserve_copy_metadata(
    raw: &BatchMetadata,
    pool: &Arc<dyn MemoryPool>,
) -> Result<MemoryReservation> {
    super::super::sql::metadata::reserve_with(
        raw,
        "distinct copy_visible_v2 metadata",
        MemoryConsumer::new("distinct.metadata").register(pool),
    )
}
fn column_schema_bound<'a>(mut fields: impl Iterator<Item = Result<&'a Field>>) -> Result<usize> {
    fields.try_fold(4096, |n, field| {
        add(n, add(512, mul(field?.name().len(), 2)?)?)
    })
}
fn record_bound(
    record: &RecordBatch,
    n: usize,
    columns: &[String],
    domain: Option<&DistinctHistory>,
    check: &dyn Fn() -> Result<()>,
) -> Result<usize> {
    let all = is_all_selected(domain);
    columns
        .iter()
        .try_fold(RECORD_DESCRIPTOR_BYTES, |bound, name| {
            let array = record
                .column_by_name(name)
                .ok_or_else(|| error("missing key"))?;
            add(
                bound,
                column_bound(array, n, all, &|row| member(record, row, domain), check)?,
            )
        })
}
fn copy_table(
    raw: &Batch,
    columns: &[String],
    domain: Option<&DistinctHistory>,
    counts: &[usize],
    check: &dyn Fn() -> Result<()>,
) -> Result<Batch> {
    let table = raw.table_payload()?;
    #[cfg(test)]
    tests::before_target_allocation();
    let schema = order_schema(table.schema(), columns)?;
    let records = table
        .batches()
        .iter()
        .zip(counts)
        .map(|(r, count)| copy_record(r, *count, &schema, columns, domain, check))
        .collect::<Result<Vec<_>>>()?;
    Batch::table(records, copy_metadata(raw.metadata())?)
}
fn copy_metadata(raw: &BatchMetadata) -> Result<BatchMetadata> {
    BatchMetadata::new(raw.source(), raw.sequence(), raw.attributes().clone())
}
fn copy_record(
    record: &RecordBatch,
    n: usize,
    schema: &SchemaRef,
    columns: &[String],
    domain: Option<&DistinctHistory>,
    check: &dyn Fn() -> Result<()>,
) -> Result<RecordBatch> {
    check()?;
    let all = is_all_selected(domain);
    let arrays = columns
        .iter()
        .map(|name| {
            copy_column(
                record.column_by_name(name).unwrap(),
                n,
                all,
                &|row| member(record, row, domain),
                check,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    RecordBatch::try_new(schema.clone(), arrays).map_err(error)
}
fn validate_backing(batch: &Batch, bound: usize) -> Result<()> {
    if backing(batch)? > bound {
        return Err(error("normalization exceeded prepaid layout"));
    }
    Ok(())
}

fn column_bound(
    array: &ArrayRef,
    n: usize,
    all: bool,
    selected: &dyn Fn(usize) -> Result<bool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<usize> {
    let parts = [
        COLUMN_DESCRIPTOR_BYTES,
        align(value_bytes(array, n, all, selected, check)?)?,
        offset_bytes(array.data_type(), n)?,
        null_bytes(n, array.null_count() > 0)?,
    ];
    parts.into_iter().try_fold(0, add)
}
fn value_bytes(
    array: &ArrayRef,
    n: usize,
    all: bool,
    selected: &dyn Fn(usize) -> Result<bool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<usize> {
    match array.data_type() {
        DataType::Utf8 => string_bytes(
            array.as_any().downcast_ref::<StringArray>().unwrap(),
            all,
            selected,
            check,
        ),
        DataType::LargeUtf8 => string_bytes(
            array.as_any().downcast_ref::<LargeStringArray>().unwrap(),
            all,
            selected,
            check,
        ),
        DataType::Boolean => Ok(n.div_ceil(8)),
        dtype => mul(
            n,
            dtype
                .primitive_width()
                .ok_or_else(|| error("input_normalization_unsupported"))?,
        ),
    }
}
fn offset_bytes(dtype: &DataType, n: usize) -> Result<usize> {
    let width = match dtype {
        DataType::Utf8 => 4,
        DataType::LargeUtf8 => 8,
        _ => return Ok(0),
    };
    align(mul(add(n, 1)?, width)?)
}
fn null_bytes(n: usize, has_null: bool) -> Result<usize> {
    if has_null {
        align(n.div_ceil(8))
    } else {
        Ok(0)
    }
}

fn string_bytes_dense<O: OffsetSizeTrait>(array: &GenericStringArray<O>) -> Result<usize> {
    let offsets = array.value_offsets();
    let bytes = offsets[array.len()].as_usize() - offsets[0].as_usize();
    if O::from_usize(bytes).is_none() {
        return Err(error("string offset overflow"));
    }
    Ok(bytes)
}

fn string_bytes_filtered<O: OffsetSizeTrait>(
    array: &GenericStringArray<O>,
    selected: &dyn Fn(usize) -> Result<bool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<usize> {
    let mut bytes = 0;
    for i in 0..array.len() {
        check_row(i, check)?;
        if selected(i)? && array.is_valid(i) {
            bytes = add(bytes, array.value(i).len())?;
        }
    }
    if O::from_usize(bytes).is_none() {
        return Err(error("string offset overflow"));
    }
    Ok(bytes)
}

fn chunk_nulls_empty<O: OffsetSizeTrait>(
    offsets: &[O],
    base: usize,
    valid_word: u64,
    bits: usize,
) -> bool {
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    };
    let mut nulls = (!valid_word) & mask;
    while nulls != 0 {
        let bit = usize::try_from(nulls.trailing_zeros()).unwrap();
        let idx = base + bit;
        if offsets[idx + 1] != offsets[idx] {
            return false;
        }
        nulls &= nulls - 1;
    }
    true
}

fn all_nulls_empty_str<O: OffsetSizeTrait>(array: &GenericStringArray<O>) -> bool {
    let Some(nulls) = array.nulls() else {
        return true;
    };
    let offsets = array.value_offsets();
    let chunks = nulls.inner().bit_chunks();
    let mut base = 0usize;
    for word in &chunks {
        if word != u64::MAX && !chunk_nulls_empty(offsets, base, word, 64) {
            return false;
        }
        base += 64;
    }
    let rem = chunks.remainder_len();
    rem == 0 || chunk_nulls_empty(offsets, base, chunks.remainder_bits(), rem)
}

fn string_bytes<O: OffsetSizeTrait>(
    array: &GenericStringArray<O>,
    all: bool,
    selected: &dyn Fn(usize) -> Result<bool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<usize> {
    if all && (array.null_count() == 0 || all_nulls_empty_str(array)) {
        check()?;
        return string_bytes_dense(array);
    }
    string_bytes_filtered(array, selected, check)
}

fn validity_filtered(
    array: &dyn Array,
    n: usize,
    selected: &dyn Fn(usize) -> Result<bool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<NullBuffer> {
    let mut bits = MutableBuffer::from_len_zeroed(n.div_ceil(8));
    let mut j = 0;
    for i in 0..array.len() {
        check_row(i, check)?;
        if selected(i)? {
            if array.is_valid(i) {
                bits.as_slice_mut()[j / 8] |= 1 << (j % 8);
            }
            j += 1;
        }
    }
    Ok(NullBuffer::new(BooleanBuffer::new(bits.into(), 0, n)))
}

fn validity(
    array: &dyn Array,
    n: usize,
    all: bool,
    selected: &dyn Fn(usize) -> Result<bool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<Option<NullBuffer>> {
    if array.null_count() == 0 {
        return Ok(None);
    }
    if all && let Some(nulls) = array.nulls() {
        check()?;
        let mut bits = MutableBuffer::from_len_zeroed(n.div_ceil(8));
        copy_validity_all(nulls, bits.as_slice_mut(), n);
        return Ok(Some(NullBuffer::new(BooleanBuffer::new(bits.into(), 0, n))));
    }
    Ok(Some(validity_filtered(array, n, selected, check)?))
}
fn copy_validity_all(nulls: &NullBuffer, dst: &mut [u8], n: usize) {
    let inner = nulls.inner();
    if inner.offset().is_multiple_of(8) {
        let start = inner.offset() / 8;
        let len = n.div_ceil(8);
        dst[..len].copy_from_slice(&inner.values()[start..start + len]);
        return;
    }
    for i in 0..n {
        if nulls.is_valid(i) {
            dst[i / 8] |= 1 << (i % 8);
        }
    }
}
fn copy_column(
    array: &ArrayRef,
    n: usize,
    all: bool,
    selected: &dyn Fn(usize) -> Result<bool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<ArrayRef> {
    #[cfg(test)]
    tests::before_target_allocation();
    let nulls = validity(array.as_ref(), n, all, selected, check)?;
    match array.data_type() {
        DataType::Int8 => copy_primitive::<Int8Type>(array, n, all, selected, nulls, check),
        DataType::Int16 => copy_primitive::<Int16Type>(array, n, all, selected, nulls, check),
        DataType::Int32 => copy_primitive::<Int32Type>(array, n, all, selected, nulls, check),
        DataType::Int64 => copy_primitive::<Int64Type>(array, n, all, selected, nulls, check),
        _ => copy_unsigned(array, n, all, selected, nulls, check),
    }
}
fn copy_unsigned(
    array: &ArrayRef,
    n: usize,
    all: bool,
    selected: &dyn Fn(usize) -> Result<bool>,
    nulls: Option<NullBuffer>,
    check: &dyn Fn() -> Result<()>,
) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::UInt8 => copy_primitive::<UInt8Type>(array, n, all, selected, nulls, check),
        DataType::UInt16 => copy_primitive::<UInt16Type>(array, n, all, selected, nulls, check),
        DataType::UInt32 => copy_primitive::<UInt32Type>(array, n, all, selected, nulls, check),
        DataType::UInt64 => copy_primitive::<UInt64Type>(array, n, all, selected, nulls, check),
        _ => copy_temporal(array, n, all, selected, nulls, check),
    }
}
fn copy_temporal(
    array: &ArrayRef,
    n: usize,
    all: bool,
    selected: &dyn Fn(usize) -> Result<bool>,
    nulls: Option<NullBuffer>,
    check: &dyn Fn() -> Result<()>,
) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::Date32 => copy_primitive::<Date32Type>(array, n, all, selected, nulls, check),
        DataType::Date64 => copy_primitive::<Date64Type>(array, n, all, selected, nulls, check),
        DataType::Timestamp(TimeUnit::Millisecond, None) => {
            copy_primitive::<TimestampMillisecondType>(array, n, all, selected, nulls, check)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            copy_primitive::<TimestampMicrosecondType>(array, n, all, selected, nulls, check)
        }
        _ => copy_variable(array, n, all, selected, nulls, check),
    }
}
fn copy_variable(
    array: &ArrayRef,
    n: usize,
    all: bool,
    selected: &dyn Fn(usize) -> Result<bool>,
    nulls: Option<NullBuffer>,
    check: &dyn Fn() -> Result<()>,
) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::Boolean => copy_boolean(array, n, selected, nulls, check),
        DataType::Utf8 => copy_string(
            array.as_any().downcast_ref::<StringArray>().unwrap(),
            n,
            all,
            selected,
            nulls,
            check,
        )
        .map(|a| Arc::new(a) as ArrayRef),
        DataType::LargeUtf8 => copy_string(
            array.as_any().downcast_ref::<LargeStringArray>().unwrap(),
            n,
            all,
            selected,
            nulls,
            check,
        )
        .map(|a| Arc::new(a) as ArrayRef),
        _ => Err(error("input_normalization_unsupported")),
    }
}
fn zero_chunk_nulls<N: Default>(dst: &mut [N], base: usize, valid_word: u64, bits: usize) {
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    };
    let mut nulls = (!valid_word) & mask;
    while nulls != 0 {
        let bit = usize::try_from(nulls.trailing_zeros()).unwrap();
        dst[base + bit] = N::default();
        nulls &= nulls - 1;
    }
}

fn zero_null_primitives<N: Default>(dst: &mut [N], nulls: &NullBuffer) {
    let chunks = nulls.inner().bit_chunks();
    let mut base = 0usize;
    for word in &chunks {
        if word != u64::MAX {
            zero_chunk_nulls(dst, base, word, 64);
        }
        base += 64;
    }
    let rem = chunks.remainder_len();
    if rem > 0 {
        zero_chunk_nulls(dst, base, chunks.remainder_bits(), rem);
    }
}

fn fill_primitive_all<T: datafusion::arrow::datatypes::ArrowPrimitiveType>(
    src: &PrimitiveArray<T>,
    values: &mut MutableBuffer,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    check()?;
    values.extend_from_slice(src.values().as_ref());
    if src.null_count() > 0
        && let Some(nulls) = src.nulls()
    {
        zero_null_primitives(values.typed_data_mut::<T::Native>(), nulls);
    }
    Ok(())
}

fn fill_primitive_filtered<T: datafusion::arrow::datatypes::ArrowPrimitiveType>(
    src: &PrimitiveArray<T>,
    values: &mut MutableBuffer,
    selected: &dyn Fn(usize) -> Result<bool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    for i in 0..src.len() {
        check_row(i, check)?;
        if selected(i)? {
            values.push(primitive_value(src, i));
        }
    }
    Ok(())
}

fn copy_primitive<T: datafusion::arrow::datatypes::ArrowPrimitiveType>(
    array: &ArrayRef,
    n: usize,
    all: bool,
    selected: &dyn Fn(usize) -> Result<bool>,
    nulls: Option<NullBuffer>,
    check: &dyn Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let src = array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .ok_or_else(|| error("input_normalization_unsupported"))?;
    let mut values = MutableBuffer::with_capacity(mul(n, size_of::<T::Native>())?);
    if all {
        fill_primitive_all(src, &mut values, check)?;
    } else {
        fill_primitive_filtered(src, &mut values, selected, check)?;
    }
    Ok(Arc::new(
        PrimitiveArray::<T>::new(ScalarBuffer::new(values.into(), 0, n), nulls)
            .with_data_type(own_dtype(array.data_type())),
    ))
}
fn primitive_value<T: datafusion::arrow::datatypes::ArrowPrimitiveType>(
    src: &PrimitiveArray<T>,
    i: usize,
) -> T::Native {
    if src.is_null(i) {
        Default::default()
    } else {
        src.value(i)
    }
}
fn copy_boolean(
    array: &ArrayRef,
    n: usize,
    selected: &dyn Fn(usize) -> Result<bool>,
    nulls: Option<NullBuffer>,
    check: &dyn Fn() -> Result<()>,
) -> Result<ArrayRef> {
    let src = array.as_any().downcast_ref::<BooleanArray>().unwrap();
    let mut values = MutableBuffer::from_len_zeroed(n.div_ceil(8));
    let mut j = 0;
    for i in 0..src.len() {
        check_row(i, check)?;
        if selected(i)? {
            if boolean_value(src, i) {
                values.as_slice_mut()[j / 8] |= 1 << (j % 8);
            }
            j += 1;
        }
    }
    Ok(Arc::new(BooleanArray::new(
        BooleanBuffer::new(values.into(), 0, n),
        nulls,
    )))
}
fn boolean_value(src: &BooleanArray, i: usize) -> bool {
    src.is_valid(i) && src.value(i)
}
pub(in crate::operator) fn check_row(i: usize, check: &dyn Fn() -> Result<()>) -> Result<()> {
    if i.is_multiple_of(256) {
        check()?;
    }
    Ok(())
}

fn copy_string_all_dense<O: OffsetSizeTrait>(
    src: &GenericStringArray<O>,
    n: usize,
    nulls: Option<NullBuffer>,
) -> Result<GenericStringArray<O>> {
    let src_offsets = src.value_offsets();
    let base = src_offsets[0].as_usize();
    let end = src_offsets[n].as_usize();
    let bytes = end - base;
    let mut offsets = string_offsets::<O>(n)?;
    if base == 0 {
        offsets.extend_from_slice(&src_offsets[..=n]);
    } else {
        for &off in &src_offsets[..=n] {
            offsets.push(O::from_usize(off.as_usize() - base).unwrap());
        }
    }
    let mut values = MutableBuffer::with_capacity(bytes);
    values.extend_from_slice(&src.value_data()[base..end]);
    Ok(GenericStringArray::new(
        OffsetBuffer::new(ScalarBuffer::new(offsets.into(), 0, n + 1)),
        values.into(),
        nulls,
    ))
}

fn copy_string_rows<O: OffsetSizeTrait>(
    src: &GenericStringArray<O>,
    n: usize,
    bytes: usize,
    selected: &dyn Fn(usize) -> Result<bool>,
    nulls: Option<NullBuffer>,
    check: &dyn Fn() -> Result<()>,
) -> Result<GenericStringArray<O>> {
    let mut offsets = string_offsets::<O>(n)?;
    let mut values = MutableBuffer::with_capacity(bytes);
    offsets.push(O::from_usize(0).unwrap());
    for i in 0..src.len() {
        check_row(i, check)?;
        if selected(i)? {
            push_string_value(src, i, &mut values, &mut offsets)?;
        }
    }
    Ok(GenericStringArray::new(
        OffsetBuffer::new(ScalarBuffer::new(offsets.into(), 0, n + 1)),
        values.into(),
        nulls,
    ))
}

fn copy_string<O: OffsetSizeTrait>(
    src: &GenericStringArray<O>,
    n: usize,
    all: bool,
    selected: &dyn Fn(usize) -> Result<bool>,
    nulls: Option<NullBuffer>,
    check: &dyn Fn() -> Result<()>,
) -> Result<GenericStringArray<O>> {
    if all && (src.null_count() == 0 || all_nulls_empty_str(src)) {
        check()?;
        return copy_string_all_dense(src, n, nulls);
    }
    let bytes = string_bytes(src, all, selected, check)?;
    copy_string_rows(src, n, bytes, selected, nulls, check)
}
fn push_string_value<O: OffsetSizeTrait>(
    src: &GenericStringArray<O>,
    i: usize,
    values: &mut MutableBuffer,
    offsets: &mut MutableBuffer,
) -> Result<()> {
    if src.is_valid(i) {
        values.extend_from_slice(src.value(i).as_bytes());
    }
    offsets.push(O::from_usize(values.len()).ok_or_else(|| error("string offset overflow"))?);
    Ok(())
}
fn string_offsets<O: OffsetSizeTrait>(n: usize) -> Result<MutableBuffer> {
    Ok(MutableBuffer::with_capacity(mul(
        add(n, 1)?,
        size_of::<O>(),
    )?))
}

pub(in crate::operator) fn counts(
    raw: &Batch,
    domain: Option<&DistinctHistory>,
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<usize>> {
    raw.table_payload()?
        .batches()
        .iter()
        .map(|record| count_record(record, domain, check))
        .collect()
}
pub(in crate::operator) fn total(counts: &[usize]) -> Result<usize> {
    counts.iter().try_fold(0, |total, count| add(total, *count))
}
fn count_record(
    record: &RecordBatch,
    domain: Option<&DistinctHistory>,
    check: &dyn Fn() -> Result<()>,
) -> Result<usize> {
    if is_all_selected(domain) {
        check()?;
        return Ok(record.num_rows());
    }
    let mut count = 0;
    for i in 0..record.num_rows() {
        check_row(i, check)?;
        if member(record, i, domain)? {
            count = add(count, 1)?;
        }
    }
    Ok(count)
}
fn member(record: &RecordBatch, row: usize, domain: Option<&DistinctHistory>) -> Result<bool> {
    let Some(DistinctHistory::ClosedWindow {
        event_time_column,
        start_micros,
        end_micros,
    }) = domain
    else {
        return Ok(true);
    };
    let Some(t) = event_time(record, row, event_time_column)? else {
        return Ok(false);
    };
    Ok((*start_micros..*end_micros).contains(&t))
}
pub(in crate::operator) fn event_time(
    record: &RecordBatch,
    row: usize,
    event_time_column: &str,
) -> Result<Option<i64>> {
    let array = record
        .column_by_name(event_time_column)
        .ok_or_else(|| error("missing event time"))?;
    if array.is_null(row) {
        return Ok(None);
    }
    let value = match array.data_type() {
        DataType::Timestamp(TimeUnit::Microsecond, _) => array
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .unwrap()
            .value(row),
        DataType::Timestamp(TimeUnit::Millisecond, _) => array
            .as_any()
            .downcast_ref::<TimestampMillisecondArray>()
            .unwrap()
            .value(row),
        _ => return Err(error("unsupported window time")),
    };
    let t = EventTime::import_timestamp(value, array.data_type(), event_time_column)?.as_micros();
    Ok(Some(t))
}
pub(in crate::operator) fn own_dtype(dtype: &DataType) -> DataType {
    match dtype {
        DataType::Timestamp(unit, tz) => {
            DataType::Timestamp(*unit, tz.as_ref().map(|tz| Arc::from(tz.as_ref())))
        }
        _ => dtype.clone(),
    }
}

pub(in crate::operator) fn schema_quote(schema: &Schema) -> Result<usize> {
    schema
        .fields()
        .iter()
        .try_fold(add(4096, map_quote(schema.metadata())?)?, |n, f| {
            add(n, field_quote(f, 0)?)
        })
}
fn map_quote(map: &Metadata) -> Result<usize> {
    map.iter().try_fold(0, |n, (k, v)| {
        add(n, add(512, mul(add(k.len(), v.len())?, 4)?)?)
    })
}
fn field_quote(field: &Field, depth: usize) -> Result<usize> {
    if depth > 64 {
        return Err(error(
            "input_normalization_unsupported: schema depth exceeds 64",
        ));
    }
    let base = add(
        1024,
        add(mul(field.name().len(), 4)?, map_quote(field.metadata())?)?,
    )?;
    add(base, type_quote(field.data_type(), depth + 1)?)
}
fn type_quote(dtype: &DataType, depth: usize) -> Result<usize> {
    if depth > 64 {
        return Err(error(
            "input_normalization_unsupported: schema depth exceeds 64",
        ));
    }
    if let Some(field) = nested_field(dtype) {
        return field_quote(field, depth);
    }
    match dtype {
        DataType::Timestamp(_, Some(tz)) => quote_timezone(tz),
        DataType::Struct(fields) => fields
            .iter()
            .try_fold(256, |n, f| add(n, field_quote(f, depth)?)),
        DataType::Union(fields, _) => fields
            .iter()
            .try_fold(256, |n, (_, f)| add(n, field_quote(f, depth)?)),
        _ => pair_type_quote(dtype, depth),
    }
}
fn quote_timezone(tz: &str) -> Result<usize> {
    add(128, mul(tz.len(), 4)?)
}
fn nested_field(dtype: &DataType) -> Option<&Field> {
    match dtype {
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => Some(f),
        _ => None,
    }
}
fn pair_type_quote(dtype: &DataType, depth: usize) -> Result<usize> {
    match dtype {
        DataType::Dictionary(k, v) => add(type_quote(k, depth + 1)?, type_quote(v, depth + 1)?),
        DataType::RunEndEncoded(a, b) => add(field_quote(a, depth)?, field_quote(b, depth)?),
        _ => Ok(256),
    }
}

pub(in crate::operator) fn fresh_schema(schema: &Schema) -> SchemaRef {
    Arc::new(Schema::new_with_metadata(
        schema
            .fields()
            .iter()
            .map(|f| fresh_field(f))
            .collect::<Vec<_>>(),
        schema
            .metadata()
            .iter()
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect::<Metadata>(),
    ))
}
fn fresh_field(field: &Field) -> Field {
    Field::new(
        field.name().to_owned(),
        fresh_type(field.data_type()),
        field.is_nullable(),
    )
    .with_metadata(
        field
            .metadata()
            .iter()
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect::<Metadata>(),
    )
}
fn fresh_list(dtype: &DataType) -> Option<DataType> {
    let dtype = match dtype {
        DataType::List(f) => DataType::List(Arc::new(fresh_field(f))),
        DataType::LargeList(f) => DataType::LargeList(Arc::new(fresh_field(f))),
        DataType::ListView(f) => DataType::ListView(Arc::new(fresh_field(f))),
        DataType::LargeListView(f) => DataType::LargeListView(Arc::new(fresh_field(f))),
        DataType::FixedSizeList(f, n) => DataType::FixedSizeList(Arc::new(fresh_field(f)), *n),
        DataType::Map(f, sorted) => DataType::Map(Arc::new(fresh_field(f)), *sorted),
        _ => return None,
    };
    Some(dtype)
}
fn fresh_type(dtype: &DataType) -> DataType {
    if let Some(list) = fresh_list(dtype) {
        return list;
    }
    match dtype {
        DataType::Struct(fields) => {
            DataType::Struct(fields.iter().map(|f| fresh_field(f)).collect())
        }
        DataType::Union(fields, mode) => DataType::Union(
            fields
                .iter()
                .map(|(id, f)| (id, Arc::new(fresh_field(f))))
                .collect(),
            *mode,
        ),
        DataType::Dictionary(k, v) => {
            DataType::Dictionary(Box::new(fresh_type(k)), Box::new(fresh_type(v)))
        }
        DataType::RunEndEncoded(a, b) => {
            DataType::RunEndEncoded(Arc::new(fresh_field(a)), Arc::new(fresh_field(b)))
        }
        other => own_dtype(other),
    }
}
fn key_type(dtype: &DataType) -> bool {
    matches!(
        dtype,
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Date32
            | DataType::Date64
    ) || matches!(dtype, DataType::Timestamp(TimeUnit::Microsecond, tz) if tz.as_deref().is_none_or(|tz| tz=="UTC"))
}
pub(in crate::operator) fn backing(batch: &Batch) -> Result<usize> {
    let t = batch.table_payload()?;
    t.batches().iter().try_fold(
        add(512, super::super::sql::ipc::schema_bytes(t.schema())?)?,
        |n, r| {
            r.columns()
                .iter()
                .try_fold(add(n, 256)?, |n, a| add(n, a.get_array_memory_size()))
        },
    )
}
pub(in crate::operator) fn reserve(
    pool: &Arc<dyn MemoryPool>,
    bytes: usize,
    role: &str,
) -> Result<MemoryReservation> {
    let lease = MemoryConsumer::new(format!("distinct copy_visible_v2 {role}")).register(pool);
    let required = add(pool.reserved(), bytes)?;
    let limit = match pool.memory_limit() {
        MemoryLimit::Finite(n) => n.to_string(),
        MemoryLimit::Infinite => "infinite".into(),
        MemoryLimit::Unknown => "unknown".into(),
    };
    lease.try_grow(bytes).map_err(|_|crate::CalcFlowError::OperatorReason {
        node_id:"distinct".into(),reason_code:crate::StreamingFailureReason::StateBudgetExceeded,
        message:format!("state_budget_exceeded: copy_visible_v2 {role} required={required} bytes limit={limit}"),
    })?;
    Ok(lease)
}
pub(in crate::operator) fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| error("accounting overflow"))
}
pub(in crate::operator) fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| error("accounting overflow"))
}
pub(in crate::operator) fn align(n: usize) -> Result<usize> {
    let rounded = mul(add(n, 63)? / 64, 64)?;
    if rounded > isize::MAX as usize {
        Err(error("layout exceeds isize"))
    } else {
        Ok(rounded)
    }
}
pub(in crate::operator) fn error(e: impl std::fmt::Display) -> crate::CalcFlowError {
    invalid("distinct", "execution", e)
}
