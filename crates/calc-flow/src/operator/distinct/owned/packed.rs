//! Detached history for consecutive singleton Int64 ingress.

use std::sync::Arc;

use datafusion::{
    arrow::{array::Int64Builder, datatypes::SchemaRef, record_batch::RecordBatch},
    execution::memory_pool::{MemoryPool, MemoryReservation},
};

use crate::{Batch, BatchMetadata, Result};

use super::{OwnedBatch, add, align, copy_metadata, mul, reserve, reserve_copy_metadata};

const INITIAL_ROWS: usize = 32;
const ROW_BYTES: usize = size_of::<Option<i64>>();

pub(in crate::operator::distinct) struct PackedTail {
    rows: Vec<Option<i64>>,
    rows_lease: MemoryReservation,
    metadata: PackedMetadata,
}

pub(super) struct PackedMetadata {
    pub(super) envelope: BatchMetadata,
    _lease: MemoryReservation,
}

impl PackedMetadata {
    pub(super) fn capture(raw: &BatchMetadata, pool: &Arc<dyn MemoryPool>) -> Result<Self> {
        let lease = reserve_copy_metadata(raw, pool)?;
        Ok(Self {
            envelope: copy_metadata(raw)?,
            _lease: lease,
        })
    }
    pub(super) fn replacement(
        &self,
        raw: &BatchMetadata,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<Option<Self>> {
        let reuse = self.envelope.source() == raw.source()
            && self.envelope.attributes().is_empty()
            && raw.attributes().is_empty();
        (!reuse).then(|| Self::capture(raw, pool)).transpose()
    }

    #[inline]
    pub(super) fn install(&mut self, replacement: Option<Self>, raw: &BatchMetadata) {
        if let Some(replacement) = replacement {
            *self = replacement;
        } else {
            self.envelope = self.envelope.with_sequence(raw.sequence());
        }
    }
}

impl PackedTail {
    pub(in crate::operator::distinct) fn new(
        value: Option<i64>,
        metadata: &BatchMetadata,
        pool: &Arc<dyn MemoryPool>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let metadata = PackedMetadata::capture(metadata, pool)?;
        let (mut rows, rows_lease) = replace_rows(&[], pool)?;
        check()?;
        rows.push(value);
        Ok(Self {
            rows,
            rows_lease,
            metadata,
        })
    }

    pub(in crate::operator::distinct) fn push(
        &mut self,
        value: Option<i64>,
        metadata: &BatchMetadata,
        pool: &Arc<dyn MemoryPool>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        let replacement_metadata = self.metadata.replacement(metadata, pool)?;
        let replacement_rows = (self.rows.len() == self.rows_lease.size() / ROW_BYTES)
            .then(|| replace_rows(&self.rows, pool))
            .transpose()?;
        check()?;
        if let Some((rows, lease)) = replacement_rows {
            self.rows = rows;
            self.rows_lease = lease;
        }
        self.metadata.install(replacement_metadata, metadata);
        self.rows.push(value);
        Ok(())
    }

    pub(super) fn history_parts(&self) -> (&[Option<i64>], &BatchMetadata) {
        (&self.rows, &self.metadata.envelope)
    }

    pub(in crate::operator::distinct) fn materialize(
        &self,
        schema: &SchemaRef,
        pool: &Arc<dyn MemoryPool>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<OwnedBatch> {
        check()?;
        let (data_lease, metadata_lease) = self.materialization_leases(schema, pool)?;
        let record = self.materialize_record(schema, check)?;
        let batch = Batch::table(vec![record], self.metadata.envelope.clone())?;
        super::validate_backing(&batch, data_lease.size())?;
        check()?;
        Ok(OwnedBatch {
            batch,
            data_lease,
            metadata_lease,
        })
    }
    fn materialization_leases(
        &self,
        schema: &SchemaRef,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<(MemoryReservation, MemoryReservation)> {
        let has_null = self.rows.iter().any(Option::is_none);
        let data_lease = reserve(
            pool,
            materialization_bound(schema, self.rows.len(), has_null)?,
            "normalization/schema",
        )?;
        let metadata_lease = reserve_copy_metadata(&self.metadata.envelope, pool)?;
        Ok((data_lease, metadata_lease))
    }

    fn materialize_record(
        &self,
        schema: &SchemaRef,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<RecordBatch> {
        let mut values = Int64Builder::with_capacity(self.rows.len());
        for (i, value) in self.rows.iter().copied().enumerate() {
            super::check_row(i, check)?;
            values.append_option(value);
        }
        RecordBatch::try_new(schema.clone(), vec![Arc::new(values.finish())]).map_err(super::error)
    }
}

pub(super) fn materialization_bound(
    schema: &SchemaRef,
    len: usize,
    has_null: bool,
) -> Result<usize> {
    let schema_bytes = super::column_schema_bound(std::iter::once(Ok(schema.field(0))))?;
    let descriptors = add(
        schema_bytes,
        super::RECORD_DESCRIPTOR_BYTES + super::COLUMN_DESCRIPTOR_BYTES,
    )?;
    let values = align(mul(len, size_of::<i64>())?)?;
    let validity = super::null_bytes(len, has_null)?;
    add(descriptors, add(values, validity)?)
}

fn replace_rows(
    prefix: &[Option<i64>],
    pool: &Arc<dyn MemoryPool>,
) -> Result<(Vec<Option<i64>>, MemoryReservation)> {
    let capacity = mul(prefix.len(), 2)?.max(INITIAL_ROWS);
    // Charge the replacement while the old buffer is still owned.
    let lease = reserve(pool, align(mul(capacity, ROW_BYTES)?)?, "packed history")?;
    let mut rows = Vec::with_capacity(capacity);
    rows.extend_from_slice(prefix);
    Ok((rows, lease))
}
