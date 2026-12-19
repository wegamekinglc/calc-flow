use std::{io::Write, sync::Arc};

use datafusion::{
    arrow::{datatypes::Schema, record_batch::RecordBatch},
    execution::memory_pool::MemoryReservation,
};

use super::{StateSegment, incremental, sql_ipc_buffer_bytes, sql_state_error};
use crate::{Batch, Result};

pub(crate) struct SqlInputSegment {
    pub segment: StateSegment,
    _reservation: Arc<MemoryReservation>,
}

impl SqlInputSegment {
    pub(crate) fn restored(
        segment: StateSegment,
        reservation: Arc<MemoryReservation>,
    ) -> Arc<Self> {
        Arc::new(Self {
            segment: segment.with_owner(reservation.clone()),
            _reservation: reservation,
        })
    }
}

pub(crate) fn encode(
    batch: &Batch,
    reservation: MemoryReservation,
    check_cancelled: impl FnMut() -> Result<()>,
) -> Result<Arc<SqlInputSegment>> {
    encode_with_owner(batch, reservation, None, check_cancelled)
}

pub(crate) fn encode_with_owner(
    batch: &Batch,
    reservation: MemoryReservation,
    owner: Option<MemoryReservation>,
    check_cancelled: impl FnMut() -> Result<()>,
) -> Result<Arc<SqlInputSegment>> {
    encode_checkpoint(batch, reservation, owner, false, check_cancelled)
}

pub(super) fn encode_checkpoint(
    batch: &Batch,
    reservation: MemoryReservation,
    owner: Option<MemoryReservation>,
    native: bool,
    mut check_cancelled: impl FnMut() -> Result<()>,
) -> Result<Arc<SqlInputSegment>> {
    let (scratch, initial_capacity) = buffer_sizes(batch, native)?;
    let mut buffer = PaidBuffer {
        bytes: Vec::new(),
        initial_capacity,
        reservation: &reservation,
        scratch,
        owner: owner.as_ref(),
    };
    let mut started = false;
    super::encode_sql_state_into(batch, &mut buffer, || {
        check_cancelled()?;
        if !started {
            incremental::ensure_reservation(&reservation, scratch, "SQL checkpoint IPC")?;
            started = true;
        }
        Ok(())
    })?;
    let bytes = buffer.bytes;
    let reservation = settle_owner(bytes.capacity(), reservation, owner)?;
    let reservation = Arc::new(reservation);
    Ok(Arc::new(SqlInputSegment {
        segment: StateSegment::new(bytes).with_owner(reservation.clone()),
        _reservation: reservation,
    }))
}

fn settle_owner(
    capacity: usize,
    reservation: MemoryReservation,
    owner: Option<MemoryReservation>,
) -> Result<MemoryReservation> {
    Ok(if let Some(owner) = owner {
        settle_reservation(capacity, &owner)?;
        owner
    } else {
        settle_reservation(capacity, &reservation)?;
        reservation
    })
}

fn settle_reservation(capacity: usize, reservation: &MemoryReservation) -> Result<()> {
    let retained = capacity
        .checked_add(256)
        .ok_or_else(|| sql_state_error("SQL IPC retained charge overflowed"))?;
    if reservation.size() > retained {
        reservation.shrink(reservation.size() - retained);
    }
    Ok(())
}

fn buffer_sizes(batch: &Batch, native: bool) -> Result<(usize, usize)> {
    let table = batch.table_payload()?;
    let schema = schema_bytes(table.schema())?;
    let fields = table
        .schema()
        .fields()
        .iter()
        .try_fold(0usize, |bytes, field| bytes.checked_add(field.size()))
        .ok_or_else(|| sql_state_error("SQL IPC schema scratch overflowed"))?;
    let largest = largest_batch_bytes(table.batches())?;
    let width = fields
        .div_ceil(size_of::<datafusion::arrow::datatypes::DataType>())
        .max(1);
    let footer = table
        .batches()
        .len()
        .checked_mul(width)
        .ok_or_else(|| sql_state_error("SQL IPC footer scratch overflowed"))?;
    let scratch = incremental::checked_bytes(
        8192,
        [(largest, 4), (schema, 16), (footer, 512)],
        "SQL checkpoint IPC",
    )?;
    let initial_capacity = if native {
        native_capacity(
            table.schema(),
            schema,
            batch.num_rows(),
            table.batches().len(),
        )
        .unwrap_or_default()
    } else {
        0
    };
    Ok((scratch, initial_capacity))
}

// Only hint when even the unpadded values require the same growth bucket.
// No raw buffer lengths here: sliced arrays can retain much larger parents.
fn native_capacity(
    schema: &Schema,
    schema_bytes: usize,
    rows: usize,
    records: usize,
) -> Option<usize> {
    let fields = schema.fields();
    let width = fields.iter().try_fold(0usize, |width, field| {
        width.checked_add(field.data_type().primitive_width()?)
    })?;
    let values = rows.checked_mul(width)?;
    if values < 64 * 1024 {
        return None;
    }

    // Allow one validity bitmap per field, both copies of the schema,
    // record metadata and padding for the two 64-byte-aligned buffers.
    // This is a hint only. Every write still checks the prepaid capacity.
    // A saturated estimate exceeds every representable power of two.
    let validity = rows.div_ceil(8).saturating_mul(fields.len());
    let per_record = fields.len().saturating_mul(192).saturating_add(256);
    let hint = values
        .saturating_add(validity)
        .saturating_add(schema_bytes.saturating_mul(4))
        .saturating_add(per_record.saturating_mul(records))
        .saturating_add(512);
    (hint <= values.checked_next_power_of_two()?).then_some(hint)
}

fn largest_batch_bytes(records: &[RecordBatch]) -> Result<usize> {
    records.iter().try_fold(0usize, |largest, record| {
        let bytes = record.columns().iter().try_fold(0usize, |bytes, array| {
            bytes
                .checked_add(sql_ipc_buffer_bytes(&array.to_data())?)
                .ok_or_else(|| sql_state_error("SQL IPC scratch overflowed"))
        })?;
        Ok::<_, crate::CalcFlowError>(largest.max(bytes))
    })
}

pub(crate) fn schema_bytes(schema: &Schema) -> Result<usize> {
    let slots = crate::state::arrow_metadata_overhead(schema.metadata().len())
        .and_then(|overhead| overhead.checked_add(size_of::<Schema>()))
        .ok_or_else(|| sql_state_error("SQL IPC schema metadata charge overflowed"))?;
    let metadata = schema
        .metadata()
        .iter()
        .try_fold(slots, |bytes, (key, value)| {
            bytes
                .checked_add(key.capacity())?
                .checked_add(value.capacity())
        })
        .ok_or_else(|| sql_state_error("SQL IPC schema metadata charge overflowed"))?;
    schema
        .fields()
        .iter()
        .try_fold(metadata, |bytes, field| bytes.checked_add(field.size()))
        .ok_or_else(|| sql_state_error("SQL IPC schema field charge overflowed"))
}

struct PaidBuffer<'a> {
    bytes: Vec<u8>,
    initial_capacity: usize,
    reservation: &'a MemoryReservation,
    scratch: usize,
    owner: Option<&'a MemoryReservation>,
}

impl PaidBuffer<'_> {
    fn reserve_growth(&self, length: usize) -> std::io::Result<usize> {
        let capacity = length
            .max(256)
            .checked_next_power_of_two()
            .ok_or_else(|| std::io::Error::other("SQL IPC capacity overflowed"))?;
        let capacity = capacity.max(self.initial_capacity);
        let owned = self.buffer_charge(capacity)?;
        let charge = self.scratch_charge(owned)?;
        self.reserve_owner(owned)?;
        incremental::ensure_reservation(self.reservation, charge, "SQL checkpoint IPC")
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        Ok(capacity)
    }

    fn buffer_charge(&self, capacity: usize) -> std::io::Result<usize> {
        capacity
            .checked_add(self.bytes.capacity())
            .and_then(|n| n.checked_add(256))
            .ok_or_else(|| std::io::Error::other("SQL IPC buffer charge overflowed"))
    }

    fn scratch_charge(&self, owned: usize) -> std::io::Result<usize> {
        // The ownership lease already pays the engine pool for the wire buffer.
        self.scratch
            .checked_add(if self.owner.is_some() { 0 } else { owned })
            .ok_or_else(|| std::io::Error::other("SQL IPC scratch charge overflowed"))
    }

    fn reserve_owner(&self, owned: usize) -> std::io::Result<()> {
        if let Some(owner) = self.owner {
            incremental::ensure_reservation(owner, owned, "SQL compact checkpoint")
                .map_err(|e| std::io::Error::other(e.to_string()))?;
        }
        Ok(())
    }

    fn grow(&mut self, length: usize) -> std::io::Result<()> {
        let capacity = self.reserve_growth(length)?;
        self.bytes
            .try_reserve_exact(capacity - self.bytes.len())
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        if self.bytes.capacity() > capacity {
            return Err(std::io::Error::other(
                "SQL IPC allocation exceeded prepaid capacity",
            ));
        }
        let settled = self.scratch + capacity + 256;
        if self.reservation.size() > settled {
            self.reservation.shrink(self.reservation.size() - settled);
        }
        Ok(())
    }
}

impl Write for PaidBuffer<'_> {
    fn write(&mut self, input: &[u8]) -> std::io::Result<usize> {
        let length = self
            .bytes
            .len()
            .checked_add(input.len())
            .ok_or_else(|| std::io::Error::other("SQL IPC byte count overflowed"))?;
        if length > self.bytes.capacity() {
            self.grow(length)?;
        }
        self.bytes.extend_from_slice(input);
        Ok(input.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::{
        array::{ArrayRef, Int64Array, StringArray},
        record_batch::RecordBatch,
    };

    use crate::{Batch, BatchMetadata, DataFusionConfig, DataFusionRuntime};

    fn checkpoint_record(rows: i64) -> RecordBatch {
        let values: ArrayRef = Arc::new(
            (0..rows)
                .map(|i| (i % 11 != 0).then_some(i))
                .collect::<Int64Array>(),
        );
        RecordBatch::try_from_iter(
            ["key", "sum", "count", "min", "max"]
                .into_iter()
                .map(|field| (field, Arc::clone(&values))),
        )
        .unwrap()
    }

    #[test]
    fn fixed_width_files_avoid_retaining_a_power_of_two_buffer() {
        let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        for rows in [&[8192, 8030][..], &[4056]] {
            let records = rows.iter().copied().map(checkpoint_record).collect();
            let batch = Batch::table(records, BatchMetadata::default()).unwrap();
            let expected = super::super::encode_sql_state(&batch).unwrap();
            let encoded = super::encode_checkpoint(
                &batch,
                runtime.incremental_reservation("ipc"),
                Some(runtime.compact_state_reservation("ipc")),
                true,
                || Ok(()),
            )
            .unwrap();
            assert_eq!(encoded.segment.bytes(), expected);
            let capacity = encoded.segment.shared_allocations().0.capacity();
            assert_eq!(runtime.compact_state_bytes(), capacity + 256);
            assert!(
                capacity <= expected.len() + 16_384,
                "{capacity} for {} bytes",
                expected.len()
            );
            drop(encoded);
            assert_eq!(runtime.take_compact_state_peak(), capacity + 256);
            assert_eq!(runtime.compact_state_bytes(), 0);
        }
    }

    #[test]
    fn small_variable_and_boundary_files_keep_incremental_growth() {
        let strings: ArrayRef = Arc::new(StringArray::from(vec!["abcdefgh"; 16_384]));
        let variable = RecordBatch::try_from_iter([("key", strings)]).unwrap();
        // 3,276 rows of five Int64 columns leave 32 bytes before 128 KiB.
        for record in [checkpoint_record(1), checkpoint_record(3276), variable] {
            let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();
            assert_eq!(super::buffer_sizes(&batch, true).unwrap().1, 0);
        }
    }

    #[test]
    fn sliced_checkpoint_prepays_visible_rows_and_refunds_a_failed_reservation() {
        let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        let pool = runtime.incremental_memory_pool();
        let batch = Batch::table(
            vec![checkpoint_record(16_384).slice(17, 4056)],
            BatchMetadata::default(),
        )
        .unwrap();
        assert_eq!(super::buffer_sizes(&batch, false).unwrap().1, 0);
        let capacity = super::buffer_sizes(&batch, true).unwrap().1;
        assert!((160_000..190_000).contains(&capacity));
        let limit = u64::try_from(capacity + 256).unwrap();
        let encode = |max| {
            runtime.set_compact_state_limit(Some(max), "ipc").unwrap();
            super::encode_checkpoint(
                &batch,
                runtime.incremental_reservation("ipc"),
                Some(runtime.compact_state_reservation("ipc")),
                true,
                || Ok(()),
            )
        };
        assert!(encode(limit - 1).is_err());
        assert_eq!(runtime.compact_state_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
        let encoded = encode(limit).unwrap();
        assert_eq!(
            encoded.segment.bytes(),
            super::super::encode_sql_state(&batch).unwrap()
        );
        drop(encoded);
        assert_eq!(runtime.compact_state_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }
}
