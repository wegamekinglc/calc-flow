use std::borrow::Cow;

use super::{MemoryReservation, Result, checked_bytes, df_error, ensure_reservation};

pub(super) struct DirtyGroups {
    bits: Vec<u64>,
    slots: Vec<usize>,
    reservation: MemoryReservation,
}

impl DirtyGroups {
    pub(super) fn empty(reservation: MemoryReservation) -> Self {
        Self {
            bits: Vec::new(),
            slots: Vec::new(),
            reservation,
        }
    }

    pub(super) fn slots(&self) -> &[usize] {
        &self.slots
    }

    /// Preserve insertion order for the next checkpoint while exporting in
    /// canonical slot order. A dense bitmap costs less to scan than sorting.
    pub(super) fn ordered_slots(&self) -> Cow<'_, [usize]> {
        if self.slots.is_sorted() {
            return Cow::Borrowed(&self.slots);
        }
        if self.slots.len() < self.bits.len() {
            let mut slots = self.slots.clone();
            slots.sort_unstable();
            return Cow::Owned(slots);
        }
        let mut slots = Vec::with_capacity(self.slots.len());
        for (index, &word) in self.bits.iter().enumerate() {
            let mut remaining = word;
            while remaining != 0 {
                slots.push(64 * index + remaining.trailing_zeros() as usize);
                remaining &= remaining - 1;
            }
        }
        Cow::Owned(slots)
    }

    pub(super) fn prepare(&self, groups: usize, name: &str) -> Result<Option<Self>> {
        if groups <= self.slots.capacity() {
            return Ok(None);
        }
        let capacity = groups
            .max(4)
            .checked_next_power_of_two()
            .ok_or_else(|| df_error(name, "dirty group capacity overflowed"))?;
        let words = capacity.div_ceil(64);
        let bytes = checked_bytes(
            4096,
            [(capacity, size_of::<usize>()), (words, size_of::<u64>())],
            name,
        )?;
        let reservation = self.reservation.new_empty();
        ensure_reservation(&reservation, bytes, name)?;
        let mut bits = vec![0; words];
        bits[..self.bits.len()].copy_from_slice(&self.bits);
        let mut slots = Vec::with_capacity(capacity);
        slots.extend_from_slice(&self.slots);
        Ok(Some(Self {
            bits,
            slots,
            reservation,
        }))
    }

    pub(super) fn mark(&mut self, slot: usize) {
        let bit = 1u64 << (slot % 64);
        let word = &mut self.bits[slot / 64];
        if *word & bit == 0 {
            *word |= bit;
            self.slots.push(slot);
        }
    }

    pub(super) fn clear(&mut self) {
        if self.slots.len() >= self.bits.len() {
            self.bits.fill(0);
        } else {
            for &slot in &self.slots {
                self.bits[slot / 64] &= !(1u64 << (slot % 64));
            }
        }
        self.slots.clear();
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        Batch, BatchMetadata, CancellationToken, EdgeCollector, JsonMap, OperatorMetadata,
        SqlOperator, StreamJobContext, StreamOperator, StreamOperatorContext,
    };
    use datafusion::arrow::{
        array::{ArrayRef, Int64Array},
        record_batch::RecordBatch,
    };
    use std::sync::Arc;

    #[test]
    fn test_stream_perf_checkpoint_reuses_ordered_dirty_slots() {
        use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryConsumer, MemoryPool};
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let reservation = MemoryConsumer::new("dirty").register(&pool);
        let mut dirty = super::DirtyGroups::empty(reservation)
            .prepare(1024, "sql")
            .unwrap()
            .unwrap();
        for slot in [0, 63, 64, 64, 511, 1023] {
            dirty.mark(slot);
        }
        let ordered = dirty.ordered_slots();
        assert_eq!(ordered.as_ref(), [0, 63, 64, 511, 1023]);
        assert_eq!(ordered.as_ptr(), dirty.slots().as_ptr());
        dirty.clear();
        for slot in [1023, 511, 64, 63, 0] {
            dirty.mark(slot);
        }
        assert_eq!(dirty.ordered_slots().as_ref(), [0, 63, 64, 511, 1023]);
        assert_eq!(dirty.slots(), [1023, 511, 64, 63, 0]);
        dirty.clear();
        for slot in (0..1024).rev().step_by(3) {
            dirty.mark(slot);
        }
        assert_eq!(
            dirty.ordered_slots().as_ref(),
            (0..1024).step_by(3).collect::<Vec<_>>()
        );
        dirty.clear();
        dirty.mark(0);
        assert_eq!(dirty.ordered_slots().as_ref(), [0]);
    }

    #[tokio::test]
    async fn test_checkpoint_disabled_sql_aggregates_without_allocating_dirty_groups() {
        let mut operator = SqlOperator::new(
            "totals",
            "SELECT value, COUNT(*) AS n FROM events GROUP BY value",
            vec!["events".into()],
            vec![],
        )
        .unwrap();
        let job = StreamJobContext::new(1, "sql", JsonMap::new(), None, CancellationToken::new())
            .with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "totals", None);
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        for values in [vec![1, 2], vec![1, 3]] {
            let record = RecordBatch::try_from_iter(vec![(
                "value",
                Arc::new(Int64Array::from(values)) as ArrayRef,
            )])
            .unwrap();
            operator
                .process_data(
                    "events",
                    Batch::table(vec![record], BatchMetadata::default()).unwrap(),
                    &context,
                    &mut output,
                )
                .await
                .unwrap();
            let state = operator.incremental.as_ref().unwrap();
            assert!(state.dirty.slots.is_empty());
            assert_eq!(state.dirty.slots.capacity(), 0);
            assert_eq!(state.dirty.bits.capacity(), 0);
            assert_eq!(state.dirty.reservation.size(), 0);
        }
        let emitted = output.drain("output");
        let batches = emitted
            .last()
            .unwrap()
            .as_data()
            .unwrap()
            .table_payload()
            .unwrap()
            .batches();
        let total = batches
            .iter()
            .map(|batch| {
                batch
                    .column_by_name("n")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .sum::<i64>()
            })
            .sum::<i64>();
        assert_eq!(total, 4);
        assert_eq!(operator.incremental.as_ref().unwrap().group_count(), 3);
    }
}
