//! Output storage for complete, distinct mean cycles.

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use datafusion::arrow::buffer::ScalarBuffer;

use super::{super::internal_error, Float64Array, MeanLane, Result};

// Align the first tick so that lanes writing full groups of eight doubles
// never share a 64-byte line. Shorter strides keep private value buffers.
const LINE_VALUES: usize = 64 / size_of::<f64>();
const PADDING: usize = LINE_VALUES - 1;

pub(super) enum MeanOutput {
    Local(Vec<f64>),
    Direct {
        cells: Arc<Vec<AtomicU64>>,
        offset: usize,
    },
}

impl MeanOutput {
    pub(super) fn overhead(width: usize, lanes: usize) -> usize {
        // The state table budgets two rows' worth of values per input row.
        // Allow both conversions to allocate separately, plus the first tick,
        // alignment padding and the Arc header. Width <= 128 and lanes <= 4.
        let metadata = (lanes + 1) * size_of::<Self>() + lanes * size_of::<MeanLane>();
        if !(width / lanes).is_multiple_of(LINE_VALUES) {
            return metadata;
        }
        metadata
            + (width + 2 * PADDING) * size_of::<u64>()
            + size_of::<Vec<AtomicU64>>()
            + 2 * size_of::<usize>()
    }

    pub(super) fn new(rows: usize, width: usize, lanes: usize) -> Self {
        if !(width / lanes).is_multiple_of(LINE_VALUES) {
            return Self::Local(Vec::with_capacity(rows));
        }
        let cells = vec![0_u64; rows + PADDING]
            .into_iter()
            .map(AtomicU64::new)
            .collect::<Vec<_>>();
        let offset = cells.as_ptr().align_offset(64);
        Self::Direct {
            cells: Arc::new(cells),
            offset,
        }
    }

    pub(super) fn for_lane(&self, rows: usize) -> Self {
        match self {
            Self::Local(_) => Self::Local(Vec::with_capacity(rows)),
            Self::Direct { cells, offset } => Self::Direct {
                cells: Arc::clone(cells),
                offset: *offset,
            },
        }
    }

    #[inline]
    pub(super) fn write(&mut self, row: usize, value: f64) {
        match self {
            Self::Local(values) => values.push(value),
            Self::Direct { cells, offset } => {
                // Each row has one writer. The operator drains every task
                // and regains exclusive ownership before reading any bits.
                cells[*offset + row].store(value.to_bits(), Ordering::Relaxed);
            }
        }
    }

    pub(super) fn into_local(self) -> Vec<f64> {
        match self {
            Self::Local(values) => values,
            Self::Direct { .. } => Vec::new(),
        }
    }

    pub(super) fn finish(
        self,
        first: &Float64Array,
        results: &[(MeanLane, Vec<f64>)],
    ) -> Result<ScalarBuffer<f64>> {
        match self {
            Self::Direct { cells, offset } => {
                let cells = Arc::try_unwrap(cells)
                    .map_err(|_| internal_error("rolling mean output still has a writer"))?;
                let mut values = cells
                    .into_iter()
                    .map(|cell| f64::from_bits(cell.into_inner()))
                    .collect::<Vec<_>>();
                let rows = values.len() - PADDING;
                values[offset..offset + first.len()].copy_from_slice(first.values());
                Ok(ScalarBuffer::new(values.into(), offset, rows))
            }
            Self::Local(mut values) => {
                let stride = first.len() / results.len();
                values.extend_from_slice(first.values());
                for start in (0..results[0].1.len()).step_by(stride) {
                    for (_, lane) in results {
                        #[cfg(test)]
                        super::COPIED_MEAN_VALUES.set(super::COPIED_MEAN_VALUES.get() + stride);
                        values.extend_from_slice(&lane[start..start + stride]);
                    }
                }
                Ok(values.into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Float64Array, MeanOutput};

    #[test]
    fn mean_worker_uses_reserved_output_storage() {
        use crate::state::{EntityKey, StateTable};
        use datafusion::arrow::array::Array;

        for width in [4, 16] {
            let mut table = StateTable::with_checkpointing(true);
            table.add_numeric_rows_column("mean", 20);
            table.begin().unwrap();
            let order = (0..width)
                .map(|key| table.resolve_or_append(EntityKey::new(vec![key])).unwrap())
                .collect::<Vec<_>>();
            table.commit().unwrap();
            let values = Float64Array::from(vec![2.0; 262_144]);
            table.begin().unwrap();
            let (first, mut lanes) = table
                .split_mean_cycle(&order, &values, false, 20, 2)
                .unwrap();
            let output = MeanOutput::new(values.len(), order.len(), 2);
            let mut writers = lanes
                .iter()
                .map(|lane| output.for_lane(lane.row_count()))
                .collect::<Vec<_>>();
            let allocation = allocation_counter::measure(|| {
                for (lane, writer) in lanes.iter_mut().zip(&mut writers) {
                    lane.evaluate_into(|_| Ok(()), |row, value| writer.write(row, value))
                        .unwrap();
                }
            });
            // Neither worker may allocate a value buffer or validity bitmap.
            assert!(allocation.bytes_total < 4096, "{allocation:?}");
            let results = lanes
                .into_iter()
                .zip(writers.into_iter().map(MeanOutput::into_local))
                .collect::<Vec<_>>();
            let merged = output.finish(&first, &results).unwrap();
            let nulls =
                super::super::interleave_validity(&first, &results, order.len() / 2, merged.len());
            let result = Float64Array::new(merged, nulls);
            assert_eq!(result.len(), values.len());
            assert_eq!(result.null_count(), order.len() * 19);
            assert_eq!(result.value(order.len() * 19).to_bits(), 2.0_f64.to_bits());
            table.rollback().unwrap();
        }
    }

    #[test]
    fn direct_output_waits_for_exclusive_ownership() {
        let output = MeanOutput::new(32, 16, 2);
        let writer = output.for_lane(8);
        let first = Float64Array::from(vec![0.0; 16]);
        assert!(output.finish(&first, &[]).is_err());
        drop(writer);
    }

    #[test]
    fn direct_output_preserves_first_tick_and_worker_bits() {
        let first = Float64Array::from(vec![-0.0; 16]);
        let output = MeanOutput::new(32, 16, 2);
        let mut left = output.for_lane(8);
        let mut right = output.for_lane(8);
        let nan = f64::from_bits(0x7ff8_0000_0000_0005);
        for row in 0..8 {
            right.write(24 + row, nan);
            left.write(16 + row, f64::NEG_INFINITY);
        }
        drop((left, right));
        let values = output.finish(&first, &[]).unwrap();
        assert_eq!(values.len(), 32);
        assert!(
            values[..16]
                .iter()
                .all(|x| x.to_bits() == (-0.0_f64).to_bits())
        );
        assert!(
            values[16..24]
                .iter()
                .all(|x| x.to_bits() == f64::NEG_INFINITY.to_bits())
        );
        assert!(values[24..].iter().all(|x| x.to_bits() == nan.to_bits()));
    }
}
