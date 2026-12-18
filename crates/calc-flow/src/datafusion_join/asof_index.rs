//! Generic equality ASOF index over right input batches.

use std::{cmp::Reverse, sync::Arc};

use ahash::RandomState;
use datafusion::{
    arrow::{
        array::{Array, ArrayRef, StringArray, UInt64Array, new_null_array},
        compute::{interleave, take},
        record_batch::RecordBatch,
    },
    common::{DataFusionError, Result as DataFusionResult},
};

use super::{AsofSpec, arrow, project_columns, timestamps};

#[derive(Clone, Copy)]
struct Entry {
    time: i64,
    position: u64,
}

type Entries = hashbrown::HashMap<String, Vec<Entry>, RandomState>;

pub(super) struct AsofIndex {
    latest: Entries,
    outputs: Vec<ArrayRef>,
}

// Each chunked position sorts in the same order as the original input.
// In the single-array path the entire u64 is a flat row number.
fn unpack(position: u64) -> (usize, usize) {
    let batch = usize::try_from(position >> 32).expect("batch index fits usize");
    let row = usize::try_from(position & u64::from(u32::MAX)).expect("row index fits usize");
    (batch, row)
}

fn can_interleave(spec: &AsofSpec, batch_size: usize) -> bool {
    // Arrow visits each source array per output chunk. Bound that work
    // for fragmented inputs and preserve concat-then-take byte accounting
    // for strings, dictionaries, views and nested values.
    let batches = &spec.right.batches;
    let data_type = spec.right.schema.field(spec.right_output).data_type();
    batches.len() > 1
        && batches.len() <= batch_size
        && u32::try_from(batches.len()).is_ok()
        && data_type.primitive_width().is_some()
        && batches.iter().all(|b| u32::try_from(b.num_rows()).is_ok())
}

fn index_batch(
    latest: &mut Entries,
    batch: usize,
    right: &RecordBatch,
    key: usize,
    time: usize,
) -> DataFusionResult<()> {
    let keys = right
        .column(key)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| DataFusionError::Internal("native ASOF key must be Utf8".into()))?;
    let times = timestamps(right.column(time))?;
    let prefix = (batch as u64) << 32;
    for row in 0..times.len() {
        if keys.is_null(row) {
            continue;
        }
        let Some(time) = times.get(row) else {
            continue;
        };
        let position = prefix | row as u64;
        latest
            .entry_ref(keys.value(row))
            .or_default()
            .push(Entry { time, position });
    }
    Ok(())
}

impl AsofIndex {
    pub(super) fn build(spec: &AsofSpec, batch_size: usize) -> DataFusionResult<Self> {
        let columns = [
            spec.right_key,
            spec.right_time,
            spec.right_sequence,
            spec.right_output,
        ];
        let batches = &spec.right.batches;
        if batches.len() == 1 || can_interleave(spec, batch_size) {
            return Self::from_batches(batches, columns);
        }
        let (projected, indices) = project_columns(&spec.right, &columns)?;
        Self::from_batches(
            &[projected],
            [indices[0], indices[1], indices[2], indices[3]],
        )
    }

    fn from_batches(
        batches: &[RecordBatch],
        [key, time, sequence, output]: [usize; 4],
    ) -> DataFusionResult<Self> {
        let mut latest = Entries::with_hasher(RandomState::new());
        let mut sequences = Vec::with_capacity(batches.len());
        let mut outputs = Vec::with_capacity(batches.len());
        for (batch, right) in batches.iter().enumerate() {
            index_batch(&mut latest, batch, right, key, time)?;
            sequences.push(
                right
                    .column(sequence)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .ok_or_else(|| {
                        DataFusionError::Internal("native ASOF sequence must be UInt64".into())
                    })?,
            );
            outputs.push(Arc::clone(right.column(output)));
        }
        select_winners(&mut latest, &sequences);
        Ok(Self { latest, outputs })
    }

    pub(super) fn lookup(&self, key: &str, time: i64) -> Option<u64> {
        let entries = self.latest.get(key)?;
        let index = entries
            .binary_search_by_key(&time, |entry| entry.time)
            .ok()?;
        Some(entries[index].position)
    }

    pub(super) fn gather(&self, matches: &UInt64Array) -> DataFusionResult<ArrayRef> {
        if let [output] = self.outputs.as_slice() {
            return take(output, matches, None).map_err(arrow);
        }
        let mut arrays = self.outputs.iter().map(AsRef::as_ref).collect::<Vec<_>>();
        let missing = (arrays.len(), 0);
        let null;
        if matches.null_count() != 0 {
            null = new_null_array(arrays[0].data_type(), 1);
            arrays.push(null.as_ref());
        }
        let indices = matches
            .iter()
            .map(|position| position.map_or(missing, unpack))
            .collect::<Vec<_>>();
        interleave(&arrays, &indices).map_err(arrow)
    }
}

fn select_winners(latest: &mut Entries, sequences: &[&UInt64Array]) {
    // Only ties read the original sequences. NULLS FIRST, then descending
    // sequence and finally the earliest row in batch order.
    let priority = |position| {
        let (batch, row) = if sequences.len() == 1 {
            (0, usize::try_from(position).expect("flat row fits usize"))
        } else {
            unpack(position)
        };
        let column = sequences[batch];
        let sequence = (!column.is_null(row)).then(|| Reverse(column.value(row)));
        (sequence, position)
    };
    for entries in latest.values_mut() {
        entries.sort_unstable_by_key(|entry| entry.time);
        entries.dedup_by(|other, winner| {
            if other.time != winner.time {
                return false;
            }
            if priority(other.position) < priority(winner.position) {
                winner.position = other.position;
            }
            true
        });
    }
}
