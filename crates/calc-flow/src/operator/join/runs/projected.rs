use super::{BucketLookup, HotProjection, Prepared, RunId, RunPayloads};
use datafusion::arrow::{
    array::{Array, ArrayRef, AsArray, Float64Array, UInt64Array},
    datatypes::{Float64Type, UInt64Type},
    record_batch::RecordBatch,
};
use std::{ops::Range, sync::Arc};

#[derive(Clone, Copy)]
struct Operands<'a> {
    sequence: Option<&'a [u64]>,
    price: &'a [f64],
}

impl<'a> Operands<'a> {
    fn read(record: &'a RecordBatch, sequence: Option<usize>, price: usize) -> Option<Self> {
        let price = record.column(price).as_primitive::<Float64Type>();
        if price.null_count() != 0 {
            return None;
        }
        let sequence = sequence.map(|index| record.column(index).as_primitive::<UInt64Type>());
        if sequence.is_some_and(|array| array.null_count() != 0) {
            return None;
        }
        Some(Self {
            sequence: sequence.map(|array| array.values().as_ref()),
            price: price.values(),
        })
    }

    fn at(self, row: usize) -> (u64, f64) {
        (
            self.sequence.map_or(0, |values| values[row]),
            self.price[row],
        )
    }
}

impl Prepared {
    /// Gather owned primitive output directly from ordered probe windows.
    /// Nulls and pairs of NaNs use the general gather and multiplication kernel.
    pub(super) fn gather_projected(
        &self,
        projection: HotProjection,
        left_width: usize,
        retained: &mut RunPayloads<'_>,
        range: &Range<usize>,
    ) -> Option<Vec<ArrayRef>> {
        if self.incoming_is_left {
            self.gather_primitive::<true>(projection, left_width, retained, range)
        } else {
            self.gather_primitive::<false>(projection, left_width, retained, range)
        }
    }

    fn gather_primitive<const LEFT: bool>(
        &self,
        projection: HotProjection,
        left_width: usize,
        retained: &mut RunPayloads<'_>,
        range: &Range<usize>,
    ) -> Option<Vec<ArrayRef>> {
        let left = (Some(projection.sequence), projection.left_price);
        let right = (
            projection.right_sequence.map(|column| column - left_width),
            projection.right_price - left_width,
        );
        let ((incoming_sequence, incoming_price), (retained_sequence, retained_price)) =
            if LEFT { (left, right) } else { (right, left) };
        let incoming = Operands::read(&self.incoming.payload, incoming_sequence, incoming_price)?;
        let buckets =
            BucketLookup::new(&retained.side.buckets, self.incoming.len().min(range.len()));
        let mut last: Option<(RunId, Operands<'_>)> = None;
        let mut sequence = Vec::with_capacity(range.len());
        let mut right_sequence = projection
            .right_sequence
            .map(|_| Vec::with_capacity(range.len()));
        let mut values = Vec::with_capacity(range.len());
        for (position, window) in self.probe.windows(range.clone()) {
            let (id, price) = incoming.at(position);
            let bucket = buckets
                .get(self.incoming.groups[position])
                .expect("probed bucket");
            let entries = &bucket.active()[window];
            for entry in entries {
                let locator = entry.locator;
                let operands = match last {
                    Some((run, operands)) if run == locator.run => operands,
                    _ => {
                        let record = retained.record(locator.run);
                        let operands = Operands::read(record, retained_sequence, retained_price)?;
                        last = Some((locator.run, operands));
                        operands
                    }
                };
                let (other_id, other_price) = operands.at(usize::from(locator.row));
                if price.is_nan() && other_price.is_nan() {
                    return None;
                }
                sequence.push(if LEFT { id } else { other_id });
                if let Some(right_sequence) = &mut right_sequence {
                    right_sequence.push(if LEFT { other_id } else { id });
                }
                #[expect(
                    clippy::if_same_then_else,
                    reason = "keep the logical operand order used by the general float product"
                )]
                values.push(if LEFT {
                    price * other_price
                } else {
                    other_price * price
                });
            }
        }
        let mut columns = vec![Arc::new(UInt64Array::from(sequence)) as ArrayRef];
        if let Some(right_sequence) = right_sequence {
            columns.push(Arc::new(UInt64Array::from(right_sequence)));
        }
        columns.push(Arc::new(Float64Array::from(values)));
        Some(columns)
    }
}
