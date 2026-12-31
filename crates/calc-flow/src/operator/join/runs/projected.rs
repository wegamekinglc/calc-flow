use super::{BucketLookup, HotProjection, LocatorEntry, Prepared, RunId, RunPayloads};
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

struct ProjectedColumns {
    sequence: Vec<u64>,
    right_sequence: Option<Vec<u64>>,
    values: Vec<f64>,
}

impl ProjectedColumns {
    fn new(capacity: usize, include_right_sequence: bool) -> Self {
        Self {
            sequence: Vec::with_capacity(capacity),
            right_sequence: include_right_sequence.then(|| Vec::with_capacity(capacity)),
            values: Vec::with_capacity(capacity),
        }
    }

    fn extend_run<const LEFT: bool>(
        &mut self,
        (id, price): (u64, f64),
        retained: Operands<'_>,
        entries: &[LocatorEntry],
    ) -> Option<()> {
        let rows = entries.iter().map(|entry| usize::from(entry.locator.row));
        if price.is_nan() && rows.clone().any(|row| retained.price[row].is_nan()) {
            return None;
        }
        let left = Some(&mut self.sequence);
        let right = self.right_sequence.as_mut();
        let (repeated, gathered) = if LEFT { (left, right) } else { (right, left) };
        if let Some(sequence) = repeated {
            sequence.resize(sequence.len() + entries.len(), id);
        }
        if let Some(sequence) = gathered {
            let ids = retained.sequence?;
            sequence.extend(rows.clone().map(|row| ids[row]));
        }
        #[expect(
            clippy::if_same_then_else,
            reason = "keep the logical operand order used by the general float product"
        )]
        self.values.extend(rows.map(|row| {
            if LEFT {
                price * retained.price[row]
            } else {
                retained.price[row] * price
            }
        }));
        Some(())
    }

    fn into_columns(self) -> Vec<ArrayRef> {
        let mut columns = vec![Arc::new(UInt64Array::from(self.sequence)) as ArrayRef];
        if let Some(right_sequence) = self.right_sequence {
            columns.push(Arc::new(UInt64Array::from(right_sequence)));
        }
        columns.push(Arc::new(Float64Array::from(self.values)));
        columns
    }
}

#[cfg(test)]
thread_local! {
    static PROJECTED_OPERAND_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(in crate::operator::join) fn reset_projected_operand_reads() {
    PROJECTED_OPERAND_READS.set(0);
}

#[cfg(test)]
pub(in crate::operator::join) fn projected_operand_reads() -> usize {
    PROJECTED_OPERAND_READS.get()
}

struct RetainedCache<'a> {
    slots: [Option<(RunId, Operands<'a>)>; 2],
}

impl<'a> RetainedCache<'a> {
    fn new() -> Self {
        Self {
            slots: [None, None],
        }
    }

    fn get(
        &mut self,
        retained: &mut RunPayloads<'a>,
        run: RunId,
        sequence: Option<usize>,
        price: usize,
    ) -> Option<Operands<'a>> {
        if let Some((cached_run, operands)) = self.slots[0]
            && cached_run == run
        {
            return Some(operands);
        }
        if let Some((cached_run, operands)) = self.slots[1]
            && cached_run == run
        {
            return Some(operands);
        }
        #[cfg(test)]
        PROJECTED_OPERAND_READS.set(PROJECTED_OPERAND_READS.get() + 1);
        let operands = Operands::read(retained.record(run), sequence, price)?;
        self.slots[1] = self.slots[0];
        self.slots[0] = Some((run, operands));
        Some(operands)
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
        if LEFT
            && projection.right_sequence.is_none()
            && let Some(run) = self.probe.dimension
        {
            let factors = Operands::read(retained.record(run), None, retained_price)?;
            return self.gather_dimension(incoming, factors.price, range);
        }
        let buckets =
            BucketLookup::new(&retained.side.buckets, self.incoming.len().min(range.len()));
        self.gather_windows::<LEFT>(
            incoming,
            &buckets,
            retained,
            (retained_sequence, retained_price),
            projection.right_sequence.is_some(),
            range,
        )
    }

    fn gather_windows<const LEFT: bool>(
        &self,
        incoming: Operands<'_>,
        buckets: &BucketLookup<'_>,
        retained: &mut RunPayloads<'_>,
        (retained_sequence, retained_price): (Option<usize>, usize),
        include_right_sequence: bool,
        range: &Range<usize>,
    ) -> Option<Vec<ArrayRef>> {
        let mut cache = RetainedCache::new();
        let mut columns = ProjectedColumns::new(range.len(), include_right_sequence);
        for (position, window) in self.probe.windows(range.clone()) {
            let (id, price) = incoming.at(position);
            let bucket = buckets
                .get(self.incoming.groups[position])
                .expect("probed bucket");
            let entries = &bucket.active()[window];
            // Only adjacent locators can share a gather without reordering matches.
            for chunk in entries.chunk_by(|a, b| a.locator.run == b.locator.run) {
                let operands = cache.get(
                    retained,
                    chunk[0].locator.run,
                    retained_sequence,
                    retained_price,
                )?;
                columns.extend_run::<LEFT>((id, price), operands, chunk)?;
            }
        }
        Some(columns.into_columns())
    }

    fn gather_dimension(
        &self,
        incoming: Operands<'_>,
        factors: &[f64],
        range: &Range<usize>,
    ) -> Option<Vec<ArrayRef>> {
        // One hit per input row, so the output range also selects the input.
        let prices = &incoming.price[range.clone()];
        let groups = &self.incoming.groups[range.clone()];
        let values = if factors.iter().any(|factor| factor.is_nan()) {
            let mut out = Vec::with_capacity(range.len());
            for (&price, group) in prices.iter().zip(groups) {
                let factor = factors[group.index()];
                if price.is_nan() && factor.is_nan() {
                    return None;
                }
                out.push(price * factor);
            }
            out
        } else {
            let mut out = Vec::with_capacity(range.len());
            for (&price, group) in prices.iter().zip(groups) {
                out.push(price * factors[group.index()]);
            }
            out
        };
        let sequence = Arc::new(UInt64Array::from(
            incoming.sequence?[range.clone()].to_vec(),
        ));
        Some(vec![sequence, Arc::new(Float64Array::from(values))])
    }
}
