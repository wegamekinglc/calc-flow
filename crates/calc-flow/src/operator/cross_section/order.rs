//! One ascending permutation per operand. A tie spans a half-open range of
//! positions. Its members always stay in canonical row order, even for top-k.

use std::{cmp::Ordering, ops::Range};

use super::{NullPlacement, RankTieMethod, Sample, SortDirection, apply_statistic};

#[derive(Default)]
pub(super) struct ValueOrder {
    indices: Vec<usize>,
    classes: Vec<Range<usize>>,
    nulls: usize,
    valid: usize,
}

impl ValueOrder {
    pub(super) fn new(samples: &[Sample], compare: impl Fn(usize, usize) -> Ordering) -> Self {
        // A dense strict order already gives each row its own rank. Retain
        // neither an identity permutation nor one range per singleton.
        if samples.iter().enumerate().all(|(i, sample)| {
            matches!(sample, Sample::Valid(_)) && (i == 0 || compare(i - 1, i).is_lt())
        }) {
            return Self {
                valid: samples.len(),
                ..Self::default()
            };
        }
        let mut indices = Vec::with_capacity(samples.len());
        let mut nulls = 0;
        for (index, sample) in samples.iter().enumerate() {
            match sample {
                Sample::Valid(_) => indices.push(index),
                Sample::Null => nulls += 1,
                Sample::Nan(_) => {}
            }
        }
        indices.sort_unstable_by(|&left, &right| compare(left, right).then(left.cmp(&right)));
        let mut classes = Vec::with_capacity(indices.len());
        let mut start = 0;
        for class in indices.chunk_by(|&a, &b| compare(a, b).is_eq()) {
            classes.push(start..start + class.len());
            start += class.len();
        }
        Self {
            valid: indices.len(),
            indices,
            classes,
            nulls,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.valid
    }

    pub(super) fn row(&self, index: usize) -> usize {
        if self.indices.is_empty() {
            index
        } else {
            self.indices[index]
        }
    }

    fn visit(&self, mut class: impl FnMut(Range<usize>, &[usize])) {
        if self.indices.is_empty() {
            for row in 0..self.valid {
                class(row..row + 1, std::slice::from_ref(&row));
            }
        } else {
            for range in &self.classes {
                class(range.clone(), &self.indices[range.clone()]);
            }
        }
    }

    pub(super) fn ranks(
        &self,
        samples: &[Sample],
        direction: SortDirection,
        method: RankTieMethod,
        placement: NullPlacement,
        minimum: u64,
        percentile: bool,
    ) -> Vec<Option<f64>> {
        let valid = self.valid;
        let leading = if placement == NullPlacement::First {
            self.nulls
        } else {
            0
        };
        let ordered = valid
            + if placement == NullPlacement::Exclude {
                0
            } else {
                self.nulls
            };
        let value = |positions| {
            apply_statistic(rank(positions, method), valid, minimum, ordered, percentile)
        };
        let mut result = vec![None; samples.len()];
        self.visit(|class, rows| {
            let positions = directed(&class, valid, direction == SortDirection::Descending);
            let statistic = value(positions.start + leading..positions.end + leading);
            for &row in rows {
                result[row] = statistic;
            }
        });
        if valid != samples.len() {
            let null_rank = match placement {
                NullPlacement::Exclude => None,
                NullPlacement::First => value(0..leading),
                NullPlacement::Last => value(valid..ordered),
            };
            fill_missing_ranks(&mut result, samples, null_rank);
        }
        result
    }

    pub(super) fn selection(
        &self,
        rows: usize,
        count: u64,
        include_ties: bool,
        minimum: u64,
        top: bool,
    ) -> Vec<Option<bool>> {
        let count = usize::try_from(count).unwrap_or(usize::MAX);
        self.mask(rows, minimum, top, |positions| {
            if include_ties && positions.start < count {
                positions.len()
            } else {
                count.saturating_sub(positions.start)
            }
        })
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "fraction selection uses the Float64 rank domain"
    )]
    pub(super) fn fraction(
        &self,
        rows: usize,
        fraction: f64,
        minimum: u64,
        top: bool,
    ) -> Vec<Option<bool>> {
        self.mask(rows, minimum, top, |positions| {
            let average = rank(positions.clone(), RankTieMethod::Average);
            if average / self.valid as f64 <= fraction {
                positions.len()
            } else {
                0
            }
        })
    }

    fn mask(
        &self,
        rows: usize,
        minimum: u64,
        top: bool,
        selected: impl Fn(Range<usize>) -> usize,
    ) -> Vec<Option<bool>> {
        let mut mask = vec![None; rows];
        if (self.valid as u64) < minimum {
            return mask;
        }
        self.visit(|class, members| {
            let count = selected(directed(&class, self.valid, top));
            for (ordinal, &row) in members.iter().enumerate() {
                mask[row] = Some(ordinal < count);
            }
        });
        mask
    }
}

fn fill_missing_ranks(result: &mut [Option<f64>], samples: &[Sample], null_rank: Option<f64>) {
    for (output, sample) in result.iter_mut().zip(samples) {
        match sample {
            Sample::Null => *output = null_rank,
            Sample::Nan(_) => *output = Some(f64::NAN),
            Sample::Valid(_) => {}
        }
    }
}

fn directed(class: &Range<usize>, valid: usize, descending: bool) -> Range<usize> {
    if descending {
        valid - class.end..valid - class.start
    } else {
        class.clone()
    }
}

fn rank(positions: Range<usize>, method: RankTieMethod) -> f64 {
    let first = f64::from(u32::try_from(positions.start + 1).unwrap_or(u32::MAX));
    let last = f64::from(u32::try_from(positions.end).unwrap_or(u32::MAX));
    match method {
        RankTieMethod::Average => first.midpoint(last),
        RankTieMethod::Min => first,
        RankTieMethod::Max => last,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strictly_increasing_values_need_no_permutation_or_tie_storage() {
        let samples = [Sample::Valid(-0.0), Sample::Valid(0.0), Sample::Valid(2.0)];
        let order = ValueOrder::new(&samples, |a, b| a.cmp(&b));
        assert_eq!(
            order.selection(3, 1, false, 1, true),
            [Some(false), Some(false), Some(true)]
        );
        assert_eq!(order.indices.capacity(), 0);
        assert_eq!(order.classes.capacity(), 0);
    }
}
