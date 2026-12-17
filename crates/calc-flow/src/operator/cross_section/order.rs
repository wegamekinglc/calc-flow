//! One ascending permutation per operand. A tie spans a half-open range of
//! positions. Its members always stay in canonical row order, even for top-k.

use std::{cmp::Ordering, ops::Range};

use super::{NullPlacement, RankTieMethod, Sample, SortDirection, apply_statistic};

#[derive(Default)]
pub(super) struct ValueOrder {
    indices: Vec<usize>,
    classes: Vec<Range<usize>>,
    nulls: usize,
}

impl ValueOrder {
    pub(super) fn new(samples: &[Sample], compare: impl Fn(usize, usize) -> Ordering) -> Self {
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
            indices,
            classes,
            nulls,
        }
    }

    pub(super) fn indices(&self) -> &[usize] {
        &self.indices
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
        let valid = self.indices.len();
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
        let null_rank = match placement {
            NullPlacement::Exclude => None,
            NullPlacement::First => value(0..leading),
            NullPlacement::Last => value(valid..ordered),
        };
        let mut result = vec![None; samples.len()];
        for class in &self.classes {
            let positions = directed(class, valid, direction == SortDirection::Descending);
            let statistic = value(positions.start + leading..positions.end + leading);
            for &row in &self.indices[class.clone()] {
                result[row] = statistic;
            }
        }
        if valid != samples.len() {
            for (row, sample) in samples.iter().enumerate() {
                match sample {
                    Sample::Null => result[row] = null_rank,
                    Sample::Nan(_) => result[row] = Some(f64::NAN),
                    Sample::Valid(_) => {}
                }
            }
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
            if average / self.indices.len() as f64 <= fraction {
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
        if (self.indices.len() as u64) < minimum {
            return mask;
        }
        for class in &self.classes {
            let count = selected(directed(class, self.indices.len(), top));
            for (ordinal, &row) in self.indices[class.clone()].iter().enumerate() {
                mask[row] = Some(ordinal < count);
            }
        }
        mask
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
