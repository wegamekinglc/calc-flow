//! Exact columnar equivalent of the existing one-row Arrow slice charge.
//!
//! Nested/dictionary/view arrays keep the generic Arrow measurement path in
//! `super::output_chunk`. Primitive and byte-array columns do not allocate a
//! Batch per row. The per-column pieces are shared with the nested-aware
//! charging plan so both paths price flat columns identically.

use datafusion::arrow::{
    array::{Array, BinaryArray, LargeBinaryArray, LargeStringArray, OffsetSizeTrait, StringArray},
    buffer::NullBuffer,
    datatypes::DataType,
    record_batch::RecordBatch,
};

use crate::{Result, batch::checked_accumulate};

pub(crate) enum RowCosts {
    Fixed(usize),
    Variable(Vec<usize>),
}

pub(crate) enum Offsets<'a> {
    Narrow(&'a [i32]),
    Wide(&'a [i64]),
}

pub(crate) fn fixed_width(data_type: &DataType) -> Option<usize> {
    data_type.primitive_width().or(match data_type {
        DataType::Null => Some(0),
        DataType::Boolean => Some(1),
        DataType::Utf8 | DataType::Binary => Some(2 * size_of::<i32>()),
        DataType::LargeUtf8 | DataType::LargeBinary => Some(2 * size_of::<i64>()),
        _ => None,
    })
}

/// The terminal offset belongs to each emitted array, in addition to its row offsets.
pub(crate) fn terminal_offset_width(data_type: &DataType) -> usize {
    match data_type {
        DataType::Utf8 | DataType::Binary | DataType::List(_) | DataType::Map(_, _) => {
            size_of::<i32>()
        }
        DataType::LargeUtf8 | DataType::LargeBinary | DataType::LargeList(_) => size_of::<i64>(),
        _ => 0,
    }
}

pub(crate) fn variable_offsets(column: &dyn Array) -> Option<Offsets<'_>> {
    match column.data_type() {
        DataType::Utf8 => Some(Offsets::Narrow(
            column
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value_offsets(),
        )),
        DataType::Binary => Some(Offsets::Narrow(
            column
                .as_any()
                .downcast_ref::<BinaryArray>()
                .unwrap()
                .value_offsets(),
        )),
        DataType::LargeUtf8 => Some(Offsets::Wide(
            column
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .unwrap()
                .value_offsets(),
        )),
        DataType::LargeBinary => Some(Offsets::Wide(
            column
                .as_any()
                .downcast_ref::<LargeBinaryArray>()
                .unwrap()
                .value_offsets(),
        )),
        _ => None,
    }
}

fn add_offset_charges<O: OffsetSizeTrait>(
    rows: &mut [usize],
    offsets: &[O],
    check: &mut (impl FnMut() -> Result<()> + ?Sized),
) -> Result<()> {
    for (index, (cost, pair)) in rows.iter_mut().zip(offsets.windows(2)).enumerate() {
        super::output_chunk::tick(index, check)?;
        let width = (pair[1] - pair[0])
            .to_usize()
            .expect("validated Arrow offsets fit the address space");
        *cost = checked_accumulate(*cost, width, "batch")?;
    }
    Ok(())
}

impl Offsets<'_> {
    #[cfg(test)]
    pub(crate) fn add_charges(&self, rows: &mut [usize]) -> Result<()> {
        self.add_charges_checked(rows, &mut || Ok(()))
    }
    pub(crate) fn add_charges_checked(
        &self,
        rows: &mut [usize],
        check: &mut (impl FnMut() -> Result<()> + ?Sized),
    ) -> Result<()> {
        match self {
            Self::Narrow(offsets) => add_offset_charges(rows, offsets, check),
            Self::Wide(offsets) => add_offset_charges(rows, offsets, check),
        }
    }

    pub(crate) fn total_width(&self) -> usize {
        match self {
            Self::Narrow(offsets) => offset_width(offsets),
            Self::Wide(offsets) => offset_width(offsets),
        }
    }

    pub(crate) fn value_width(&self, row: usize) -> usize {
        match self {
            Self::Narrow(offsets) => usize::try_from(offsets[row + 1] - offsets[row])
                .expect("validated Arrow offsets fit the address space"),
            Self::Wide(offsets) => usize::try_from(offsets[row + 1] - offsets[row])
                .expect("validated Arrow offsets fit the address space"),
        }
    }
}

fn offset_width<O: OffsetSizeTrait>(offsets: &[O]) -> usize {
    let first = offsets.first().expect("Arrow offsets contain a start");
    let last = offsets.last().expect("Arrow offsets contain an end");
    (*last - *first)
        .to_usize()
        .expect("validated Arrow offsets fit the address space")
}

#[derive(Default)]
pub(crate) struct ColumnCharges<'a> {
    pub(crate) fixed: usize,
    pub(crate) variable: Vec<Offsets<'a>>,
    pub(crate) validity: Vec<&'a NullBuffer>,
}

impl<'a> ColumnCharges<'a> {
    /// Charges one flat (primitive or byte-array) column per row, or reports
    /// `false` when the column needs the nested-aware path.
    pub(crate) fn add_flat_column(&mut self, column: &'a dyn Array) -> Result<bool> {
        let Some(width) = fixed_width(column.data_type()) else {
            return Ok(false);
        };
        self.fixed = checked_accumulate(self.fixed, width, "batch")?;
        self.variable.extend(variable_offsets(column));
        self.validity.extend(column.nulls());
        Ok(true)
    }

    pub(crate) fn read(record: &'a RecordBatch) -> Result<Option<Self>> {
        let mut charges = Self::default();
        for column in record.columns() {
            if !charges.add_flat_column(column.as_ref())? {
                return Ok(None);
            }
        }
        Ok(Some(charges))
    }

    fn add_null_charges(
        &self,
        rows: &mut [usize],
        check: &mut (impl FnMut() -> Result<()> + ?Sized),
    ) -> Result<()> {
        // Arrow removes a zero-null bitmap when constructing ArrayData for a
        // one-row slice. Only a null row incurs the one-byte charge.
        for nulls in &self.validity {
            for (index, (cost, valid)) in rows.iter_mut().zip(nulls.iter()).enumerate() {
                super::output_chunk::tick(index, check)?;
                *cost = checked_accumulate(*cost, usize::from(!valid), "batch")?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn materialize(&self, row_count: usize) -> Result<RowCosts> {
        self.materialize_checked(row_count, &mut || Ok(()))
    }
    pub(crate) fn materialize_checked(
        &self,
        row_count: usize,
        check: &mut (impl FnMut() -> Result<()> + ?Sized),
    ) -> Result<RowCosts> {
        check()?;
        if self.is_fixed() {
            return Ok(RowCosts::Fixed(self.fixed));
        }
        let mut rows = vec![self.fixed; row_count];
        for offsets in &self.variable {
            offsets.add_charges_checked(&mut rows, check)?;
        }
        self.add_null_charges(&mut rows, check)?;
        Ok(RowCosts::Variable(rows))
    }

    fn is_fixed(&self) -> bool {
        self.variable.is_empty() && self.validity.is_empty()
    }

    fn total(&self, row_count: usize) -> Option<usize> {
        let fixed = self.fixed.checked_mul(row_count)?;
        self.variable
            .iter()
            .map(Offsets::total_width)
            .chain(self.validity.iter().map(|nulls| nulls.null_count()))
            .try_fold(fixed, usize::checked_add)
    }
}

impl RowCosts {
    pub(crate) fn try_total(record: &RecordBatch) -> Result<Option<usize>> {
        Ok(ColumnCharges::read(record)?.and_then(|charges| charges.total(record.num_rows())))
    }

    #[cfg(test)]
    fn try_new(record: &RecordBatch) -> Result<Option<Self>> {
        let Some(charges) = ColumnCharges::read(record)? else {
            return Ok(None);
        };
        charges.materialize(record.num_rows()).map(Some)
    }

    pub(crate) fn get(&self, row: usize) -> usize {
        match self {
            Self::Fixed(cost) => *cost,
            Self::Variable(costs) => costs[row],
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, NullArray};

    use super::*;
    use crate::{Batch, BatchMetadata};

    #[test]
    fn columnar_row_charges_match_arrow_for_slices_nulls_and_variable_values() {
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Float64Array::from(vec![
                Some(1.0),
                None,
                Some(3.0),
                Some(4.0),
            ])),
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            Arc::new(BooleanArray::from(vec![
                Some(true),
                None,
                Some(false),
                Some(true),
            ])),
            Arc::new(StringArray::from(vec![
                Some("wide"),
                None,
                Some("中文"),
                Some(""),
            ])),
            Arc::new(LargeStringArray::from(vec![
                Some("a"),
                Some("bc"),
                None,
                Some("def"),
            ])),
            Arc::new(BinaryArray::from(vec![
                Some(b"a".as_slice()),
                None,
                Some(b"bc"),
                Some(b""),
            ])),
            Arc::new(LargeBinaryArray::from(vec![
                Some(b"ab".as_slice()),
                Some(b""),
                None,
                Some(b"x"),
            ])),
            Arc::new(NullArray::new(4)),
        ];
        let record = RecordBatch::try_from_iter(
            columns
                .into_iter()
                .enumerate()
                .map(|(index, array)| (format!("c{index}"), array)),
        )
        .unwrap();
        for record in [record.clone(), record.slice(1, 3), record.slice(2, 1)] {
            let costs = RowCosts::try_new(&record).unwrap().unwrap();
            let mut expected_total = 0;
            for index in 0..record.num_rows() {
                let oracle = Batch::table(vec![record.slice(index, 1)], BatchMetadata::default())
                    .unwrap()
                    .estimated_bytes()
                    .unwrap();
                assert_eq!(costs.get(index), oracle, "row {index}");
                expected_total += oracle;
            }
            assert_eq!(RowCosts::try_total(&record).unwrap(), Some(expected_total));
        }
    }

    #[test]
    fn fixed_width_charges_do_not_depend_on_row_count() {
        let record = RecordBatch::try_from_iter(vec![(
            "value",
            Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef,
        )])
        .unwrap();
        assert!(matches!(
            RowCosts::try_new(&record).unwrap(),
            Some(RowCosts::Fixed(8))
        ));
    }

    #[test]
    fn whole_record_charge_matches_row_sums_without_per_row_allocations() {
        fn record(rows: usize) -> RecordBatch {
            RecordBatch::try_from_iter(vec![
                (
                    "value",
                    Arc::new(Float64Array::from(vec![Some(1.0); rows])) as ArrayRef,
                ),
                (
                    "text",
                    Arc::new(StringArray::from(
                        (0..rows)
                            .map(|index| if index % 3 == 0 { None } else { Some("中文") })
                            .collect::<Vec<_>>(),
                    )) as ArrayRef,
                ),
            ])
            .unwrap()
        }

        for record in [record(32), record(4096).slice(3, 4000), record(0)] {
            let rows = RowCosts::try_new(&record).unwrap().unwrap();
            let expected = (0..record.num_rows()).map(|row| rows.get(row)).sum();
            let measured = allocation_counter::measure(|| {
                assert_eq!(RowCosts::try_total(&record).unwrap(), Some(expected));
            });
            assert!(
                measured.bytes_total < 1024,
                "row count {}: {} allocated bytes",
                record.num_rows(),
                measured.bytes_total
            );
        }
    }
}
