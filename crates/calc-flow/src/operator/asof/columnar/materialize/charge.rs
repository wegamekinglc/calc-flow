use super::{
    AlignedRuns, ColumnarState, OutputPlan, OutputSources, RowLocator, Selection, SideLayout,
    invalid,
};
use crate::Result;
use crate::operator::asof::columnar::run::{
    logical_array_indices_charge, logical_array_range_charge, logical_full_selection_charge,
    logical_null_charge,
};
use datafusion::arrow::buffer::BooleanBuffer;
use datafusion::arrow::record_batch::RecordBatch;
use std::collections::BTreeMap;

impl ColumnarState {
    pub(in crate::operator::asof) fn plan_output<'a>(
        &'a self,
        selection: &'a Selection,
        projection: Option<&'a [(usize, usize)]>,
    ) -> Result<OutputPlan<'a>> {
        validate_projection(projection)?;
        let charge = |side| match projection {
            Some(fields) => self.side_output_charge(
                selection,
                side,
                &fields
                    .iter()
                    .filter_map(move |&(source, column)| (source == side).then_some(column)),
            ),
            None => self.side_output_charge(selection, side, &(0..self.column_count(side))),
        };
        let (left_charge, left) = charge(0)?;
        let (right_charge, right) = charge(1)?;
        Ok(OutputPlan {
            state: self,
            projection,
            sources: OutputSources::Selected(selection, [left, right]),
            charge: add_charge(left_charge, right_charge)?,
        })
    }

    pub(in crate::operator::asof) fn plan_aligned_output<'a>(
        &'a self,
        runs: AlignedRuns,
        projection: Option<&'a [(usize, usize)]>,
    ) -> Result<OutputPlan<'a>> {
        validate_projection(projection)?;
        let record = |side, id| {
            self.run(side, id)
                .payload_record()
                .expect("aligned ASOF run has a complete live payload")
        };
        let [left, right] = [record(0, runs.left), record(1, runs.right)];
        let charge = |side, record: &RecordBatch| match projection {
            Some(fields) => self.aligned_side_charge(
                side,
                record,
                fields
                    .iter()
                    .filter_map(move |&(source, column)| (source == side).then_some(column)),
            ),
            None => self.aligned_side_charge(side, record, 0..self.column_count(side)),
        };
        Ok(OutputPlan {
            state: self,
            projection,
            sources: OutputSources::Aligned([left, right]),
            charge: add_charge(charge(0, left)?, charge(1, right)?)?,
        })
    }

    fn aligned_side_charge(
        &self,
        side: usize,
        record: &RecordBatch,
        columns: impl Iterator<Item = usize> + Clone,
    ) -> Result<usize> {
        let charge = self.column_overhead(side, columns.clone(), record.num_rows(), 0)?;
        complete_record_charge(record, columns, charge)
    }

    fn side_output_charge(
        &self,
        selection: &Selection,
        side: usize,
        columns: &(impl Iterator<Item = usize> + Clone),
    ) -> Result<(usize, SideLayout<'_>)> {
        if columns.clone().next().is_none() {
            return Ok((0, SideLayout::Unused));
        }
        let (locators, validity) = if side == 0 {
            (&selection.left, None)
        } else {
            (&selection.right, Some(&selection.right_validity))
        };
        let unmatched = validity.map_or(0, |bits| locators.len() - bits.count_set_bits());
        let overhead = self.column_overhead(side, columns.clone(), locators.len(), unmatched)?;
        if unmatched == 0
            && let Some(charged) = self.run_output_charge(side, locators, columns, overhead)?
        {
            return Ok(charged);
        }
        Ok((
            self.indexed_output_charge(side, locators, validity, columns, overhead)?,
            SideLayout::Indexed {
                has_unmatched: unmatched != 0,
            },
        ))
    }

    fn run_output_charge(
        &self,
        side: usize,
        locators: &[RowLocator],
        columns: &(impl Iterator<Item = usize> + Clone),
        overhead: usize,
    ) -> Result<Option<(usize, SideLayout<'_>)>> {
        if let Some(records) = self.complete_runs(side, locators) {
            let charge = records.iter().try_fold(overhead, |charge, record| {
                complete_record_charge(record, columns.clone(), charge)
            })?;
            return Ok(Some((charge, SideLayout::Complete(records))));
        }
        let Some(ranges) = self.contiguous_run_ranges(side, locators) else {
            return Ok(None);
        };
        let charge = ranges.iter().try_fold(overhead, |charge, range| {
            columns
                .clone()
                .map(|column| logical_array_range_charge(range.record.column(column), &range.rows))
                .try_fold(charge, add_charge)
        })?;
        // Arrow concat reserves its values buffer before validating narrow offsets.
        Ok(i32::try_from(charge)
            .is_ok()
            .then_some((charge, SideLayout::Ranges(ranges))))
    }

    #[cfg(test)]
    pub(in crate::operator::asof::columnar) fn partial_run_charge(
        &self,
        locators: &[RowLocator],
        column: usize,
        overhead: usize,
    ) -> Option<usize> {
        match self
            .run_output_charge(0, locators, &std::iter::once(column), overhead)
            .unwrap()
        {
            Some((charge, SideLayout::Ranges(_))) => Some(charge),
            _ => None,
        }
    }

    fn indexed_output_charge(
        &self,
        side: usize,
        locators: &[RowLocator],
        validity: Option<&BooleanBuffer>,
        columns: &(impl Iterator<Item = usize> + Clone),
        overhead: usize,
    ) -> Result<usize> {
        if let Some(charge) =
            self.single_run_indexed_charge(side, locators, validity, columns, overhead)?
        {
            return Ok(charge);
        }
        if columns
            .clone()
            .all(|col| !is_variable_width(self.schemas[side].field(col).data_type()))
        {
            return self.fixed_width_multi_run_charge(side, locators, validity, columns, overhead);
        }
        selected_rows(locators, validity)
            .into_iter()
            .try_fold(overhead, |charge, (run, rows)| {
                let record = self
                    .run(side, run)
                    .payload_record()
                    .expect("selected live ASOF payload");
                columns
                    .clone()
                    .map(|column| {
                        logical_array_indices_charge(
                            record.column(column),
                            rows.len(),
                            rows.iter().copied(),
                        )
                    })
                    .try_fold(charge, add_charge)
            })
    }

    fn fixed_width_multi_run_charge(
        &self,
        side: usize,
        locators: &[RowLocator],
        validity: Option<&BooleanBuffer>,
        columns: &(impl Iterator<Item = usize> + Clone),
        overhead: usize,
    ) -> Result<usize> {
        selected_run_counts(locators, validity)
            .into_iter()
            .try_fold(overhead, |charge, (run, count)| {
                let record = self
                    .run(side, run)
                    .payload_record()
                    .expect("selected live ASOF payload");
                columns
                    .clone()
                    .map(|column| {
                        logical_array_indices_charge(
                            record.column(column),
                            count,
                            std::iter::empty(),
                        )
                    })
                    .try_fold(charge, add_charge)
            })
    }

    fn single_run_indexed_charge(
        &self,
        side: usize,
        locators: &[RowLocator],
        validity: Option<&BooleanBuffer>,
        columns: &(impl Iterator<Item = usize> + Clone),
        overhead: usize,
    ) -> Result<Option<usize>> {
        let runs = self.runs(side);
        if runs.len() != 1 {
            return Ok(None);
        }
        let matched = validity.map_or(locators.len(), BooleanBuffer::count_set_bits);
        if matched == 0 {
            return Ok(Some(overhead));
        }
        let record = runs
            .first_key_value()
            .expect("single run")
            .1
            .payload_record()
            .expect("selected live ASOF payload");
        let charge = columns.clone().try_fold(overhead, |total, column| {
            let array = record.column(column);
            let bytes = if is_variable_width(array.data_type()) {
                let rows = locators.iter().enumerate().filter_map(|(index, locator)| {
                    validity
                        .is_none_or(|bits| bits.value(index))
                        .then_some(locator.row as usize)
                });
                logical_array_indices_charge(array, matched, rows)
            } else {
                logical_array_indices_charge(array, matched, std::iter::empty())
            };
            add_charge(total, bytes)
        })?;
        Ok(Some(charge))
    }

    fn column_overhead(
        &self,
        side: usize,
        mut columns: impl Iterator<Item = usize>,
        rows: usize,
        unmatched: usize,
    ) -> Result<usize> {
        columns.try_fold(0, |total, column| {
            let field = self.schemas[side]
                .fields()
                .get(column)
                .ok_or_else(|| invalid("ASOF projection column is out of bounds"))?;
            let total = add_charge(total, 256)?;
            if unmatched == 0 {
                return Ok(total);
            }
            let total = total
                .checked_add(rows.div_ceil(8))
                .ok_or_else(|| invalid("ASOF output validity charge overflowed"))?;
            total
                .checked_add(logical_null_charge(field.data_type(), unmatched))
                .ok_or_else(|| invalid("ASOF output null-data charge overflowed"))
        })
    }
}

fn validate_projection(projection: Option<&[(usize, usize)]>) -> Result<()> {
    if projection.is_some_and(|fields| fields.iter().any(|&(side, _)| side > 1)) {
        return Err(invalid("ASOF projection side is invalid"));
    }
    Ok(())
}

fn complete_record_charge(
    record: &RecordBatch,
    columns: impl Iterator<Item = usize>,
    charge: usize,
) -> Result<usize> {
    columns
        .map(|column| logical_full_selection_charge(record.column(column)))
        .try_fold(charge, add_charge)
}

fn selected_run_counts(
    locators: &[RowLocator],
    validity: Option<&BooleanBuffer>,
) -> Vec<(u64, usize)> {
    let mut counts: Vec<(u64, usize)> = Vec::new();
    let mut last = None::<(u64, usize)>;
    for (index, locator) in locators.iter().enumerate() {
        if validity.is_some_and(|bits| !bits.value(index)) {
            continue;
        }
        if let Some((run_id, pos)) = last
            && run_id == locator.run
        {
            counts[pos].1 += 1;
            continue;
        }
        let pos = if let Some(pos) = counts.iter().position(|&(run_id, _)| run_id == locator.run) {
            counts[pos].1 += 1;
            pos
        } else {
            let pos = counts.len();
            counts.push((locator.run, 1));
            pos
        };
        last = Some((locator.run, pos));
    }
    counts
}

fn selected_rows(
    locators: &[RowLocator],
    validity: Option<&BooleanBuffer>,
) -> BTreeMap<u64, Vec<usize>> {
    let mut rows = BTreeMap::<_, Vec<_>>::new();
    for (index, locator) in locators.iter().enumerate() {
        if validity.is_none_or(|bits| bits.value(index)) {
            rows.entry(locator.run)
                .or_default()
                .push(locator.row as usize);
        }
    }
    rows
}

fn is_variable_width(data_type: &datafusion::arrow::datatypes::DataType) -> bool {
    matches!(
        data_type,
        datafusion::arrow::datatypes::DataType::Utf8
            | datafusion::arrow::datatypes::DataType::LargeUtf8
            | datafusion::arrow::datatypes::DataType::Binary
            | datafusion::arrow::datatypes::DataType::LargeBinary
    )
}

fn add_charge(total: usize, bytes: usize) -> Result<usize> {
    total
        .checked_add(bytes)
        .ok_or_else(|| invalid("ASOF output workspace charge overflowed"))
}
