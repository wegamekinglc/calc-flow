mod charge;

use super::{AlignedRuns, ColumnarState, RowLocator, Selection, parallel};
use crate::Result;
use crate::operator::asof::{arrow_error, kernel::KernelContext};
use datafusion::arrow::{
    array::{Array, ArrayRef, UInt32Array, new_null_array},
    buffer::{BooleanBuffer, NullBuffer},
    compute::{concat, interleave, take},
    datatypes::{DataType, SchemaRef},
    error::ArrowError,
    record_batch::RecordBatch,
};
use std::{collections::HashMap, convert::AsRef, ops::Range, sync::Arc};

// Each partial run adds a temporary sliced Arrow array per projected column.
const MIN_CONCAT_RUN_ROWS: usize = 8;

#[cfg(test)]
thread_local! {
    pub(super) static INDEXED_OUTPUT_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

enum SideLayout<'a> {
    Unused,
    Complete(Vec<&'a RecordBatch>),
    Ranges(Vec<RunRange<'a>>),
    Indexed { has_unmatched: bool },
}

struct RunRange<'a> {
    record: &'a RecordBatch,
    rows: Range<usize>,
}

fn has_minimum_run_span(first: &RowLocator, last: &RowLocator) -> bool {
    last.run == first.run
        && (last.row as usize).checked_sub(first.row as usize) == Some(MIN_CONCAT_RUN_ROWS - 1)
}

fn can_concat_ranges(rows: &[RowLocator]) -> bool {
    let [first, .., last] = rows else {
        return false;
    };
    let Some(tail) = rows.len().checked_sub(MIN_CONCAT_RUN_ROWS) else {
        return false;
    };
    first.run < last.run && has_minimum_run_span(&rows[tail], last)
}

fn contiguous_ordinals(first: &RowLocator, rest: &[RowLocator]) -> Option<Range<usize>> {
    let start = first.row as usize;
    let mut end = start + 1;
    for next in rest {
        if next.run > first.run {
            break;
        }
        if next.run < first.run || next.row as usize != end {
            return None;
        }
        end += 1;
    }
    Some(start..end)
}

pub(in crate::operator::asof) struct OutputPlan<'a> {
    state: &'a ColumnarState,
    projection: Option<&'a [(usize, usize)]>,
    sources: OutputSources<'a>,
    pub(in crate::operator::asof) charge: usize,
}

enum OutputSources<'a> {
    Selected(&'a Selection, [SideLayout<'a>; 2]),
    Aligned([&'a RecordBatch; 2]),
}

enum SideSources<'a> {
    AllNull,
    CompleteRecord(&'a RecordBatch),
    CompleteRuns(Vec<&'a RecordBatch>),
    Ranges(Vec<RunRange<'a>>),
    Take {
        record: &'a RecordBatch,
        indices: UInt32Array,
    },
    Interleave {
        runs: Vec<u64>,
        positions: Vec<(usize, usize)>,
        has_nulls: bool,
    },
}

impl<'a> OutputSources<'a> {
    fn len(&self) -> usize {
        match self {
            Self::Selected(selection, _) => selection.len(),
            Self::Aligned(records) => records[0].num_rows(),
        }
    }

    fn sides(self, state: &'a ColumnarState) -> [SideSources<'a>; 2] {
        match self {
            Self::Selected(selection, [left, right]) => [
                left.sources(state, 0, &selection.left, None),
                right.sources(state, 1, &selection.right, Some(&selection.right_validity)),
            ],
            Self::Aligned(records) => records.map(SideSources::CompleteRecord),
        }
    }
}

fn single_run_indices(
    locators: &[RowLocator],
    nulls: Option<&BooleanBuffer>,
    run_rows: usize,
) -> Option<UInt32Array> {
    let Some(validity) = nulls else {
        return Some(UInt32Array::from_iter_values(
            locators.iter().map(|locator| locator.row),
        ));
    };
    // An out-of-range index keeps unselected payload bytes out of masked output slots.
    let absent = u32::try_from(run_rows).ok()?;
    let rows = locators.iter().enumerate().map(|(i, locator)| {
        if validity.value(i) {
            locator.row
        } else {
            absent
        }
    });
    Some(UInt32Array::from_iter_values_with_nulls(
        rows,
        Some(NullBuffer::new(validity.clone())),
    ))
}

impl<'a> SideLayout<'a> {
    fn sources(
        self,
        state: &'a ColumnarState,
        side: usize,
        locators: &[RowLocator],
        validity: Option<&BooleanBuffer>,
    ) -> SideSources<'a> {
        match self {
            Self::Unused => SideSources::AllNull,
            Self::Complete(records) => SideSources::CompleteRuns(records),
            Self::Ranges(ranges) => SideSources::Ranges(ranges),
            Self::Indexed { has_unmatched } => {
                state.indexed_sources(side, locators, validity.filter(|_| has_unmatched))
            }
        }
    }
}

impl OutputPlan<'_> {
    #[cfg(test)]
    pub(in crate::operator::asof) fn materialize(self, schema: &SchemaRef) -> Result<RecordBatch> {
        let Self {
            state,
            projection,
            sources,
            ..
        } = self;
        let rows = sources.len();
        if rows == 0 {
            return Ok(RecordBatch::new_empty(schema.clone()));
        }
        let requests = output_requests(state, projection, schema)?;
        let sources = sources.sides(state);
        let columns = requests
            .iter()
            .enumerate()
            .map(|(ordinal, &(side, column))| {
                let data_type = schema.field(ordinal).data_type();
                state.materialize_side(side, &sources[side], column, data_type, rows)
            })
            .collect::<Result<Vec<_>>>()?;
        RecordBatch::try_new(schema.clone(), columns).map_err(|error| arrow_error(&error))
    }

    pub(in crate::operator::asof) async fn materialize_async(
        self,
        schema: &SchemaRef,
        context: &dyn KernelContext,
    ) -> Result<RecordBatch> {
        let Self {
            state,
            projection,
            sources,
            ..
        } = self;
        let rows = sources.len();
        if rows == 0 {
            return Ok(RecordBatch::new_empty(schema.clone()));
        }
        let requests = output_requests(state, projection, schema)?;
        let sources = sources.sides(state);
        if let Some(columns) =
            materialize_all_columns_parallel(state, &sources, &requests, schema, rows, context)
                .await?
        {
            return RecordBatch::try_new(schema.clone(), columns)
                .map_err(|error| arrow_error(&error));
        }
        let mut columns = Vec::with_capacity(requests.len());
        for (ordinal, &(side, column)) in requests.iter().enumerate() {
            let data_type = schema.field(ordinal).data_type();
            let array = materialize_column_async(
                state,
                side,
                &sources[side],
                column,
                data_type,
                rows,
                context,
            )
            .await?;
            columns.push(array);
        }
        RecordBatch::try_new(schema.clone(), columns).map_err(|error| arrow_error(&error))
    }
}

type SharedPositions = Arc<Vec<(usize, usize)>>;
type ColumnTask = (usize, parallel::ColumnMaterializeWork, usize);
type PlannedColumnTasks = (Vec<Option<ArrayRef>>, Vec<ColumnTask>);

fn plan_column_tasks(
    state: &ColumnarState,
    sources: &[SideSources<'_>; 2],
    requests: &[(usize, usize)],
    schema: &SchemaRef,
    rows: usize,
) -> Result<PlannedColumnTasks> {
    let mut columns: Vec<Option<ArrayRef>> = vec![None; requests.len()];
    let mut tasks = Vec::new();
    let shared_positions: [Option<SharedPositions>; 2] = std::array::from_fn(|side| {
        if let SideSources::Interleave { positions, .. } = &sources[side] {
            Some(Arc::new(positions.clone()))
        } else {
            None
        }
    });
    for (ordinal, &(side, column)) in requests.iter().enumerate() {
        let data_type = schema.field(ordinal).data_type();
        let row_bytes = data_type.primitive_width().unwrap_or(16);
        match &sources[side] {
            SideSources::Take { record, indices } => {
                tasks.push((
                    ordinal,
                    parallel::ColumnMaterializeWork::Take {
                        column: Arc::clone(record.column(column)),
                        indices: indices.clone(),
                    },
                    row_bytes,
                ));
            }
            SideSources::Interleave {
                runs, has_nulls, ..
            } => {
                let arrays =
                    interleave_source_arrays(state, side, runs, *has_nulls, column, data_type);
                let positions = Arc::clone(
                    shared_positions[side]
                        .as_ref()
                        .expect("interleave positions"),
                );
                tasks.push((
                    ordinal,
                    parallel::ColumnMaterializeWork::Interleave { arrays, positions },
                    row_bytes,
                ));
            }
            other => {
                columns[ordinal] =
                    Some(state.materialize_side(side, other, column, data_type, rows)?);
            }
        }
    }
    Ok((columns, tasks))
}

async fn materialize_all_columns_parallel(
    state: &ColumnarState,
    sources: &[SideSources<'_>; 2],
    requests: &[(usize, usize)],
    schema: &SchemaRef,
    rows: usize,
    context: &dyn KernelContext,
) -> Result<Option<Vec<ArrayRef>>> {
    if requests.len() < 2 || parallel::parallel_lanes(context, rows).is_none() {
        return Ok(None);
    }
    let (mut columns, tasks) = plan_column_tasks(state, sources, requests, schema, rows)?;
    let Some(built) =
        parallel::materialize_columns_parallel(&state.name, tasks, rows, context).await?
    else {
        return Ok(None);
    };
    for (ordinal, array) in built {
        columns[ordinal] = Some(array);
    }
    Ok(Some(
        columns
            .into_iter()
            .map(|c| c.expect("every requested column materialized"))
            .collect(),
    ))
}

async fn materialize_column_async(
    state: &ColumnarState,
    side: usize,
    source: &SideSources<'_>,
    column: usize,
    data_type: &DataType,
    rows: usize,
    context: &dyn KernelContext,
) -> Result<ArrayRef> {
    match source {
        SideSources::Take { record, indices } => {
            parallel::take_column_parallel(&state.name, record.column(column), indices, context)
                .await
        }
        SideSources::Interleave {
            runs,
            positions,
            has_nulls,
        } => {
            let arrays = interleave_source_arrays(state, side, runs, *has_nulls, column, data_type);
            parallel::interleave_column_parallel(&state.name, arrays, positions, context).await
        }
        other => state.materialize_side(side, other, column, data_type, rows),
    }
}

fn interleave_source_arrays(
    state: &ColumnarState,
    side: usize,
    runs: &[u64],
    has_nulls: bool,
    column: usize,
    data_type: &DataType,
) -> Vec<ArrayRef> {
    let mut arrays = Vec::with_capacity(runs.len() + usize::from(has_nulls));
    if has_nulls {
        arrays.push(new_null_array(data_type, 1));
    }
    for &run in runs {
        arrays.push(
            state
                .run(side, run)
                .payload
                .as_ref()
                .expect("selected live ASOF payload")
                .column(column)
                .clone(),
        );
    }
    arrays
}

fn output_requests(
    state: &ColumnarState,
    projection: Option<&[(usize, usize)]>,
    schema: &SchemaRef,
) -> Result<Vec<(usize, usize)>> {
    let requests = projection.map_or_else(
        || {
            (0..state.column_count(0))
                .map(|column| (0, column))
                .chain((0..state.column_count(1)).map(|column| (1, column)))
                .collect()
        },
        <[(usize, usize)]>::to_vec,
    );
    if requests.len() != schema.fields().len() {
        return Err(invalid("ASOF projection and output schema lengths differ"));
    }
    Ok(requests)
}

impl ColumnarState {
    fn indexed_sources(
        &self,
        side: usize,
        locators: &[RowLocator],
        nulls: Option<&BooleanBuffer>,
    ) -> SideSources<'_> {
        #[cfg(test)]
        INDEXED_OUTPUT_ROWS.set(INDEXED_OUTPUT_ROWS.get() + locators.len());
        if let Some(single) = self.single_run_indexed_sources(side, locators, nulls) {
            return single;
        }
        let (runs, by_run) = collect_indexed_runs(locators, nulls);
        if runs.is_empty() {
            return SideSources::AllNull;
        }
        if let [run] = runs.as_slice() {
            let record = self
                .run(side, *run)
                .payload_record()
                .expect("selected live ASOF payload");
            if let Some(indices) = single_run_indices(locators, nulls, record.num_rows()) {
                return SideSources::Take { record, indices };
            }
        }
        let has_nulls = nulls.is_some();
        let positions =
            build_interleave_positions(locators, nulls, &by_run, usize::from(has_nulls));
        SideSources::Interleave {
            runs,
            positions,
            has_nulls,
        }
    }

    fn single_run_indexed_sources(
        &self,
        side: usize,
        locators: &[RowLocator],
        nulls: Option<&BooleanBuffer>,
    ) -> Option<SideSources<'_>> {
        let runs = self.runs(side);
        if runs.len() != 1 {
            return None;
        }
        let matched = nulls.map_or(locators.len(), BooleanBuffer::count_set_bits);
        if matched == 0 {
            return Some(SideSources::AllNull);
        }
        let record = runs
            .first_key_value()?
            .1
            .payload_record()
            .expect("selected live ASOF payload");
        let indices = single_run_indices(locators, nulls, record.num_rows())?;
        Some(SideSources::Take { record, indices })
    }

    fn complete_run_payload(
        &self,
        side: usize,
        first: &RowLocator,
        previous: Option<u64>,
    ) -> Option<&RecordBatch> {
        if first.row != 0
            || first.run < self.first_fresh_run
            || previous.is_some_and(|run| run >= first.run)
        {
            return None;
        }
        self.run(side, first.run).payload_record()
    }

    // Only forward whole payloads. A small output must not pin a larger source array.
    fn complete_runs(&self, side: usize, mut rows: &[RowLocator]) -> Option<Vec<&RecordBatch>> {
        let mut records = Vec::new();
        let mut previous = None;
        while let Some(first) = rows.first() {
            let record = self.complete_run_payload(side, first, previous)?;
            let (selected, rest) = rows.split_at_checked(record.num_rows())?;
            if !selected
                .iter()
                .enumerate()
                .all(|(i, row)| row.run == first.run && row.row as usize == i)
            {
                return None;
            }
            #[cfg(test)]
            super::VERIFIED_RUN_ROWS.set(super::VERIFIED_RUN_ROWS.get() + selected.len());
            records.push(record);
            previous = Some(first.run);
            rows = rest;
        }
        (!records.is_empty()).then_some(records)
    }

    fn contiguous_run_ranges(
        &self,
        side: usize,
        mut rows: &[RowLocator],
    ) -> Option<Vec<RunRange<'_>>> {
        if !can_concat_ranges(rows) {
            return None;
        }
        let mut ranges = Vec::new();
        while let Some((first, rest)) = rows.split_first() {
            if !has_minimum_run_span(first, rows.get(MIN_CONCAT_RUN_ROWS - 1)?) {
                return None;
            }
            let selected = contiguous_ordinals(first, rest)?;
            let record = self.run(side, first.run).payload_record()?;
            if selected.end > record.num_rows() {
                return None;
            }
            let count = selected.end - selected.start;
            ranges.push(RunRange {
                record,
                rows: selected,
            });
            rows = &rows[count..];
        }
        Some(ranges)
    }

    fn materialize_side(
        &self,
        side: usize,
        sources: &SideSources<'_>,
        column: usize,
        data_type: &DataType,
        rows: usize,
    ) -> Result<ArrayRef> {
        let (runs, positions, has_nulls) = match sources {
            SideSources::AllNull => return Ok(new_null_array(data_type, rows)),
            SideSources::CompleteRecord(record) => return Ok(record.column(column).clone()),
            SideSources::CompleteRuns(records) => {
                if let [record] = records.as_slice() {
                    return Ok(record.column(column).clone());
                }
                let arrays = records
                    .iter()
                    .map(|record| record.column(column).as_ref())
                    .collect::<Vec<_>>();
                return concat(&arrays).map_err(|error| arrow_error(&error));
            }
            SideSources::Ranges(ranges) => {
                // Concatenating multiple slices copies the selected spans into owned buffers.
                let slices = ranges
                    .iter()
                    .map(|range| {
                        range
                            .record
                            .column(column)
                            .slice(range.rows.start, range.rows.len())
                    })
                    .collect::<Vec<_>>();
                let arrays = slices.iter().map(AsRef::as_ref).collect::<Vec<_>>();
                return concat(&arrays).map_err(|error| arrow_error(&error));
            }
            SideSources::Take { record, indices } => {
                return take(record.column(column).as_ref(), indices, None)
                    .map_err(|error| arrow_error(&error));
            }
            SideSources::Interleave {
                runs,
                positions,
                has_nulls,
            } => (runs, positions, has_nulls),
        };
        let null = has_nulls.then(|| new_null_array(data_type, 1));
        let null_ref = null.as_ref().map(AsRef::as_ref);
        let arrays = null_ref
            .into_iter()
            .chain(runs.iter().map(|run| {
                self.run(side, *run)
                    .payload
                    .as_ref()
                    .expect("selected live ASOF payload")
                    .column(column)
                    .as_ref()
            }))
            .collect::<Vec<&dyn Array>>();
        interleave(&arrays, positions).map_err(|error| arrow_error(&error))
    }
}

fn collect_indexed_runs(
    locators: &[RowLocator],
    nulls: Option<&BooleanBuffer>,
) -> (Vec<u64>, HashMap<u64, usize>) {
    let mut by_run = HashMap::new();
    let mut runs = Vec::new();
    let mut cached = None::<u64>;
    for (index, locator) in locators.iter().copied().enumerate() {
        if nulls.is_some_and(|validity| !validity.value(index)) || cached == Some(locator.run) {
            continue;
        }
        let next = runs.len();
        by_run.entry(locator.run).or_insert_with(|| {
            runs.push(locator.run);
            next
        });
        cached = Some(locator.run);
    }
    (runs, by_run)
}

fn build_interleave_positions(
    locators: &[RowLocator],
    nulls: Option<&BooleanBuffer>,
    by_run: &HashMap<u64, usize>,
    offset: usize,
) -> Vec<(usize, usize)> {
    let mut last = None::<(u64, usize)>;
    locators
        .iter()
        .copied()
        .enumerate()
        .map(|(index, locator)| {
            if nulls.is_some_and(|validity| !validity.value(index)) {
                return (0, 0);
            }
            let slot = match last {
                Some((run_id, slot)) if run_id == locator.run => slot,
                _ => {
                    let slot = by_run[&locator.run] + offset;
                    last = Some((locator.run, slot));
                    slot
                }
            };
            (slot, locator.row as usize)
        })
        .collect()
}

fn invalid(message: &str) -> crate::CalcFlowError {
    arrow_error(&ArrowError::InvalidArgumentError(message.into()))
}
