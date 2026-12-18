//! Plan flat Join fan-out up front and gather each range on demand.

use super::{
    Batch, BatchMetadata, JoinSide, OUTPUT_CHUNK_ROWS, Prepared, PreparedRuns, Result,
    RunOutputContext, RunPayloads, RunState, StreamJoinType, next_output_sequence, run_error,
};
use super::{
    operator_error,
    output_gather::{self, Indices, SideGather},
};
use crate::{StreamCollector, StreamOperatorContext};
use datafusion::arrow::{
    array::UInt32Array,
    record_batch::{RecordBatch, RecordBatchOptions},
};
use std::sync::Arc;
use std::{collections::BTreeMap, ops::Range};

/// Fixed-width chunks have identical strides except for the last chunk.
/// Only variable byte charges require explicit boundaries before delivery.
pub(super) enum ChunkRanges {
    Fixed { total: usize, stride: usize },
    Variable(Vec<Range<usize>>),
}

impl ChunkRanges {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Fixed { total, stride } => total.div_ceil(*stride),
            Self::Variable(ranges) => ranges.len(),
        }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = Range<usize>> {
        (0..self.len()).map(move |i| match self {
            Self::Fixed { total, stride } => {
                let start = i * stride;
                start..start.saturating_add(*stride).min(*total)
            }
            Self::Variable(ranges) => ranges[i].clone(),
        })
    }
}

impl RunOutputContext<'_> {
    pub(super) fn can_defer_fanout(&self, matches: usize) -> bool {
        self.defer_fanout
            && matches > self.budget.max_rows.min(OUTPUT_CHUNK_ROWS)
            && self.join_type == StreamJoinType::Inner
            && self.product.is_none()
            && self.anti_left.is_none()
            // Non-null values have a conservative charge, including offsets.
            && self.schema.fields().iter().all(|field| {
                !field.is_nullable()
                    && crate::operator::row_cost::fixed_width(field.data_type()).is_some()
            })
    }
}

pub(super) struct PlannedOutput {
    pub(super) pieces: Vec<Prepared>,
    ranges: Vec<ChunkRanges>,
    metadata: BatchMetadata,
    pub(super) next_output: u64,
}

impl PlannedOutput {
    pub(super) fn prepare(
        pieces: &[Prepared],
        state: &RunState,
        output: &RunOutputContext<'_>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Option<Box<Self>>> {
        let mut next_output = state.next_output;
        let mut ranges = Vec::with_capacity(pieces.len());
        for piece in pieces {
            check()?;
            if piece.probe.len() == 0 {
                ranges.push(ChunkRanges::Variable(Vec::new()));
                continue;
            }
            let mut payloads = piece.payloads(state);
            let (chunks, fits) = piece.ranges(output, &mut payloads, check)?;
            if !fits {
                // A conservative one-row charge can exceed the actual size.
                // Fall back to exact eager validation before emitting anything.
                return Ok(None);
            }
            next_output = next_output_sequence(next_output, chunks.len())?;
            ranges.push(chunks);
        }
        Ok(Some(Box::new(Self {
            pieces: Vec::new(),
            ranges,
            metadata: BatchMetadata::new(&state.name, state.next_output, BTreeMap::new())?,
            next_output,
        })))
    }

    async fn emit_ranges(
        &self,
        state: &RunState,
        layout: &RunOutputContext<'_>,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let mut sequence = self.metadata.sequence();
        for (piece, ranges) in self.pieces.iter().zip(&self.ranges) {
            let mut payloads = piece.payloads(state);
            for range in ranges.iter() {
                context.check_cancelled()?;
                let batch = {
                    #[cfg(feature = "benchmark-internals")]
                    let _span = context.job().join_cpu_trace().stage(
                        &state.name,
                        "run_materialize",
                        range.len(),
                    );
                    self.gather(piece, layout, &mut payloads, range.clone(), sequence)?
                };
                context.check_cancelled()?;
                #[cfg(feature = "benchmark-internals")]
                let _emit =
                    context
                        .job()
                        .join_cpu_trace()
                        .stage(&state.name, "run_emit", range.len());
                output.emit("output", batch).await?;
                sequence += 1;
            }
        }
        debug_assert_eq!(sequence, self.next_output);
        Ok(())
    }

    fn gather(
        &self,
        piece: &Prepared,
        layout: &RunOutputContext<'_>,
        payloads: &mut RunPayloads<'_>,
        range: Range<usize>,
        sequence: u64,
    ) -> Result<Batch> {
        let record = piece.deferred_record(self.metadata.source(), layout, payloads, range)?;
        let batch = Batch::table(vec![record], self.metadata.with_sequence(sequence))?;
        if batch.estimated_bytes()? > layout.budget.max_bytes {
            return Err(run_error("planned Join chunk exceeded its byte bound"));
        }
        Ok(batch)
    }
}

impl Prepared {
    // The preflight admits only flat inner joins without computed products.
    // Finish one side before allocating the other side's coordinates. Scatter
    // the resulting columns back to their declared order, including repeats.
    fn deferred_record(
        &self,
        name: &str,
        layout: &RunOutputContext<'_>,
        payloads: &mut RunPayloads<'_>,
        range: Range<usize>,
    ) -> Result<RecordBatch> {
        let count = range.len();
        let mut columns = vec![None; layout.schema.fields().len()];
        for incoming in [true, false] {
            let mut selection = None;
            for (ordinal, field) in layout.schema.fields().iter().enumerate() {
                let logical = layout
                    .projection
                    .map_or(ordinal, |indices| indices[ordinal]);
                let left = logical < layout.left_width;
                if (left == self.incoming_is_left) != incoming {
                    continue;
                }
                if selection.is_none() {
                    let windows = self.probe.windows(range.clone());
                    selection = if incoming {
                        SideGather::repeated(
                            self.incoming.payload.columns(),
                            windows.map(|(position, window)| (position, window.len())),
                            count,
                        )
                    } else {
                        self.retained_selection(payloads, range.clone())
                    };
                }
                let index = if left {
                    logical
                } else {
                    logical - layout.left_width
                };
                columns[ordinal] = Some(output_gather::column(
                    selection.as_ref(),
                    index,
                    field.data_type(),
                )?);
            }
        }
        let columns = columns
            .into_iter()
            .map(|c| c.expect("each column belongs to one side"))
            .collect();
        RecordBatch::try_new_with_options(
            Arc::clone(layout.schema),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(count)),
        )
        .map_err(|error| operator_error(name, &format!("run output failed: {error}")))
    }

    fn retained_selection<'a>(
        &self,
        payloads: &mut RunPayloads<'a>,
        range: Range<usize>,
    ) -> Option<SideGather<'a>> {
        let count = range.len();
        let side = payloads.side;
        let windows = self.probe.windows(range).map(|(position, window)| {
            &side.buckets[&self.incoming.groups[position]].active()[window]
        });
        // With one live run every active locator already addresses the same
        // payload. Arrow take accepts UInt32 directly, widening smaller types.
        if side.runs.len() == 1 {
            let (_, live) = side.runs.first_key_value()?;
            let mut rows = Vec::with_capacity(count);
            for entries in windows {
                rows.extend(entries.iter().map(|entry| u32::from(entry.locator.row)));
            }
            return Some(SideGather::Single {
                columns: live.run.payload.columns(),
                rows: Indices::Narrow(UInt32Array::from(rows)),
            });
        }
        SideGather::with_capacity(
            windows
                .flatten()
                .map(|entry| payloads.payload(entry.locator)),
            count,
        )
    }

    pub(super) fn payloads<'a>(&self, state: &'a RunState) -> RunPayloads<'a> {
        let opposite = if self.incoming_is_left {
            JoinSide::Right
        } else {
            JoinSide::Left
        };
        RunPayloads {
            side: &state.sides[opposite.index()],
            by_id: BTreeMap::new(),
            last: None,
        }
    }
}

impl PreparedRuns {
    pub(in crate::operator::join) async fn emit(
        &mut self,
        state: &RunState,
        layout: RunOutputContext<'_>,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        if let Some(plan) = &self.planned {
            plan.emit_ranges(state, &layout, context, output).await?;
            self.planned = None;
            return Ok(());
        }
        #[cfg(feature = "benchmark-internals")]
        let _emit =
            context
                .job()
                .join_cpu_trace()
                .stage(&state.name, "run_emit", self.matched_rows());
        for batch in self.drain_outputs() {
            context.check_cancelled()?;
            output.emit("output", batch).await?;
        }
        Ok(())
    }
}
