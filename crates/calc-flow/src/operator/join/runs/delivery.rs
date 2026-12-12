//! Plan flat Join fan-out up front and gather each range on demand.

use super::{
    Batch, BatchMetadata, JoinSide, OUTPUT_CHUNK_ROWS, Prepared, PreparedRuns, Result,
    RunOutputContext, RunPayloads, RunState, StreamJoinType, next_output_sequence, run_error,
};
use crate::{StreamCollector, StreamOperatorContext};
use std::{collections::BTreeMap, ops::Range};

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
    ranges: Vec<Vec<Range<usize>>>,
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
                ranges.push(Vec::new());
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
            for range in ranges {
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
        let record = piece.record_range(self.metadata.source(), layout, payloads, range)?;
        let batch = Batch::table(vec![record], self.metadata.with_sequence(sequence))?;
        if batch.estimated_bytes()? > layout.budget.max_bytes {
            return Err(run_error("planned Join chunk exceeded its byte bound"));
        }
        Ok(batch)
    }
}

impl Prepared {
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
