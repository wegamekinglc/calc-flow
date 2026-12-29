//! Parallel finite-mode probe, run-build, and output materialization for
//! `StreamJoinOperator`.
//!
//! Only enabled when `RunState::finite_parallel_workers >= 2` (set exclusively
//! by `StreamJoinOperator::process_finite`); streaming jobs keep the default
//! value of 1 and never enter these paths.

use super::{
    Batch, BatchMetadata, Bucket, BucketLookup, Incoming, InputMatches, JoinSide, JoinTimeBounds,
    Prepared, Probe, ProbeCursors, Run, RunId, RunOutputContext, RunState, Side,
    next_output_sequence, opposite, run_error,
};
use crate::Result;
use std::sync::Arc;

pub(super) const MIN_PARALLEL_ROWS: usize = 32_768;
pub(super) type PreparedMorsels = (Vec<Prepared>, Vec<Arc<Run>>, u64, u64);

pub(super) fn probe_bucket_row(
    probe: &mut Probe,
    cursors: &mut ProbeCursors,
    row: usize,
    incoming_len: usize,
    bucket: &Bucket,
    group: super::GroupId,
    range: (crate::EventTime, crate::EventTime),
) -> Result<()> {
    if let [match_row] = bucket.active() {
        if (range.0..=range.1).contains(&match_row.time) {
            probe.push(row, 0..1)?;
        }
        return Ok(());
    }
    let found = cursors.window(group, incoming_len, bucket, range);
    if found.matches() > 0 {
        probe.push(row, found.range())?;
    }
    Ok(())
}

fn probe_inner_readonly(
    opposite_side: &Side,
    incoming: &Incoming,
    bounds: JoinTimeBounds,
    incoming_is_left: bool,
) -> Result<Probe> {
    if opposite_side.buckets.is_empty() {
        return Ok(Probe::default());
    }
    if let Some(probe) = Probe::dense_matches(opposite_side, incoming, bounds, incoming_is_left) {
        return Ok(probe);
    }
    let mut probe = Probe::default();
    let buckets = BucketLookup::new(&opposite_side.buckets, incoming.len());
    let mut cursors = ProbeCursors::default();
    for row in 0..incoming.len() {
        let group = incoming.groups[row];
        let Some(bucket) = buckets.get(group) else {
            continue;
        };
        let range =
            super::super::native_lookup::time_range(bounds, incoming_is_left, incoming.times[row]);
        probe_bucket_row(
            &mut probe,
            &mut cursors,
            row,
            incoming.len(),
            bucket,
            group,
            range,
        )?;
    }
    Ok(probe)
}

fn prepare_chunk_inner(
    opposite_side: &Side,
    bounds: JoinTimeBounds,
    incoming_is_left: bool,
    items: Vec<(u64, Incoming)>,
) -> Result<Vec<(Prepared, Option<Arc<Run>>)>> {
    let mut out = Vec::with_capacity(items.len());
    for (run_id, incoming) in items {
        let probe = probe_inner_readonly(opposite_side, &incoming, bounds, incoming_is_left)?;
        let run = Run::new(RunId(run_id), &incoming)?;
        out.push((
            Prepared {
                incoming_is_left,
                incoming,
                probe,
            },
            run,
        ));
    }
    Ok(out)
}

pub(super) fn validate_incoming_frontiers(
    incoming: &[Incoming],
    mut expected_min: u64,
    first_run: u64,
) -> Result<(u64, u64)> {
    let mut next_run = first_run;
    for morsel in incoming {
        if morsel.next_row_id < expected_min {
            return Err(run_error("Join run row-ID frontier regressed"));
        }
        expected_min = morsel.next_row_id;
        if morsel.retain.true_count() > 0 {
            next_run = next_run
                .checked_add(1)
                .ok_or_else(|| run_error("run-ID frontier overflowed"))?;
        }
    }
    Ok((next_run, expected_min))
}

pub(super) fn assign_run_ids(incoming: Vec<Incoming>, first_run: u64) -> Vec<(u64, Incoming)> {
    let mut cursor = first_run;
    incoming
        .into_iter()
        .map(|morsel| {
            let id = cursor;
            if morsel.retain.true_count() > 0 {
                cursor += 1;
            }
            (id, morsel)
        })
        .collect()
}

pub(super) fn items_per_lane(total: usize, lanes: usize) -> usize {
    total.div_ceil(lanes)
}

pub(super) fn split_into_lanes<T>(mut items: Vec<T>, lanes: usize) -> Vec<Vec<T>> {
    let per_lane = items_per_lane(items.len(), lanes);
    let mut chunks = Vec::with_capacity(lanes);
    while !items.is_empty() {
        let take = per_lane.min(items.len());
        let tail = items.split_off(take);
        chunks.push(items);
        items = tail;
    }
    chunks
}

pub(super) fn prepare_inner_parallel(
    state: &mut RunState,
    incoming_side: JoinSide,
    incoming: Vec<Incoming>,
    matches: &mut InputMatches,
) -> Result<PreparedMorsels> {
    let workers = state.finite_parallel_workers;
    let first_run = state.next_run;
    let (next_run, next_row_id) =
        validate_incoming_frontiers(&incoming, state.next_row_id(incoming_side), first_run)?;
    let lanes = workers.min(incoming.len());
    let chunks = split_into_lanes(assign_run_ids(incoming, first_run), lanes);
    let opposite_side = &state.sides[opposite(incoming_side).index()];
    let bounds = state.bounds;
    let incoming_is_left = incoming_side == JoinSide::Left;
    let chunk_results = std::thread::scope(|scope| {
        let mut iter = chunks.into_iter();
        let first = iter.next().expect("non-empty chunks");
        let handles = iter
            .map(|chunk| {
                scope.spawn(move || {
                    prepare_chunk_inner(opposite_side, bounds, incoming_is_left, chunk)
                })
            })
            .collect::<Vec<_>>();
        let mut results = Vec::with_capacity(handles.len() + 1);
        results.push(prepare_chunk_inner(
            opposite_side,
            bounds,
            incoming_is_left,
            first,
        )?);
        for handle in handles {
            results.push(
                handle
                    .join()
                    .unwrap_or_else(|_| Err(run_error("Join prepare lane panicked")))?,
            );
        }
        Ok::<_, crate::CalcFlowError>(results)
    })?;
    collect_prepared_inner(state, chunk_results, matches, next_run, next_row_id)
}

pub(super) fn collect_prepared_inner(
    state: &mut RunState,
    chunk_results: Vec<Vec<(Prepared, Option<Arc<Run>>)>>,
    matches: &mut InputMatches,
    next_run: u64,
    next_row_id: u64,
) -> Result<PreparedMorsels> {
    let mut prepared = Vec::new();
    let mut runs = Vec::new();
    for chunk in chunk_results {
        for (piece, run) in chunk {
            matches.count = matches
                .count
                .checked_add(piece.probe.count)
                .ok_or_else(|| run_error("input batch match count overflowed"))?;
            state.check_match_limit(matches.count)?;
            if let Some(run) = run {
                runs.push(run);
            }
            prepared.push(piece);
        }
    }
    Ok((prepared, runs, next_run, next_row_id))
}

fn materialize_chunk(
    state: &RunState,
    output: &RunOutputContext<'_>,
    pieces: &[Prepared],
) -> Result<Vec<Vec<Batch>>> {
    let mut metadata = None;
    let mut out = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let batches = piece.materialize(state, output, None, &mut metadata, &mut || Ok(()))?;
        out.push(batches);
    }
    Ok(out)
}

pub(super) fn stamp_sequences(
    groups: Vec<Vec<Batch>>,
    start: u64,
    source_name: &str,
) -> Result<(Vec<Vec<Batch>>, u64)> {
    let mut seq = start;
    let mut stamped = Vec::with_capacity(groups.len());
    for group in groups {
        let mut next_group = Vec::with_capacity(group.len());
        for batch in group {
            let records = batch.table_payload()?.batches().to_vec();
            let meta = BatchMetadata::new(source_name, seq, std::collections::BTreeMap::new())?;
            next_group.push(Batch::table(records, meta)?);
            seq = next_output_sequence(seq, 1)?;
        }
        stamped.push(next_group);
    }
    Ok((stamped, seq))
}

pub(super) fn merge_buckets_parallel(
    side: &Side,
    grouped: Vec<(super::GroupId, Vec<super::LocatorEntry>)>,
    workers: usize,
) -> Vec<(super::GroupId, Bucket)> {
    if grouped.len() < 8 {
        return grouped
            .into_iter()
            .map(|(group, entries)| super::merge_one_bucket(side, group, entries))
            .collect();
    }
    let lanes = workers.min(grouped.len());
    let chunks = split_into_lanes(grouped, lanes);
    std::thread::scope(|scope| {
        let mut iter = chunks.into_iter();
        let first = iter.next().expect("non-empty chunks");
        let handles = iter
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .into_iter()
                        .map(|(g, e)| super::merge_one_bucket(side, g, e))
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>();
        let mut out = first
            .into_iter()
            .map(|(g, e)| super::merge_one_bucket(side, g, e))
            .collect::<Vec<_>>();
        for handle in handles {
            out.extend(handle.join().expect("Join bucket merge lane panicked"));
        }
        out
    })
}

fn run_materialize_lanes(
    state: &RunState,
    prepared: &[Prepared],
    output: &RunOutputContext<'_>,
) -> Result<Vec<Vec<Batch>>> {
    let lanes = state.finite_parallel_workers.min(prepared.len());
    let stride = prepared.len().div_ceil(lanes);
    let slices: Vec<&[Prepared]> = prepared.chunks(stride).collect();
    std::thread::scope(|scope| {
        let mut iter = slices.into_iter();
        let first = iter.next().expect("non-empty slices");
        let handles = iter
            .map(|slice| scope.spawn(move || materialize_chunk(state, output, slice)))
            .collect::<Vec<_>>();
        let mut results = Vec::with_capacity(prepared.len());
        results.extend(materialize_chunk(state, output, first)?);
        for handle in handles {
            results.extend(
                handle
                    .join()
                    .unwrap_or_else(|_| Err(run_error("Join materialize lane panicked")))?,
            );
        }
        Ok(results)
    })
}

pub(super) fn materialize_outputs_parallel(
    state: &RunState,
    prepared: &[Prepared],
    output: &RunOutputContext<'_>,
    pack: bool,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<(Vec<Vec<Batch>>, u64)> {
    let grouped = run_materialize_lanes(state, prepared, output)?;
    if !pack {
        return stamp_sequences(grouped, state.next_output, &state.name);
    }
    let template = BatchMetadata::new(
        &state.name,
        state.next_output,
        std::collections::BTreeMap::new(),
    )?;
    let envelopes = super::pack_output_envelopes(
        grouped.into_iter().flatten(),
        &template,
        state.next_output,
        output.budget,
        check,
    )?;
    let next_output = next_output_sequence(state.next_output, envelopes.len())?;
    Ok((vec![envelopes], next_output))
}
