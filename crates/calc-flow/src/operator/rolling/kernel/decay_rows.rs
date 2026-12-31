//! Periodic dense and entity-sharded parallel streaming `decay` kernel.
//!
//! Bit-identical with [`super::decay::OwnedDecay::advance`] on complete-cycle
//! finite `Float64` batches while streaming cache-line strips (`STRIP = 8`) on
//! 1T and entity-sharded lanes on multi-worker runtimes.

use std::sync::Arc;

use datafusion::arrow::{
    array::{ArrayRef, BooleanBufferBuilder, Float64Array},
    buffer::NullBuffer,
};

use super::{
    RollingMetricsRecorder, RollingWork, TypedEntityState, TypedWindowState, complete_cycles,
    decay::OwnedDecay,
};

const STRIP: usize = 8;
const PARALLEL_MIN_ROWS: usize = 32_768;
const MIN_ROWS_PER_LANE: usize = 8_192;
const PARALLEL_INTERLEAVE_MIN_ROWS: usize = 250_000;

#[derive(Clone, Copy)]
struct StripLayout<'a> {
    values: &'a [f64],
    width: usize,
    ticks: usize,
    window: usize,
    min_periods: u64,
    j_start: usize,
    out_stride: usize,
}

fn decay_parallel_lanes(width: usize, rows: usize) -> usize {
    if rows < PARALLEL_MIN_ROWS || width < 4 {
        return 1;
    }
    let workers = tokio::runtime::Handle::try_current()
        .map_or(1, |handle| handle.metrics().num_workers())
        .min(8);
    if workers < 2 {
        return 1;
    }
    [8, 4, 2]
        .into_iter()
        .find(|&n| n <= workers && width.is_multiple_of(n) && rows / n >= MIN_ROWS_PER_LANE)
        .unwrap_or(1)
}

fn all_finite_values(values: &[f64]) -> bool {
    let (chunks, tail) = values.as_chunks::<8>();
    for chunk in chunks {
        let ok = chunk[0].is_finite()
            & chunk[1].is_finite()
            & chunk[2].is_finite()
            & chunk[3].is_finite()
            & chunk[4].is_finite()
            & chunk[5].is_finite()
            & chunk[6].is_finite()
            & chunk[7].is_finite();
        if !ok {
            return false;
        }
    }
    tail.iter().all(|v| v.is_finite())
}

fn eval_prefix_ticks(
    layout: StripLayout<'_>,
    local_j: usize,
    decays: &mut [&mut OwnedDecay],
    out: &mut [f64],
    null_rows: &mut Vec<usize>,
) {
    let sw = decays.len();
    let global_j = layout.j_start + local_j;
    let prefix = layout.ticks.min(layout.window);
    for tick in 0..prefix {
        let src = &layout.values[tick * layout.width + global_j..][..sw];
        let dst = &mut out[tick * layout.out_stride + local_j..][..sw];
        for (idx, ((decay, &val), slot)) in decays.iter_mut().zip(src).zip(dst).enumerate() {
            decay.advance(Some(val));
            if decay.valid_count() >= layout.min_periods
                && let Some(latest) = decay.latest
            {
                *slot = latest;
            } else {
                *slot = 0.0;
                null_rows.push(tick * layout.width + global_j + idx);
            }
        }
    }
}

fn eval_steady_ticks(
    layout: StripLayout<'_>,
    local_j: usize,
    decays: &mut [&mut OwnedDecay],
    out: &mut [f64],
) {
    let sw = decays.len();
    let global_j = layout.j_start + local_j;
    let prefix = layout.ticks.min(layout.window);
    if layout.ticks <= prefix {
        return;
    }
    for tick in prefix..layout.ticks {
        let dst = &mut out[tick * layout.out_stride + local_j..][..sw];
        for (idx, (decay, slot)) in decays.iter_mut().zip(dst).enumerate() {
            *slot = decay.step_dense_steady(layout.values, layout.width, tick, global_j + idx);
        }
    }
    let last_row = &out[(layout.ticks - 1) * layout.out_stride + local_j..][..sw];
    for (idx, (decay, &last)) in decays.iter_mut().zip(last_row).enumerate() {
        decay.sync_dense_tail(
            layout.values,
            layout.width,
            layout.ticks,
            global_j + idx,
            last,
        );
    }
}

fn eval_fallback_tail(
    layout: StripLayout<'_>,
    local_j: usize,
    decays: &mut [&mut OwnedDecay],
    out: &mut [f64],
    null_rows: &mut Vec<usize>,
) {
    let sw = decays.len();
    let global_j = layout.j_start + local_j;
    let prefix = layout.ticks.min(layout.window);
    for tick in prefix..layout.ticks {
        let src = &layout.values[tick * layout.width + global_j..][..sw];
        let dst = &mut out[tick * layout.out_stride + local_j..][..sw];
        for (idx, ((decay, &val), slot)) in decays.iter_mut().zip(src).zip(dst).enumerate() {
            decay.advance(Some(val));
            if decay.valid_count() >= layout.min_periods
                && let Some(latest) = decay.latest
            {
                *slot = latest;
            } else {
                *slot = 0.0;
                null_rows.push(tick * layout.width + global_j + idx);
            }
        }
    }
}

fn eval_decay_strip(
    layout: StripLayout<'_>,
    local_j: usize,
    strip: &mut [Arc<TypedEntityState>],
    out: &mut [f64],
    null_rows: &mut Vec<usize>,
) {
    let mut decays: Vec<&mut OwnedDecay> = strip
        .iter_mut()
        .map(|entity| {
            let TypedWindowState::Decay(Some(cache)) = &mut Arc::make_mut(entity).groups[0] else {
                unreachable!("verified decay cache presence above");
            };
            Arc::get_mut(cache).expect("decay cache is privately admitted before fill")
        })
        .collect();
    eval_prefix_ticks(layout, local_j, &mut decays, out, null_rows);
    if layout.ticks <= layout.window {
        return;
    }
    let all_steady = decays.iter().all(|d| d.has_full_dense_window());
    if all_steady && u64::try_from(layout.window).is_ok_and(|w| w >= layout.min_periods) {
        eval_steady_ticks(layout, local_j, &mut decays, out);
    } else {
        eval_fallback_tail(layout, local_j, &mut decays, out, null_rows);
    }
}

fn eval_decay_strips(
    layout: StripLayout<'_>,
    chunk: &mut [Arc<TypedEntityState>],
    out: &mut [f64],
) -> Vec<usize> {
    let mut null_rows = Vec::new();
    for local_j in (0..chunk.len()).step_by(STRIP) {
        let sw = STRIP.min(chunk.len() - local_j);
        eval_decay_strip(
            layout,
            local_j,
            &mut chunk[local_j..local_j + sw],
            out,
            &mut null_rows,
        );
    }
    null_rows
}

fn interleave_f64_chunk(
    dst: &mut [f64],
    lanes: &[Vec<f64>],
    stride: usize,
    width: usize,
    start_tick: usize,
) {
    let chunk_ticks = dst.len() / width;
    for local_tick in 0..chunk_ticks {
        let src_start = (start_tick + local_tick) * stride;
        let dst_row = &mut dst[local_tick * width..(local_tick + 1) * width];
        for (lane_idx, lane) in lanes.iter().enumerate() {
            let off = lane_idx * stride;
            dst_row[off..off + stride].copy_from_slice(&lane[src_start..src_start + stride]);
        }
    }
}

fn interleave_f64_lanes(lanes: &[Vec<f64>], stride: usize, width: usize, out: &mut [f64]) {
    if out.len() < PARALLEL_INTERLEAVE_MIN_ROWS {
        interleave_f64_chunk(out, lanes, stride, width, 0);
        return;
    }
    let ticks = out.len() / width;
    let chunk_ticks = ticks.div_ceil(lanes.len());
    let chunk_elems = chunk_ticks * width;
    std::thread::scope(|scope| {
        for (chunk_idx, dst) in out.chunks_mut(chunk_elems).enumerate() {
            let start_tick = chunk_idx * chunk_ticks;
            scope.spawn(move || interleave_f64_chunk(dst, lanes, stride, width, start_tick));
        }
    });
}

fn build_null_buffer(row_count: usize, null_lists: &[Vec<usize>]) -> Option<NullBuffer> {
    if null_lists.iter().all(Vec::is_empty) {
        return None;
    }
    let mut builder = BooleanBufferBuilder::new(row_count);
    builder.append_n(row_count, true);
    for list in null_lists {
        for &row in list {
            builder.set_bit(row, false);
        }
    }
    Some(NullBuffer::new(builder.finish()))
}

fn prepare_entities(
    states: &mut [Arc<TypedEntityState>],
    ticks: u64,
    row_count: usize,
    observer: Option<&RollingMetricsRecorder>,
) -> Option<()> {
    if states
        .iter()
        .any(|e| e.transition_count.checked_add(ticks).is_none())
    {
        return None;
    }
    let mut copied = 0;
    for entity in states.iter_mut() {
        copied += usize::from(Arc::strong_count(entity) > 1);
        Arc::make_mut(entity).transition_count += ticks;
    }
    if let Some(recorder) = observer {
        recorder.add(RollingWork::CopiedEntities, copied);
        recorder.add(RollingWork::NumericRows, row_count);
    }
    Some(())
}

fn prove_window(states: &[Arc<TypedEntityState>]) -> Option<usize> {
    let first = match states.first()?.groups.first()? {
        TypedWindowState::Decay(Some(cache)) => cache.window(),
        _ => return None,
    };
    (first > 0).then_some(first)
}

/// Fast periodic dense path for single-output streaming `decay`, returning the
/// final `Float64Array` plus kernel and arrow-output timings in nanoseconds.
pub(super) fn try_fill_periodic(
    source: &Float64Array,
    entity_ids: &[usize],
    states: &mut [Arc<TypedEntityState>],
    min_periods: u64,
    observer: Option<&RollingMetricsRecorder>,
) -> Option<(ArrayRef, u64, u64)> {
    let width = states.len();
    let row_count = entity_ids.len();
    if width == 0 || row_count < width * 2 {
        return None;
    }
    let window = prove_window(states)?;
    if !complete_cycles(entity_ids, width, window, source) {
        return None;
    }
    let values = source.values().as_ref();
    if !all_finite_values(values) {
        return None;
    }
    let ticks = row_count / width;
    let ticks_u64 = u64::try_from(ticks).ok()?;
    let kernel_start = std::time::Instant::now();
    let numeric_stage = observer.map(|recorder| recorder.stage(super::RollingStage::NumericUpdate));
    prepare_entities(states, ticks_u64, row_count, observer)?;
    let lanes = decay_parallel_lanes(width, row_count);
    let (out, null_lists) = execute_lanes(values, width, ticks, window, min_periods, states, lanes);
    let kernel_ns = super::nanos(kernel_start.elapsed());
    drop(numeric_stage);
    let output_start = std::time::Instant::now();
    let _stage = observer.map(|recorder| recorder.stage(super::RollingStage::ArrowOutput));
    let nulls = build_null_buffer(row_count, &null_lists);
    let array: ArrayRef = Arc::new(Float64Array::new(out.into(), nulls));
    Some((array, kernel_ns, super::nanos(output_start.elapsed())))
}

fn execute_lanes(
    values: &[f64],
    width: usize,
    ticks: usize,
    window: usize,
    min_periods: u64,
    states: &mut [Arc<TypedEntityState>],
    lanes: usize,
) -> (Vec<f64>, Vec<Vec<usize>>) {
    let row_count = ticks * width;
    if lanes <= 1 {
        let mut out = vec![0.0_f64; row_count];
        let layout = StripLayout {
            values,
            width,
            ticks,
            window,
            min_periods,
            j_start: 0,
            out_stride: width,
        };
        let nulls = eval_decay_strips(layout, states, &mut out);
        return (out, vec![nulls]);
    }
    let stride = width / lanes;
    let results: Vec<(Vec<f64>, Vec<usize>)> = std::thread::scope(|scope| {
        let handles = states
            .chunks_mut(stride)
            .enumerate()
            .map(|(lane_idx, chunk)| {
                let layout = StripLayout {
                    values,
                    width,
                    ticks,
                    window,
                    min_periods,
                    j_start: lane_idx * stride,
                    out_stride: stride,
                };
                scope.spawn(move || {
                    let mut lane_out = vec![0.0_f64; ticks * stride];
                    let nulls = eval_decay_strips(layout, chunk, &mut lane_out);
                    (lane_out, nulls)
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|h| h.join().expect("rolling decay lane worker panicked"))
            .collect()
    });
    let mut lane_outs = Vec::with_capacity(lanes);
    let mut null_lists = Vec::with_capacity(lanes);
    for (lane_out, nulls) in results {
        lane_outs.push(lane_out);
        null_lists.push(nulls);
    }
    let mut out = vec![0.0_f64; row_count];
    interleave_f64_lanes(&lane_outs, stride, width, &mut out);
    (out, null_lists)
}

#[cfg(test)]
mod tests {
    use datafusion::arrow::array::Array;

    use super::*;
    use crate::operator::rolling::kernel::decay::cache_pool;

    fn make_states(width: usize, window: usize) -> Vec<Arc<TypedEntityState>> {
        let pool = cache_pool();
        (0..width)
            .map(|_| {
                let cache = OwnedDecay::try_new(window, window, Arc::clone(&pool)).unwrap();
                Arc::new(TypedEntityState {
                    transition_count: 0,
                    shared_duration: None,
                    shared_rows: None,
                    groups: vec![TypedWindowState::Decay(Some(Arc::new(cache)))].into_boxed_slice(),
                })
            })
            .collect()
    }

    fn run_reference(
        values: &[f64],
        width: usize,
        window: usize,
        min_periods: u64,
    ) -> (Vec<f64>, Vec<bool>) {
        let pool = cache_pool();
        let mut decays: Vec<OwnedDecay> = (0..width)
            .map(|_| OwnedDecay::try_new(window, window, Arc::clone(&pool)).unwrap())
            .collect();
        let mut out = Vec::with_capacity(values.len());
        let mut valid = Vec::with_capacity(values.len());
        for (row, &val) in values.iter().enumerate() {
            let decay = &mut decays[row % width];
            decay.advance(Some(val));
            if decay.valid_count() >= min_periods
                && let Some(latest) = decay.latest
            {
                out.push(latest);
                valid.push(true);
            } else {
                out.push(0.0);
                valid.push(false);
            }
        }
        (out, valid)
    }

    fn build_periodic_batch(
        width: usize,
        ticks: usize,
        offset: usize,
    ) -> (Float64Array, Vec<usize>) {
        let rows = width * ticks;
        let ids: Vec<usize> = (0..rows).map(|r| r % width).collect();
        let vals: Vec<f64> = (0..rows)
            .map(|r| {
                let tick = offset + r / width;
                let col = r % width;
                if col == 1 && (30..55).contains(&tick) {
                    0.0
                } else {
                    100.0 + f64::from(u32::try_from((tick * 7 + col * 13) % 997).unwrap()) * 0.05
                }
            })
            .collect();
        (Float64Array::from(vals), ids)
    }

    #[test]
    fn periodic_decay_matches_reference_serial_and_multi_batch_with_min_periods() {
        let width = 8_usize;
        let window = 20_usize;
        let mut states = make_states(width, window);
        let (b1, ids1) = build_periodic_batch(width, 45, 0);
        let (b2, ids2) = build_periodic_batch(width, 35, 45);
        let all_vals: Vec<f64> = b1
            .values()
            .iter()
            .chain(b2.values().iter())
            .copied()
            .collect();
        let (ref_vals, ref_valid) = run_reference(&all_vals, width, window, 20);

        let (arr1, _, _) = try_fill_periodic(&b1, &ids1, &mut states, 20, None).unwrap();
        let (arr2, _, _) = try_fill_periodic(&b2, &ids2, &mut states, 20, None).unwrap();
        let a1 = arr1.as_any().downcast_ref::<Float64Array>().unwrap();
        let a2 = arr2.as_any().downcast_ref::<Float64Array>().unwrap();
        assert!(a1.null_count() > 0);
        assert_eq!(a2.null_count(), 0);
        for (idx, (r_val, r_ok)) in ref_vals.iter().zip(&ref_valid).enumerate() {
            let (arr, pos) = if idx < b1.len() {
                (a1, idx)
            } else {
                (a2, idx - b1.len())
            };
            assert_eq!(arr.is_valid(pos), *r_ok, "idx={idx}");
            if *r_ok {
                assert_eq!(arr.value(pos).to_bits(), r_val.to_bits(), "idx={idx}");
            }
        }
    }

    #[test]
    fn periodic_decay_parallel_lanes_and_interleave_match_reference() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .build()
            .unwrap();
        rt.block_on(async {
            let width = 16_usize;
            let window = 20_usize;
            // Cover both < 250k serial interleave and >= 250k parallel interleave.
            for ticks in [2_500_usize, 16_000_usize] {
                let mut states = make_states(width, window);
                let (batch, ids) = build_periodic_batch(width, ticks, 0);
                let (ref_vals, ref_valid) = run_reference(batch.values(), width, window, 1);
                let (arr, _, _) = try_fill_periodic(&batch, &ids, &mut states, 1, None).unwrap();
                let actual = arr.as_any().downcast_ref::<Float64Array>().unwrap();
                assert_eq!(actual.null_count(), 0);
                assert!(ref_valid.iter().all(|&v| v));
                for (i, (&got, &want)) in actual.values().iter().zip(&ref_vals).enumerate() {
                    assert_eq!(got.to_bits(), want.to_bits(), "ticks={ticks}, row={i}");
                }
            }
        });
    }
}
