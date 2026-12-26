//! Post-compile chunk-pipelined fusion for linear chains of row-local
//! `ExpressionOperator` stages (such as symbolic CSE tiers).

use std::{ops::Range, sync::Arc};

use datafusion::arrow::{datatypes::SchemaRef, record_batch::RecordBatch};

use super::{
    super::projection::{ColumnProjection, PreparedColumnProjection},
    NativeExprTemplate,
    bind::bind_template,
    build_chunks,
    eval::EvalFallback,
    eval_chunk,
    ir::BoundNativeExpr,
};
use crate::{
    Batch, Result,
    datafusion::{MAX_SQL_RESULT_BYTES, MAX_SQL_RESULT_ROWS, bounded_sql_batch_size},
};

const CHAIN_MIN_PARALLEL_ROWS: usize = 65_536;
const CHAIN_ROWS_PER_LANE: usize = 65_536;
const CHAIN_MAX_LANES: usize = 8;

/// Immutable stage template extracted from an `ExpressionOperator` after
/// `compile_graph` has finalized the graph fingerprint.
#[derive(Clone)]
pub(crate) enum ChainStageTemplate {
    Projection(ColumnProjection),
    Native(Arc<NativeExprTemplate>),
}

/// One node in a post-compile fused expression chain.
#[derive(Clone)]
pub(crate) struct ChainStageSpec {
    pub(crate) stage: ChainStageTemplate,
    pub(crate) input_schema: Option<SchemaRef>,
    pub(crate) output_schema: Option<SchemaRef>,
}

/// Output and exact per-stage row accounting produced by a fused chain run.
pub(crate) struct FusedChainOutput {
    pub(crate) batch: Batch,
    pub(crate) stage_output_rows: Vec<usize>,
    pub(crate) stage_is_native: Vec<bool>,
    pub(crate) lanes: usize,
}

enum BoundStage {
    Projection {
        indices: Vec<usize>,
        schema: SchemaRef,
    },
    Native(BoundNativeExpr),
}

impl BoundStage {
    fn schema(&self) -> &SchemaRef {
        match self {
            Self::Projection { schema, .. } => schema,
            Self::Native(bound) => &bound.schema,
        }
    }

    const fn is_native(&self) -> bool {
        matches!(self, Self::Native(_))
    }
}

fn bind_chain(
    stages: &[ChainStageSpec],
    input_schema: &SchemaRef,
    lanes: usize,
) -> Option<Vec<BoundStage>> {
    let mut cur_schema = Arc::clone(input_schema);
    let mut bound = Vec::with_capacity(stages.len());
    for spec in stages {
        if let Some(expected_in) = &spec.input_schema
            && expected_in != &cur_schema
        {
            return None;
        }
        let stage = match &spec.stage {
            ChainStageTemplate::Projection(proj) => {
                let prepared =
                    PreparedColumnProjection::new(proj, &cur_schema, spec.output_schema.as_ref())?;
                let (indices, schema) = prepared.into_parts();
                BoundStage::Projection { indices, schema }
            }
            ChainStageTemplate::Native(tpl) => BoundStage::Native(
                bind_template(tpl, &cur_schema, spec.output_schema.as_ref())?.for_lanes(lanes),
            ),
        };
        cur_schema = Arc::clone(stage.schema());
        bound.push(stage);
    }
    bound.iter().any(BoundStage::is_native).then_some(bound)
}

fn choose_chain_lanes(total_rows: usize, workers: usize) -> usize {
    let cap = workers.clamp(1, CHAIN_MAX_LANES);
    if cap <= 1 || total_rows < CHAIN_MIN_PARALLEL_ROWS {
        return 1;
    }
    total_rows.div_ceil(CHAIN_ROWS_PER_LANE).clamp(1, cap)
}

fn eval_projection_chunk(
    indices: &[usize],
    schema: &SchemaRef,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> std::result::Result<RecordBatch, EvalFallback> {
    let full = range.start == 0 && range.end == batch.num_rows();
    let cols = indices
        .iter()
        .map(|&idx| {
            let src = batch.column(idx);
            if full {
                Arc::clone(src)
            } else {
                src.slice(range.start, range.len())
            }
        })
        .collect();
    RecordBatch::try_new(Arc::clone(schema), cols).map_err(|_| EvalFallback)
}

fn eval_stage_chunk(
    stage: &BoundStage,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> std::result::Result<Option<RecordBatch>, EvalFallback> {
    match stage {
        BoundStage::Projection { indices, schema } => {
            eval_projection_chunk(indices, schema, batch, range).map(Some)
        }
        BoundStage::Native(bound) => eval_chunk(bound, batch, range),
    }
}

struct ChunkGroupStats {
    records: Vec<RecordBatch>,
    stage_rows: Vec<usize>,
    stage_bytes: Vec<usize>,
}

fn eval_chain_chunk(
    stages: &[BoundStage],
    batch: &RecordBatch,
    range: &Range<usize>,
    stage_rows: &mut [usize],
    stage_bytes: &mut [usize],
) -> std::result::Result<Option<RecordBatch>, EvalFallback> {
    let Some(mut cur) = eval_stage_chunk(&stages[0], batch, range)? else {
        return Ok(None);
    };
    record_stage_budget(&cur, 0, stage_rows, stage_bytes)?;
    for (idx, stage) in stages.iter().enumerate().skip(1) {
        let full = 0..cur.num_rows();
        let Some(next) = eval_stage_chunk(stage, &cur, &full)? else {
            return Ok(None);
        };
        record_stage_budget(&next, idx, stage_rows, stage_bytes)?;
        cur = next;
    }
    Ok(Some(cur))
}

fn record_stage_budget(
    record: &RecordBatch,
    idx: usize,
    stage_rows: &mut [usize],
    stage_bytes: &mut [usize],
) -> std::result::Result<(), EvalFallback> {
    // A pass-through slice can retain the full input buffer in every chunk.
    (stage_rows[idx], stage_bytes[idx]) = bounded_sql_batch_size(
        stage_rows[idx],
        stage_bytes[idx],
        record,
        MAX_SQL_RESULT_ROWS,
        MAX_SQL_RESULT_BYTES,
    )
    .map_err(|_| EvalFallback)?;
    Ok(())
}

fn eval_chain_group(
    stages: &[BoundStage],
    records: &[RecordBatch],
    group: &[(usize, Range<usize>)],
) -> std::result::Result<ChunkGroupStats, EvalFallback> {
    let mut out = Vec::with_capacity(group.len());
    let mut stage_rows = vec![0_usize; stages.len()];
    let mut stage_bytes = vec![0_usize; stages.len()];
    for (b_idx, range) in group {
        if let Some(rec) = eval_chain_chunk(
            stages,
            &records[*b_idx],
            range,
            &mut stage_rows,
            &mut stage_bytes,
        )? {
            out.push(rec);
        }
    }
    Ok(ChunkGroupStats {
        records: out,
        stage_rows,
        stage_bytes,
    })
}

fn merge_group_stats(
    parts: Vec<ChunkGroupStats>,
    stage_count: usize,
) -> std::result::Result<(Vec<RecordBatch>, Vec<usize>), EvalFallback> {
    let total_batches: usize = parts.iter().map(|p| p.records.len()).sum();
    let mut records = Vec::with_capacity(total_batches);
    let mut stage_rows = vec![0_usize; stage_count];
    let mut stage_bytes = vec![0_usize; stage_count];
    for part in parts {
        records.extend(part.records);
        for i in 0..stage_count {
            stage_rows[i] = stage_rows[i].saturating_add(part.stage_rows[i]);
            stage_bytes[i] = stage_bytes[i].saturating_add(part.stage_bytes[i]);
            if stage_rows[i] > MAX_SQL_RESULT_ROWS || stage_bytes[i] > MAX_SQL_RESULT_BYTES {
                return Err(EvalFallback);
            }
        }
    }
    Ok((records, stage_rows))
}

async fn execute_chain_parallel(
    stages: Arc<[BoundStage]>,
    records: Arc<[RecordBatch]>,
    chunks: Vec<(usize, Range<usize>)>,
    lanes: usize,
) -> std::result::Result<(Vec<RecordBatch>, Vec<usize>), EvalFallback> {
    let worker_count = lanes.min(chunks.len());
    let per_worker = chunks.len().div_ceil(worker_count);
    let handles: Vec<_> = chunks
        .chunks(per_worker)
        .map(<[(usize, Range<usize>)]>::to_vec)
        .map(|group| {
            let stages = Arc::clone(&stages);
            let records = Arc::clone(&records);
            tokio::task::spawn_blocking(move || eval_chain_group(&stages, &records, &group))
        })
        .collect();
    let mut parts = Vec::with_capacity(handles.len());
    for handle in handles {
        parts.push(handle.await.map_err(|_| EvalFallback)??);
    }
    merge_group_stats(parts, stages.len())
}

/// Executes a linear chain of expression stages chunk-by-chunk so intermediate
/// CSE columns stay L2-resident and never materialize full intermediate tables.
pub(crate) async fn try_execute_fused_chain(
    specs: &[ChainStageSpec],
    input: &Batch,
    workers: usize,
) -> Result<Option<FusedChainOutput>> {
    let table = input.table_payload()?;
    let lanes = choose_chain_lanes(input.num_rows(), workers);
    let Some(bound) = bind_chain(specs, table.schema(), lanes) else {
        return Ok(None);
    };
    let final_schema = Arc::clone(bound.last().expect("non-empty chain").schema());
    let stage_is_native: Vec<bool> = bound.iter().map(BoundStage::is_native).collect();
    let records = table.batches();
    let chunks = build_chunks(records);
    let produced = if lanes >= 2 && chunks.len() >= 2 {
        execute_chain_parallel(Arc::from(bound), Arc::from(records), chunks, lanes).await
    } else {
        eval_chain_group(&bound, records, &chunks).map(|s| (s.records, s.stage_rows))
    };
    let Ok((mut out_records, stage_output_rows)) = produced else {
        return Ok(None);
    };
    if out_records.is_empty() {
        out_records.push(RecordBatch::new_empty(final_schema));
    }
    let batch = Batch::table(out_records, input.metadata().clone())?.with_source_cursor(None);
    Ok(Some(FusedChainOutput {
        batch,
        stage_output_rows,
        stage_is_native,
        lanes,
    }))
}

#[cfg(test)]
mod tests;
