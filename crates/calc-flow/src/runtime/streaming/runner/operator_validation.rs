//! Read-only checks over the manifest selected by runner preflight.

#[cfg(test)]
mod tests;

use std::{collections::BTreeMap, path::Path};

use datafusion::arrow::datatypes::SchemaRef;

use super::{checkpoint_v4_metadata, opaque_preload_bytes, restored_output_frontier_value};
use crate::{
    CalcFlowError, IngressProgressSnapshot, OperatorMetadata, OperatorStateSnapshot,
    OperatorStateValidation, Result, RollingOperator, SnapshotSqlOperator, StateBudget,
    StreamAsofJoinOperator, StreamAsofJoinSpec, StreamRuntimeConfig,
    pipeline::{
        CompiledStreamOperator, OUTPUT_FRONTIER_METADATA_KEY_V1, OperatorCheckpointCapability,
        RuntimeStreamNode,
    },
    runtime::streaming::operator_task::restored_ingress_progress,
    state::{
        load_rolling_pages_parallel,
        v4::{
            OperatorV4, V4Handle, V4InflightBudget, V4Manifest, V4OpaqueAdapter, V4Store,
            store::MAX_WORKERS,
        },
    },
};

pub(crate) struct Checks {
    nodes: BTreeMap<String, Check>,
    snapshot_budget: Option<StateBudget>,
    inflight: V4InflightBudget,
}

struct Check {
    capability: OperatorCheckpointCapability,
    ingresses: Vec<String>,
    decoder: Decoder,
}

enum Decoder {
    PagedMeans {
        window: usize,
        operator: Box<RollingOperator>,
    },
    SnapshotSql(Box<SnapshotSqlOperator>),
    Asof {
        name: String,
        left: SchemaRef,
        right: SchemaRef,
        spec: Box<StreamAsofJoinSpec>,
    },
    NotCovered,
}

// Copy only declarations. Never move a binding, external operator or live pool
// into the blocking worker. External ingress edges are added only at startup.
pub(crate) fn prepare<'a>(
    nodes: impl Iterator<Item = (&'a RuntimeStreamNode, Vec<String>)>,
    config: StreamRuntimeConfig,
) -> Result<Checks> {
    let mut checks = BTreeMap::new();
    for (node, ingresses) in nodes {
        let decoder = match &node.operator {
            CompiledStreamOperator::Rolling(rolling) => match rolling.paged_restore_target()? {
                Some((window, target)) => Decoder::PagedMeans {
                    window,
                    operator: Box::new(target),
                },
                None => Decoder::NotCovered,
            },
            CompiledStreamOperator::SnapshotSql(sql) => Decoder::SnapshotSql(Box::new(sql.fresh())),
            CompiledStreamOperator::StreamAsofJoin(asof) => {
                let schema = |port: &str| {
                    node.input_ports
                        .get(port)
                        .and_then(crate::Port::schema)
                        .cloned()
                        .ok_or_else(|| CalcFlowError::Internal {
                            message: "compiled ASOF input lacks an exact schema".into(),
                        })
                };
                Decoder::Asof {
                    name: asof.name().into(),
                    left: schema("left")?,
                    right: schema("right")?,
                    spec: Box::new(asof.spec().clone()),
                }
            }
            _ => Decoder::NotCovered,
        };
        checks.insert(
            node.operator_id.as_str().to_owned(),
            Check {
                capability: node.checkpoint_capability,
                ingresses,
                decoder,
            },
        );
    }
    Ok(Checks {
        nodes: checks,
        snapshot_budget: config.sql_snapshot_state_budget,
        inflight: V4InflightBudget::new(config.checkpoint_inflight_max_bytes),
    })
}

impl Checks {
    pub(crate) fn validate_manifest(&self, manifest: &V4Manifest) -> Result<()> {
        for (id, check) in &self.nodes {
            // Selection already checked the exact participant set.
            if let Some((metadata, empty)) = manifest.operators[id].opaque_metadata() {
                check
                    .capability
                    .validate_snapshot_fields(id, metadata, empty)?;
            }
        }
        checkpoint_v4_metadata::validate_terminal_progress(
            manifest,
            self.nodes
                .iter()
                .map(|(id, check)| (id.as_str(), check.ingresses.iter())),
        )?;
        Ok(())
    }

    pub(crate) fn decode(
        self,
        namespace: &Path,
        manifest: &V4Manifest,
    ) -> BTreeMap<String, OperatorStateValidation> {
        let mut store = V4Store::new(namespace.join("lineage"));
        self.nodes
            .into_iter()
            .map(|(id, check)| {
                // Keep raw engine errors (including paths or payload text) out of the report.
                let status = check
                    .decode(
                        &mut store,
                        manifest,
                        &id,
                        self.snapshot_budget,
                        &self.inflight,
                    )
                    .unwrap_or(OperatorStateValidation::Failed);
                (id, status)
            })
            .collect()
    }
}

impl Check {
    fn decode(
        self,
        store: &mut V4Store,
        manifest: &V4Manifest,
        id: &str,
        budget: Option<StateBudget>,
        inflight: &V4InflightBudget,
    ) -> Result<OperatorStateValidation> {
        let entry = &manifest.operators[id];
        let requires_frontier = matches!(self.decoder, Decoder::Asof { .. });
        let decode = |raw| {
            let snapshot = self.capability.decode_snapshot(id, raw)?;
            restore_progress(id, entry, snapshot, requires_frontier, &self.ingresses)
        };
        let load = || decode(V4OpaqueAdapter::restore(store, manifest, id)?);
        match self.decoder {
            Decoder::PagedMeans {
                window,
                mut operator,
            } => {
                // Older opaque snapshots still require a startup rehearsal.
                if !matches!(entry, OperatorV4::Table { .. }) {
                    return Ok(OperatorStateValidation::NotCovered);
                }
                let raw = load_rolling_pages_parallel(
                    store,
                    manifest,
                    id,
                    window,
                    inflight,
                    MAX_WORKERS,
                )?;
                let (snapshot, _) = decode(raw)?;
                operator.restore_paged(&snapshot)?;
                Ok(OperatorStateValidation::Passed)
            }
            Decoder::SnapshotSql(mut sql) => validate_sql(&mut sql, entry, budget, load),
            Decoder::Asof {
                name,
                left,
                right,
                spec,
            } => {
                let mut asof = StreamAsofJoinOperator::new(name, left, right, *spec)?;
                validate_asof(&mut asof, entry, load)
            }
            Decoder::NotCovered => Ok(OperatorStateValidation::NotCovered),
        }
    }
}

fn restore_progress(
    id: &str,
    entry: &OperatorV4,
    mut snapshot: OperatorStateSnapshot,
    requires_frontier: bool,
    ingresses: &[String],
) -> Result<(OperatorStateSnapshot, IngressProgressSnapshot)> {
    let frontier = restored_output_frontier_value(
        id,
        requires_frontier,
        snapshot
            .inline_metadata
            .remove(OUTPUT_FRONTIER_METADATA_KEY_V1),
    )?;
    if frontier != entry.output_frontier() {
        return Err(CalcFlowError::CheckpointMismatch {
            message: format!("checkpoint operator {id:?} has inconsistent output frontiers"),
        });
    }
    let progress = restored_ingress_progress(ingresses, entry.progress(), frontier)?;
    Ok((snapshot, progress))
}

fn check_sql_budget(
    sql: &mut SnapshotSqlOperator,
    blocks: &[V4Handle],
    budget: Option<StateBudget>,
) -> Result<()> {
    if let Some(budget) = budget {
        sql.set_state_budget(budget)?;
    }
    sql.check_recovery_segment_budget(blocks.iter().map(|b| (b.segment_id(), b.byte_len())))
}

fn validate_sql(
    sql: &mut SnapshotSqlOperator,
    entry: &OperatorV4,
    budget: Option<StateBudget>,
    load: impl FnOnce() -> Result<(OperatorStateSnapshot, IngressProgressSnapshot)>,
) -> Result<OperatorStateValidation> {
    let OperatorV4::Opaque { blocks, .. } = entry else {
        return Ok(OperatorStateValidation::Failed);
    };
    check_sql_budget(sql, blocks, budget)?;
    let (snapshot, _) = load()?;
    let _envelope = sql.reserve_recovery_envelope(&snapshot)?;
    sql.prepare_restore(&snapshot, &|| Ok(()))?;
    Ok(OperatorStateValidation::Passed)
}

fn validate_asof(
    asof: &mut StreamAsofJoinOperator,
    entry: &OperatorV4,
    load: impl FnOnce() -> Result<(OperatorStateSnapshot, IngressProgressSnapshot)>,
) -> Result<OperatorStateValidation> {
    let Some(bytes) = opaque_preload_bytes(entry)? else {
        return Ok(OperatorStateValidation::Failed);
    };
    // Startup attaches the preload reservation to the segments.
    let preload = asof.reserve_checkpoint_preload([bytes])?;
    let (snapshot, progress) = load()?;
    let _segments = (!snapshot.segments.is_empty()).then_some(preload);
    if snapshot.inline_metadata.contains_key("source_replay") {
        asof.validate_replay_envelope(&snapshot)?;
        return Ok(OperatorStateValidation::NotCovered);
    }
    asof.validate_native_restore(&snapshot, &progress, entry.output_frontier())?;
    Ok(OperatorStateValidation::Passed)
}
