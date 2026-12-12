//! Read-only checks over the manifest selected by runner preflight.

use std::{collections::BTreeMap, path::Path};

use datafusion::arrow::datatypes::SchemaRef;

use super::{opaque_preload_bytes, restored_output_frontier_value};
use crate::{
    CalcFlowError, IngressProgressSnapshot, OperatorMetadata, OperatorStateSnapshot,
    OperatorStateValidation, Result, SnapshotSqlOperator, StateBudget, StreamAsofJoinOperator,
    StreamAsofJoinSpec, StreamRuntimeConfig,
    pipeline::{
        CompiledStreamOperator, OUTPUT_FRONTIER_METADATA_KEY_V1, OperatorCheckpointCapability,
        RuntimeStreamNode,
    },
    runtime::streaming::operator_task::restored_ingress_progress,
    state::v4::{OperatorV4, V4Manifest, V4OpaqueAdapter, V4Store},
};

pub(crate) struct Checks {
    nodes: BTreeMap<String, Check>,
    snapshot_budget: Option<StateBudget>,
}

struct Check {
    capability: OperatorCheckpointCapability,
    ingresses: Vec<String>,
    decoder: Decoder,
}

enum Decoder {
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
pub(crate) fn prepare(nodes: &[RuntimeStreamNode], config: StreamRuntimeConfig) -> Result<Checks> {
    let mut checks = BTreeMap::new();
    for node in nodes {
        let decoder = match &node.operator {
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
                ingresses: node.input_ports.keys().cloned().collect(),
                decoder,
            },
        );
    }
    Ok(Checks {
        nodes: checks,
        snapshot_budget: config.sql_snapshot_state_budget,
    })
}

impl Checks {
    pub(crate) fn validate_versions(&self, manifest: &V4Manifest) -> Result<()> {
        for (id, check) in &self.nodes {
            // Selection already checked the exact participant set.
            if let Some((metadata, empty)) = manifest.operators[id].opaque_metadata() {
                check
                    .capability
                    .validate_snapshot_fields(id, metadata, empty)?;
            }
        }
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
                    .decode(&mut store, manifest, &id, self.snapshot_budget)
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
    ) -> Result<OperatorStateValidation> {
        if matches!(self.decoder, Decoder::NotCovered) {
            return Ok(OperatorStateValidation::NotCovered);
        }
        let (snapshot, progress) = self.load_snapshot(store, manifest, id)?;
        match self.decoder {
            Decoder::SnapshotSql(mut sql) => validate_sql(&mut sql, &snapshot, budget),
            Decoder::Asof {
                name,
                left,
                right,
                spec,
            } => {
                let mut asof = StreamAsofJoinOperator::new(name, left, right, *spec)?;
                validate_asof(&mut asof, &manifest.operators[id], &snapshot, &progress)
            }
            Decoder::NotCovered => unreachable!("unsupported operators skip loading"),
        }
    }

    fn load_snapshot(
        &self,
        store: &mut V4Store,
        manifest: &V4Manifest,
        id: &str,
    ) -> Result<(OperatorStateSnapshot, IngressProgressSnapshot)> {
        let entry = &manifest.operators[id];
        let raw = V4OpaqueAdapter::restore(store, manifest, id)?;
        let mut snapshot = self.capability.decode_snapshot(id, raw)?;
        let frontier = restored_output_frontier_value(
            id,
            matches!(self.decoder, Decoder::Asof { .. }),
            snapshot
                .inline_metadata
                .remove(OUTPUT_FRONTIER_METADATA_KEY_V1),
        )?;
        if frontier != entry.output_frontier() {
            return Err(CalcFlowError::CheckpointMismatch {
                message: format!("checkpoint operator {id:?} has inconsistent output frontiers"),
            });
        }
        let progress = restored_ingress_progress(&self.ingresses, entry.progress(), frontier)?;
        Ok((snapshot, progress))
    }
}

fn validate_sql(
    sql: &mut SnapshotSqlOperator,
    snapshot: &OperatorStateSnapshot,
    budget: Option<StateBudget>,
) -> Result<OperatorStateValidation> {
    if let Some(budget) = budget {
        sql.set_state_budget(budget)?;
    }
    let _envelope = sql.reserve_recovery_envelope(snapshot)?;
    sql.prepare_restore(snapshot, &|| Ok(()))?;
    Ok(OperatorStateValidation::Passed)
}

fn validate_asof(
    asof: &mut StreamAsofJoinOperator,
    entry: &OperatorV4,
    snapshot: &OperatorStateSnapshot,
    progress: &IngressProgressSnapshot,
) -> Result<OperatorStateValidation> {
    let Some(bytes) = opaque_preload_bytes(entry)? else {
        return Ok(OperatorStateValidation::Failed);
    };
    // Startup attaches the preload reservation to the segments.
    let preload = asof.reserve_checkpoint_preload([bytes])?;
    let _segments = (!snapshot.segments.is_empty()).then_some(preload);
    if snapshot.inline_metadata.contains_key("source_replay") {
        asof.validate_replay_envelope(snapshot)?;
        return Ok(OperatorStateValidation::NotCovered);
    }
    asof.validate_native_restore(snapshot, progress, entry.output_frontier())?;
    Ok(OperatorStateValidation::Passed)
}
