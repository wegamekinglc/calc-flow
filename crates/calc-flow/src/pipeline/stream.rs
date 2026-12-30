//! The continuously running stream execution plan (plan task M1.1).
//!
//! A `StreamExecutionPlan` is a compiled artifact: graph topology, stable
//! edge IDs, source/sink binding slots, the semantic fingerprint, and the
//! delivery requirements. It never executes directly; the crate-private M2
//! runtime consumes it. Runtime-tunable values feed only the runtime-config hash
//! (spec NFR-5), never the semantic fingerprint.

use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use datafusion::arrow::datatypes::SchemaRef;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::continuous::{SinkBinding, SourceBinding};
use crate::{
    BatchKind, CalcFlowError, DataFusionConfig, Edge, NodeOperator, OperatorMetadata,
    PipelineBuilder, Port, PortEndpoint, Result, StreamJoinOperator, StreamOperator, UdfKind,
    UdfRegistrySnapshot, UnionOperator, canonical_json,
};

use super::{NodeDefinition, TablePlanResources, compile_graph};

mod projection;

#[cfg(test)]
mod proof_tests;

/// Per graph-output delivery requests recorded into the compiled stream plan
/// (API note A1.2).
#[derive(Clone, Debug, Default)]
pub struct StreamRequirements {
    /// Outputs absent from the map default to
    /// [`DeliveryGuarantee::AtLeastOnce`].
    pub delivery: BTreeMap<String, DeliveryGuarantee>,
}

/// The per-sink delivery contract requested for one graph output.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryGuarantee {
    BestEffort,
    AtLeastOnce,
    ExactlyOnce,
}

/// Envelope, row, and byte hard limits for one edge channel (spec S10.1).
///
/// `max_rows` independently caps queued envelopes and charged rows;
/// `max_bytes` caps charged bytes. Direct channel callers should choose
/// `max_rows >= max(required rows, required simultaneous messages)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EdgeBudget {
    pub max_rows: usize,
    pub max_bytes: usize,
}

impl EdgeBudget {
    /// Address-space maximum; row limits are chosen explicitly by callers.
    pub const MAX_ROWS: usize = usize::MAX;
    /// Address-space maximum; byte limits are chosen explicitly by callers.
    pub const MAX_BYTES: usize = usize::MAX;

    /// Creates a budget with positive, caller-chosen limits (S10.1).
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] naming the zero field.
    pub fn new(max_rows: usize, max_bytes: usize) -> Result<Self> {
        if max_rows == 0 {
            return Err(CalcFlowError::InvalidArgument {
                field: "max_rows".into(),
                message: "must be greater than zero".into(),
            });
        }
        if max_bytes == 0 {
            return Err(CalcFlowError::InvalidArgument {
                field: "max_bytes".into(),
                message: "must be greater than zero".into(),
            });
        }
        Ok(Self {
            max_rows,
            max_bytes,
        })
    }
}

impl Default for EdgeBudget {
    fn default() -> Self {
        Self {
            max_rows: 1_000_000,
            max_bytes: usize::MAX,
        }
    }
}

/// Runtime-tunable stream configuration (API note A6).
///
/// These settings feed the runtime-config hash for observability and diagnostics,
/// never the semantic fingerprint. Checkpoint mode is fixed before job startup;
/// tuning the other settings does not invalidate existing checkpoints.
#[derive(Clone, Copy, Debug)]
pub struct StreamRuntimeConfig {
    /// Enables managed checkpoints and their recovery journal for this job.
    /// Defaults to `true`; `false` requires a runner without checkpoint storage.
    pub checkpointing: bool,
    pub checkpoint_interval: Duration,
    pub checkpoint_timeout: Duration,
    pub edge_budget: EdgeBudget,
    /// Optional retained-input limit for each aggregate SQL node.
    pub sql_state_budget: Option<crate::StateBudget>,
    pub retained_epochs: usize,
    /// Logical checkpoint-retention limit for one in-flight epoch.
    /// Defaults to 1 GiB and does not represent process RSS.
    pub checkpoint_inflight_max_bytes: u64,
    /// Optional per-node compact ownership limit (rows count groups).
    /// Supplying this requires every aggregate SQL node to admit compact execution.
    /// Candidate copies and cached checkpoints share the byte limit.
    /// Input/output buffers and serialization scratch use separate reservations;
    /// this is not a process RSS limit. Both SQL budgets apply when configured.
    pub sql_compact_state_budget: Option<crate::StateBudget>,
    /// Per-node latest-relation rows and owned bytes for snapshot SQL.
    /// Includes candidates, metadata and cached segments; scratch is separate.
    pub sql_snapshot_state_budget: Option<crate::StateBudget>,
    /// Required owned-state limit for each complete replacement SQL aggregate.
    pub sql_replacement_state_budget: Option<crate::StateBudget>,
}

const MAX_JSON_SAFE_INTEGER: u64 = 9_007_199_254_740_991;

impl Default for StreamRuntimeConfig {
    fn default() -> Self {
        Self {
            checkpointing: true,
            checkpoint_interval: Duration::from_mins(1),
            checkpoint_timeout: Duration::from_mins(10),
            edge_budget: EdgeBudget::default(),
            sql_state_budget: None,
            retained_epochs: 2,
            checkpoint_inflight_max_bytes: 1 << 30,
            sql_compact_state_budget: None,
            sql_snapshot_state_budget: None,
            sql_replacement_state_budget: None,
        }
    }
}

impl StreamRuntimeConfig {
    /// Validates the configuration.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when a duration is not
    /// positive, is not an exact multiple of one microsecond, or exceeds the
    /// microsecond range, or when `retained_epochs` is zero.
    pub fn validate(&self) -> Result<()> {
        if self.checkpoint_interval.is_zero() {
            return Err(CalcFlowError::InvalidArgument {
                field: "checkpoint_interval".into(),
                message: "must be positive".into(),
            });
        }
        if self.checkpoint_timeout.is_zero() {
            return Err(CalcFlowError::InvalidArgument {
                field: "checkpoint_timeout".into(),
                message: "must be positive".into(),
            });
        }
        if self.retained_epochs == 0 {
            return Err(CalcFlowError::InvalidArgument {
                field: "retained_epochs".into(),
                message: "must be positive".into(),
            });
        }
        exact_micros(self.checkpoint_interval, "checkpoint_interval")?;
        exact_micros(self.checkpoint_timeout, "checkpoint_timeout")?;
        EdgeBudget::new(self.edge_budget.max_rows, self.edge_budget.max_bytes)?;
        if self.checkpoint_inflight_max_bytes == 0
            || self.checkpoint_inflight_max_bytes > MAX_JSON_SAFE_INTEGER
        {
            return Err(CalcFlowError::InvalidArgument {
                field: "checkpoint_inflight_max_bytes".into(),
                message: "must be a positive JSON-safe integer".into(),
            });
        }
        Ok(())
    }
}

fn exact_micros(duration: Duration, field: &str) -> Result<u64> {
    let nanos = duration.as_nanos();
    if !nanos.is_multiple_of(1_000) {
        return Err(CalcFlowError::InvalidArgument {
            field: field.into(),
            message: "must be an exact multiple of one microsecond".into(),
        });
    }
    u64::try_from(nanos / 1_000).map_err(|_| CalcFlowError::InvalidArgument {
        field: field.into(),
        message: "exceeds the microsecond range".into(),
    })
}

#[allow(
    dead_code,
    reason = "M2.3 operator tasks drive the compiled stream operators"
)]
pub(crate) enum CompiledStreamOperator {
    External(Box<dyn StreamOperator>),
    NativeSequence(crate::array::NativeStreamOperator),
    SyncArraySequence(
        Box<crate::operator::sync_operator::SyncNode<crate::array::NativeStreamOperator>>,
    ),
    Expression(crate::ExpressionOperator),
    SyncExpression(
        Box<crate::operator::sync_operator::SyncNode<crate::operator::SyncExpressionOperator>>,
    ),
    SyncRolling(
        Box<
            crate::operator::sync_operator::SyncNode<
                crate::operator::rolling::sync::SyncRollingOperator,
            >,
        >,
    ),
    SyncUnion(
        Box<crate::operator::sync_operator::SyncNode<crate::operator::union::SyncUnionOperator>>,
    ),
    SyncCrossSection(
        Box<
            crate::operator::sync_operator::SyncNode<
                crate::operator::cross_section::sync::SyncCrossSectionOperator,
            >,
        >,
    ),
    Sql(crate::SqlOperator),
    SnapshotSql(crate::SnapshotSqlOperator),
    BoundedOrder(crate::BoundedOrderOperator),
    Distinct(crate::DistinctOperator),
    CheckpointLoan,
    Union(UnionOperator),
    Window(crate::WindowAggregateOperator),
    Rolling(crate::RollingOperator),
    CrossSection(crate::CrossSectionOperator),
    StreamJoin(Box<StreamJoinOperator>),
    StreamAsofJoin(Box<crate::StreamAsofJoinOperator>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OperatorCheckpointCapability {
    Stateless,
    CheckpointedStateful { state_version: u32 },
    Unproven,
}

pub(crate) const OPERATOR_STATE_VERSION_KEY: &str = "__calc_flow_operator_state_version";
pub(crate) const OUTPUT_FRONTIER_METADATA_KEY_V1: &str = "__calc_flow_output_frontier_micros_v1";

impl OperatorCheckpointCapability {
    pub(crate) const fn supports_deterministic_restore(self) -> bool {
        matches!(self, Self::Stateless | Self::CheckpointedStateful { .. })
    }

    pub(crate) fn encode_snapshot(
        self,
        operator_id: &str,
        mut snapshot: crate::OperatorStateSnapshot,
    ) -> Result<crate::OperatorStateSnapshot> {
        match self {
            Self::Stateless if snapshot_is_empty(&snapshot) => Ok(snapshot),
            Self::Stateless => Err(checkpoint_capability_mismatch(
                operator_id,
                "declared stateless but produced checkpoint state",
            )),
            Self::CheckpointedStateful { state_version: 0 } => Err(checkpoint_capability_mismatch(
                operator_id,
                "declared checkpoint state version 0",
            )),
            Self::CheckpointedStateful { state_version } => {
                if snapshot
                    .inline_metadata
                    .insert(OPERATOR_STATE_VERSION_KEY.into(), json!(state_version))
                    .is_some()
                {
                    return Err(checkpoint_capability_mismatch(
                        operator_id,
                        "used the reserved operator state version key",
                    ));
                }
                Ok(snapshot)
            }
            Self::Unproven => Err(checkpoint_capability_mismatch(
                operator_id,
                "has no proven checkpoint capability",
            )),
        }
    }

    pub(crate) fn decode_snapshot(
        self,
        operator_id: &str,
        mut snapshot: crate::OperatorStateSnapshot,
    ) -> Result<crate::OperatorStateSnapshot> {
        self.validate_snapshot_fields(
            operator_id,
            &snapshot.inline_metadata,
            snapshot.segments.is_empty(),
        )?;
        snapshot.inline_metadata.remove(OPERATOR_STATE_VERSION_KEY);
        Ok(snapshot)
    }

    pub(crate) fn validate_snapshot_fields(
        self,
        operator_id: &str,
        fields: &crate::JsonMap,
        segments_empty: bool,
    ) -> Result<()> {
        match self {
            Self::Stateless if fields.is_empty() && segments_empty => Ok(()),
            Self::Stateless => Err(checkpoint_capability_mismatch(
                operator_id,
                "declared stateless but its restored checkpoint contains state",
            )),
            Self::CheckpointedStateful { state_version } => {
                validate_restored_version(operator_id, fields, state_version)
            }
            Self::Unproven => Err(checkpoint_capability_mismatch(
                operator_id,
                "has no proven restore capability",
            )),
        }
    }

    pub(crate) fn restored_metadata_fields(
        fields: &crate::JsonMap,
    ) -> impl Iterator<Item = (&String, &serde_json::Value)> + Clone {
        fields
            .iter()
            .filter(|(key, _)| key.as_str() != OPERATOR_STATE_VERSION_KEY)
    }
}

fn validate_restored_version(
    operator_id: &str,
    fields: &crate::JsonMap,
    expected: u32,
) -> Result<()> {
    let restored = fields
        .get(OPERATOR_STATE_VERSION_KEY)
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| {
            checkpoint_capability_mismatch(
                operator_id,
                "checkpoint is missing a valid operator state version",
            )
        })?;
    if restored != expected {
        return Err(checkpoint_capability_mismatch(
            operator_id,
            &format!(
                "checkpoint state version {restored} is incompatible with declared version {expected}"
            ),
        ));
    }
    Ok(())
}

fn snapshot_is_empty(snapshot: &crate::OperatorStateSnapshot) -> bool {
    snapshot.inline_metadata.is_empty() && snapshot.segments.is_empty()
}

fn checkpoint_capability_mismatch(operator_id: &str, message: &str) -> CalcFlowError {
    CalcFlowError::CheckpointMismatch {
        message: format!("operator {operator_id:?} {message}"),
    }
}

/// Cross-restart operator identity derived from the compiled graph node ID.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct StableOperatorId(String);

impl StableOperatorId {
    fn from_node_id(node_id: &str) -> Self {
        debug_assert!(!node_id.is_empty(), "compiled node IDs are non-empty");
        Self(node_id.into())
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

/// A directly owned compiled node ready to move into one runtime task.
pub(crate) struct RuntimeStreamNode {
    pub(crate) node_id: String,
    pub(crate) operator_id: StableOperatorId,
    pub(crate) operator: CompiledStreamOperator,
    pub(crate) checkpoint_capability: OperatorCheckpointCapability,
    pub(crate) input_ports: BTreeMap<String, Port>,
    pub(crate) output_ports: BTreeMap<String, Port>,
    pub(crate) ingress_edges: BTreeMap<String, String>,
    pub(crate) output_edges: BTreeMap<String, Vec<String>>,
    pub(crate) late_output_ports: BTreeSet<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RuntimeEdgeKind {
    SourceBoundary,
    Internal,
    SinkBoundary,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum RuntimeProducer {
    Source { binding_id: String },
    Node { node_id: String, port: String },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum RuntimeConsumer {
    Node { node_id: String, ingress: String },
    Sink { output_id: String },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RuntimeSourceRoute {
    pub(crate) binding_id: String,
    pub(crate) target: PortEndpoint,
    pub(crate) edge_id: String,
    pub(crate) expected_kind: BatchKind,
    pub(crate) expected_schema: Option<SchemaRef>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RuntimeSinkRoute {
    pub(crate) output_id: String,
    pub(crate) source: PortEndpoint,
    pub(crate) edge_id: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RuntimeEdge {
    pub(crate) stable_id: String,
    pub(crate) kind: RuntimeEdgeKind,
    pub(crate) producer: RuntimeProducer,
    pub(crate) consumer: RuntimeConsumer,
    pub(crate) budget: EdgeBudget,
}

pub(crate) struct StreamRuntimePlanParts {
    pub(crate) name: String,
    pub(crate) fingerprint: String,
    pub(crate) requirements: StreamRequirements,
    pub(crate) nodes: Vec<RuntimeStreamNode>,
    pub(crate) edges: BTreeMap<String, RuntimeEdge>,
    pub(crate) source_routes: BTreeMap<String, RuntimeSourceRoute>,
    pub(crate) sink_routes: BTreeMap<String, RuntimeSinkRoute>,
    pub(crate) static_input_ids: BTreeSet<String>,
    pub(crate) static_input_ports: BTreeMap<String, BTreeMap<String, String>>,
}

impl CompiledStreamOperator {
    pub(crate) const fn requires_output_frontier_state(&self) -> bool {
        matches!(self, Self::StreamJoin(_) | Self::StreamAsofJoin(_))
    }

    /// Returns the Join node's payload-free status, when this is a Join.
    pub(crate) fn stream_join_status(&self) -> Option<crate::StreamJoinStatus> {
        match self {
            Self::StreamJoin(operator) => Some(operator.status()),
            _ => None,
        }
    }

    pub(crate) fn stream_asof_join_status(&self) -> Option<crate::StreamAsofJoinStatus> {
        match self {
            Self::StreamAsofJoin(operator) => Some(operator.status()),
            _ => None,
        }
    }

    pub(crate) fn output_frontier_candidate(
        &self,
        aggregate_input_frontier: Option<crate::EventTime>,
        ingress_progress: &crate::IngressProgressSnapshot,
    ) -> Result<Option<crate::EventTime>> {
        match self {
            Self::CheckpointLoan => Err(checkpoint_loan_error()),
            Self::StreamJoin(operator) => operator.output_frontier_candidate(ingress_progress),
            Self::StreamAsofJoin(operator) => operator.output_frontier_candidate(ingress_progress),
            Self::External(_)
            | Self::NativeSequence(_)
            | Self::SyncArraySequence(_)
            | Self::Expression(_)
            | Self::SyncExpression(_)
            | Self::SyncRolling(_)
            | Self::SyncUnion(_)
            | Self::SyncCrossSection(_)
            | Self::Sql(_)
            | Self::SnapshotSql(_)
            | Self::BoundedOrder(_)
            | Self::Distinct(_)
            | Self::Union(_)
            | Self::Window(_)
            | Self::Rolling(_)
            | Self::CrossSection(_) => Ok(aggregate_input_frontier),
        }
    }

    pub(crate) const fn suppresses_output_idle(&self) -> bool {
        matches!(self, Self::StreamAsofJoin(_))
    }

    pub(crate) async fn on_ingress_progress(
        &mut self,
        ingress: &str,
        context: &crate::StreamOperatorContext<'_>,
        output: &mut dyn crate::StreamCollector,
    ) -> Result<()> {
        match self {
            Self::External(operator) => {
                operator
                    .on_ingress_progress_with_output(ingress, context, output)
                    .await
            }
            Self::NativeSequence(operator) => operator.on_ingress_progress(ingress, context).await,
            Self::Expression(operator) => operator.on_ingress_progress(ingress, context).await,
            Self::SyncArraySequence(_)
            | Self::SyncExpression(_)
            | Self::SyncRolling(_)
            | Self::SyncUnion(_)
            | Self::SyncCrossSection(_) => Ok(()),
            Self::CheckpointLoan => Err(checkpoint_loan_error()),
            Self::Sql(operator) => operator.on_ingress_progress(ingress, context).await,
            Self::SnapshotSql(operator) => operator.on_ingress_progress(ingress, context).await,
            Self::BoundedOrder(operator) => operator.on_ingress_progress(ingress, context).await,
            Self::Distinct(operator) => operator.on_ingress_progress(ingress, context).await,
            Self::Union(operator) => operator.on_ingress_progress(ingress, context).await,
            Self::Window(operator) => operator.on_ingress_progress(ingress, context).await,
            Self::Rolling(operator) => operator.on_ingress_progress(ingress, context).await,
            Self::CrossSection(operator) => operator.on_ingress_progress(ingress, context).await,
            Self::StreamJoin(operator) => {
                operator
                    .on_ingress_progress_with_output(ingress, context, output)
                    .await
            }
            Self::StreamAsofJoin(operator) => {
                operator
                    .on_ingress_progress_with_output(ingress, context, output)
                    .await
            }
        }
    }

    fn convert(definition: NodeDefinition, table: Option<&TablePlanResources>) -> Result<Self> {
        match definition.operator {
            NodeOperator::Expression(mut operator) => {
                if let Some(table) = table {
                    operator.set_stream_resources(
                        table.config,
                        table.udfs.clone(),
                        table.selected_udfs.clone(),
                    );
                }
                Ok(Self::Expression(operator))
            }
            NodeOperator::Sql(mut operator) => {
                if let Some(table) = table {
                    operator.set_stream_resources(
                        table.config,
                        table.udfs.clone(),
                        table.selected_udfs.clone(),
                    );
                }
                Ok(Self::Sql(operator))
            }
            NodeOperator::SnapshotSql(mut operator) => {
                if let Some(table) = table {
                    operator.set_stream_resources(
                        table.config,
                        table.udfs.clone(),
                        table.selected_udfs.clone(),
                    );
                }
                Ok(Self::SnapshotSql(operator))
            }
            NodeOperator::BoundedOrder(mut operator) => {
                if let Some(table) = table {
                    operator.set_datafusion_config(table.config);
                }
                Ok(Self::BoundedOrder(operator))
            }
            NodeOperator::Distinct(mut operator) => {
                if let Some(table) = table {
                    operator.set_datafusion_config(table.config);
                }
                Ok(Self::Distinct(operator))
            }
            NodeOperator::Union(operator) => Ok(Self::Union(operator)),
            NodeOperator::Window(operator) => Ok(Self::Window(operator)),
            NodeOperator::Rolling(operator) => Ok(Self::Rolling(operator)),
            NodeOperator::CrossSection(operator) => Ok(Self::CrossSection(operator)),
            NodeOperator::StreamJoin(mut operator) => {
                if let Some(table) = table {
                    operator.set_stream_resources(table.config, table.udfs.clone());
                }
                Ok(Self::StreamJoin(operator))
            }
            NodeOperator::StreamAsofJoin(operator) => Ok(Self::StreamAsofJoin(operator)),
            NodeOperator::Stream(operator) => match crate::array::into_native_sequence(operator) {
                Ok(operator) => Ok(Self::NativeSequence(operator)),
                Err(operator) => Ok(Self::External(operator)),
            },
            NodeOperator::Batch(_) => Err(CalcFlowError::Compile {
                message: format!(
                    "node {:?} offers only a batch operator; stream graphs require stream-capable operators",
                    definition.node_id
                ),
            }),
        }
    }

    pub(crate) fn reset(&mut self) -> Result<()> {
        match self {
            Self::External(operator) => operator.reset(),
            Self::NativeSequence(operator) => operator.reset(),
            Self::SyncArraySequence(node) => {
                crate::operator::sync_operator::SyncStreamOperator::reset(node.operator_mut())
            }
            Self::Expression(operator) => operator.reset(),
            Self::SyncExpression(node) => {
                crate::operator::sync_operator::SyncStreamOperator::reset(node.operator_mut())
            }
            Self::SyncRolling(node) => {
                crate::operator::sync_operator::SyncStreamOperator::reset(node.operator_mut())
            }
            Self::SyncUnion(node) => {
                crate::operator::sync_operator::SyncStreamOperator::reset(node.operator_mut())
            }
            Self::SyncCrossSection(node) => {
                crate::operator::sync_operator::SyncStreamOperator::reset(node.operator_mut())
            }
            Self::CheckpointLoan => Err(checkpoint_loan_error()),
            Self::Sql(operator) => operator.reset(),
            Self::SnapshotSql(operator) => operator.reset(),
            Self::BoundedOrder(operator) => operator.reset(),
            Self::Distinct(operator) => operator.reset(),
            Self::Union(operator) => operator.reset(),
            Self::Window(operator) => operator.reset(),
            Self::Rolling(operator) => operator.reset(),
            Self::CrossSection(operator) => operator.reset(),
            Self::StreamJoin(operator) => operator.reset(),
            Self::StreamAsofJoin(operator) => operator.reset(),
        }
    }

    pub(crate) async fn prepare_checkpoint_async(
        &mut self,
        context: &crate::StreamOperatorContext<'_>,
    ) -> Result<()> {
        match self {
            Self::External(operator) => operator.prepare_checkpoint_async(context).await,
            Self::NativeSequence(operator) => operator.prepare_checkpoint_async(context).await,
            Self::Expression(operator) => operator.prepare_checkpoint_async(context).await,
            Self::SyncArraySequence(_)
            | Self::SyncExpression(_)
            | Self::SyncRolling(_)
            | Self::SyncUnion(_)
            | Self::SyncCrossSection(_) => context.check_cancelled(),
            Self::CheckpointLoan => Err(checkpoint_loan_error()),
            Self::Sql(operator) => operator.prepare_checkpoint_async(context).await,
            Self::SnapshotSql(operator) => operator.prepare_checkpoint_async(context).await,
            Self::BoundedOrder(operator) => operator.prepare_checkpoint_async(context).await,
            Self::Distinct(operator) => operator.prepare_checkpoint_async(context).await,
            Self::Union(operator) => operator.prepare_checkpoint_async(context).await,
            Self::Window(operator) => operator.prepare_checkpoint_async(context).await,
            Self::Rolling(operator) => operator.prepare_checkpoint_async(context).await,
            Self::CrossSection(operator) => operator.prepare_checkpoint_async(context).await,
            Self::StreamJoin(operator) => operator.prepare_checkpoint_async(context).await,
            Self::StreamAsofJoin(operator) => operator.prepare_checkpoint_async(context).await,
        }
    }

    pub(crate) fn native_checkpoint(
        &mut self,
        epoch: crate::Epoch,
        operator_id: &str,
        job: &crate::StreamJobContext,
    ) -> Result<Option<crate::state::v4::native::ManagedOperatorCapture>> {
        use crate::state::v4::native::ManagedOperatorCapture;

        match self {
            Self::StreamJoin(operator) => operator
                .native_checkpoint(epoch)
                .map(|capture| capture.map(ManagedOperatorCapture::Standard)),
            Self::SyncRolling(node) => node
                .operator_mut()
                .capture_native_pages(epoch, operator_id, job)
                .map(|capture| capture.map(ManagedOperatorCapture::Rolling)),
            Self::Rolling(operator) => operator
                .capture_native_pages(epoch, operator_id, job)
                .map(|capture| capture.map(ManagedOperatorCapture::Rolling)),
            Self::CheckpointLoan => Err(checkpoint_loan_error()),
            _ => Ok(None),
        }
    }

    pub(crate) fn abort_native_checkpoint(&mut self, epoch: crate::Epoch) -> Result<()> {
        match self {
            Self::SyncRolling(node) => node.operator_mut().abort_native_pages(epoch)?,
            Self::Rolling(operator) => operator.abort_native_pages(epoch)?,
            _ => {}
        }
        Ok(())
    }

    #[allow(
        dead_code,
        reason = "M5 barrier coordination calls the M4 lifecycle dispatch seam"
    )]
    pub(crate) fn checkpoint(
        &mut self,
        epoch: crate::Epoch,
    ) -> Result<crate::OperatorStateSnapshot> {
        match self {
            Self::External(operator) => operator.checkpoint(epoch),
            Self::NativeSequence(operator) => operator.checkpoint(epoch),
            Self::SyncArraySequence(node) => {
                crate::operator::sync_operator::SyncStreamOperator::checkpoint(
                    node.operator_mut(),
                    epoch,
                )
            }
            Self::Expression(operator) => operator.checkpoint(epoch),
            Self::SyncExpression(node) => {
                crate::operator::sync_operator::SyncStreamOperator::checkpoint(
                    node.operator_mut(),
                    epoch,
                )
            }
            Self::SyncRolling(node) => {
                crate::operator::sync_operator::SyncStreamOperator::checkpoint(
                    node.operator_mut(),
                    epoch,
                )
            }
            Self::SyncUnion(node) => {
                crate::operator::sync_operator::SyncStreamOperator::checkpoint(
                    node.operator_mut(),
                    epoch,
                )
            }
            Self::SyncCrossSection(node) => {
                crate::operator::sync_operator::SyncStreamOperator::checkpoint(
                    node.operator_mut(),
                    epoch,
                )
            }
            Self::CheckpointLoan => Err(checkpoint_loan_error()),
            Self::Sql(operator) => operator.checkpoint(epoch),
            Self::SnapshotSql(operator) => operator.checkpoint(epoch),
            Self::BoundedOrder(operator) => operator.checkpoint(epoch),
            Self::Distinct(operator) => operator.checkpoint(epoch),
            Self::Union(operator) => operator.checkpoint(epoch),
            Self::Window(operator) => operator.checkpoint(epoch),
            Self::Rolling(operator) => operator.checkpoint(epoch),
            Self::CrossSection(operator) => operator.checkpoint(epoch),
            Self::StreamJoin(operator) => operator.checkpoint(epoch),
            Self::StreamAsofJoin(operator) => operator.checkpoint(epoch),
        }
    }

    #[allow(
        dead_code,
        reason = "M5 recovery coordination calls the M4 lifecycle dispatch seam"
    )]
    pub(crate) fn restore(&mut self, snapshot: &crate::OperatorStateSnapshot) -> Result<()> {
        match self {
            Self::External(operator) => operator.restore(snapshot),
            Self::NativeSequence(operator) => operator.restore(snapshot),
            Self::SyncArraySequence(node) => {
                crate::operator::sync_operator::SyncStreamOperator::restore(
                    node.operator_mut(),
                    snapshot,
                )
            }
            Self::Expression(operator) => operator.restore(snapshot),
            Self::SyncExpression(node) => {
                crate::operator::sync_operator::SyncStreamOperator::restore(
                    node.operator_mut(),
                    snapshot,
                )
            }
            Self::SyncRolling(node) => crate::operator::sync_operator::SyncStreamOperator::restore(
                node.operator_mut(),
                snapshot,
            ),
            Self::SyncUnion(node) => crate::operator::sync_operator::SyncStreamOperator::restore(
                node.operator_mut(),
                snapshot,
            ),
            Self::SyncCrossSection(node) => {
                crate::operator::sync_operator::SyncStreamOperator::restore(
                    node.operator_mut(),
                    snapshot,
                )
            }
            Self::CheckpointLoan => Err(checkpoint_loan_error()),
            Self::Sql(operator) => operator.restore(snapshot),
            Self::SnapshotSql(operator) => operator.restore(snapshot),
            Self::BoundedOrder(operator) => operator.restore(snapshot),
            Self::Distinct(operator) => operator.restore(snapshot),
            Self::Union(operator) => operator.restore(snapshot),
            Self::Window(operator) => operator.restore(snapshot),
            Self::Rolling(operator) => operator.restore(snapshot),
            Self::CrossSection(operator) => operator.restore(snapshot),
            Self::StreamJoin(operator) => operator.restore(snapshot),
            Self::StreamAsofJoin(operator) => operator.restore(snapshot),
        }
    }

    pub(crate) fn restore_rolling_pages(
        &mut self,
        snapshot: &crate::state::PreloadedSnapshot,
    ) -> Result<()> {
        if let Self::Rolling(operator) = self
            && snapshot.is_rolling_pages()
        {
            return operator.restore_paged(snapshot);
        }
        Err(CalcFlowError::CheckpointMismatch {
            message: "Rolling page recovery requires a prepared Rolling Table checkpoint".into(),
        })
    }

    pub(crate) async fn restore_async(
        &mut self,
        snapshot: &crate::OperatorStateSnapshot,
        context: &crate::StreamOperatorContext<'_>,
    ) -> Result<()> {
        match self {
            Self::External(operator) => operator.restore_async(snapshot, context).await,
            Self::NativeSequence(operator) => operator.restore_async(snapshot, context).await,
            Self::BoundedOrder(operator) => operator.restore_async(snapshot, context).await,
            Self::Distinct(operator) => operator.restore_async(snapshot, context).await,
            Self::Rolling(operator)
                if matches!(
                    operator.state_layout_version(),
                    crate::ROLLING_INDICATOR_STATE_LAYOUT_VERSION
                        | crate::ROLLING_MACD_STATE_LAYOUT_VERSION
                ) =>
            {
                operator.restore_async(snapshot, context).await
            }
            _ => self.restore(snapshot),
        }
    }

    pub(crate) fn restore_with_progress(
        &mut self,
        snapshot: &crate::OperatorStateSnapshot,
        progress: &crate::IngressProgressSnapshot,
        output_frontier: Option<crate::EventTime>,
    ) -> Result<()> {
        match self {
            Self::StreamAsofJoin(operator) => {
                operator.restore_with_progress(snapshot, progress, output_frontier)
            }
            _ => self.restore(snapshot),
        }
    }

    pub(crate) async fn process_data(
        &mut self,
        ingress: &str,
        batch: crate::Batch,
        context: &crate::StreamOperatorContext<'_>,
        output: &mut dyn crate::StreamCollector,
    ) -> Result<()> {
        match self {
            Self::External(operator) => {
                operator.process_data(ingress, batch, context, output).await
            }
            Self::NativeSequence(operator) => {
                operator.process_data(ingress, batch, context, output).await
            }
            Self::SyncArraySequence(_)
            | Self::SyncExpression(_)
            | Self::SyncRolling(_)
            | Self::SyncUnion(_)
            | Self::SyncCrossSection(_) => Err(sync_adapter_error()),
            Self::Expression(operator) => {
                operator.process_data(ingress, batch, context, output).await
            }
            Self::CheckpointLoan => Err(checkpoint_loan_error()),
            Self::Sql(operator) => operator.process_data(ingress, batch, context, output).await,
            Self::SnapshotSql(operator) => {
                operator.process_data(ingress, batch, context, output).await
            }
            Self::BoundedOrder(operator) => {
                operator.process_data(ingress, batch, context, output).await
            }
            Self::Distinct(operator) => {
                operator.process_data(ingress, batch, context, output).await
            }
            Self::Union(operator) => operator.process_data(ingress, batch, context, output).await,
            Self::Window(operator) => operator.process_data(ingress, batch, context, output).await,
            Self::Rolling(operator) => operator.process_data(ingress, batch, context, output).await,
            Self::CrossSection(operator) => {
                operator.process_data(ingress, batch, context, output).await
            }
            Self::StreamJoin(operator) => {
                operator.process_data(ingress, batch, context, output).await
            }
            Self::StreamAsofJoin(operator) => {
                operator.process_data(ingress, batch, context, output).await
            }
        }
    }

    pub(crate) async fn on_watermark(
        &mut self,
        watermark: crate::EventTime,
        context: &crate::StreamOperatorContext<'_>,
        output: &mut dyn crate::StreamCollector,
    ) -> Result<()> {
        match self {
            Self::External(operator) => operator.on_watermark(watermark, context, output).await,
            Self::NativeSequence(operator) => {
                operator.on_watermark(watermark, context, output).await
            }
            Self::Expression(operator) => operator.on_watermark(watermark, context, output).await,
            Self::SyncArraySequence(_)
            | Self::SyncExpression(_)
            | Self::SyncRolling(_)
            | Self::SyncUnion(_)
            | Self::SyncCrossSection(_) => Err(sync_adapter_error()),
            Self::CheckpointLoan => Err(checkpoint_loan_error()),
            Self::Sql(operator) => operator.on_watermark(watermark, context, output).await,
            Self::SnapshotSql(operator) => operator.on_watermark(watermark, context, output).await,
            Self::BoundedOrder(operator) => operator.on_watermark(watermark, context, output).await,
            Self::Distinct(operator) => operator.on_watermark(watermark, context, output).await,
            Self::Union(operator) => operator.on_watermark(watermark, context, output).await,
            Self::Window(operator) => operator.on_watermark(watermark, context, output).await,
            Self::Rolling(operator) => operator.on_watermark(watermark, context, output).await,
            Self::CrossSection(operator) => operator.on_watermark(watermark, context, output).await,
            Self::StreamJoin(operator) => operator.on_watermark(watermark, context, output).await,
            // ASOF already processed this exact ingress snapshot with a collector.
            Self::StreamAsofJoin(_) => Ok(()),
        }
    }

    pub(crate) async fn on_end(
        &mut self,
        context: &crate::StreamOperatorContext<'_>,
        output: &mut dyn crate::StreamCollector,
    ) -> Result<()> {
        match self {
            Self::External(operator) => operator.on_end(context, output).await,
            Self::NativeSequence(operator) => operator.on_end(context, output).await,
            Self::Expression(operator) => operator.on_end(context, output).await,
            Self::SyncArraySequence(_)
            | Self::SyncExpression(_)
            | Self::SyncRolling(_)
            | Self::SyncUnion(_)
            | Self::SyncCrossSection(_) => Err(sync_adapter_error()),
            Self::CheckpointLoan => Err(checkpoint_loan_error()),
            Self::Sql(operator) => operator.on_end(context, output).await,
            Self::SnapshotSql(operator) => operator.on_end(context, output).await,
            Self::BoundedOrder(operator) => operator.on_end(context, output).await,
            Self::Distinct(operator) => operator.on_end(context, output).await,
            Self::Union(operator) => operator.on_end(context, output).await,
            Self::Window(operator) => operator.on_end(context, output).await,
            Self::Rolling(operator) => operator.on_end(context, output).await,
            Self::CrossSection(operator) => operator.on_end(context, output).await,
            Self::StreamJoin(operator) => operator.on_end(context, output).await,
            Self::StreamAsofJoin(operator) => operator.on_end(context, output).await,
        }
    }

    pub(crate) fn datafusion_runtime_initialized(&self) -> bool {
        match self {
            Self::Expression(operator) => operator.stream_runtime_initialized(),
            Self::SyncExpression(node) => node.operator().stream_runtime_initialized(),
            Self::Sql(operator) => operator.stream_runtime_initialized(),
            Self::SnapshotSql(operator) => operator.stream_runtime_initialized(),
            Self::StreamJoin(operator) => operator.stream_runtime_initialized(),
            Self::CheckpointLoan
            | Self::BoundedOrder(_)
            | Self::Distinct(_)
            | Self::StreamAsofJoin(_)
            | Self::External(_)
            | Self::NativeSequence(_)
            | Self::SyncArraySequence(_)
            | Self::Union(_)
            | Self::Window(_)
            | Self::Rolling(_)
            | Self::SyncRolling(_)
            | Self::SyncUnion(_)
            | Self::SyncCrossSection(_)
            | Self::CrossSection(_) => false,
        }
    }
}

fn checkpoint_loan_error() -> CalcFlowError {
    CalcFlowError::Internal {
        message: "SQL operator is owned by checkpoint work".into(),
    }
}

fn sync_adapter_error() -> CalcFlowError {
    CalcFlowError::Internal {
        message: "synchronous operator callback requires the runtime sync adapter".into(),
    }
}

impl std::fmt::Debug for StreamExecutionPlan {
    /// Diagnostics show the pipeline identity only; operator state never
    /// appears (invariant I4).
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("StreamExecutionPlan")
            .field("name", &self.name)
            .field("fingerprint", &self.fingerprint)
            .finish_non_exhaustive()
    }
}

/// The compiled continuously running plan (plan task M1.1).
pub struct StreamExecutionPlan {
    name: String,
    nodes: Vec<RuntimeStreamNode>,
    external_inputs: BTreeMap<String, PortEndpoint>,
    external_outputs: BTreeMap<String, PortEndpoint>,
    edges: BTreeMap<String, Edge>,
    fingerprint: String,
    requirements: StreamRequirements,
    table: Option<TablePlanResources>,
    project_sources: Option<BTreeMap<String, SourceBinding>>,
    project_sinks: Option<BTreeMap<String, Vec<SinkBinding>>>,
    static_inputs: BTreeMap<String, crate::StaticInputSpec>,
    static_input_ports: BTreeMap<String, BTreeMap<String, String>>,
    native_statics: crate::array::NativeStaticPlan,
    native_sequence_nodes: BTreeSet<String>,
}

impl PipelineBuilder {
    /// Validates and consumes this graph into an immutable stream execution
    /// topology.
    ///
    /// Every stream-rule violation is reported here, before any source opens
    /// (plan M1.1 acceptance gate): multi-alias SQL, batch-only operators,
    /// unknown delivery outputs, and volatile UDFs in an exactly-once plan.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::Compile`] for an invalid graph or a stream
    /// rule violation.
    ///
    /// # Panics
    ///
    /// Panics when a node that passed stream-capability validation still
    /// fails conversion; validation runs before conversion, so this is
    /// unreachable and guards the internal invariant only.
    pub fn compile_stream(
        mut self,
        udfs: &UdfRegistrySnapshot,
        requirements: &StreamRequirements,
    ) -> Result<StreamExecutionPlan> {
        super::order::prepare(&mut self);
        for id in super::analysis::replacement_nodes(&self)? {
            let node = self.nodes.get_mut(&id).expect("proved node");
            if let NodeOperator::Sql(operator) = &mut node.operator {
                operator.enable_replacement()?;
                node.checkpoint_capability =
                    OperatorCheckpointCapability::CheckpointedStateful { state_version: 3 };
            }
        }
        for (node_id, node) in &self.nodes {
            validate_stream_query(
                node_id,
                &node.operator,
                crate::expression::default_function_registry(),
            )?;
            validate_stream_node(node_id, &node.operator)?;
        }
        let graph = compile_graph(&self, "stream", udfs)?;
        validate_snapshot_nodes(&self, requirements, &graph.external_outputs)?;
        for output in requirements.delivery.keys() {
            if !graph.external_outputs.contains_key(output) {
                return Err(CalcFlowError::Compile {
                    message: format!("delivery requirement names unknown graph output {output:?}"),
                });
            }
        }
        prepare_stream_operators(&mut self, requirements, udfs, graph.table.as_ref())?;
        let edges = self
            .edges
            .iter()
            .map(|edge| (edge.stable_id(), edge.clone()))
            .collect::<BTreeMap<_, _>>();
        let name = self.name.clone();
        let native_sequence_nodes = self
            .nodes
            .iter()
            .filter(|(_, node)| crate::array::is_native_sequence_operator(&node.operator))
            .map(|(id, _)| id.clone())
            .collect();
        let table = graph.table;
        let mut native_statics = crate::array::NativeStaticPlan::default();
        native_statics.set_endpoints(&graph.external_inputs);
        for node in self.nodes.values() {
            native_statics.push(&node.node_id, node.operator.metadata());
        }
        let nodes = build_runtime_nodes(self, &graph.order, table.as_ref(), &graph.late_outputs);
        Ok(StreamExecutionPlan {
            name,
            nodes,
            external_inputs: graph.external_inputs,
            external_outputs: graph.external_outputs,
            edges,
            fingerprint: graph.fingerprint,
            requirements: requirements.clone(),
            table,
            project_sources: None,
            project_sinks: None,
            static_inputs: BTreeMap::new(),
            static_input_ports: BTreeMap::new(),
            native_statics,
            native_sequence_nodes,
        })
    }
}

fn prepare_stream_operators(
    builder: &mut PipelineBuilder,
    requirements: &StreamRequirements,
    udfs: &UdfRegistrySnapshot,
    table: Option<&TablePlanResources>,
) -> Result<()> {
    validate_deterministic_udfs(&builder.nodes, requirements, udfs)?;
    validate_external_provider_lifecycles(&builder.nodes, requirements)?;
    projection::push_output_projections(builder, table)
}

fn build_runtime_nodes(
    mut builder: PipelineBuilder,
    order: &[String],
    table: Option<&TablePlanResources>,
    late_outputs: &BTreeMap<PortEndpoint, PortEndpoint>,
) -> Vec<RuntimeStreamNode> {
    let inbound = builder
        .edges
        .iter()
        .map(|edge| {
            (
                (edge.target.node_id.clone(), edge.target.port.clone()),
                edge.stable_id(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let mut outbound = BTreeMap::<(String, String), Vec<String>>::new();
    for edge in &builder.edges {
        outbound
            .entry((edge.source.node_id.clone(), edge.source.port.clone()))
            .or_default()
            .push(edge.stable_id());
    }
    for edge_ids in outbound.values_mut() {
        edge_ids.sort();
        edge_ids.dedup();
    }
    order
        .iter()
        .map(|node_id| {
            let definition = builder
                .nodes
                .remove(node_id)
                .expect("topology contains every validated node exactly once");
            let input_ports = definition
                .operator
                .input_ports()
                .iter()
                .cloned()
                .map(|port| (port.name().to_owned(), port))
                .collect::<BTreeMap<_, _>>();
            let output_ports = definition
                .operator
                .output_ports()
                .iter()
                .cloned()
                .map(|port| (port.name().to_owned(), port))
                .collect::<BTreeMap<_, _>>();
            let ingress_edges = input_ports
                .keys()
                .filter_map(|ingress| {
                    inbound
                        .get(&(node_id.clone(), ingress.clone()))
                        .cloned()
                        .map(|edge_id| (ingress.clone(), edge_id))
                })
                .collect();
            let output_edges = output_ports
                .keys()
                .filter_map(|port| {
                    outbound
                        .get(&(node_id.clone(), port.clone()))
                        .cloned()
                        .map(|edge_ids| (port.clone(), edge_ids))
                })
                .collect();
            let checkpoint_capability = definition.checkpoint_capability;
            RuntimeStreamNode {
                node_id: node_id.clone(),
                operator_id: StableOperatorId::from_node_id(node_id),
                operator: CompiledStreamOperator::convert(definition, table)
                    .expect("stream-capable nodes were validated before conversion"),
                checkpoint_capability,
                input_ports,
                output_ports,
                ingress_edges,
                output_edges,
                late_output_ports: late_outputs
                    .keys()
                    .filter(|endpoint| endpoint.node_id == *node_id)
                    .map(|endpoint| endpoint.port.clone())
                    .collect(),
            }
        })
        .collect()
}

fn validate_stream_node(node_id: &str, operator: &NodeOperator) -> Result<()> {
    match operator {
        NodeOperator::SnapshotSql(operator) => {
            if operator
                .input_ports()
                .iter()
                .chain(operator.output_ports())
                .any(|p| p.schema().is_none())
            {
                return Err(CalcFlowError::Compile {
                    message: format!("snapshot_sql node {node_id:?} requires exact schemas"),
                });
            }
            Ok(())
        }
        NodeOperator::Expression(_)
        | NodeOperator::Union(_)
        | NodeOperator::BoundedOrder(_)
        | NodeOperator::Distinct(_)
        | NodeOperator::Window(_)
        | NodeOperator::Rolling(_)
        | NodeOperator::CrossSection(_)
        | NodeOperator::StreamJoin(_)
        | NodeOperator::StreamAsofJoin(_)
        | NodeOperator::Stream(_) => Ok(()),
        NodeOperator::Sql(operator) if operator.input_ports().len() == 1 => Ok(()),
        NodeOperator::Sql(_) => Err(CalcFlowError::Compile {
            message: format!(
                "stream node {node_id:?} uses multi-input SQL; incremental multi-input joins are unsupported"
            ),
        }),
        NodeOperator::Batch(_) => Err(CalcFlowError::Compile {
            message: format!(
                "node {node_id:?} offers only a batch operator; stream graphs require stream-capable operators"
            ),
        }),
    }
}

/// Rejects native batch ASOF joins and queries that call volatile or wall-clock
/// built-in functions in stream graphs.
///
/// The expression and SQL operators report deterministic, replay-safe
/// lifecycles; that claim only holds when every function a stream query can
/// resolve is non-volatile, so stream compilation checks each query against
/// the default function registry before any source opens.
pub(crate) fn validate_stream_query(
    node_id: &str,
    operator: &NodeOperator,
    registry: &impl datafusion::execution::FunctionRegistry,
) -> Result<()> {
    let query = match operator {
        NodeOperator::Expression(operator) => operator.validated_query(),
        NodeOperator::Sql(operator) => operator.validated_query(),
        NodeOperator::SnapshotSql(operator) => operator.validated_query(),
        _ => return Ok(()),
    };
    query.validate_stream_asof(node_id)?;
    crate::expression::validate_no_volatile_functions(node_id, query.text(), registry)
}

fn validate_deterministic_udfs(
    nodes: &BTreeMap<String, NodeDefinition>,
    requirements: &StreamRequirements,
    udfs: &UdfRegistrySnapshot,
) -> Result<()> {
    let exactly_once = requirements
        .delivery
        .values()
        .any(|guarantee| *guarantee == DeliveryGuarantee::ExactlyOnce);
    for (node_id, node) in nodes {
        let aligned =
            matches!(&node.operator, NodeOperator::SnapshotSql(operator) if operator.is_aligned());
        if !exactly_once && !aligned {
            continue;
        }
        for reference in node.operator.udf_references() {
            if reference.kind() != UdfKind::DataFusionScalar {
                continue;
            }
            let udf = udfs.resolve_native(&reference)?;
            if matches!(
                udf.signature().volatility,
                datafusion::logical_expr::Volatility::Volatile
            ) {
                let requirement = if aligned {
                    "aligned_snapshot_sql"
                } else {
                    "exactly-once"
                };
                return Err(CalcFlowError::Compile {
                    message: format!(
                        "node {node_id:?} selects volatile UDF {}:{}@{}; {requirement} requires deterministic operators",
                        reference.provider(),
                        reference.name(),
                        reference.version()
                    ),
                });
            }
        }
    }
    Ok(())
}

fn validate_external_provider_lifecycles(
    nodes: &BTreeMap<String, NodeDefinition>,
    requirements: &StreamRequirements,
) -> Result<()> {
    let exactly_once = requirements
        .delivery
        .values()
        .any(|guarantee| *guarantee == DeliveryGuarantee::ExactlyOnce);
    for (node_id, node) in nodes {
        if let NodeOperator::BoundedOrder(operator) = &node.operator
            && exactly_once
            && !operator.lifecycle().is_exactly_once_safe()
        {
            return Err(CalcFlowError::Compile {
                message: format!(
                    "node {node_id:?} bounded_order ties are unspecified; deterministic replay requires explicit sequence_by with whole-H uniqueness"
                ),
            });
        }

        let NodeOperator::Stream(operator) = &node.operator else {
            continue;
        };
        #[cfg(test)]
        if node.checkpoint_test_override {
            continue;
        }
        validate_external_lifecycle(
            node_id,
            node.checkpoint_capability,
            operator.lifecycle(),
            exactly_once,
        )?;
    }
    Ok(())
}

fn validate_external_lifecycle(
    node_id: &str,
    capability: OperatorCheckpointCapability,
    lifecycle: crate::StreamOperatorLifecycle,
    exactly_once: bool,
) -> Result<()> {
    match capability {
        OperatorCheckpointCapability::Stateless => validate_stateless_proof(node_id, lifecycle)?,
        OperatorCheckpointCapability::CheckpointedStateful { state_version } => {
            validate_stateful_proof(node_id, lifecycle, state_version)?;
        }
        OperatorCheckpointCapability::Unproven => return Ok(()),
    }
    validate_external_delivery(node_id, lifecycle, exactly_once)
}

fn validate_stateless_proof(
    node_id: &str,
    lifecycle: crate::StreamOperatorLifecycle,
) -> Result<()> {
    if !lifecycle.is_proven_stateless() {
        return Err(CalcFlowError::Compile {
            message: format!(
                "stream provider node {node_id:?} does not prove a stateless micro-batch-invariant lifecycle"
            ),
        });
    }
    Ok(())
}

fn validate_stateful_proof(
    node_id: &str,
    lifecycle: crate::StreamOperatorLifecycle,
    expected: u32,
) -> Result<()> {
    if !lifecycle.proves_checkpointed_state(expected) {
        return Err(CalcFlowError::Compile {
            message: format!(
                "stream provider node {node_id:?} does not prove checkpointed state version {expected} with micro-batch invariance"
            ),
        });
    }
    Ok(())
}

fn validate_external_delivery(
    node_id: &str,
    lifecycle: crate::StreamOperatorLifecycle,
    exactly_once: bool,
) -> Result<()> {
    if exactly_once && !lifecycle.is_exactly_once_safe() {
        return Err(CalcFlowError::Compile {
            message: format!(
                "stream provider node {node_id:?} is not deterministic and replay safe; exactly-once delivery is unavailable"
            ),
        });
    }
    Ok(())
}

type ProjectRuntimeBindings = (
    BTreeMap<String, SourceBinding>,
    BTreeMap<String, Vec<SinkBinding>>,
);

impl StreamExecutionPlan {
    pub(crate) fn has_only_row_local_expressions(&self) -> bool {
        self.nodes.iter().all(|node| {
            matches!(&node.operator, CompiledStreamOperator::Expression(operator)
                if operator.stream_required_columns().is_some())
        })
    }

    pub(crate) fn with_project_fingerprint(mut self, canonical_project: &str) -> Self {
        let value = json!({
            "graph_fingerprint": self.fingerprint,
            "project": canonical_project,
        });
        let canonical = canonical_json(&value)
            .expect("project and graph fingerprints are always canonical JSON values");
        self.fingerprint = hex::encode(Sha256::digest(canonical.as_bytes()));
        self
    }

    pub(crate) fn with_project_bindings(
        mut self,
        sources: BTreeMap<String, SourceBinding>,
        sinks: BTreeMap<String, Vec<SinkBinding>>,
    ) -> Self {
        self.project_sources = Some(sources);
        self.project_sinks = Some(sinks);
        self
    }

    /// Attaches the plan's static-input declarations (SCE-11).
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::Compile`] when a declaration duplicates a
    /// name or does not name a graph external input binding. Native sequence
    /// static ingress returns [`CalcFlowError::InvalidArgument`] at its binding.
    pub(crate) fn with_static_input_specs(
        mut self,
        specs: Vec<crate::StaticInputSpec>,
    ) -> Result<Self> {
        for spec in specs {
            let name = spec.name().to_owned();
            if !self.external_inputs.contains_key(&name) {
                return Err(CalcFlowError::Compile {
                    message: format!(
                        "static input {name:?} does not name a graph external input binding"
                    ),
                });
            }
            if self.static_inputs.contains_key(&name) {
                return Err(CalcFlowError::Compile {
                    message: format!("static input name {name:?} is declared twice"),
                });
            }
            if self.nodes.iter().any(|node| {
                node.node_id == self.external_inputs[&name].node_id
                    && matches!(&node.operator, CompiledStreamOperator::SnapshotSql(operator) if operator.is_aligned())
            }) {
                return Err(CalcFlowError::Compile {
                    message: format!("aligned_snapshot_sql input {name:?} requires a replayable source"),
                });
            }
            self.validate_sequence_static_role(&name)?;
            self.static_inputs.insert(name, spec);
        }
        self.native_statics
            .configure(&self.external_inputs, &self.static_inputs)?;
        self.static_input_ports = static_projection(&self.static_inputs, &self.external_inputs);
        if !self.static_inputs.is_empty() {
            let value = json!({
                "graph_fingerprint": self.fingerprint.as_str(),
                "static_inputs": &self.static_inputs,
            });
            let canonical = canonical_json(&value)
                .expect("static input declarations are always canonical JSON values");
            self.fingerprint = hex::encode(Sha256::digest(canonical.as_bytes()));
        }
        Ok(self)
    }

    pub(crate) fn native_static_plan(&self) -> &crate::array::NativeStaticPlan {
        &self.native_statics
    }
    pub(crate) fn native_context_copies(&self) -> Result<usize> {
        let sources = self
            .external_inputs
            .keys()
            .filter(|name| !self.static_inputs.contains_key(*name))
            .count();
        [
            1,
            self.nodes.len(),
            sources,
            self.external_outputs.len(),
            usize::from(cfg!(feature = "benchmark-internals")),
        ]
        .into_iter()
        .try_fold(0_usize, |total, count| {
            total
                .checked_add(count)
                .ok_or_else(|| CalcFlowError::InvalidArgument {
                    field: "static_inputs.bytes".into(),
                    message: "native context descriptor count overflowed".into(),
                })
        })
    }
    fn validate_sequence_static_role(&self, name: &str) -> Result<()> {
        let endpoint = &self.external_inputs[name];
        if self.native_sequence_nodes.contains(&endpoint.node_id) {
            return Err(CalcFlowError::InvalidArgument {
                field: format!("static_inputs.{name}"),
                message: format!(
                    "native:array_sequence@1 operator {:?} requires dynamic input",
                    endpoint.node_id
                ),
            });
        }
        Ok(())
    }

    pub(crate) fn take_project_bindings(&mut self) -> Option<ProjectRuntimeBindings> {
        match (self.project_sources.take(), self.project_sinks.take()) {
            (Some(sources), Some(sinks)) => Some((sources, sinks)),
            (None, None) => None,
            _ => unreachable!("project connector bindings are attached atomically"),
        }
    }

    /// Rebinds project endpoints for controlled connector comparisons.
    ///
    /// # Errors
    /// Returns an error when the plan has no project-owned endpoints.
    #[cfg(feature = "benchmark-internals")]
    #[doc(hidden)]
    pub fn benchmark_project_overrides(
        &mut self,
        mut sources: BTreeMap<String, SourceBinding>,
        mut sinks: BTreeMap<String, Vec<SinkBinding>>,
    ) -> Result<ProjectRuntimeBindings> {
        let (mut project_sources, mut project_sinks) =
            self.take_project_bindings()
                .ok_or_else(|| CalcFlowError::InvalidArgument {
                    field: "bindings".into(),
                    message: "connector benchmark requires a project-owned plan".into(),
                })?;
        project_sources.append(&mut sources);
        project_sinks.append(&mut sinks);
        Ok((project_sources, project_sinks))
    }

    /// Returns whether this plan owns project-v3 connector bindings.
    pub fn has_project_bindings(&self) -> bool {
        self.project_sources.is_some()
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// The semantic fingerprint (spec NFR-5): execution mode, graph
    /// structure, operator configurations, and the UDF catalog. It decides
    /// checkpoint compatibility.
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// Hashes runtime-tunable configuration for observability and
    /// diagnostics (spec NFR-5); the value is a pure function of `config`
    /// and never affects the semantic fingerprint. It takes `&self` to pair
    /// with [`Self::fingerprint`] at call sites in the checkpoint manifest.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when the configuration is
    /// invalid (see [`StreamRuntimeConfig::validate`]).
    pub fn runtime_config_hash(&self, config: &StreamRuntimeConfig) -> Result<String> {
        config.validate()?;
        let mut value = json!({
            "checkpoint_interval_micros": exact_micros(config.checkpoint_interval, "checkpoint_interval")?,
            "checkpoint_timeout_micros": exact_micros(config.checkpoint_timeout, "checkpoint_timeout")?,
            "edge_budget": {
                "max_rows": config.edge_budget.max_rows,
                "max_bytes": config.edge_budget.max_bytes,
            },
            "retained_epochs": config.retained_epochs,
        });
        let fields = value
            .as_object_mut()
            .ok_or_else(|| CalcFlowError::Internal {
                message: "runtime configuration hash value is not an object".into(),
            })?;
        insert_checkpoint_runtime_fields(fields, config);
        insert_sql_budget_fields(fields, config);
        let canonical = canonical_json(&value)?;
        Ok(hex::encode(Sha256::digest(canonical.as_bytes())))
    }

    pub const fn requirements(&self) -> &StreamRequirements {
        &self.requirements
    }

    /// Validates runtime requirements before sources or binding factories are opened.
    ///
    /// # Errors
    /// Replacement aggregates require an explicit budget and reject compact-only state.
    pub fn validate_sql_budgets(&self, config: &StreamRuntimeConfig) -> Result<()> {
        config.validate()?;
        for node in &self.nodes {
            if matches!(&node.operator, CompiledStreamOperator::Sql(o) if o.is_replacement()) {
                let field = if config.sql_replacement_state_budget.is_none() {
                    Some("sql_replacement_state_budget")
                } else if config.sql_compact_state_budget.is_some() {
                    Some("sql_compact_state_budget")
                } else {
                    None
                };
                if let Some(field) = field {
                    return Err(CalcFlowError::InvalidArgument {
                        field: field.into(),
                        message: format!(
                            "node {}: complete replacement requires explicit replacement budget and is incompatible with compact state",
                            node.node_id
                        ),
                    });
                }
            }
        }
        Ok(())
    }
    pub(crate) fn set_sql_budgets(&mut self, config: &StreamRuntimeConfig) -> Result<()> {
        self.validate_sql_budgets(config)?;
        if let Some(budget) = config.sql_replacement_state_budget {
            for node in &mut self.nodes {
                if let CompiledStreamOperator::Sql(operator) = &mut node.operator {
                    operator.set_replacement_budget(budget)?;
                }
            }
        }
        if let Some(budget) = config.sql_snapshot_state_budget {
            for node in &mut self.nodes {
                if let CompiledStreamOperator::SnapshotSql(operator) = &mut node.operator {
                    operator.set_budget(Some(budget))?;
                }
            }
        }
        if let Some(budget) = config.sql_state_budget {
            self.set_sql_state_budget(Some(budget))?;
        }
        if let Some(budget) = config.sql_compact_state_budget {
            self.set_sql_compact_state_budget(Some(budget))?;
        }
        Ok(())
    }

    pub(crate) fn set_sql_compact_state_budget(
        &mut self,
        budget: Option<crate::StateBudget>,
    ) -> Result<()> {
        for node in &mut self.nodes {
            if let CompiledStreamOperator::Sql(operator) = &mut node.operator {
                operator.set_compact_state_budget(budget)?;
            }
        }
        Ok(())
    }

    pub(crate) fn set_sql_state_budget(
        &mut self,
        budget: Option<crate::StateBudget>,
    ) -> Result<()> {
        for node in &mut self.nodes {
            if let CompiledStreamOperator::Sql(operator) = &mut node.operator {
                operator.set_stream_state_budget(budget)?;
            }
        }
        Ok(())
    }

    /// Binding IDs feeding snapshot SQL through per-batch expressions. Each
    /// message on these inputs must contain one complete replacement relation.
    /// SQL and stateful boundaries retain their own output batch semantics.
    #[doc(hidden)]
    pub fn snapshot_source_binding_ids(&self) -> Vec<String> {
        let whole_inputs = self.snapshot_input_nodes();
        self.external_inputs
            .iter()
            .filter(|(_, endpoint)| whole_inputs.contains(endpoint.node_id.as_str()))
            .map(|(name, _)| name.clone())
            .collect()
    }

    fn snapshot_input_nodes(&self) -> BTreeSet<&str> {
        let nodes: BTreeMap<_, _> = self.nodes.iter().map(|n| (n.node_id.as_str(), n)).collect();
        let mut pending: Vec<_> = self
            .nodes
            .iter()
            .filter(|n| matches!(n.operator, CompiledStreamOperator::SnapshotSql(_)))
            .map(|n| n.node_id.as_str())
            .collect();
        let mut visited = BTreeSet::new();
        while let Some(node_id) = pending.pop() {
            if !matches!(
                nodes[node_id].operator,
                CompiledStreamOperator::SnapshotSql(_) | CompiledStreamOperator::Expression(_)
            ) || !visited.insert(node_id)
            {
                continue;
            }
            pending.extend(
                self.edges
                    .values()
                    .filter(|edge| edge.target.node_id == node_id)
                    .map(|edge| edge.source.node_id.as_str()),
            );
        }
        visited
    }

    /// The stable source binding slots: external graph input names in
    /// deterministic order (plan M1.1). Static input names are excluded
    /// because they are not source bindings (SCE-11).
    pub fn source_binding_ids(&self) -> Vec<&str> {
        self.external_inputs
            .keys()
            .filter(|name| !self.static_inputs.contains_key(*name))
            .map(String::as_str)
            .collect()
    }

    pub(crate) fn checkpoint_nodes(
        &self,
    ) -> impl Iterator<Item = (&RuntimeStreamNode, Vec<String>)> {
        self.nodes.iter().map(|node| {
            // Startup adds external source edges, excluding static inputs.
            let statics = self.static_input_ports.get(&node.node_id);
            let ingresses = node
                .input_ports
                .keys()
                .filter(|port| statics.is_none_or(|ports| !ports.contains_key(*port)))
                .cloned()
                .collect();
            (node, ingresses)
        })
    }

    pub(crate) fn checkpoint_operator_ids(&self) -> impl Iterator<Item = &str> {
        self.nodes.iter().map(|node| node.operator_id.as_str())
    }

    /// The static input names declared by this plan in sorted order (SCE-11).
    pub fn static_input_ids(&self) -> Vec<&str> {
        self.static_inputs.keys().map(String::as_str).collect()
    }

    /// The static input declarations by name (SCE-11).
    pub const fn static_inputs(&self) -> &BTreeMap<String, crate::StaticInputSpec> {
        &self.static_inputs
    }

    /// The stable sink binding slots: external graph output names in
    /// deterministic order (plan M1.1).
    pub fn sink_binding_ids(&self) -> Vec<&str> {
        self.external_outputs.keys().map(String::as_str).collect()
    }

    pub(crate) fn reachable_source_binding_ids(&self, output: &str) -> BTreeSet<&str> {
        let Some(endpoint) = self.external_outputs.get(output) else {
            return BTreeSet::new();
        };
        let mut nodes = BTreeSet::from([endpoint.node_id.as_str()]);
        loop {
            let before = nodes.len();
            for edge in self.edges.values() {
                if nodes.contains(edge.target.node_id.as_str()) {
                    nodes.insert(edge.source.node_id.as_str());
                }
            }
            if nodes.len() == before {
                break;
            }
        }
        self.external_inputs
            .iter()
            .filter_map(|(binding, endpoint)| {
                nodes
                    .contains(endpoint.node_id.as_str())
                    .then_some(binding.as_str())
            })
            .filter(|binding| !self.static_inputs.contains_key(*binding))
            .collect()
    }

    pub(crate) fn reachable_source_binding_ids_for_operator(
        &self,
        operator_id: &str,
    ) -> BTreeSet<&str> {
        let mut nodes = BTreeSet::from([operator_id]);
        loop {
            let before = nodes.len();
            for edge in self.edges.values() {
                if nodes.contains(edge.target.node_id.as_str()) {
                    nodes.insert(edge.source.node_id.as_str());
                }
            }
            if nodes.len() == before {
                break;
            }
        }
        self.external_inputs
            .iter()
            .filter_map(|(binding, endpoint)| {
                nodes
                    .contains(endpoint.node_id.as_str())
                    .then_some(binding.as_str())
            })
            .collect()
    }

    /// The stable edge identifiers in deterministic order (plan M1.1).
    pub fn edge_ids(&self) -> Vec<&str> {
        self.edges.keys().map(String::as_str).collect()
    }

    pub fn topological_order(&self) -> Vec<&str> {
        self.nodes
            .iter()
            .map(|node| node.node_id.as_str())
            .collect()
    }

    pub const fn external_inputs(&self) -> &BTreeMap<String, PortEndpoint> {
        &self.external_inputs
    }

    pub const fn external_outputs(&self) -> &BTreeMap<String, PortEndpoint> {
        &self.external_outputs
    }

    pub const fn datafusion_config(&self) -> Option<DataFusionConfig> {
        match &self.table {
            Some(table) => Some(table.config),
            None => None,
        }
    }

    /// Returns whether any node needs a `DataFusion` session. Pure array
    /// graphs never initialize one (plan section 2.2).
    pub const fn requires_datafusion(&self) -> bool {
        self.table.is_some()
    }

    /// Consumes the compiled plan into directly owned runtime wiring.
    pub(crate) fn into_runtime_parts(
        self,
        default_budget: EdgeBudget,
    ) -> Result<StreamRuntimePlanParts> {
        let StreamExecutionPlan {
            name,
            mut nodes,
            external_inputs,
            external_outputs,
            edges: compiled_edges,
            fingerprint,
            requirements,
            table: _,
            project_sources: _,
            project_sinks: _,
            static_inputs,
            static_input_ports,
            native_statics: _,
            native_sequence_nodes: _,
        } = self;
        let static_input_ids = static_inputs.into_keys().collect::<BTreeSet<_>>();
        let external_inputs = external_inputs
            .into_iter()
            .filter(|(name, _)| !static_input_ids.contains(name))
            .collect::<BTreeMap<_, _>>();
        let mut edges = project_internal_edges(compiled_edges, default_budget)?;
        let node_indexes = nodes
            .iter()
            .enumerate()
            .map(|(index, node)| (node.node_id.clone(), index))
            .collect::<BTreeMap<_, _>>();
        let source_routes = project_source_routes(
            &mut nodes,
            &node_indexes,
            external_inputs,
            &mut edges,
            default_budget,
        )?;
        let sink_routes = project_sink_routes(
            &mut nodes,
            &node_indexes,
            external_outputs,
            &mut edges,
            default_budget,
        )?;

        Ok(StreamRuntimePlanParts {
            name,
            fingerprint,
            requirements,
            nodes,
            edges,
            source_routes,
            sink_routes,
            static_input_ids,
            static_input_ports,
        })
    }
}

fn static_projection(
    specs: &BTreeMap<String, crate::StaticInputSpec>,
    external: &BTreeMap<String, PortEndpoint>,
) -> BTreeMap<String, BTreeMap<String, String>> {
    let mut projection: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    for name in specs.keys() {
        if let Some(endpoint) = external.get(name) {
            projection
                .entry(endpoint.node_id.clone())
                .or_default()
                .insert(endpoint.port.clone(), name.clone());
        }
    }
    projection
}

fn project_internal_edges(
    compiled_edges: BTreeMap<String, Edge>,
    budget: EdgeBudget,
) -> Result<BTreeMap<String, RuntimeEdge>> {
    let mut edges = BTreeMap::new();
    for (stable_id, edge) in compiled_edges {
        insert_runtime_edge(
            &mut edges,
            RuntimeEdge {
                stable_id,
                kind: RuntimeEdgeKind::Internal,
                producer: RuntimeProducer::Node {
                    node_id: edge.source.node_id,
                    port: edge.source.port,
                },
                consumer: RuntimeConsumer::Node {
                    node_id: edge.target.node_id,
                    ingress: edge.target.port,
                },
                budget,
            },
        )?;
    }
    Ok(edges)
}

fn project_source_routes(
    nodes: &mut [RuntimeStreamNode],
    node_indexes: &BTreeMap<String, usize>,
    external_inputs: BTreeMap<String, PortEndpoint>,
    edges: &mut BTreeMap<String, RuntimeEdge>,
    budget: EdgeBudget,
) -> Result<BTreeMap<String, RuntimeSourceRoute>> {
    let mut routes = BTreeMap::new();
    for (binding_id, target) in external_inputs {
        let target_port = &nodes[node_indexes[&target.node_id]].input_ports[&target.port];
        let expected_kind = target_port.kind();
        let expected_schema = target_port.schema().cloned();
        let edge_id = format!(
            "source/{}/{}/{}",
            hex::encode(binding_id.as_bytes()),
            hex::encode(target.node_id.as_bytes()),
            hex::encode(target.port.as_bytes())
        );
        insert_runtime_edge(
            edges,
            RuntimeEdge {
                stable_id: edge_id.clone(),
                kind: RuntimeEdgeKind::SourceBoundary,
                producer: RuntimeProducer::Source {
                    binding_id: binding_id.clone(),
                },
                consumer: RuntimeConsumer::Node {
                    node_id: target.node_id.clone(),
                    ingress: target.port.clone(),
                },
                budget,
            },
        )?;
        let previous = nodes[node_indexes[&target.node_id]]
            .ingress_edges
            .insert(target.port.clone(), edge_id.clone());
        debug_assert!(
            previous.is_none(),
            "external inputs have no internal ingress edge"
        );
        routes.insert(
            binding_id.clone(),
            RuntimeSourceRoute {
                binding_id,
                target,
                edge_id,
                expected_kind,
                expected_schema,
            },
        );
    }
    Ok(routes)
}

fn project_sink_routes(
    nodes: &mut [RuntimeStreamNode],
    node_indexes: &BTreeMap<String, usize>,
    external_outputs: BTreeMap<String, PortEndpoint>,
    edges: &mut BTreeMap<String, RuntimeEdge>,
    budget: EdgeBudget,
) -> Result<BTreeMap<String, RuntimeSinkRoute>> {
    let mut routes = BTreeMap::new();
    for (output_id, source) in external_outputs {
        let edge_id = format!(
            "sink/{}/{}/{}",
            hex::encode(source.node_id.as_bytes()),
            hex::encode(source.port.as_bytes()),
            hex::encode(output_id.as_bytes())
        );
        insert_runtime_edge(
            edges,
            RuntimeEdge {
                stable_id: edge_id.clone(),
                kind: RuntimeEdgeKind::SinkBoundary,
                producer: RuntimeProducer::Node {
                    node_id: source.node_id.clone(),
                    port: source.port.clone(),
                },
                consumer: RuntimeConsumer::Sink {
                    output_id: output_id.clone(),
                },
                budget,
            },
        )?;
        nodes[node_indexes[&source.node_id]]
            .output_edges
            .entry(source.port.clone())
            .or_default()
            .push(edge_id.clone());
        routes.insert(
            output_id.clone(),
            RuntimeSinkRoute {
                output_id,
                source,
                edge_id,
            },
        );
    }
    Ok(routes)
}

fn insert_runtime_edge(edges: &mut BTreeMap<String, RuntimeEdge>, edge: RuntimeEdge) -> Result<()> {
    let stable_id = edge.stable_id.clone();
    if edges.insert(stable_id.clone(), edge).is_some() {
        return Err(CalcFlowError::Compile {
            message: format!("runtime edge ID {stable_id:?} is not unique"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod runtime_projection_tests {
    use std::{sync::Arc, time::Duration};

    use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};

    use crate::{
        BatchKind, Edge, Epoch, ExpressionOperator, OperatorStateSnapshot, PipelineBuilder, Port,
        PortEndpoint, SqlOperator, StreamOperator, StreamRequirements, UdfRegistry, UnionOperator,
        WindowAggregateOperator, WindowSpec,
    };

    use super::{
        CompiledStreamOperator, EdgeBudget, OperatorCheckpointCapability, RuntimeEdgeKind,
        RuntimeProducer,
    };

    #[test]
    fn cpu_default_edge_budget_accepts_one_million_rows_without_byte_limit() {
        let budget = EdgeBudget::default();
        assert_eq!(budget.max_rows, 1_000_000);
        assert_eq!(budget.max_bytes, usize::MAX);
        assert_eq!(EdgeBudget::MAX_BYTES, usize::MAX);
        assert!(EdgeBudget::new(1_000_000, usize::MAX).is_ok());
    }

    #[test]
    fn cpu_explicit_edge_byte_budget_has_no_arbitrary_global_ceiling() {
        let explicit = EdgeBudget::new(17, (256 << 20) + 1).unwrap();
        assert_eq!(explicit.max_rows, 17);
        assert_eq!(explicit.max_bytes, (256 << 20) + 1);
        assert!(EdgeBudget::new(5_000_000, 1).is_ok());
        assert!(EdgeBudget::new(usize::MAX, usize::MAX).is_ok());
        assert!(EdgeBudget::new(0, 1).is_err());
        assert!(EdgeBudget::new(1, 0).is_err());
    }

    fn endpoint(node_id: &str, port: &str) -> PortEndpoint {
        PortEndpoint::new(node_id, port).unwrap()
    }

    fn union(name: &str, ingresses: &[&str]) -> UnionOperator {
        UnionOperator::new(
            name,
            ingresses
                .iter()
                .map(|ingress| Port::new(ingress, BatchKind::Table, true, None).unwrap())
                .collect(),
        )
        .unwrap()
    }

    fn only_capability(builder: PipelineBuilder) -> OperatorCheckpointCapability {
        builder
            .compile_stream(
                &UdfRegistry::new().snapshot(),
                &StreamRequirements::default(),
            )
            .unwrap()
            .into_runtime_parts(EdgeBudget::default())
            .unwrap()
            .nodes
            .into_iter()
            .next()
            .unwrap()
            .checkpoint_capability
    }

    #[test]
    fn asof_checkpoint_capability_matches_its_v3_snapshot_contract() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("key", DataType::Utf8, false),
            Field::new(
                "time",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("sequence", DataType::Int64, false),
        ]));
        let spec = crate::StreamAsofJoinSpec::new(
            crate::AsofJoinSide::new(
                vec!["key".into()],
                "time".into(),
                vec!["sequence".into()],
                "left__".into(),
            )
            .unwrap(),
            crate::AsofJoinSide::new(
                vec!["key".into()],
                "time".into(),
                vec!["sequence".into()],
                "right__".into(),
            )
            .unwrap(),
            Duration::ZERO,
            crate::AsofStateLimits::new(100, 1_000_000).unwrap(),
        )
        .unwrap();
        let operator =
            crate::StreamAsofJoinOperator::new("asof", schema.clone(), schema, spec).unwrap();
        let builder = PipelineBuilder::new("asof")
            .unwrap()
            .add_node("asof", operator)
            .unwrap();
        assert_eq!(
            only_capability(builder),
            OperatorCheckpointCapability::CheckpointedStateful { state_version: 3 }
        );
    }

    #[test]
    fn built_in_and_external_operators_have_explicit_checkpoint_capabilities() {
        let expression = PipelineBuilder::new("expression")
            .unwrap()
            .add_node(
                "expression",
                Box::new(
                    ExpressionOperator::new(
                        "expression",
                        "total = a + b",
                        Vec::new(),
                        None,
                        Vec::new(),
                    )
                    .unwrap(),
                ),
            )
            .unwrap();
        let sql = PipelineBuilder::new("sql")
            .unwrap()
            .add_node(
                "sql",
                Box::new(
                    SqlOperator::new(
                        "sql",
                        "SELECT a FROM events",
                        vec!["events".into()],
                        Vec::new(),
                    )
                    .unwrap(),
                ),
            )
            .unwrap();
        let aggregate_sql = PipelineBuilder::new("aggregate-sql")
            .unwrap()
            .add_node(
                "sql",
                Box::new(
                    SqlOperator::new(
                        "sql",
                        "SELECT SUM(a) AS total FROM events",
                        vec!["events".into()],
                        Vec::new(),
                    )
                    .unwrap(),
                ),
            )
            .unwrap();
        let union_builder = PipelineBuilder::new("union")
            .unwrap()
            .add_node("union", Box::new(union("union", &["left", "right"])))
            .unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        )]));
        let window = PipelineBuilder::new("window")
            .unwrap()
            .add_node(
                "window",
                WindowAggregateOperator::new(
                    "window",
                    schema,
                    WindowSpec::tumbling("event_time", Duration::from_secs(1)).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
        let external = PipelineBuilder::new("external")
            .unwrap()
            .add_node(
                "external",
                Box::new(union("external", &["left", "right"])) as Box<dyn StreamOperator>,
            )
            .unwrap();

        assert_eq!(
            only_capability(expression),
            OperatorCheckpointCapability::Stateless
        );
        assert_eq!(
            only_capability(sql),
            OperatorCheckpointCapability::Stateless
        );
        assert_eq!(
            only_capability(aggregate_sql),
            OperatorCheckpointCapability::CheckpointedStateful { state_version: 2 }
        );
        assert_eq!(
            only_capability(union_builder),
            OperatorCheckpointCapability::Stateless
        );
        assert_eq!(
            only_capability(window),
            OperatorCheckpointCapability::CheckpointedStateful { state_version: 1 }
        );
        assert_eq!(
            external.nodes["external"].checkpoint_capability,
            OperatorCheckpointCapability::Unproven
        );
    }

    #[test]
    fn checkpoint_capability_versions_state_and_fails_closed_on_mismatch() {
        let capability = OperatorCheckpointCapability::CheckpointedStateful { state_version: 7 };
        let snapshot = OperatorStateSnapshot {
            inline_metadata: [("value".into(), serde_json::json!(11))]
                .into_iter()
                .collect(),
            segments: [("delta".into(), crate::StateSegment::new(vec![1, 2, 3]))]
                .into_iter()
                .collect(),
        };

        let encoded = capability
            .encode_snapshot("stateful", snapshot.clone())
            .unwrap();
        assert_ne!(encoded.inline_metadata, snapshot.inline_metadata);
        let decoded = capability
            .decode_snapshot("stateful", encoded.clone())
            .unwrap();
        assert_eq!(decoded.inline_metadata, snapshot.inline_metadata);
        assert_eq!(decoded.segments, snapshot.segments);

        let mismatch = OperatorCheckpointCapability::CheckpointedStateful { state_version: 8 }
            .decode_snapshot("stateful", encoded)
            .unwrap_err();
        assert!(matches!(
            mismatch,
            crate::CalcFlowError::CheckpointMismatch { .. }
        ));
        assert!(mismatch.to_string().contains("stateful"));
        assert!(mismatch.to_string().contains("version 7"));
        assert!(mismatch.to_string().contains("version 8"));
    }

    #[test]
    fn checkpoint_capability_rejects_state_for_stateless_and_unproven_operators() {
        let state = OperatorStateSnapshot {
            inline_metadata: [("value".into(), serde_json::json!(1))]
                .into_iter()
                .collect(),
            segments: std::collections::BTreeMap::new(),
        };

        assert!(
            OperatorCheckpointCapability::Stateless
                .encode_snapshot("stateless", OperatorStateSnapshot::default())
                .is_ok()
        );
        assert!(
            OperatorCheckpointCapability::Stateless
                .encode_snapshot("stateless", state)
                .is_err()
        );
        assert!(
            OperatorCheckpointCapability::Unproven
                .encode_snapshot("external", OperatorStateSnapshot::default())
                .is_err()
        );
    }

    #[test]
    fn checkpoint_state_version_changes_stream_fingerprint() {
        let fingerprint = |state_version| {
            PipelineBuilder::new("versioned")
                .unwrap()
                .add_checkpoint_capable_node_with_version(
                    "stateful",
                    Box::new(union("stateful", &["left", "right"])) as Box<dyn StreamOperator>,
                    state_version,
                )
                .unwrap()
                .compile_stream(
                    &UdfRegistry::new().snapshot(),
                    &StreamRequirements::default(),
                )
                .unwrap()
                .fingerprint()
                .to_owned()
        };

        assert_ne!(fingerprint(1), fingerprint(2));
    }

    #[test]
    fn runtime_projection_owns_operators_and_synthesizes_exact_boundary_ids() {
        let plan = PipelineBuilder::new("runtime projection")
            .unwrap()
            .add_node("first", Box::new(union("first", &["left", "right"])))
            .unwrap()
            .add_node("tail", Box::new(union("tail", &["main", "side"])))
            .unwrap()
            .connect(Edge::new(
                endpoint("first", "output"),
                endpoint("tail", "main"),
            ))
            .unwrap()
            .compile_stream(
                &UdfRegistry::new().snapshot(),
                &StreamRequirements::default(),
            )
            .unwrap();

        let parts = plan
            .into_runtime_parts(EdgeBudget {
                max_rows: 7,
                max_bytes: 11,
            })
            .unwrap();

        assert_eq!(parts.name, "runtime projection");
        assert!(!parts.fingerprint.is_empty());
        assert_eq!(parts.nodes.len(), 2);
        assert_eq!(parts.nodes[0].node_id, "first");
        assert_eq!(parts.nodes[1].node_id, "tail");
        assert_eq!(parts.nodes[0].operator_id.as_str(), "first");
        assert_eq!(parts.nodes[1].operator_id.as_str(), "tail");
        assert_eq!(parts.nodes[0].input_ports.len(), 2);
        assert_eq!(parts.nodes[1].output_ports.len(), 1);
        assert_eq!(
            parts.source_routes["left"].edge_id,
            "source/6c656674/6669727374/6c656674"
        );
        assert_eq!(
            parts.source_routes["right"].edge_id,
            "source/7269676874/6669727374/7269676874"
        );
        assert_eq!(
            parts.source_routes["side"].edge_id,
            "source/73696465/7461696c/73696465"
        );
        assert_eq!(
            parts.sink_routes["output"].edge_id,
            "sink/7461696c/6f7574707574/6f7574707574"
        );
        assert_eq!(
            parts.edges["first.output->tail.main"].kind,
            RuntimeEdgeKind::Internal
        );
        assert!(matches!(
            parts.edges["source/6c656674/6669727374/6c656674"].producer,
            RuntimeProducer::Source { ref binding_id } if binding_id == "left"
        ));
        assert!(
            parts
                .edges
                .values()
                .all(|edge| edge.budget.max_rows == 7 && edge.budget.max_bytes == 11)
        );
        assert_eq!(parts.edges.len(), 5);
    }

    #[test]
    fn compiled_window_dispatches_checkpoint_and_restore_lifecycle() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        )]));
        let window = WindowAggregateOperator::new(
            "window",
            schema,
            WindowSpec::tumbling("event_time", Duration::from_secs(1)).unwrap(),
        )
        .unwrap();
        let mut compiled = CompiledStreamOperator::Window(window);

        let capability = OperatorCheckpointCapability::CheckpointedStateful { state_version: 1 };
        let snapshot = compiled.checkpoint(Epoch::INITIAL).unwrap();
        assert!(!snapshot.inline_metadata.is_empty());
        assert!(snapshot.segments.is_empty());
        let encoded = capability.encode_snapshot("window", snapshot).unwrap();
        let decoded = capability.decode_snapshot("window", encoded).unwrap();
        compiled.restore(&decoded).unwrap();
        compiled.restore(&OperatorStateSnapshot::default()).unwrap();
    }
}

#[cfg(test)]
mod volatile_query_tests {
    use std::sync::Arc;

    use datafusion::{
        arrow::datatypes::DataType,
        common::ScalarValue,
        execution::context::SessionContext,
        logical_expr::{ColumnarValue, Volatility, create_udf},
    };

    use crate::{
        CalcFlowError, ExpressionOperator, NodeOperator, PipelineBuilder, SqlOperator,
        StreamRequirements, UdfRegistry, expression::default_function_registry,
        pipeline::stream::validate_stream_query,
    };

    fn volatile_roll_context() -> SessionContext {
        let context = SessionContext::new();
        context.register_udf(create_udf(
            "roll",
            vec![],
            DataType::Float64,
            Volatility::Volatile,
            Arc::new(|_| Ok(ColumnarValue::Scalar(ScalarValue::Float64(Some(0.5))))),
        ));
        context
    }

    #[test]
    fn expression_and_sql_queries_reject_volatile_builtins() {
        let context = volatile_roll_context();
        let expression = NodeOperator::Expression(
            ExpressionOperator::new("features", "score = roll()", Vec::new(), None, Vec::new())
                .unwrap(),
        );
        let error = validate_stream_query("features", &expression, &context).unwrap_err();
        let CalcFlowError::Compile { message } = error else {
            panic!("expected a compile error, got {error:?}");
        };
        assert!(message.contains("features"), "{message}");
        assert!(message.contains("roll"), "{message}");

        let sql = NodeOperator::Sql(
            SqlOperator::new(
                "features",
                "SELECT roll() AS score FROM input",
                vec!["input".into()],
                Vec::new(),
            )
            .unwrap(),
        );
        assert!(validate_stream_query("features", &sql, &context).is_err());
    }

    #[test]
    fn wall_clock_queries_are_rejected_by_stream_compilation() {
        for expression in [
            "ts = now()",
            "ts = NOW()",
            "ts = current_date()",
            "ts = current_time()",
            "ts = current_timestamp()",
            "ts = current_timestamp",
        ] {
            let plan = PipelineBuilder::new("wall-clock")
                .unwrap()
                .add_node(
                    "features",
                    Box::new(
                        ExpressionOperator::new(
                            "features",
                            expression,
                            Vec::new(),
                            None,
                            Vec::new(),
                        )
                        .unwrap(),
                    ),
                )
                .unwrap()
                .compile_stream(
                    &UdfRegistry::new().snapshot(),
                    &StreamRequirements::default(),
                );
            let error = plan.unwrap_err();
            let CalcFlowError::Compile { message } = error else {
                panic!("expected a compile error for {expression}, got {error:?}");
            };
            assert!(message.contains("features"), "{message} for {expression}");
            assert!(message.contains("wall-clock"), "{message} for {expression}");
        }

        let sql = NodeOperator::Sql(
            SqlOperator::new(
                "features",
                "SELECT now() AS ts FROM input",
                vec!["input".into()],
                Vec::new(),
            )
            .unwrap(),
        );
        assert!(validate_stream_query("features", &sql, &SessionContext::new()).is_err());
    }

    #[test]
    fn non_query_operators_skip_the_volatility_check() {
        let context = volatile_roll_context();
        let union = NodeOperator::Union(
            crate::UnionOperator::new(
                "merge",
                vec![
                    crate::Port::new("left", crate::BatchKind::Table, true, None).unwrap(),
                    crate::Port::new("right", crate::BatchKind::Table, true, None).unwrap(),
                ],
            )
            .unwrap(),
        );
        assert!(validate_stream_query("merge", &union, &context).is_ok());
    }

    #[test]
    fn deterministic_queries_still_compile_through_the_default_registry() {
        let plan = PipelineBuilder::new("deterministic")
            .unwrap()
            .add_node(
                "features",
                Box::new(
                    ExpressionOperator::new(
                        "features",
                        "score = abs(x) + ln(x)",
                        Vec::new(),
                        Some("sqrt(x) > 0.0".into()),
                        Vec::new(),
                    )
                    .unwrap(),
                ),
            )
            .unwrap()
            .compile_stream(
                &UdfRegistry::new().snapshot(),
                &StreamRequirements::default(),
            );
        assert!(plan.is_ok(), "{:?}", plan.err());
        let _ = default_function_registry();
    }
}

fn insert_checkpoint_runtime_fields(
    fields: &mut serde_json::Map<String, serde_json::Value>,
    config: &StreamRuntimeConfig,
) {
    // Preserve the existing hash for the default checkpoint-enabled mode.
    if !config.checkpointing {
        fields.insert("checkpointing".into(), json!(false));
    }
    // Preserve the historical hash for the default 1 GiB reservation.
    if config.checkpoint_inflight_max_bytes != 1 << 30 {
        fields.insert(
            "checkpoint_inflight_max_bytes".into(),
            json!(config.checkpoint_inflight_max_bytes),
        );
    }
}

fn insert_sql_budget_fields(
    fields: &mut serde_json::Map<String, serde_json::Value>,
    config: &StreamRuntimeConfig,
) {
    if let Some(budget) = config.sql_replacement_state_budget {
        fields.insert("sql_replacement_state_budget".into(), json!(budget));
    }
    if let Some(budget) = config.sql_state_budget {
        fields.insert("sql_state_budget".into(), json!(budget));
    }
    if let Some(budget) = config.sql_snapshot_state_budget {
        fields.insert("sql_snapshot_state_budget".into(), json!(budget));
    }
    if let Some(budget) = config.sql_compact_state_budget {
        fields.insert("sql_compact_state_budget".into(), json!(budget));
    }
}

fn validate_snapshot_nodes(
    builder: &PipelineBuilder,
    requirements: &StreamRequirements,
    outputs: &BTreeMap<String, PortEndpoint>,
) -> Result<()> {
    for (node_id, node) in &builder.nodes {
        let NodeOperator::SnapshotSql(operator) = &node.operator else {
            continue;
        };
        if operator.is_aligned()
            && builder
                .edges
                .iter()
                .any(|edge| edge.target.node_id == *node_id)
        {
            return Err(CalcFlowError::Compile {
                message: format!(
                    "aligned_snapshot_sql node {node_id:?} requires direct source bindings"
                ),
            });
        }
        if builder.edges.iter().any(|e| e.source.node_id == *node_id) {
            return Err(CalcFlowError::Compile {
                message: format!(
                    "snapshot_sql node {node_id:?} outputs must connect directly to sinks"
                ),
            });
        }
        for (output, _) in outputs
            .iter()
            .filter(|(_, endpoint)| endpoint.node_id == *node_id)
        {
            if requirements.delivery.get(output) == Some(&DeliveryGuarantee::ExactlyOnce) {
                return Err(CalcFlowError::Compile {
                    message: format!(
                        "snapshot_sql output {output:?} does not support exactly-once replay ordering"
                    ),
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod runtime_config_tests {
    use super::*;

    #[test]
    fn checkpoint_inflight_limit_is_json_safe() {
        let config = StreamRuntimeConfig::default();
        config.validate().unwrap();
        assert_eq!(config.checkpoint_inflight_max_bytes, 1 << 30);
        for value in [0, MAX_JSON_SAFE_INTEGER + 1] {
            let invalid = StreamRuntimeConfig {
                checkpoint_inflight_max_bytes: value,
                ..config
            };
            assert!(invalid.validate().is_err());
        }
    }

    #[test]
    fn checkpoint_durations_and_retention_must_be_positive() {
        let config = StreamRuntimeConfig::default();
        for (invalid, field) in [
            (
                StreamRuntimeConfig {
                    checkpoint_interval: Duration::ZERO,
                    ..config
                },
                "checkpoint_interval",
            ),
            (
                StreamRuntimeConfig {
                    checkpoint_timeout: Duration::ZERO,
                    ..config
                },
                "checkpoint_timeout",
            ),
            (
                StreamRuntimeConfig {
                    retained_epochs: 0,
                    ..config
                },
                "retained_epochs",
            ),
        ] {
            assert!(matches!(
                invalid.validate(),
                Err(CalcFlowError::InvalidArgument { field: actual, .. }) if actual == field
            ));
        }
    }
}
