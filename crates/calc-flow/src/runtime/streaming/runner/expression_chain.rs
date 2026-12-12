//! Admission and preparation for the managed runner's computed Expression lane.

use std::collections::BTreeMap;

use futures::FutureExt;

use super::{EntryFailure, OperatorRegistration, prepare_operator_task};
use crate::{
    ManifestIngressState, StreamJobContext,
    operator::{PreparedExpression, SyncExpressionOperator, sync_operator::PrepareContext},
    pipeline::{
        CompiledStreamOperator, OperatorCheckpointCapability, RuntimeEdgeKind, RuntimeStreamNode,
        StreamRuntimePlanParts,
    },
    runtime::streaming::operator_task::{
        OperatorRestoreState, PreparedExpressions, register_direct_expression_chain,
    },
};

pub(super) enum ExpressionChain {
    Direct(Vec<SyncExpressionOperator>),
    Fallback(PreparedExpressions),
}

impl ExpressionChain {
    pub(super) async fn prepare(
        plan: &StreamRuntimePlanParts,
        context: &StreamJobContext,
        restores: &BTreeMap<String, OperatorRestoreState>,
    ) -> Option<Self> {
        if !admitted(plan, restores) {
            return None;
        }
        let prepare = PrepareContext::new(context);
        let mut stages = Vec::with_capacity(plan.nodes.len());
        for node in &plan.nodes {
            let CompiledStreamOperator::Expression(operator) = &node.operator else {
                unreachable!("the chain admission proved Expression")
            };
            let prepared = std::panic::AssertUnwindSafe(operator.clone().prepare_sync(&prepare))
                .catch_unwind()
                .await
                .ok()
                .and_then(Result::ok);
            match prepared {
                Some(PreparedExpression::Sync(stage)) if stage.has_exact_computed_schema() => {
                    stages.push(stage);
                }
                prepared => return Some(Self::fallback(plan, stages, prepared)),
            }
        }
        Some(Self::Direct(stages))
    }

    fn fallback(
        plan: &StreamRuntimePlanParts,
        stages: Vec<SyncExpressionOperator>,
        rejected: Option<PreparedExpression>,
    ) -> Self {
        let prefix = stages.into_iter().map(PreparedExpression::Sync);
        let prepared = plan
            .nodes
            .iter()
            .zip(prefix.chain(rejected))
            .map(|(node, expression)| (node.node_id.clone(), Box::new(expression)))
            .collect();
        Self::Fallback(prepared)
    }

    pub(super) fn register(
        stages: Vec<SyncExpressionOperator>,
        nodes: Vec<RuntimeStreamNode>,
        registration: &mut OperatorRegistration<'_>,
    ) -> Result<(), EntryFailure> {
        let members = nodes
            .into_iter()
            .zip(stages)
            .map(|(node, expression)| {
                let inputs = prepare_operator_task(node, registration)?;
                let token = registration
                    .supervisor
                    .reserve_logical(format!("operator:{}", inputs.node_id));
                Ok((inputs, token, expression))
            })
            .collect::<Result<Vec<_>, EntryFailure>>()?;
        register_direct_expression_chain(registration.supervisor, members);
        Ok(())
    }
}

fn admitted(
    plan: &StreamRuntimePlanParts,
    restores: &BTreeMap<String, OperatorRestoreState>,
) -> bool {
    (2..=8).contains(&plan.nodes.len())
        && plan.edges.len() == plan.nodes.len() + 1
        && plan.source_routes.len() == 1
        && plan.sink_routes.len() == 1
        && plan.static_input_ids.is_empty()
        && plan.nodes.iter().all(computed_candidate)
        && connected(plan)
        && restores.values().all(|restore| {
            restore
                .progress
                .values()
                .all(|ingress| ingress.state != ManifestIngressState::Ended)
        })
}

fn computed_candidate(node: &RuntimeStreamNode) -> bool {
    matches!(&node.operator, CompiledStreamOperator::Expression(operator)
        if operator.can_prepare_computed_chain_stage())
        && node.checkpoint_capability == OperatorCheckpointCapability::Stateless
        && node.input_ports.len() == 1
        && node.output_ports.len() == 1
        && node.ingress_edges.len() == 1
        && node.output_edges.len() == 1
        && node.late_output_ports.is_empty()
}

fn connected(plan: &StreamRuntimePlanParts) -> bool {
    let head = &plan.nodes[0];
    let tail = &plan.nodes[plan.nodes.len() - 1];
    let source = plan.source_routes.values().next().expect("one source");
    let sink = plan.sink_routes.values().next().expect("one sink");
    head.ingress_edges.get("input") == Some(&source.edge_id)
        && tail.output_edges.get("output").map(Vec::as_slice)
            == Some(std::slice::from_ref(&sink.edge_id))
        && plan
            .nodes
            .windows(2)
            .all(|pair| connected_pair(plan, &pair[0], &pair[1]))
}

fn connected_pair(
    plan: &StreamRuntimePlanParts,
    upstream: &RuntimeStreamNode,
    downstream: &RuntimeStreamNode,
) -> bool {
    let Some([edge]) = upstream.output_edges.get("output").map(Vec::as_slice) else {
        return false;
    };
    let schemas = upstream
        .output_ports
        .get("output")
        .and_then(|port| port.schema())
        .zip(
            downstream
                .input_ports
                .get("input")
                .and_then(|port| port.schema()),
        );
    downstream.ingress_edges.get("input") == Some(edge)
        && schemas.is_some_and(|(output, input)| output == input)
        && plan.edges.get(edge).is_some_and(|edge| {
            // A restored frontier may precede Idle or EOF in the same handoff.
            edge.kind == RuntimeEdgeKind::Internal && edge.budget.max_rows >= 2
        })
}
