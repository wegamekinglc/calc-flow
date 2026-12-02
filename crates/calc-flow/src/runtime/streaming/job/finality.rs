use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use crate::{
    OperatorMetadata, Result, SourceBoundedness,
    dataframe::invalid,
    pipeline::{
        CompiledStreamOperator, RuntimeProducer, RuntimeStreamNode, StreamRuntimePlanParts,
    },
    runtime::streaming::{
        progress::{PreparedStreamJob, prepare::NormalizedWatermarkMode},
        source_task::SourceBinding,
    },
};

pub(super) type WindowColumnMappings<'plan> =
    BTreeMap<&'plan str, BTreeMap<String, Option<String>>>;

pub(super) fn validate_window_progress<'plan>(
    plan: &'plan StreamRuntimePlanParts,
    bindings: &BTreeMap<String, SourceBinding>,
    progress: &PreparedStreamJob,
    node: &RuntimeStreamNode,
    event_time_column: &str,
    history_field: &str,
    window_columns: &mut WindowColumnMappings<'plan>,
) -> Result<()> {
    let (source, time) = source_time(
        plan,
        node.ingress_edges.values().next().unwrap(),
        event_time_column,
        history_field,
        window_columns,
    )?;
    let prepared = progress
        .bindings
        .iter()
        .find(|binding| binding.identity.as_str() == source)
        .unwrap();
    if !progress_matches(&prepared.normalized_watermark, &time)
        && bindings[source].sampled_boundedness() != SourceBoundedness::Bounded
    {
        return Err(invalid(
            &format!("stream.inputs.{source}.watermark_policy"),
            "finality_unproven",
            "selected window requires a trustworthy watermark on its original time coordinate or a bounded EOF cut",
        ));
    }
    Ok(())
}

fn progress_matches(mode: &NormalizedWatermarkMode, time: &str) -> bool {
    match mode {
        NormalizedWatermarkMode::SourceProvided { .. } => true,
        NormalizedWatermarkMode::Generated { event_time, .. } => event_time.name.as_ref() == time,
        NormalizedWatermarkMode::Disabled { .. } => false,
    }
}

fn source_time<'a>(
    plan: &'a StreamRuntimePlanParts,
    edge: &str,
    time: &str,
    history_field: &str,
    window_columns: &mut WindowColumnMappings<'a>,
) -> Result<(&'a str, String)> {
    match &plan.edges[edge].producer {
        RuntimeProducer::Source { binding_id } => Ok((binding_id, time.into())),
        RuntimeProducer::Node { node_id, .. } => {
            let node = plan
                .nodes
                .iter()
                .find(|node| node.node_id == *node_id)
                .unwrap();
            let columns = match window_columns.entry(node_id.as_str()) {
                Entry::Occupied(entry) => Some(&*entry.into_mut()),
                Entry::Vacant(entry) => {
                    let (query, alias) = match &node.operator {
                        CompiledStreamOperator::Expression(op) => (op.query_text(), "input"),
                        CompiledStreamOperator::Sql(op) => {
                            (op.query_text(), op.input_ports()[0].name())
                        }
                        _ => {
                            return Err(invalid(
                                history_field,
                                "capability_mismatch",
                                "window time lineage is not row-local",
                            ));
                        }
                    };
                    crate::sql::sql_passthrough_columns(query, alias)?
                        .map(|columns| &*entry.insert(columns))
                }
            };
            let original = crate::sql::window_time_from_columns(columns, time)?;
            source_time(
                plan,
                node.ingress_edges.values().next().unwrap(),
                &original,
                history_field,
                window_columns,
            )
        }
    }
}

pub(super) fn upstream_sources<'a>(
    plan: &'a StreamRuntimePlanParts,
    node: &RuntimeStreamNode,
) -> BTreeSet<&'a str> {
    let nodes: BTreeMap<_, _> = plan
        .nodes
        .iter()
        .map(|node| (node.node_id.as_str(), node))
        .collect();
    let mut pending = node
        .ingress_edges
        .values()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let mut seen = BTreeSet::new();
    let mut sources = BTreeSet::new();
    while let Some(edge) = pending.pop() {
        if !seen.insert(edge) {
            continue;
        }
        match &plan.edges[edge].producer {
            RuntimeProducer::Source { binding_id } => {
                sources.insert(binding_id.as_str());
            }
            RuntimeProducer::Node { node_id, .. } => pending.extend(
                nodes[node_id.as_str()]
                    .ingress_edges
                    .values()
                    .map(String::as_str),
            ),
        }
    }
    sources
}
