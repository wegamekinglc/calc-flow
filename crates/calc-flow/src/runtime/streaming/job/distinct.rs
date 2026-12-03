//! Source obligations are mandatory for every runner, independently of requests.
use super::finality::{WindowColumnMappings, upstream_sources, validate_window_progress};
use crate::runtime::streaming::progress::PreparedStreamJob;
use crate::{
    Result, SourceBoundedness,
    dataframe::invalid,
    pipeline::{CompiledStreamOperator, StreamRuntimePlanParts},
    runtime::streaming::source_task::SourceBinding,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub(super) fn validate_progress<'plan>(
    plan: &'plan StreamRuntimePlanParts,
    bindings: &BTreeMap<String, SourceBinding>,
    progress: &PreparedStreamJob,
    window_columns: &mut WindowColumnMappings<'plan>,
) -> Result<()> {
    for node in &plan.nodes {
        let CompiledStreamOperator::Distinct(operator) = &node.operator else {
            continue;
        };
        let crate::DistinctHistory::ClosedWindow {
            event_time_column, ..
        } = operator.spec().history()
        else {
            continue;
        };
        validate_window_progress(
            plan,
            bindings,
            progress,
            node,
            event_time_column,
            "distinct.spec.history",
            window_columns,
        )?;
    }
    Ok(())
}

pub(super) fn fingerprint(
    plan: &StreamRuntimePlanParts,
    bindings: &BTreeMap<String, SourceBinding>,
) -> Result<String> {
    let mut proofs = BTreeMap::new();
    for node in &plan.nodes {
        let CompiledStreamOperator::Distinct(operator) = &node.operator else {
            continue;
        };
        let inputs = upstream_sources(plan, node);
        if inputs.len() != 1 {
            return Err(invalid(
                "distinct.input",
                "capability_mismatch",
                "one source path required",
            ));
        }
        for source in inputs {
            let boundedness = bindings[source].sampled_boundedness();
            validate_boundedness(operator.spec().history(), source, boundedness)?;
            proofs.insert(source, boundedness);
        }
    }
    if proofs.is_empty() {
        return Ok(plan.fingerprint.clone());
    }
    let encoded = crate::canonical_json(&serde_json::json!([
        plan.fingerprint,
        "distinct_v2",
        proofs
    ]))?;
    Ok(hex::encode(Sha256::digest(encoded.as_bytes())))
}
fn validate_boundedness(
    history: &crate::DistinctHistory,
    source: &str,
    boundedness: SourceBoundedness,
) -> Result<()> {
    if matches!(history, crate::DistinctHistory::BoundedSource)
        && boundedness != SourceBoundedness::Bounded
    {
        let code = if boundedness == SourceBoundedness::Unknown {
            "source_boundedness_unproved"
        } else {
            "source_unbounded"
        };
        return Err(invalid(
            &format!("stream.inputs.{source}.boundedness"),
            code,
            "final DISTINCT requires a fixed finite cut; a possible future EOF is insufficient",
        ));
    }
    Ok(())
}
