//! Side-effect-free admission of finite connector project bindings.

use std::collections::BTreeSet;

use super::{
    BatchConnectorPlan, CompileMode, DeliveryRequest, ProjectSpec, ValidationIssue,
    ValidationReport, build_project, connector_identity, field_from_spec, graph_error_path, issue,
    semantic_issues, validate_arrow_fields, validate_project_connector_config,
    validate_sink_coverage, validate_source_coverage, validation_error,
};
use crate::{
    BatchExecutionPlan, BatchKind, CalcFlowError, ConnectorRegistrySnapshot, ProviderRegistry,
    Result, UdfRegistrySnapshot,
};

/// Validates a batch project with finite connector bindings using a captured registry.
///
/// Compiles only the graph and binding contract. Connector resources stay unopened.
pub fn validate_batch_connector_project(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
    connectors: &ConnectorRegistrySnapshot,
) -> ValidationReport {
    match checked_batch_connector_project(project, providers, udfs, connectors) {
        Ok(plan) => ValidationReport {
            valid: true,
            issues: Vec::new(),
            fingerprint: Some(plan.fingerprint().to_owned()),
        },
        Err(issues) => ValidationReport {
            valid: false,
            issues,
            fingerprint: None,
        },
    }
}

/// Compiles a finite connector project without opening any connectors.
/// # Errors
/// Returns a validation error when the project, its topology, or its connector
/// bindings cannot be executed in the batch lifecycle.
pub fn compile_batch_connector_project(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
    connectors: &ConnectorRegistrySnapshot,
) -> Result<BatchConnectorPlan> {
    checked_batch_connector_project(project, providers, udfs, connectors).map_err(|issues| {
        issues.first().map_or_else(
            || CalcFlowError::Internal {
                message: "batch connector validation failed without an issue".into(),
            },
            validation_error,
        )
    })
}

fn checked_batch_connector_project(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
    connectors: &ConnectorRegistrySnapshot,
) -> std::result::Result<BatchConnectorPlan, Vec<ValidationIssue>> {
    let issues = semantic_issues(project, providers, udfs, CompileMode::Batch);
    if !issues.is_empty() {
        return Err(issues);
    }
    let (plan, mut issues) = build_project(project, providers, udfs)
        .map_err(|error| vec![batch_compile_issue(project, &error)])?;
    let Some(plan) = plan else {
        return Err(issues);
    };
    validate_finite_binding_endpoints(project, &plan, &mut issues);
    if issues.is_empty() {
        validate_source_coverage(
            project,
            plan.external_inputs().keys().map(String::as_str),
            CompileMode::Batch,
            &mut issues,
        );
        if !project.sinks.is_empty() {
            validate_sink_coverage(
                project,
                plan.external_outputs().keys().map(String::as_str),
                &mut issues,
            );
        }
    }
    if !issues.is_empty() {
        return Err(issues);
    }
    validate_finite_connectors(project, connectors, &mut issues);
    if !issues.is_empty() {
        return Err(issues);
    }
    BatchConnectorPlan::compile(project, &plan, connectors)
        .map_err(|error| vec![batch_compile_issue(project, &error)])
}

fn validate_finite_binding_endpoints(
    project: &ProjectSpec,
    plan: &BatchExecutionPlan,
    issues: &mut Vec<ValidationIssue>,
) {
    for (index, source) in project.sources.iter().enumerate() {
        let base = format!("sources[{index}]");
        let Some(endpoint) = plan.external_inputs().get(&source.binding) else {
            issues.push(issue(
                format!("{base}.binding"),
                "unknown_binding",
                format!("{:?} does not name a graph external input", source.binding),
            ));
            continue;
        };
        let port = plan
            .nodes()
            .iter()
            .find(|node| node.node_id == endpoint.node_id)
            .and_then(|node| {
                node.input_ports
                    .iter()
                    .find(|port| port.name() == endpoint.port)
            })
            .expect("compiled input endpoint names an input port");
        if port.kind() != BatchKind::Table {
            issues.push(issue(
                format!("{base}.binding"),
                "incompatible_batch_kind",
                "finite connector sources require a table input",
            ));
        }
        if let Some(schema) = port.schema() {
            let declared = source
                .schema
                .iter()
                .map(field_from_spec)
                .collect::<Result<Vec<_>>>()
                .expect("source Arrow fields were validated");
            if schema
                .fields()
                .iter()
                .map(AsRef::as_ref)
                .ne(declared.iter())
            {
                issues.push(issue(
                    format!("{base}.schema"),
                    "schema_mismatch",
                    "source schema must match the graph input in field order, type, and nullability",
                ));
            }
        }
    }
    for (index, sink) in project.sinks.iter().enumerate() {
        if !plan.external_outputs().contains_key(&sink.binding) {
            issues.push(issue(
                format!("sinks[{index}].binding"),
                "unknown_binding",
                format!("{:?} does not name a graph output", sink.binding),
            ));
        }
    }
}

fn batch_compile_issue(project: &ProjectSpec, error: &CalcFlowError) -> ValidationIssue {
    let path = match error {
        CalcFlowError::InvalidArgument { field, .. } => field.clone(),
        _ => graph_error_path(project, error),
    };
    issue(path, "batch_connector_compile", error.to_string())
}

fn validate_finite_connectors(
    project: &ProjectSpec,
    connectors: &ConnectorRegistrySnapshot,
    issues: &mut Vec<ValidationIssue>,
) {
    for (index, binding) in project.sources.iter().enumerate() {
        let base = format!("sources[{index}]");
        let Some(identity) = connector_identity(&binding.connector, &base, issues) else {
            continue;
        };
        let factory = match connectors.resolve_finite_source(&identity) {
            Ok(factory) => factory,
            Err(error) => {
                issues.push(issue(
                    format!("{base}.connector"),
                    "missing_connector",
                    error.to_string(),
                ));
                continue;
            }
        };
        validate_project_connector_config(
            &base,
            factory.descriptor(),
            factory.validate(binding),
            binding.format.as_ref(),
            &binding.secrets,
            connectors,
            issues,
        );
    }
    for (index, binding) in project.sinks.iter().enumerate() {
        let base = format!("sinks[{index}]");
        let Some(identity) = connector_identity(&binding.connector, &base, issues) else {
            continue;
        };
        let factory = match connectors.resolve_finite_sink(&identity) {
            Ok(factory) => factory,
            Err(error) => {
                issues.push(issue(
                    format!("{base}.connector"),
                    "missing_connector",
                    error.to_string(),
                ));
                continue;
            }
        };
        validate_project_connector_config(
            &base,
            factory.descriptor(),
            factory.validate(binding),
            binding.format.as_ref(),
            &binding.secrets,
            connectors,
            issues,
        );
    }
}

pub(super) fn validate_batch_connector_bindings(
    project: &ProjectSpec,
    issues: &mut Vec<ValidationIssue>,
) {
    if project.sources.is_empty() && project.sinks.is_empty() {
        return;
    }
    let mut inputs = project
        .data_sources
        .iter()
        .map(|source| source.input.as_str())
        .collect::<BTreeSet<_>>();
    for (index, source) in project.sources.iter().enumerate() {
        let base = format!("sources[{index}]");
        if !inputs.insert(source.binding.as_str()) {
            issues.push(issue(
                format!("{base}.binding"),
                "duplicate_input",
                format!("external input {:?} already has a source", source.binding),
            ));
        }
        if source.schema.is_empty() {
            issues.push(issue(
                format!("{base}.schema"),
                "missing_schema",
                "batch connector sources require an exact Arrow schema",
            ));
        }
        validate_arrow_fields(&source.schema, &format!("{base}.schema"), issues);
        if source.watermark.is_some() {
            issues.push(issue(
                format!("{base}.watermark"),
                "stream_only_option",
                "batch connector sources do not accept a watermark policy",
            ));
        }
    }
    validate_batch_connector_sinks(project, issues);
}

fn validate_batch_connector_sinks(project: &ProjectSpec, issues: &mut Vec<ValidationIssue>) {
    let mut outputs = BTreeSet::new();
    for (index, sink) in project.sinks.iter().enumerate() {
        let base = format!("sinks[{index}]");
        if !outputs.insert(sink.binding.as_str()) {
            issues.push(issue(
                format!("{base}.binding"),
                "duplicate_output",
                format!("external output {:?} already has a sink", sink.binding),
            ));
        }
        if sink.delivery != DeliveryRequest::BestEffort {
            issues.push(issue(
                format!("{base}.delivery"),
                "stream_only_option",
                "finite writes require best_effort delivery; publication follows the sink contract",
            ));
        }
    }
}
