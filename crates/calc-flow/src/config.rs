mod asof;
mod finite;
mod finite_validation;
mod late_output;
mod native_static;

pub use finite::BatchConnectorPlan;
pub use finite_validation::{compile_batch_connector_project, validate_batch_connector_project};

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, OnceLock},
    time::Duration,
};

use async_trait::async_trait;
use datafusion::arrow::datatypes::{DataType, Field, SchemaRef, TimeUnit};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Deserializer, Serialize, de::Error as _};
use serde_json::{Value, json};

use crate::operator::{expression_query, supported_key_type};
use crate::{
    Batch, BatchExecutionPlan, BatchKind, CalcFlowError, ConnectorIdentity,
    ConnectorRegistrySnapshot, ConnectorSinkFactory, ConnectorSourceFactory, CrossSectionOperator,
    CrossSectionSpec, Cursor, DataFusionConfig, DeliveryGuarantee, DeliveryParticipant,
    DurableCursorAcknowledger, Edge, Epoch, ExpressionOperator, ExternalOperatorSpec,
    FormatIdentity, JsonMap, NodeOperator, ParticipantRole, PipelineBuilder, Port, PortEndpoint,
    ProviderRegistry, Result, RetentionClass, RollingOperator, RollingSpec, SecretHandle,
    SecretReference, SecretResolver, SecretResolverKind, SinkBinding as RuntimeSinkBinding,
    SinkRecovery, SnapshotSqlOperator, SourceBinding as RuntimeSourceBinding, SourceBoundedness,
    SourceCapabilities, SourceEvent, SourceSchema, SqlAggregateOutputMode, SqlOperator,
    StaticInputSpec, StreamAsofJoinSpec, StreamExecutionPlan, StreamJoinOperator, StreamJoinSpec,
    StreamRequirements, StreamSink, StreamSource, TransactionSupport, TransactionalStreamSink,
    UdfKind, UdfReference, UdfRegistrySnapshot, UnionOperator, WatermarkPolicy,
    WindowAggregateOperator, WindowSpec, validate_delivery_guarantee, validate_selected_udfs,
};

pub const PROJECT_FORMAT_VERSION: u32 = 3;

const MAX_INPUT_BYTES: usize = 10 * 1024 * 1024;
const MAX_ROWS: usize = 100_000;
const MAX_TIMEOUT_SECONDS: u64 = 30;
const MIN_MEMORY_MB: usize = 64;
const MAX_MEMORY_MB: usize = 2_048;
const MAX_OUTPUT_ROWS: usize = 10_000;
const MAX_BATCH_SIZE: usize = 1_000_000;
const MAX_TARGET_PARTITIONS: usize = 256;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectSpec {
    #[serde(deserialize_with = "deserialize_format_version")]
    pub format_version: u32,
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub runtime: RuntimeSpec,
    pub graph: PipelineSpec,
    #[serde(default)]
    pub data_sources: Vec<DataSourceSpec>,
    #[serde(default)]
    pub sources: Vec<ProjectSourceBinding>,
    #[serde(default)]
    pub sinks: Vec<ProjectSinkBinding>,
    #[serde(default)]
    pub state: StateConfig,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub static_inputs: Vec<StaticInputSpec>,
}

/// Runtime mode and mode-specific limits for a project-v3 document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(
    tag = "mode",
    content = "options",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum RuntimeSpec {
    /// A bounded batch run using inline data fixtures.
    Batch(#[serde(default)] RunOptions),
    /// A continuous run using registered connector bindings.
    Stream(#[serde(default)] StreamRunOptions),
}

impl Default for RuntimeSpec {
    fn default() -> Self {
        Self::Batch(RunOptions::default())
    }
}

/// Continuous runtime limits carried by project v3.
///
/// Omitted JSON fields retain the project-v3 defaults for stable document
/// fingerprints. [`Self::default`] uses current runtime defaults, which
/// serialize explicitly.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default = "project_v3_stream_defaults", deny_unknown_fields)]
pub struct StreamRunOptions {
    pub checkpoint_interval_ms: u64,
    #[schemars(range(min = 1))]
    pub max_batch_rows: usize,
    #[schemars(range(min = 1))]
    pub max_batch_bytes: usize,
}

impl Default for StreamRunOptions {
    fn default() -> Self {
        Self {
            checkpoint_interval_ms: 30_000,
            max_batch_rows: 1_000_000,
            max_batch_bytes: usize::MAX,
        }
    }
}

fn project_v3_stream_defaults() -> StreamRunOptions {
    StreamRunOptions {
        checkpoint_interval_ms: 30_000,
        max_batch_rows: 10_000,
        max_batch_bytes: 64 << 20,
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PipelineSpec {
    pub name: String,
    pub nodes: Vec<NodeSpec>,
    #[serde(default)]
    pub edges: Vec<EdgeSpec>,
    #[serde(default)]
    pub datafusion: DataFusionConfig,
    /// Relation update interpretation; omitted legacy graphs keep their original bytes.
    #[serde(default, skip_serializing_if = "is_default")]
    pub update_semantics: crate::UpdateSemantics,
}

fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NodeSpec {
    pub id: String,
    pub operator: OperatorSpec,
    #[serde(default)]
    pub input_ports: Vec<PortSpec>,
    #[serde(default)]
    pub output_ports: Vec<PortSpec>,
    #[serde(default)]
    pub position: Option<PositionSpec>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum OperatorSpec {
    /// Analytic columns over a complete explicitly bounded history.
    BoundedOver {
        #[schemars(length(min = 1))]
        expressions: Vec<crate::AnalyticExpr>,
        spec: crate::OverSpec,
    },
    /// Final ordering over an explicit finite history domain.
    BoundedOrder {
        #[schemars(length(min = 1))]
        by: Vec<crate::SortKey>,
        #[serde(deserialize_with = "required_order_fetch")]
        #[schemars(with = "OrderFetchSchema")]
        fetch: Option<u64>,
        spec: crate::SortSpec,
    },
    /// Final DISTINCT over an explicit finite history domain.
    Distinct {
        columns: Vec<String>,
        spec: crate::DistinctSpec,
    },
    Expression {
        #[serde(default)]
        expression: String,
        #[serde(default)]
        select: Vec<String>,
        #[serde(default)]
        filter: Option<String>,
        #[serde(default)]
        udfs: Vec<UdfReference>,
    },
    Sql {
        query: String,
        aliases: Vec<String>,
        #[serde(default)]
        udfs: Vec<UdfReference>,
        #[serde(default, skip_serializing_if = "SqlAggregateOutputMode::is_snapshot")]
        aggregate_output: SqlAggregateOutputMode,
    },
    /// Complete-relation replacement SQL for stream graphs.
    SnapshotSql {
        query: String,
        aliases: Vec<String>,
        #[serde(default)]
        udfs: Vec<UdfReference>,
    },
    /// Version-aligned complete-relation SQL for stream graphs.
    AlignedSnapshotSql {
        query: String,
        aliases: Vec<String>,
        #[serde(default)]
        udfs: Vec<UdfReference>,
    },
    /// Same-schema multi-input forwarding for stream graphs.
    Union,
    /// Stateful event-time aggregation for stream graphs.
    Window { spec: WindowSpec },
    /// Native row-window lag/delta over partitioned event-time rows.
    Rolling { spec: RollingSpec },
    /// Native complete-group cross-section statistics over event-time groups.
    CrossSection { spec: CrossSectionSpec },
    /// Bounded two-input event-time inner Join for stream graphs.
    StreamJoin { spec: StreamJoinSpec },
    /// Bounded backward ASOF with left-preserving final append-only output.
    StreamAsofJoin { spec: StreamAsofJoinSpec },
    External {
        provider: String,
        name: String,
        version: String,
        #[serde(default)]
        options: JsonMap,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PortSpec {
    pub name: String,
    pub kind: BatchKind,
    #[serde(default = "default_true")]
    pub required: bool,
    #[serde(default)]
    pub schema: Vec<ArrowFieldSpec>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArrowFieldSpec {
    pub name: String,
    pub data_type: String,
    #[serde(default = "default_true")]
    pub nullable: bool,
}

impl ArrowFieldSpec {
    /// Converts a portable declaration into an exact Arrow field.
    ///
    /// # Errors
    /// Returns an invalid argument error when the declared type is outside the
    /// portable project schema vocabulary.
    pub fn to_arrow_field(&self) -> Result<Field> {
        field_from_spec(self)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EdgeSpec {
    pub source_node: String,
    #[serde(default = "default_output")]
    pub source_port: String,
    pub target_node: String,
    #[serde(default = "default_input")]
    pub target_port: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PositionSpec {
    #[serde(deserialize_with = "deserialize_finite")]
    pub x: f64,
    #[serde(deserialize_with = "deserialize_finite")]
    pub y: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DataSourceSpec {
    pub id: String,
    pub input: String,
    pub format: String,
    pub data: Value,
}

/// A data-only source binding to one registered connector.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectSourceBinding {
    /// External graph input this binding feeds.
    pub binding: String,
    /// Exact registered connector identity.
    pub connector: ConnectorRef,
    /// Optional exact wire-format identity.
    #[serde(default)]
    pub format: Option<FormatRef>,
    /// Bounded non-secret connector options.
    #[serde(default)]
    pub options: JsonMap,
    /// Named secret references resolved only when the connector opens.
    #[serde(default)]
    pub secrets: BTreeMap<String, SecretReference>,
    /// Optional event-time watermark policy.
    #[serde(default)]
    pub watermark: Option<ProjectWatermarkPolicy>,
    /// Optional exact Arrow schema.
    #[serde(default)]
    pub schema: Vec<ArrowFieldSpec>,
}

/// Read-only source binding and ingress limits from a validated stream project.
pub struct CompiledProjectSource<'a> {
    binding: &'a ProjectSourceBinding,
    capabilities: &'a SourceCapabilities,
}

impl<'a> CompiledProjectSource<'a> {
    /// The binding validated by project compilation.
    pub const fn binding(&self) -> &'a ProjectSourceBinding {
        self.binding
    }

    /// The source capabilities used when validating runtime ingress.
    pub const fn capabilities(&self) -> &'a SourceCapabilities {
        self.capabilities
    }
}

/// A data-only sink binding to one registered connector.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectSinkBinding {
    /// External graph output this binding drains.
    pub binding: String,
    /// Exact registered connector identity.
    pub connector: ConnectorRef,
    /// Optional exact wire-format identity.
    #[serde(default)]
    pub format: Option<FormatRef>,
    /// Bounded non-secret connector options.
    #[serde(default)]
    pub options: JsonMap,
    /// Named secret references resolved only when the connector opens.
    #[serde(default)]
    pub secrets: BTreeMap<String, SecretReference>,
    /// Requested delivery guarantee for this output.
    pub delivery: DeliveryRequest,
}

/// Exact identity of a connector implementation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConnectorRef {
    pub provider: String,
    pub name: String,
    pub version: String,
}

/// Exact identity of a registered format codec.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FormatRef {
    pub name: String,
    pub version: String,
}

/// Requested delivery guarantee for one project output.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryRequest {
    BestEffort,
    AtLeastOnce,
    ExactlyOnce,
}

/// Event-time policy carried by one project source binding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "policy", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProjectWatermarkPolicy {
    SourceProvided,
    BoundedOutOfOrderness {
        column: String,
        delay_ms: u64,
        #[serde(default)]
        emit_interval_ms: u64,
        #[serde(default)]
        idle_timeout_ms: Option<u64>,
    },
    Disabled,
}

/// Managed state location and checkpoint retention for stream projects.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct StateConfig {
    pub root: String,
    pub retention: usize,
}

impl Default for StateConfig {
    fn default() -> Self {
        Self {
            root: ".calc-flow-state".into(),
            retention: 3,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct RunOptions {
    pub max_input_bytes: usize,
    pub max_rows: usize,
    pub timeout_seconds: u64,
    pub memory_limit_mb: usize,
    pub output_rows: usize,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            max_input_bytes: MAX_INPUT_BYTES,
            max_rows: MAX_ROWS,
            timeout_seconds: MAX_TIMEOUT_SECONDS,
            memory_limit_mb: 512,
            output_rows: 1_000,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ValidationIssue {
    pub path: String,
    pub code: String,
    pub message: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ValidationReport {
    pub valid: bool,
    pub issues: Vec<ValidationIssue>,
    pub fingerprint: Option<String>,
}

/// Generates the single canonical JSON Schema for project format v3.
///
/// # Errors
///
/// Returns [`CalcFlowError::Format`] if the generated schema cannot be encoded.
pub fn project_json_schema() -> Result<Value> {
    let mut value =
        serde_json::to_value(schema_for!(ProjectSpec)).map_err(|error| CalcFlowError::Format {
            message: error.to_string(),
        })?;
    value["title"] = Value::String("Calc Flow Project V3".into());
    value["properties"]["format_version"] = json!({
        "const": PROJECT_FORMAT_VERSION,
        "type": "integer"
    });
    Ok(crate::json::sort_value(&value))
}

/// Validates both deserialized and directly constructed project models.
pub fn validate_project(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
) -> ValidationReport {
    let mut issues = semantic_issues(project, providers, udfs, CompileMode::Batch);
    if issues.is_empty() {
        issues.extend(finite_registry_required(project));
    }
    if !issues.is_empty() {
        return ValidationReport {
            valid: false,
            issues,
            fingerprint: None,
        };
    }
    let mut issues = Vec::new();
    let mut fingerprint = None;
    match build_project(project, providers, udfs) {
        Ok((plan, native_issues)) => {
            issues.extend(native_issues);
            if let Some(plan) = plan {
                validate_source_coverage(
                    project,
                    plan.external_inputs().keys().map(String::as_str),
                    CompileMode::Batch,
                    &mut issues,
                );
                fingerprint = issues.is_empty().then(|| plan.fingerprint().into());
            }
        }
        Err(error) => issues.push(issue(
            graph_error_path(project, &error),
            "graph_compile",
            error.to_string(),
        )),
    }
    ValidationReport {
        valid: issues.is_empty(),
        issues,
        fingerprint,
    }
}

/// Compiles a strict, data-only project through the public pipeline builder.
///
/// # Errors
///
/// Returns a stable validation error or the underlying graph compilation
/// failure. No executable value is read from project configuration.
pub fn compile_project(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
) -> Result<BatchExecutionPlan> {
    let issues = semantic_issues(project, providers, udfs, CompileMode::Batch);
    if let Some(first) = issues.first() {
        return Err(validation_error(first));
    }
    if let Some(issue) = finite_registry_required(project) {
        return Err(validation_error(&issue));
    }
    let plan = validated_project_builder(project, providers, CompileMode::Batch)?
        .compile_batch(udfs)?
        .with_static_input_specs(project.static_inputs.clone())?;
    let mut coverage = Vec::new();
    validate_source_coverage(
        project,
        plan.external_inputs().keys().map(String::as_str),
        CompileMode::Batch,
        &mut coverage,
    );
    if let Some(first) = coverage.first() {
        return Err(validation_error(first));
    }
    Ok(plan)
}

fn finite_registry_required(project: &ProjectSpec) -> Option<ValidationIssue> {
    let path = if !project.sources.is_empty() {
        "sources"
    } else if !project.sinks.is_empty() {
        "sinks"
    } else {
        return None;
    };
    Some(issue(
        path,
        "finite_registry_required",
        "batch connector bindings require compile_batch_connector_project and a connector registry",
    ))
}

/// Compiles a strict, data-only project into a continuous stream plan.
///
/// # Errors
///
/// Returns a stable validation error or the underlying stream graph
/// compilation failure. External operators must provide a stream factory.
pub fn compile_stream_project(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
    connectors: &ConnectorRegistrySnapshot,
    requirements: &StreamRequirements,
) -> Result<StreamExecutionPlan> {
    compile_bound_stream_project(project, providers, udfs, connectors, requirements, false)
}

/// Compiles a stream project whose outputs drain to host result sinks.
///
/// The project owns every dynamic source. The runner must supply one or
/// more ordinary sinks for every output.
///
/// # Errors
/// Rejects incomplete source bindings, explicit project sinks, and invalid
/// graph, format, or connector declarations.
#[doc(hidden)]
pub fn compile_stream_connector_results(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
    connectors: &ConnectorRegistrySnapshot,
) -> Result<StreamExecutionPlan> {
    if project.sources.is_empty() || !project.sinks.is_empty() {
        return Err(CalcFlowError::InvalidArgument {
            field: "bindings".into(),
            message: "connector results require project sources and host result sinks".into(),
        });
    }
    compile_bound_stream_project(
        project,
        providers,
        udfs,
        connectors,
        &StreamRequirements::default(),
        true,
    )
}

fn compile_bound_stream_project(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
    connectors: &ConnectorRegistrySnapshot,
    requirements: &StreamRequirements,
    result_sinks: bool,
) -> Result<StreamExecutionPlan> {
    let issues = semantic_issues(project, providers, udfs, CompileMode::Stream);
    if let Some(first) = issues.first() {
        return Err(validation_error(first));
    }
    let requirements = project_stream_requirements(project, requirements)?;
    let plan = validated_project_builder(project, providers, CompileMode::Stream)?
        .compile_stream(udfs, &requirements)?
        .with_static_input_specs(project.static_inputs.clone())?;
    bind_stream_project_connectors(project, connectors, &requirements, plan, result_sinks)
}

fn bind_stream_project_connectors(
    project: &ProjectSpec,
    connectors: &ConnectorRegistrySnapshot,
    requirements: &StreamRequirements,
    plan: StreamExecutionPlan,
    result_sinks: bool,
) -> Result<StreamExecutionPlan> {
    let mut coverage = Vec::new();
    validate_source_coverage(
        project,
        plan.source_binding_ids(),
        CompileMode::Stream,
        &mut coverage,
    );
    if !result_sinks {
        validate_sink_coverage(project, plan.sink_binding_ids(), &mut coverage);
    }
    if let Some(first) = coverage.first() {
        return Err(validation_error(first));
    }
    let connector_issues = validate_project_connectors(project, connectors, requirements, &plan);
    if let Some(first) = connector_issues.first() {
        return Err(validation_error(first));
    }
    let project_json = serde_json::to_value(project).map_err(|error| CalcFlowError::Format {
        message: error.to_string(),
    })?;
    let project_fingerprint = crate::canonical_json(&project_json)?;
    let (sources, sinks) = build_project_runtime_bindings(project, connectors, &plan)?;
    Ok(plan
        .with_project_fingerprint(&project_fingerprint)
        .with_project_bindings(sources, sinks))
}

fn project_stream_requirements(
    project: &ProjectSpec,
    supplied: &StreamRequirements,
) -> Result<StreamRequirements> {
    let mut delivery = BTreeMap::new();
    for (index, sink) in project.sinks.iter().enumerate() {
        let guarantee = match sink.delivery {
            DeliveryRequest::BestEffort => DeliveryGuarantee::BestEffort,
            DeliveryRequest::AtLeastOnce => DeliveryGuarantee::AtLeastOnce,
            DeliveryRequest::ExactlyOnce => DeliveryGuarantee::ExactlyOnce,
        };
        if delivery.insert(sink.binding.clone(), guarantee).is_some() {
            return Err(CalcFlowError::InvalidArgument {
                field: format!("sinks[{index}].binding"),
                message: "sink bindings must be unique".into(),
            });
        }
    }
    for (output, requested) in &supplied.delivery {
        match delivery.get(output) {
            Some(project_request) if project_request == requested => {}
            Some(_) => {
                return Err(CalcFlowError::InvalidArgument {
                    field: format!("sinks.{output}.delivery"),
                    message: "project sink delivery disagrees with the compile requirement".into(),
                });
            }
            None => {
                return Err(CalcFlowError::InvalidArgument {
                    field: format!("requirements.delivery.{output}"),
                    message: "delivery requirement names an unbound project output".into(),
                });
            }
        }
    }
    Ok(StreamRequirements { delivery })
}

/// Compiles only the graph portion of a stream-mode project.
///
/// This preserves the public A6 host-provided source/sink workflow. Project-v3
/// connector documents must use [`compile_stream_project`] so connector,
/// secret, format, and delivery preflight cannot be bypassed.
///
/// # Errors
///
/// Returns a stable validation or graph compilation error. Connector bindings
/// are rejected because this entry point leaves source and sink ownership to
/// the host runtime.
#[doc(hidden)]
pub fn compile_stream_project_graph(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
    requirements: &StreamRequirements,
) -> Result<StreamExecutionPlan> {
    let issues = semantic_issues(project, providers, udfs, CompileMode::Stream);
    if let Some(first) = issues.first() {
        return Err(validation_error(first));
    }
    if !project.sources.is_empty() || !project.sinks.is_empty() {
        return Err(CalcFlowError::InvalidArgument {
            field: "sources".into(),
            message: "host-provided stream compilation rejects connector bindings".into(),
        });
    }
    validated_project_builder(project, providers, CompileMode::Stream)?
        .compile_stream(udfs, requirements)?
        .with_static_input_specs(project.static_inputs.clone())
}

fn validate_project_connectors(
    project: &ProjectSpec,
    connectors: &ConnectorRegistrySnapshot,
    requirements: &StreamRequirements,
    plan: &StreamExecutionPlan,
) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();
    let row_local =
        project.graph.update_semantics.is_legacy() && plan.has_only_row_local_expressions();
    for (index, binding) in project.sources.iter().enumerate() {
        let base = format!("sources[{index}]");
        let Some(identity) = connector_identity(&binding.connector, &base, &mut issues) else {
            continue;
        };
        let factory = match connectors.resolve_source(&identity) {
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
            factory.validate_project_source(
                binding,
                row_local && binding.watermark == Some(ProjectWatermarkPolicy::Disabled),
            ),
            binding.format.as_ref(),
            &binding.secrets,
            connectors,
            &mut issues,
        );
    }
    for (index, binding) in project.sinks.iter().enumerate() {
        let base = format!("sinks[{index}]");
        let Some(identity) = connector_identity(&binding.connector, &base, &mut issues) else {
            continue;
        };
        let factory = match connectors.resolve_sink(&identity) {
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
            factory.validate(&binding.options),
            binding.format.as_ref(),
            &binding.secrets,
            connectors,
            &mut issues,
        );
    }
    validate_stream_join_watermarks(project, connectors, plan, &mut issues);
    validate_project_delivery(project, connectors, requirements, plan, &mut issues);
    issues
}

fn validate_stream_join_watermarks(
    project: &ProjectSpec,
    connectors: &ConnectorRegistrySnapshot,
    plan: &StreamExecutionPlan,
    issues: &mut Vec<ValidationIssue>,
) {
    for node in &project.graph.nodes {
        if !matches!(
            node.operator,
            OperatorSpec::StreamJoin { .. } | OperatorSpec::StreamAsofJoin { .. }
        ) {
            continue;
        }
        for binding_id in plan.reachable_source_binding_ids_for_operator(&node.id) {
            let Some((source_index, binding)) = project
                .sources
                .iter()
                .enumerate()
                .find(|(_, binding)| binding.binding == binding_id)
            else {
                continue;
            };
            let has_progress = match binding.watermark {
                Some(ProjectWatermarkPolicy::Disabled) => false,
                Some(
                    ProjectWatermarkPolicy::SourceProvided
                    | ProjectWatermarkPolicy::BoundedOutOfOrderness { .. },
                ) => true,
                None => ConnectorIdentity::new(
                    &binding.connector.provider,
                    &binding.connector.name,
                    &binding.connector.version,
                )
                .ok()
                .and_then(|identity| connectors.resolve_source(&identity).ok())
                .and_then(|factory| factory.capabilities(&binding.options).ok())
                .is_some_and(|capabilities| {
                    capabilities.watermark == crate::WatermarkSupport::Native
                }),
            };
            if !has_progress {
                issues.push(issue(
                    format!("sources[{source_index}].watermark"),
                    "watermark_required",
                    format!(
                        "source binding {binding_id:?} reaches stream Join {:?} and must provide watermark progress",
                        node.id
                    ),
                ));
            }
        }
    }
}

// Delivery validation is an exhaustive capability cross-product whose issues
// must be accumulated deterministically in sink order.
// #lizard forgives
fn validate_project_delivery(
    project: &ProjectSpec,
    connectors: &ConnectorRegistrySnapshot,
    requirements: &StreamRequirements,
    plan: &StreamExecutionPlan,
    issues: &mut Vec<ValidationIssue>,
) {
    for (sink_index, binding) in project.sinks.iter().enumerate() {
        let requested = match binding.delivery {
            DeliveryRequest::BestEffort => DeliveryGuarantee::BestEffort,
            DeliveryRequest::AtLeastOnce => DeliveryGuarantee::AtLeastOnce,
            DeliveryRequest::ExactlyOnce => DeliveryGuarantee::ExactlyOnce,
        };
        if let Some(requirement) = requirements.delivery.get(&binding.binding)
            && *requirement != requested
        {
            issues.push(issue(
                format!("sinks[{sink_index}].delivery"),
                "delivery_mismatch",
                "project sink delivery disagrees with the compile requirement",
            ));
            continue;
        }
        let mut participants = Vec::new();
        let reachable_sources = plan.reachable_source_binding_ids(&binding.binding);
        for (source_index, source) in project.sources.iter().enumerate() {
            if !reachable_sources.contains(source.binding.as_str()) {
                continue;
            }
            let Ok(identity) = ConnectorIdentity::new(
                &source.connector.provider,
                &source.connector.name,
                &source.connector.version,
            ) else {
                continue;
            };
            if let Ok(factory) = connectors.resolve_source(&identity)
                && let Ok(capabilities) = factory.capabilities(&source.options)
            {
                if let Err(error) = factory.validate_source_delivery(&source.options, requested) {
                    issues.push(issue(
                        format!("sinks[{sink_index}].delivery"),
                        "unsupported_delivery",
                        format!("sources[{source_index}]: {error}"),
                    ));
                }
                participants.push(DeliveryParticipant {
                    path: format!("sources[{source_index}]"),
                    role: ParticipantRole::Source,
                    capabilities,
                });
            }
        }
        let Ok(identity) = ConnectorIdentity::new(
            &binding.connector.provider,
            &binding.connector.name,
            &binding.connector.version,
        ) else {
            continue;
        };
        if let Ok(factory) = connectors.resolve_sink(&identity)
            && let Ok(capabilities) = factory.capabilities(&binding.options)
        {
            participants.push(DeliveryParticipant {
                path: format!("sinks[{sink_index}]"),
                role: ParticipantRole::Sink,
                capabilities,
            });
        }
        if let Err(error) = validate_delivery_guarantee(requested, &participants) {
            issues.push(issue(
                format!("sinks[{sink_index}].delivery"),
                "unsupported_delivery",
                error.to_string(),
            ));
        }
    }
}

fn connector_identity(
    reference: &ConnectorRef,
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) -> Option<ConnectorIdentity> {
    match ConnectorIdentity::new(&reference.provider, &reference.name, &reference.version) {
        Ok(identity) => Some(identity),
        Err(error) => {
            issues.push(issue(
                format!("{base}.connector"),
                "invalid_connector",
                error.to_string(),
            ));
            None
        }
    }
}

// Connector config validation intentionally accumulates independent option,
// format, and secret errors rather than returning only the first failure.
// #lizard forgives
fn validate_project_connector_config(
    base: &str,
    descriptor: &crate::ConnectorDescriptor,
    option_validation: Result<()>,
    format: Option<&FormatRef>,
    secrets: &BTreeMap<String, SecretReference>,
    connectors: &ConnectorRegistrySnapshot,
    issues: &mut Vec<ValidationIssue>,
) {
    if let Err(error) = option_validation {
        issues.push(issue(
            format!("{base}.options"),
            "invalid_connector_options",
            error.to_string(),
        ));
    }
    for slot in secrets.keys() {
        if !descriptor.secret_slots.contains(slot) {
            issues.push(issue(
                format!("{base}.secrets.{slot}"),
                "unknown_secret_slot",
                "connector does not declare this secret slot",
            ));
        }
    }
    for slot in &descriptor.required_secret_slots {
        if !secrets.contains_key(slot) {
            issues.push(issue(
                format!("{base}.secrets.{slot}"),
                "missing_secret_slot",
                "connector requires this secret reference",
            ));
        }
    }
    let Some(format) = format else {
        return;
    };
    let identity = match FormatIdentity::new(&format.name, &format.version) {
        Ok(identity) => identity,
        Err(error) => {
            issues.push(issue(
                format!("{base}.format"),
                "invalid_format",
                error.to_string(),
            ));
            return;
        }
    };
    if let Err(error) = connectors.resolve_format(&identity) {
        issues.push(issue(
            format!("{base}.format"),
            "missing_format",
            error.to_string(),
        ));
    } else if !descriptor.formats.contains(&identity) {
        issues.push(issue(
            format!("{base}.format"),
            "unsupported_format",
            "connector does not support this registered format",
        ));
    }
}

type RuntimeProjectBindings = (
    BTreeMap<String, RuntimeSourceBinding>,
    BTreeMap<String, Vec<RuntimeSinkBinding>>,
);

fn build_project_runtime_bindings(
    project: &ProjectSpec,
    connectors: &ConnectorRegistrySnapshot,
    plan: &StreamExecutionPlan,
) -> Result<RuntimeProjectBindings> {
    let RuntimeSpec::Stream(options) = &project.runtime else {
        return Err(CalcFlowError::InvalidArgument {
            field: "runtime.mode".into(),
            message: "connector bindings require stream mode".into(),
        });
    };
    Ok((
        build_project_runtime_sources(project, connectors, options, plan)?,
        build_project_runtime_sinks(project, connectors)?,
    ))
}

// Window fingerprints already include the historical Unknown value for
// deferred sources. Only request a proof for paths requiring a global cut.
fn global_inputs<'a>(project: &ProjectSpec, plan: &'a StreamExecutionPlan) -> BTreeSet<&'a str> {
    project
        .graph
        .nodes
        .iter()
        .filter(|node| match &node.operator {
            OperatorSpec::BoundedOrder { spec, .. } => {
                matches!(spec.history(), crate::SortHistory::BoundedSource)
            }
            OperatorSpec::Distinct { spec, .. } => {
                matches!(spec.history(), crate::DistinctHistory::BoundedSource)
            }
            _ => false,
        })
        .flat_map(|node| plan.reachable_source_binding_ids_for_operator(&node.id))
        .collect()
}

fn build_project_runtime_sources(
    project: &ProjectSpec,
    connectors: &ConnectorRegistrySnapshot,
    options: &StreamRunOptions,
    plan: &StreamExecutionPlan,
) -> Result<BTreeMap<String, RuntimeSourceBinding>> {
    let global = global_inputs(project, plan);
    let mut sources = BTreeMap::new();
    for binding in &project.sources {
        let identity = ConnectorIdentity::new(
            &binding.connector.provider,
            &binding.connector.name,
            &binding.connector.version,
        )?;
        let factory = connectors.resolve_source(&identity)?;
        let capabilities = source_capabilities(factory.as_ref(), binding, options)?;
        let require_natural_eof = global.contains(binding.binding.as_str());
        let source = DeferredProjectSource {
            boundedness: if require_natural_eof {
                factory.project_source_boundedness(binding)?
            } else {
                SourceBoundedness::Unknown
            },
            managed: factory.requires_managed_checkpoints(&binding.options),
            coordination: Arc::default(),
            factory,
            binding: binding.clone(),
            secrets: ProjectBindingSecretResolver::new(
                binding.secrets.clone(),
                connectors.registered_secret_resolver(),
            ),
            capabilities,
            inner: None,
        };
        let mut runtime_binding = RuntimeSourceBinding::new(source);
        if require_natural_eof {
            runtime_binding.require_natural_eof();
        }
        if let Some(policy) = &binding.watermark {
            runtime_binding =
                runtime_binding.with_watermark_policy(runtime_watermark_policy(policy));
        }
        sources.insert(binding.binding.clone(), runtime_binding);
    }
    Ok(sources)
}

// Runtime sink construction keeps identity, factory, delivery, format, and
// secret binding checks in one fail-closed conversion boundary.
// #lizard forgives
fn build_project_runtime_sinks(
    project: &ProjectSpec,
    connectors: &ConnectorRegistrySnapshot,
) -> Result<BTreeMap<String, Vec<RuntimeSinkBinding>>> {
    let mut sinks = BTreeMap::<String, Vec<RuntimeSinkBinding>>::new();
    for (index, binding) in project.sinks.iter().enumerate() {
        let identity = ConnectorIdentity::new(
            &binding.connector.provider,
            &binding.connector.name,
            &binding.connector.version,
        )?;
        let factory = connectors.resolve_sink(&identity)?;
        let sink_id = format!("{}-{index}", binding.binding);
        let secrets = ProjectBindingSecretResolver::new(
            binding.secrets.clone(),
            connectors.registered_secret_resolver(),
        );
        let transaction = factory.capabilities(&binding.options)?.transaction;
        let runtime_binding = match (binding.delivery, transaction) {
            (
                DeliveryRequest::BestEffort | DeliveryRequest::AtLeastOnce,
                TransactionSupport::None,
            ) => RuntimeSinkBinding::ordinary(
                &sink_id,
                DeferredProjectSink {
                    factory,
                    options: binding.options.clone(),
                    secrets,
                    inner: None,
                },
            )?,
            (_, TransactionSupport::PreCommitCommit) => RuntimeSinkBinding::transactional(
                &sink_id,
                DeferredProjectTransactionalSink {
                    lineage: None,
                    factory,
                    options: binding.options.clone(),
                    secrets,
                    inner: None,
                },
            )?,
            (_, TransactionSupport::LedgerIdempotent) => RuntimeSinkBinding::epoch_idempotent(
                &sink_id,
                DeferredProjectTransactionalSink {
                    lineage: None,
                    factory,
                    options: binding.options.clone(),
                    secrets,
                    inner: None,
                },
                "connector-ledger",
                RetentionClass::Unbounded,
            )?,
            (_, TransactionSupport::RetryDeduplicated) => RuntimeSinkBinding::epoch_idempotent(
                &sink_id,
                DeferredProjectTransactionalSink {
                    lineage: None,
                    factory,
                    options: binding.options.clone(),
                    secrets,
                    inner: None,
                },
                "connector-retry-deduplicated",
                RetentionClass::Bounded,
            )?,
            (DeliveryRequest::ExactlyOnce, TransactionSupport::None) => {
                return Err(CalcFlowError::Compile {
                    message: format!(
                        "sink {:?} requests exactly-once but its connector has no transaction support",
                        binding.binding
                    ),
                });
            }
        };
        sinks
            .entry(binding.binding.clone())
            .or_default()
            .push(runtime_binding);
    }
    Ok(sinks)
}

fn source_capabilities(
    factory: &dyn ConnectorSourceFactory,
    binding: &ProjectSourceBinding,
    options: &StreamRunOptions,
) -> Result<SourceCapabilities> {
    let schema = if binding.schema.is_empty() {
        SourceSchema::DynamicOrUnknown
    } else {
        let fields = binding
            .schema
            .iter()
            .map(|field| {
                arrow_field(field).ok_or_else(|| CalcFlowError::InvalidArgument {
                    field: "sources.schema.data_type".into(),
                    message: format!("unsupported Arrow type {:?}", field.data_type),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        SourceSchema::Exact(Arc::new(datafusion::arrow::datatypes::Schema::new(fields)))
    };
    let capabilities = factory.capabilities(&binding.options)?;
    Ok(SourceCapabilities {
        replay_positioning: capabilities.replay_positioning(),
        delivery: capabilities.source_delivery(),
        max_batch_rows: options.max_batch_rows,
        max_batch_bytes: options.max_batch_bytes,
        schema,
        native_watermarks: capabilities.native_watermarks(),
    })
}

fn runtime_watermark_policy(policy: &ProjectWatermarkPolicy) -> WatermarkPolicy {
    match policy {
        ProjectWatermarkPolicy::SourceProvided => WatermarkPolicy::SourceProvided,
        ProjectWatermarkPolicy::BoundedOutOfOrderness {
            column,
            delay_ms,
            emit_interval_ms,
            idle_timeout_ms,
        } => WatermarkPolicy::BoundedOutOfOrderness {
            event_time_column: column.clone(),
            max_out_of_orderness: Duration::from_millis(*delay_ms),
            emit_interval: Duration::from_millis(*emit_interval_ms),
            idle_timeout: idle_timeout_ms.map(Duration::from_millis),
        },
        ProjectWatermarkPolicy::Disabled => WatermarkPolicy::Disabled { idle_timeout: None },
    }
}

struct ProjectBindingSecretResolver {
    references: BTreeMap<String, SecretReference>,
    registered: Option<Arc<dyn SecretResolver>>,
}

impl ProjectBindingSecretResolver {
    fn new(
        references: BTreeMap<String, SecretReference>,
        registered: Option<Arc<dyn SecretResolver>>,
    ) -> Self {
        Self {
            references,
            registered,
        }
    }
}

impl SecretResolver for ProjectBindingSecretResolver {
    fn has_reference(&self, requested: &SecretReference) -> Option<bool> {
        Some(self.references.contains_key(&requested.key))
    }

    fn resolve(&self, requested: &SecretReference) -> Result<SecretHandle> {
        let reference =
            self.references
                .get(&requested.key)
                .ok_or_else(|| CalcFlowError::NotFound {
                    resource: "connector secret slot".into(),
                    key: requested.key.clone(),
                })?;
        match reference.resolver {
            SecretResolverKind::Environment => std::env::var(&reference.key)
                .map(|value| SecretHandle::from_bytes(value.as_bytes()))
                .map_err(|_| CalcFlowError::NotFound {
                    resource: "secret".into(),
                    key: reference.key.clone(),
                }),
            SecretResolverKind::File => std::fs::read(&reference.key)
                .map(|value| SecretHandle::from_bytes(&value))
                .map_err(|source| CalcFlowError::Io {
                    path: reference.key.clone(),
                    source,
                }),
            SecretResolverKind::Registered => self
                .registered
                .as_deref()
                .ok_or_else(|| CalcFlowError::NotFound {
                    resource: "registered secret resolver".into(),
                    key: reference.key.clone(),
                })?
                .resolve(reference),
        }
    }
}

// The runner samples both handles before opening connector resources. Publish
// them together only after open succeeds, independently of storage requirements.
#[derive(Default)]
struct DeferredCoordination(OnceLock<SourceHandles>);

struct SourceHandles {
    gate: Option<Arc<dyn crate::SourceCheckpointGate>>,
    ack: Option<Arc<dyn DurableCursorAcknowledger>>,
}

impl DeferredCoordination {
    fn handles(&self) -> Result<&SourceHandles> {
        self.0.get().ok_or_else(|| CalcFlowError::Internal {
            message: "project source checkpoint handles are not initialized".into(),
        })
    }
}

#[async_trait]
impl DurableCursorAcknowledger for DeferredCoordination {
    async fn acknowledge(&self, cursor: &Cursor) -> Result<()> {
        if let Some(ack) = &self.handles()?.ack {
            ack.acknowledge(cursor).await?;
        }
        Ok(())
    }
}

#[async_trait]
impl crate::SourceCheckpointGate for DeferredCoordination {
    async fn wait_ready(&self) -> Result<()> {
        if let Some(gate) = &self.handles()?.gate {
            gate.wait_ready().await?;
        }
        Ok(())
    }

    fn accepts_cursor(&self, cursor: &Cursor) -> bool {
        self.0.get().is_some_and(|handles| {
            handles
                .gate
                .as_ref()
                .is_none_or(|gate| gate.accepts_cursor(cursor))
        })
    }
}

struct DeferredProjectSource {
    boundedness: SourceBoundedness,
    coordination: Arc<DeferredCoordination>,
    managed: bool,
    factory: Arc<dyn ConnectorSourceFactory>,
    binding: ProjectSourceBinding,
    secrets: ProjectBindingSecretResolver,
    capabilities: SourceCapabilities,
    inner: Option<Box<dyn StreamSource>>,
}

#[async_trait]
impl StreamSource for DeferredProjectSource {
    fn boundedness(&self) -> SourceBoundedness {
        self.boundedness
    }

    fn capabilities(&self) -> SourceCapabilities {
        self.capabilities.clone()
    }

    fn requires_managed_checkpoints(&self) -> bool {
        self.managed
    }

    fn durable_cursor_acknowledger(&self) -> Option<Arc<dyn DurableCursorAcknowledger>> {
        Some(self.coordination.clone())
    }

    fn checkpoint_gate(&self) -> Option<Arc<dyn crate::SourceCheckpointGate>> {
        Some(self.coordination.clone())
    }

    async fn recover_terminal_ack(&mut self, cursor: &Cursor) -> Result<()> {
        if !self.managed {
            return Ok(());
        }
        let project = CompiledProjectSource {
            binding: &self.binding,
            capabilities: &self.capabilities,
        };
        self.factory
            .open_compiled_project_source(project, &self.secrets)
            .await?
            .recover_terminal_ack(cursor)
            .await
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        let project = CompiledProjectSource {
            binding: &self.binding,
            capabilities: &self.capabilities,
        };
        let mut source = self
            .factory
            .open_compiled_project_source(project, &self.secrets)
            .await?;
        if let Err(error) = source.open(cursor).await {
            let _cleanup = source.close().await;
            return Err(error);
        }
        if self.boundedness != SourceBoundedness::Unknown
            && source.boundedness() != self.boundedness
        {
            let _cleanup = source.close().await;
            return Err(CalcFlowError::InvalidArgument {
                field: format!("stream.inputs.{}.boundedness", self.binding.binding),
                message: "opened project source did not confirm its declared boundedness".into(),
            });
        }
        let handles = SourceHandles {
            ack: source.durable_cursor_acknowledger(),
            gate: source.checkpoint_gate(),
        };
        if self.managed && handles.ack.is_none() {
            let _cleanup = source.close().await;
            return Err(CalcFlowError::InvalidArgument {
                field: "sources".into(),
                message: "managed project source did not supply an acknowledgement handle".into(),
            });
        }
        if self.coordination.0.set(handles).is_err() {
            let _cleanup = source.close().await;
            return Err(CalcFlowError::Internal {
                message: "project source checkpoint handles were initialized twice".into(),
            });
        }
        self.inner = Some(source);
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        self.inner
            .as_mut()
            .ok_or_else(|| CalcFlowError::Internal {
                message: "project source was polled before open".into(),
            })?
            .next()
            .await
    }

    async fn close(&mut self) -> Result<()> {
        match self.inner.as_mut() {
            Some(source) => source.close().await,
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod deferred_source_tests {
    use super::*;
    use std::sync::{
        Weak,
        atomic::{AtomicBool, Ordering},
    };

    struct ConnectingFactory {
        closed: Weak<AtomicBool>,
        block_open: bool,
    }

    #[async_trait]
    impl ConnectorSourceFactory for ConnectingFactory {
        fn descriptor(&self) -> &crate::ConnectorDescriptor {
            unreachable!("the test wraps an already validated factory")
        }

        async fn open(&self, _: &JsonMap, _: &dyn SecretResolver) -> Result<Box<dyn StreamSource>> {
            Ok(Box::new(ConnectingSource(Arc::new(ConnectionHandle {
                closed: self.closed.upgrade().unwrap(),
                block_open: self.block_open,
            }))))
        }
    }

    struct ConnectionHandle {
        closed: Arc<AtomicBool>,
        block_open: bool,
    }

    #[async_trait]
    impl DurableCursorAcknowledger for ConnectionHandle {
        async fn acknowledge(&self, _: &Cursor) -> Result<()> {
            Ok(())
        }
    }

    struct ConnectingSource(Arc<ConnectionHandle>);

    #[async_trait]
    impl StreamSource for ConnectingSource {
        fn capabilities(&self) -> SourceCapabilities {
            unreachable!("the wrapper owns preflight capabilities")
        }

        fn durable_cursor_acknowledger(&self) -> Option<Arc<dyn DurableCursorAcknowledger>> {
            Some(self.0.clone())
        }

        async fn open(&mut self, _: Option<Cursor>) -> Result<()> {
            if self.0.block_open {
                std::future::pending().await
            } else {
                Ok(())
            }
        }

        async fn next(&mut self) -> Result<Option<SourceEvent>> {
            unreachable!("a cancelled source does not poll")
        }

        async fn close(&mut self) -> Result<()> {
            self.0.closed.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    fn deferred_source(connection: &Arc<AtomicBool>, block_open: bool) -> DeferredProjectSource {
        DeferredProjectSource {
            boundedness: SourceBoundedness::Unknown,
            coordination: Arc::default(),
            managed: true,
            factory: Arc::new(ConnectingFactory {
                closed: Arc::downgrade(connection),
                block_open,
            }),
            binding: serde_json::from_value(json!({
                "binding": "input",
                "connector": {"provider": "test", "name": "connecting", "version": "1"},
            }))
            .unwrap(),
            secrets: ProjectBindingSecretResolver::new(BTreeMap::new(), None),
            capabilities: SourceCapabilities {
                replay_positioning: crate::ReplayPositioning::ExactPauseReportAndSeek,
                delivery: crate::SourceDeliveryCapability::Lossless,
                max_batch_rows: 1,
                max_batch_bytes: 1024,
                schema: SourceSchema::DynamicOrUnknown,
                native_watermarks: crate::NativeWatermarkCapability::NeverEmits,
            },
            inner: None,
        }
    }

    #[tokio::test]
    async fn test_open_closes_a_source_that_does_not_confirm_its_finite_cut() {
        let closed = Arc::new(AtomicBool::new(false));
        let mut source = deferred_source(&closed, false);
        source.boundedness = SourceBoundedness::Bounded;
        let error = source.open(None).await.unwrap_err();
        assert!(error.to_string().contains("boundedness"), "{error}");
        assert!(closed.load(Ordering::SeqCst));
        assert!(source.coordination.0.get().is_none());
        assert!(source.next().await.is_err());
    }

    #[tokio::test]
    async fn cancelled_project_source_open_does_not_retain_the_connection_in_the_durable_handle() {
        let connection = Arc::new(AtomicBool::new(false));
        let mut source = deferred_source(&connection, true);
        let coordinator_handle = source.durable_cursor_acknowledger().unwrap();
        let mut opening = source.open(None);
        assert!(futures::poll!(opening.as_mut()).is_pending());
        assert_eq!(Arc::strong_count(&connection), 2);
        drop(opening);
        source.close().await.unwrap();
        drop(source);
        assert_eq!(Arc::strong_count(&connection), 1);
        drop(coordinator_handle);
    }
}

struct DeferredProjectSink {
    factory: Arc<dyn ConnectorSinkFactory>,
    options: JsonMap,
    secrets: ProjectBindingSecretResolver,
    inner: Option<Box<dyn StreamSink>>,
}

#[async_trait]
impl StreamSink for DeferredProjectSink {
    async fn open(&mut self) -> Result<()> {
        let mut sink = self.factory.open(&self.options, &self.secrets).await?;
        if let Err(error) = sink.open().await {
            let _cleanup = sink.close().await;
            return Err(error);
        }
        self.inner = Some(sink);
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.inner
            .as_mut()
            .ok_or_else(|| CalcFlowError::Internal {
                message: "project sink was written before open".into(),
            })?
            .write(batch)
            .await
    }

    async fn close(&mut self) -> Result<()> {
        match self.inner.as_mut() {
            Some(sink) => sink.close().await,
            None => Ok(()),
        }
    }
}

struct DeferredProjectTransactionalSink {
    lineage: Option<[u8; 16]>,
    factory: Arc<dyn ConnectorSinkFactory>,
    options: JsonMap,
    secrets: ProjectBindingSecretResolver,
    inner: Option<Box<dyn TransactionalStreamSink>>,
}

impl DeferredProjectTransactionalSink {
    fn inner(&mut self) -> Result<&mut Box<dyn TransactionalStreamSink>> {
        self.inner.as_mut().ok_or_else(|| CalcFlowError::Internal {
            message: "project transactional sink was used before open".into(),
        })
    }
}

#[async_trait]
impl TransactionalStreamSink for DeferredProjectTransactionalSink {
    fn set_checkpoint_lineage(&mut self, identity: [u8; 16]) {
        self.lineage = Some(identity);
    }

    async fn open(&mut self) -> Result<()> {
        let mut sink = self
            .factory
            .open_transactional(&self.options, &self.secrets)
            .await?
            .ok_or_else(|| CalcFlowError::Compile {
                message: "connector declared transaction support without a transactional factory"
                    .into(),
            })?;
        if let Some(identity) = self.lineage {
            sink.set_checkpoint_lineage(identity);
        }
        self.inner = Some(sink);
        self.inner()?.open().await
    }

    async fn settle_open(&mut self) -> Result<()> {
        match self.inner.as_mut() {
            Some(sink) => sink.settle_open().await,
            None => Ok(()),
        }
    }

    async fn begin_epoch(&mut self, epoch: Epoch) -> Result<()> {
        self.inner()?.begin_epoch(epoch).await
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.inner()?.write(batch).await
    }

    async fn pre_commit(&mut self, epoch: Epoch) -> Result<JsonMap> {
        self.inner()?.pre_commit(epoch).await
    }

    async fn pre_commit_segments(&mut self, epoch: Epoch) -> Result<BTreeMap<String, Vec<u8>>> {
        self.inner()?.pre_commit_segments(epoch).await
    }

    async fn commit(&mut self, epoch: Epoch, pre_commit: &JsonMap) -> Result<()> {
        self.inner()?.commit(epoch, pre_commit).await
    }

    async fn abort(&mut self, epoch: Epoch, pre_commit: Option<&JsonMap>) -> Result<()> {
        self.inner()?.abort(epoch, pre_commit).await
    }

    async fn recover(&mut self, recovery: &SinkRecovery) -> Result<()> {
        self.inner()?.recover(recovery).await
    }

    async fn close(&mut self) -> Result<()> {
        match self.inner.as_mut() {
            Some(sink) => sink.close().await,
            None => Ok(()),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CompileMode {
    Batch,
    Stream,
}

fn build_project(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
) -> Result<(Option<BatchExecutionPlan>, Vec<ValidationIssue>)> {
    let builder = build_project_builder(project, providers, CompileMode::Batch)?;
    let issues = native_static::binding_issues(project, &builder);
    if !issues.is_empty() {
        return Ok((None, issues));
    }
    let plan = builder.compile_batch(udfs)?;
    let plan = if project.static_inputs.iter().any(native_static::is_native) {
        plan.with_static_input_specs(project.static_inputs.clone())?
    } else {
        plan
    };
    Ok((Some(plan), issues))
}

fn validated_project_builder(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    mode: CompileMode,
) -> Result<PipelineBuilder> {
    let builder = build_project_builder(project, providers, mode)?;
    if let Some(first) = native_static::binding_issues(project, &builder).first() {
        return Err(validation_error(first));
    }
    Ok(builder)
}

fn build_project_builder(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    mode: CompileMode,
) -> Result<PipelineBuilder> {
    let builder = PipelineBuilder::new(&project.graph.name)?
        .with_datafusion_config(project.graph.datafusion)
        .with_update_semantics(project.graph.update_semantics);
    let builder = add_project_nodes(builder, project, providers, mode)?;
    add_project_edges(builder, project)
}

fn add_project_nodes(
    mut builder: PipelineBuilder,
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    mode: CompileMode,
) -> Result<PipelineBuilder> {
    for node in &project.graph.nodes {
        let operator = project_node_operator(node, providers, mode)?;
        builder = builder.add_node(&node.id, operator)?;
    }
    Ok(builder)
}

fn add_project_edges(
    mut builder: PipelineBuilder,
    project: &ProjectSpec,
) -> Result<PipelineBuilder> {
    for edge in &project.graph.edges {
        builder = builder.connect(Edge::new(
            PortEndpoint::new(&edge.source_node, &edge.source_port)?,
            PortEndpoint::new(&edge.target_node, &edge.target_port)?,
        ))?;
    }
    Ok(builder)
}

fn order_node(
    node: &NodeSpec,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
    by: &[crate::SortKey],
    fetch: Option<u64>,
    spec: &crate::SortSpec,
) -> Result<NodeOperator> {
    let (inputs, outputs) =
        builtin_ports(inputs, outputs, &["input"], &["output"], BatchKind::Table)?;
    let schema = inputs[0]
        .schema()
        .ok_or_else(|| {
            crate::dataframe::invalid("sort.input", "unresolved_type", "exact schema required")
        })?
        .clone();
    let operator =
        crate::BoundedOrderOperator::new(&node.id, schema, by.to_vec(), fetch, spec.clone())?;
    if outputs[0].schema() != crate::OperatorMetadata::output_ports(&operator)[0].schema() {
        return Err(crate::dataframe::invalid(
            "sort.output",
            "schema_mismatch",
            "exact input schema required",
        ));
    }
    Ok(operator.into())
}

fn over_node(
    node: &NodeSpec,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
    expressions: &[crate::AnalyticExpr],
    spec: &crate::OverSpec,
) -> Result<NodeOperator> {
    let (inputs, outputs) =
        builtin_ports(inputs, outputs, &["input"], &["output"], BatchKind::Table)?;
    let schema = inputs[0]
        .schema()
        .ok_or_else(|| {
            crate::dataframe::invalid("over.input", "unresolved_type", "exact schema required")
        })?
        .clone();
    let operator = crate::BoundedOrderOperator::new_over(
        &node.id,
        schema,
        expressions.to_vec(),
        spec.clone(),
    )?;
    if outputs[0].schema() != crate::OperatorMetadata::output_ports(&operator)[0].schema() {
        return Err(crate::dataframe::invalid(
            "over.output",
            "schema_mismatch",
            "exact analytic output schema required",
        ));
    }
    Ok(operator.into())
}

fn project_node_operator(
    node: &NodeSpec,
    providers: &ProviderRegistry,
    mode: CompileMode,
) -> Result<NodeOperator> {
    let inputs = configured_ports(node, true)?;
    let outputs = configured_ports(node, false)?;
    match &node.operator {
        OperatorSpec::Expression {
            expression,
            select,
            filter,
            udfs: references,
        } => expression_node(
            node,
            inputs,
            outputs,
            expression,
            select,
            filter.as_deref(),
            references,
        ),
        OperatorSpec::Sql {
            query,
            aliases,
            udfs: references,
            aggregate_output,
        } => sql_node(
            node,
            inputs,
            outputs,
            query,
            aliases,
            references,
            *aggregate_output,
        ),
        OperatorSpec::SnapshotSql { .. } | OperatorSpec::AlignedSnapshotSql { .. } => {
            snapshot_sql_node(node, inputs, outputs)
        }
        OperatorSpec::Union => union_node(node, inputs, &outputs, mode),
        OperatorSpec::BoundedOver { expressions, spec } => {
            over_node(node, inputs, outputs, expressions, spec)
        }
        OperatorSpec::BoundedOrder { by, fetch, spec } => {
            order_node(node, inputs, outputs, by, *fetch, spec)
        }
        OperatorSpec::Distinct { columns, spec } => {
            let (inputs, outputs) =
                builtin_ports(inputs, outputs, &["input"], &["output"], BatchKind::Table)?;
            let schema = inputs[0]
                .schema()
                .ok_or_else(|| {
                    crate::dataframe::invalid(
                        "distinct.input",
                        "unresolved_type",
                        "exact schema required",
                    )
                })?
                .clone();
            let operator =
                crate::DistinctOperator::new(&node.id, schema, columns.clone(), spec.clone())?;
            if outputs[0].schema() != crate::OperatorMetadata::output_ports(&operator)[0].schema() {
                return Err(crate::dataframe::invalid(
                    "distinct.output",
                    "schema_mismatch",
                    "exact projected schema required",
                ));
            }
            Ok(operator.into())
        }
        OperatorSpec::Window { spec } => window_node(node, &inputs, &outputs, spec, mode),
        OperatorSpec::Rolling { spec } => rolling_node(node, &inputs, &outputs, spec),
        OperatorSpec::CrossSection { spec } => cross_section_node(node, &inputs, &outputs, spec),
        OperatorSpec::StreamJoin { spec } => stream_join_node(node, &inputs, &outputs, spec, mode),
        OperatorSpec::StreamAsofJoin { spec } => {
            asof::build_node(node, &inputs, &outputs, spec, mode)
        }
        OperatorSpec::External {
            provider,
            name,
            version,
            options,
        } => external_node(
            providers,
            mode,
            inputs,
            outputs,
            (provider, name, version),
            options,
        ),
    }
}

fn union_node(
    node: &NodeSpec,
    inputs: Vec<Port>,
    outputs: &[Port],
    mode: CompileMode,
) -> Result<NodeOperator> {
    let operator = UnionOperator::new(&node.id, inputs)?;
    if mode == CompileMode::Batch {
        operator.validate_batch()?;
    }
    validate_derived_outputs(outputs, crate::OperatorMetadata::output_ports(&operator))?;
    Ok(NodeOperator::Union(operator))
}

// Window construction validates the complete window operator contract
// before exposing the node to the compiled plan.
// #lizard forgives
fn window_node(
    node: &NodeSpec,
    inputs: &[Port],
    outputs: &[Port],
    spec: &WindowSpec,
    _mode: CompileMode,
) -> Result<NodeOperator> {
    let [input] = inputs else {
        return Err(CalcFlowError::InvalidArgument {
            field: "node.input_ports".into(),
            message: "window operators require one explicit input port".into(),
        });
    };
    if input.name() != "input" || input.kind() != BatchKind::Table || !input.required() {
        return Err(CalcFlowError::InvalidArgument {
            field: "node.input_ports".into(),
            message: "window operators require one required table input named `input`".into(),
        });
    }
    let schema = input
        .schema()
        .cloned()
        .ok_or_else(|| CalcFlowError::InvalidArgument {
            field: "node.input_ports[0].schema".into(),
            message: "window operators require an exact input schema".into(),
        })?;
    let operator = WindowAggregateOperator::new(&node.id, schema, spec.clone())?;
    validate_derived_outputs(outputs, crate::OperatorMetadata::output_ports(&operator))?;
    Ok(NodeOperator::Window(operator))
}

// Rolling construction validates the complete dual-mode operator contract
// before exposing the node to the compiled plan.
// #lizard forgives
fn rolling_node(
    node: &NodeSpec,
    inputs: &[Port],
    outputs: &[Port],
    spec: &RollingSpec,
) -> Result<NodeOperator> {
    let [input] = inputs else {
        return Err(CalcFlowError::InvalidArgument {
            field: "node.input_ports".into(),
            message: "rolling operators require one explicit input port".into(),
        });
    };
    if input.name() != "input" || input.kind() != BatchKind::Table || !input.required() {
        return Err(CalcFlowError::InvalidArgument {
            field: "node.input_ports".into(),
            message: "rolling operators require one required table input named `input`".into(),
        });
    }
    let schema = input
        .schema()
        .cloned()
        .ok_or_else(|| CalcFlowError::InvalidArgument {
            field: "node.input_ports[0].schema".into(),
            message: "rolling operators require an exact input schema".into(),
        })?;
    let operator = RollingOperator::new(&node.id, schema, spec.clone())?;
    validate_derived_outputs(outputs, crate::OperatorMetadata::output_ports(&operator))?;
    Ok(NodeOperator::Rolling(operator))
}

// Cross-section construction validates the complete dual-mode operator
// contract before exposing the node to the compiled plan.
fn cross_section_node(
    node: &NodeSpec,
    inputs: &[Port],
    outputs: &[Port],
    spec: &CrossSectionSpec,
) -> Result<NodeOperator> {
    let [input] = inputs else {
        return Err(CalcFlowError::InvalidArgument {
            field: "node.input_ports".into(),
            message: "cross-section operators require one explicit input port".into(),
        });
    };
    if input.name() != "input" || input.kind() != BatchKind::Table || !input.required() {
        return Err(CalcFlowError::InvalidArgument {
            field: "node.input_ports".into(),
            message: "cross-section operators require one required table input named `input`"
                .into(),
        });
    }
    let schema = input
        .schema()
        .cloned()
        .ok_or_else(|| CalcFlowError::InvalidArgument {
            field: "node.input_ports[0].schema".into(),
            message: "cross-section operators require an exact input schema".into(),
        })?;
    let operator = CrossSectionOperator::new(&node.id, schema, spec.clone())?;
    validate_derived_outputs(outputs, crate::OperatorMetadata::output_ports(&operator))?;
    Ok(NodeOperator::CrossSection(operator))
}

fn stream_join_node(
    node: &NodeSpec,
    inputs: &[Port],
    outputs: &[Port],
    spec: &StreamJoinSpec,
    _mode: CompileMode,
) -> Result<NodeOperator> {
    let [left, right] = inputs else {
        return Err(CalcFlowError::InvalidArgument {
            field: "node.input_ports".into(),
            message: "stream_join requires required table inputs named left and right".into(),
        });
    };
    require_stream_join_input(left, "left")?;
    require_stream_join_input(right, "right")?;
    let operator = build_stream_join_operator(node, left, right, spec)?;
    validate_derived_outputs(outputs, crate::OperatorMetadata::output_ports(&operator))?;
    Ok(NodeOperator::StreamJoin(Box::new(operator)))
}

fn build_stream_join_operator(
    node: &NodeSpec,
    left: &Port,
    right: &Port,
    spec: &StreamJoinSpec,
) -> Result<StreamJoinOperator> {
    let left_schema = exact_stream_join_schema(left, "node.input_ports[0].schema", "left")?;
    let right_schema = exact_stream_join_schema(right, "node.input_ports[1].schema", "right")?;
    StreamJoinOperator::new(&node.id, left_schema, right_schema, spec.clone())
}

fn require_stream_join_input(port: &Port, name: &str) -> Result<()> {
    if port.name() != name || port.kind() != BatchKind::Table || !port.required() {
        return Err(CalcFlowError::InvalidArgument {
            field: "node.input_ports".into(),
            message: "stream_join requires required table inputs named left and right in order"
                .into(),
        });
    }
    Ok(())
}

fn exact_stream_join_schema(port: &Port, field: &str, side: &str) -> Result<SchemaRef> {
    port.schema()
        .cloned()
        .ok_or_else(|| CalcFlowError::InvalidArgument {
            field: field.into(),
            message: format!("stream_join requires an exact {side} schema"),
        })
}

fn validate_derived_outputs(configured: &[Port], actual: &[Port]) -> Result<()> {
    if configured.is_empty() {
        return Ok(());
    }
    let matches = configured.len() == actual.len()
        && configured.iter().zip(actual).all(|(configured, actual)| {
            configured.name() == actual.name()
                && configured.kind() == actual.kind()
                && configured.required() == actual.required()
                && configured.schema() == actual.schema()
        });
    if matches {
        Ok(())
    } else {
        Err(CalcFlowError::InvalidArgument {
            field: "node.output_ports".into(),
            message: "configured output ports do not match the derived operator outputs".into(),
        })
    }
}

fn expression_node(
    node: &NodeSpec,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
    expression: &str,
    select: &[String],
    filter: Option<&str>,
    references: &[UdfReference],
) -> Result<NodeOperator> {
    let (inputs, outputs) =
        builtin_ports(inputs, outputs, &["input"], &["output"], BatchKind::Table)?;
    Ok(NodeOperator::Expression(
        ExpressionOperator::new(
            &node.id,
            expression,
            select.to_vec(),
            filter.map(str::to_owned),
            references.to_vec(),
        )?
        .with_ports(
            inputs.into_iter().next().unwrap(),
            outputs.into_iter().next().unwrap(),
        )?,
    ))
}

fn sql_node(
    node: &NodeSpec,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
    query: &str,
    aliases: &[String],
    references: &[UdfReference],
    aggregate_output: SqlAggregateOutputMode,
) -> Result<NodeOperator> {
    let expected = aliases.iter().map(String::as_str).collect::<Vec<_>>();
    let (inputs, outputs) =
        builtin_ports(inputs, outputs, &expected, &["output"], BatchKind::Table)?;
    let mut operator = SqlOperator::new(&node.id, query, aliases.to_vec(), references.to_vec())?;
    operator.set_aggregate_output_mode(aggregate_output)?;
    Ok(NodeOperator::Sql(
        operator.with_ports(inputs, outputs.into_iter().next().unwrap())?,
    ))
}

fn external_node(
    providers: &ProviderRegistry,
    mode: CompileMode,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
    identity: (&str, &str, &str),
    options: &JsonMap,
) -> Result<NodeOperator> {
    let (provider, name, version) = identity;
    let spec = ExternalOperatorSpec::new(provider, name, version, options.clone())?;
    match mode {
        CompileMode::Batch => Ok(NodeOperator::Batch(
            providers
                .resolve_batch(provider, name, version)?
                .create(&spec, inputs, outputs)?,
        )),
        CompileMode::Stream => Ok(NodeOperator::Stream(
            providers
                .resolve_stream(provider, name, version)?
                .create(&spec, inputs, outputs)?,
        )),
    }
}

fn configured_ports(node: &NodeSpec, inputs: bool) -> Result<Vec<Port>> {
    let ports = if inputs {
        &node.input_ports
    } else {
        &node.output_ports
    };
    ports.iter().map(port_from_spec).collect()
}

fn port_from_spec(spec: &PortSpec) -> Result<Port> {
    let fields = (!spec.schema.is_empty())
        .then(|| {
            spec.schema
                .iter()
                .map(field_from_spec)
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    Port::new(&spec.name, spec.kind, spec.required, fields)
}

pub(crate) fn field_from_spec(spec: &ArrowFieldSpec) -> Result<Field> {
    arrow_field(spec).ok_or_else(|| CalcFlowError::InvalidArgument {
        field: "port.schema.data_type".into(),
        message: format!("unsupported Arrow type {:?}", spec.data_type),
    })
}

fn builtin_ports(
    inputs: Vec<Port>,
    outputs: Vec<Port>,
    input_names: &[&str],
    output_names: &[&str],
    kind: BatchKind,
) -> Result<(Vec<Port>, Vec<Port>)> {
    let inputs = if inputs.is_empty() {
        input_names
            .iter()
            .map(|name| Port::new(name, kind, true, None))
            .collect::<Result<Vec<_>>>()?
    } else {
        inputs
    };
    let outputs = if outputs.is_empty() {
        output_names
            .iter()
            .map(|name| Port::new(name, kind, true, None))
            .collect::<Result<Vec<_>>>()?
    } else {
        outputs
    };
    Ok((inputs, outputs))
}

fn semantic_issues(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
    mode: CompileMode,
) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();
    if project.format_version != PROJECT_FORMAT_VERSION {
        issues.push(issue(
            "format_version",
            "unsupported_version",
            format!(
                "project format version {} is unsupported; expected {PROJECT_FORMAT_VERSION}",
                project.format_version
            ),
        ));
    }
    validate_id(&project.id, "id", &mut issues);
    validate_required(&project.name, "name", 120, &mut issues);
    if project.description.len() > 2_000 {
        issues.push(issue(
            "description",
            "out_of_range",
            "must contain at most 2000 bytes",
        ));
    }
    validate_required(&project.graph.name, "graph.name", 120, &mut issues);
    if project.graph.nodes.is_empty() {
        issues.push(issue(
            "graph.nodes",
            "required",
            "graph requires at least one node",
        ));
    }
    if project_requires_datafusion(project) {
        if let Err(CalcFlowError::InvalidArgument { field, message }) =
            project.graph.datafusion.validate()
        {
            issues.push(issue(format!("graph.{field}"), "out_of_range", message));
        }
        validate_maximum(
            project.graph.datafusion.batch_size,
            MAX_BATCH_SIZE,
            "graph.datafusion.batch_size",
            &mut issues,
        );
        validate_maximum(
            project.graph.datafusion.target_partitions,
            MAX_TARGET_PARTITIONS,
            "graph.datafusion.target_partitions",
            &mut issues,
        );
    }
    validate_runtime(project, mode, &mut issues);
    validate_nodes(project, providers, udfs, mode, &mut issues);
    validate_edges(project, &mut issues);
    if mode == CompileMode::Batch {
        validate_sources(project, &mut issues);
        finite_validation::validate_batch_connector_bindings(project, &mut issues);
    }
    issues
}

fn validate_runtime(project: &ProjectSpec, mode: CompileMode, issues: &mut Vec<ValidationIssue>) {
    match (&project.runtime, mode) {
        (RuntimeSpec::Batch(options), CompileMode::Batch) => {
            validate_run_options(options, issues);
        }
        (RuntimeSpec::Stream(options), CompileMode::Stream) => {
            if !project.data_sources.is_empty() {
                issues.push(issue(
                    "data_sources",
                    "mixed_runtime_inputs",
                    "stream projects reject inline data fixtures",
                ));
            }
            if options.checkpoint_interval_ms == 0 {
                issues.push(issue(
                    "runtime.options.checkpoint_interval_ms",
                    "out_of_range",
                    "must be greater than zero",
                ));
            }
            if options.max_batch_rows == 0 {
                issues.push(issue(
                    "runtime.options.max_batch_rows",
                    "out_of_range",
                    "must be greater than zero",
                ));
            }
            if options.max_batch_bytes == 0 {
                issues.push(issue(
                    "runtime.options.max_batch_bytes",
                    "out_of_range",
                    "must be greater than zero",
                ));
            }
        }
        (RuntimeSpec::Batch(_), CompileMode::Stream) => issues.push(issue(
            "runtime.mode",
            "runtime_mode_mismatch",
            "stream compilation requires runtime.mode to be stream",
        )),
        (RuntimeSpec::Stream(_), CompileMode::Batch) => issues.push(issue(
            "runtime.mode",
            "runtime_mode_mismatch",
            "batch compilation requires runtime.mode to be batch",
        )),
    }
}

fn project_requires_datafusion(project: &ProjectSpec) -> bool {
    project.graph.nodes.iter().any(|node| {
        matches!(
            node.operator,
            OperatorSpec::Expression { .. }
                | OperatorSpec::Sql { .. }
                | OperatorSpec::SnapshotSql { .. }
                | OperatorSpec::AlignedSnapshotSql { .. }
                | OperatorSpec::StreamJoin { .. }
                | OperatorSpec::StreamAsofJoin { .. }
        )
    })
}

// SQL validation accumulates the same stable issue paths as the expression
// arm while deriving its input ports from the aliases.
fn validate_sql_operator<'a>(
    query: &str,
    aliases: &'a [String],
    references: &[UdfReference],
    base: &str,
    udfs: &UdfRegistrySnapshot,
    issues: &mut Vec<ValidationIssue>,
) -> (Option<Vec<&'a str>>, Option<Vec<&'static str>>) {
    if query.trim().is_empty() || aliases.is_empty() {
        issues.push(issue(
            base,
            "invalid_operator",
            "SQL requires a query and at least one alias",
        ));
    } else if let Err(error) = crate::expression::validate_select_query(query) {
        issues.push(issue(base, "invalid_operator", error.to_string()));
    }
    let unique = aliases.iter().collect::<BTreeSet<_>>();
    if unique.len() != aliases.len() {
        issues.push(issue(
            format!("{base}.aliases"),
            "duplicate_alias",
            "SQL aliases must be unique",
        ));
    }
    validate_udfs(references, base, udfs, issues);
    (
        Some(aliases.iter().map(String::as_str).collect()),
        Some(vec!["output"]),
    )
}

fn single_table_io() -> (Option<Vec<&'static str>>, Option<Vec<&'static str>>) {
    (Some(vec!["input"]), Some(vec!["output"]))
}

fn join_table_io() -> (Option<Vec<&'static str>>, Option<Vec<&'static str>>) {
    (Some(vec!["left", "right"]), Some(vec!["output"]))
}

fn validate_nodes(
    project: &ProjectSpec,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
    mode: CompileMode,
    issues: &mut Vec<ValidationIssue>,
) {
    let mut node_ids = BTreeSet::new();
    let mut selected_udfs = Vec::new();
    for (node_index, node) in project.graph.nodes.iter().enumerate() {
        let base = format!("graph.nodes[{node_index}]");
        validate_id(&node.id, &format!("{base}.id"), issues);
        if !node_ids.insert(node.id.as_str()) {
            issues.push(issue(
                format!("{base}.id"),
                "duplicate_id",
                format!("duplicate node ID {:?}", node.id),
            ));
        }
        if let Some(position) = node.position {
            for (coordinate, value) in [("x", position.x), ("y", position.y)] {
                if !value.is_finite() {
                    issues.push(issue(
                        format!("{base}.position.{coordinate}"),
                        "not_finite",
                        "position coordinates must be finite",
                    ));
                }
            }
        }
        validate_ports(&node.input_ports, &format!("{base}.input_ports"), issues);
        validate_ports(&node.output_ports, &format!("{base}.output_ports"), issues);
        validate_operator(node, node_index, providers, udfs, mode, issues);
        selected_udfs.extend(operator_udfs(&node.operator).iter().cloned());
    }
    validate_static_inputs(project, issues);
    if validate_selected_udfs(&selected_udfs).is_err() {
        let path = project
            .graph
            .nodes
            .iter()
            .enumerate()
            .find(|(_, node)| !operator_udfs(&node.operator).is_empty())
            .map_or_else(
                || "graph.nodes".into(),
                |(index, _)| format!("graph.nodes[{index}].operator.udfs"),
            );
        issues.push(issue(
            path,
            "conflicting_udf",
            "selected native UDFs contain conflicting DataFusion SQL names",
        ));
    }
}

/// Validates static-input declarations (SCE-11): unique portable names
/// naming graph external input bindings that are not source bindings,
/// with strict digest-v1 table schemas or array descriptors.
// #lizard forgives
fn validate_static_inputs(project: &ProjectSpec, issues: &mut Vec<ValidationIssue>) {
    let connected = project
        .graph
        .edges
        .iter()
        .map(|edge| (edge.target_node.as_str(), edge.target_port.as_str()))
        .map(|(node, port)| (node.to_owned(), port.to_owned()))
        .collect::<BTreeSet<(String, String)>>();
    let external_inputs = project
        .graph
        .nodes
        .iter()
        .flat_map(|node| {
            node.input_ports
                .iter()
                .filter(|port| !connected.contains(&(node.id.clone(), port.name.clone())))
                .map(|port| (port.name.as_str(), port.kind))
        })
        .collect::<BTreeMap<_, _>>();
    let source_bindings = project
        .sources
        .iter()
        .map(|binding| binding.binding.as_str())
        .collect::<BTreeSet<_>>();
    let mut names = BTreeSet::new();
    for (index, spec) in project.static_inputs.iter().enumerate() {
        let base = format!("static_inputs[{index}]");
        let (name, declared_kind) = match spec {
            StaticInputSpec::Table { name, schema, .. } => {
                let mut field_names = BTreeSet::new();
                for (field_index, field) in schema.iter().enumerate() {
                    let field_base = format!("{base}.schema[{field_index}]");
                    if !field_names.insert(field.name.as_str()) {
                        issues.push(issue(
                            format!("{field_base}.name"),
                            "duplicate_field",
                            format!("duplicate Arrow field {:?}", field.name),
                        ));
                    }
                    if arrow_data_type(&field.data_type).is_none() {
                        issues.push(issue(
                            format!("{field_base}.data_type"),
                            "unsupported_arrow_type",
                            format!("unsupported Arrow type {:?}", field.data_type),
                        ));
                    }
                }
                (name, BatchKind::Table)
            }
            StaticInputSpec::Array {
                name,
                backend,
                dtype,
                shape,
                ..
            } => {
                if backend.is_empty() || backend.len() > 64 {
                    issues.push(issue(
                        format!("{base}.backend"),
                        "out_of_range",
                        "backend must contain 1 to 64 bytes",
                    ));
                }
                if !crate::static_input::is_supported_array_dtype(dtype) {
                    issues.push(issue(
                        format!("{base}.dtype"),
                        "unsupported_dtype",
                        format!("array dtype {dtype:?} is outside the digest-v1 set"),
                    ));
                }
                if shape.len() > 16 {
                    issues.push(issue(
                        format!("{base}.shape"),
                        "out_of_range",
                        "array rank must not exceed 16 dimensions",
                    ));
                }
                (name, BatchKind::Array)
            }
        };
        validate_static_input_name(
            name,
            &base,
            &external_inputs,
            &source_bindings,
            &mut names,
            issues,
            native_static::is_native(spec),
        );
        validate_static_input_kind(
            name,
            declared_kind,
            native_static::legacy_kind(spec, &external_inputs),
            &base,
            issues,
        );
    }
}

fn validate_static_input_kind(
    name: &str,
    declared: BatchKind,
    port: Option<BatchKind>,
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    let Some(port) = port else {
        return;
    };
    if declared == port {
        return;
    }
    let (declaration, required, found) = match (declared, port) {
        (BatchKind::Array, BatchKind::Table) => ("array", "an array", "table"),
        (BatchKind::Table, BatchKind::Array) => ("table", "a table", "array"),
        _ => return,
    };
    issues.push(issue(
        format!("{base}.kind"),
        "incompatible_batch_kind",
        format!("{declaration} static input {name:?} requires {required} port, found {found}"),
    ));
}

fn validate_static_input_name(
    name: &str,
    base: &str,
    external_inputs: &BTreeMap<&str, BatchKind>,
    source_bindings: &BTreeSet<&str>,
    names: &mut BTreeSet<String>,
    issues: &mut Vec<ValidationIssue>,
    native: bool,
) {
    if !native && !is_port_identifier(name) {
        issues.push(issue(
            format!("{base}.name"),
            "invalid_field",
            "static input name must be a portable SQL identifier",
        ));
    }
    if !names.insert(name.to_owned()) {
        issues.push(issue(
            format!("{base}.name"),
            "duplicate_name",
            format!("duplicate static input name {name:?}"),
        ));
    }
    if !native && !external_inputs.contains_key(name) {
        issues.push(issue(
            format!("{base}.name"),
            "unknown_binding",
            format!("static input {name:?} does not name a graph external input binding"),
        ));
    }
    if source_bindings.contains(name) {
        issues.push(issue(
            format!("{base}.name"),
            "source_binding_conflict",
            format!("static input {name:?} is also declared as a source binding"),
        ));
    }
}

fn snapshot_sql_parts(operator: &OperatorSpec) -> Option<(&str, &[String], &[UdfReference])> {
    match operator {
        OperatorSpec::SnapshotSql {
            query,
            aliases,
            udfs,
        }
        | OperatorSpec::AlignedSnapshotSql {
            query,
            aliases,
            udfs,
        } => Some((query, aliases, udfs)),
        _ => None,
    }
}

fn snapshot_sql_node(
    node: &NodeSpec,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
) -> Result<NodeOperator> {
    let (query, aliases, references) =
        snapshot_sql_parts(&node.operator).expect("snapshot SQL operator");
    let expected = aliases.iter().map(String::as_str).collect::<Vec<_>>();
    let (inputs, outputs) =
        builtin_ports(inputs, outputs, &expected, &["output"], BatchKind::Table)?;
    let constructor = if matches!(node.operator, OperatorSpec::AlignedSnapshotSql { .. }) {
        SnapshotSqlOperator::new_aligned
    } else {
        SnapshotSqlOperator::new
    };
    Ok(NodeOperator::SnapshotSql(
        constructor(&node.id, query, aliases.to_vec(), references.to_vec())?
            .with_ports(inputs, outputs.into_iter().next().unwrap())?,
    ))
}

fn validate_snapshot_sql_declaration<'a>(
    node: &'a NodeSpec,
    mode: CompileMode,
    base: &str,
    registry: &UdfRegistrySnapshot,
    issues: &mut Vec<ValidationIssue>,
) -> (Option<Vec<&'a str>>, Option<Vec<&'static str>>) {
    let (query, aliases, references) =
        snapshot_sql_parts(&node.operator).expect("snapshot SQL operator");
    if matches!(mode, CompileMode::Batch) {
        issues.push(issue(
            base,
            "unsupported_mode",
            "snapshot_sql requires stream mode",
        ));
    }
    if let Err(error) =
        SnapshotSqlOperator::new(&node.id, query, aliases.to_vec(), references.to_vec())
    {
        issues.push(issue(base, "invalid_operator", error.to_string()));
    }
    if node
        .input_ports
        .iter()
        .chain(&node.output_ports)
        .any(|p| p.schema.is_empty())
    {
        issues.push(issue(
            base,
            "missing_schema",
            "snapshot_sql requires exact schemas",
        ));
    }
    validate_sql_operator(query, aliases, references, base, registry, issues)
}

fn validate_operator(
    node: &NodeSpec,
    index: usize,
    providers: &ProviderRegistry,
    udfs: &UdfRegistrySnapshot,
    mode: CompileMode,
    issues: &mut Vec<ValidationIssue>,
) {
    let base = format!("graph.nodes[{index}].operator");
    late_output::validate_node(node, index, mode, issues);
    let (expected_inputs, expected_outputs) = match &node.operator {
        OperatorSpec::Expression {
            expression,
            select,
            filter,
            udfs: references,
        } => {
            let invalid_mode = expression.trim().is_empty() == select.is_empty()
                || select.iter().any(|value| value.trim().is_empty());
            if invalid_mode {
                issues.push(issue(
                    &base,
                    "invalid_operator",
                    "expression requires exactly one expression or non-empty select list",
                ));
            } else if let Err(error) = expression_query(
                (!expression.trim().is_empty()).then_some(expression.as_str()),
                select,
                filter.as_deref(),
            ) {
                issues.push(issue(&base, "invalid_operator", error.to_string()));
            }
            validate_udfs(references, &base, udfs, issues);
            (Some(vec!["input"]), Some(vec!["output"]))
        }
        OperatorSpec::Sql {
            query,
            aliases,
            udfs: references,
            ..
        } => validate_sql_operator(query, aliases, references, &base, udfs, issues),
        OperatorSpec::SnapshotSql { .. } | OperatorSpec::AlignedSnapshotSql { .. } => {
            validate_snapshot_sql_declaration(node, mode, &base, udfs, issues)
        }
        OperatorSpec::Union => {
            validate_union_operator(node, index, mode, &base, issues);
            (None, Some(vec!["output"]))
        }
        OperatorSpec::BoundedOver { .. }
        | OperatorSpec::BoundedOrder { .. }
        | OperatorSpec::Distinct { .. } => single_table_io(),
        OperatorSpec::Window { spec } => {
            validate_window_operator(node, index, spec, mode, &base, issues);
            single_table_io()
        }
        OperatorSpec::Rolling { spec } => {
            validate_rolling_operator(node, index, spec, &base, issues);
            late_output_io(spec.late_policy)
        }
        OperatorSpec::CrossSection { spec } => {
            validate_cross_section_operator(node, index, spec, &base, issues);
            late_output_io(spec.late_policy)
        }
        OperatorSpec::StreamJoin { spec } => {
            validate_stream_join_operator(node, index, spec, mode, &base, issues);
            join_table_io()
        }
        OperatorSpec::StreamAsofJoin { spec } => {
            asof::validate_node(node, index, spec, mode, &base, issues);
            join_table_io()
        }
        OperatorSpec::External {
            provider,
            name,
            version,
            ..
        } => {
            validate_external_operator(providers, mode, provider, name, version, &base, issues);
            (None, None)
        }
    };
    if let Some(names) = expected_inputs {
        validate_builtin_port_specs(
            &node.input_ports,
            &names,
            &format!("graph.nodes[{index}].input_ports"),
            true,
            issues,
        );
    }
    if let Some(names) = expected_outputs {
        validate_builtin_port_specs(
            &node.output_ports,
            &names,
            &format!("graph.nodes[{index}].output_ports"),
            false,
            issues,
        );
    }
}

fn late_output_io(
    policy: crate::LatePolicySpec,
) -> (Option<Vec<&'static str>>, Option<Vec<&'static str>>) {
    if matches!(policy, crate::LatePolicySpec::SideOutput { .. }) {
        (Some(vec!["input"]), Some(vec!["output", "late"]))
    } else {
        single_table_io()
    }
}

fn validate_late_output_ports(
    node: &NodeSpec,
    base: &str,
    actual: &[Port],
    issues: &mut Vec<ValidationIssue>,
) {
    if let Ok(configured) = configured_ports(node, false)
        && let Err(error) = validate_derived_outputs(&configured, actual)
    {
        let path = format!("{}.output_ports", base.trim_end_matches(".operator"));
        issues.push(issue(path, "schema_mismatch", error.to_string()));
    }
}

fn validate_union_operator(
    node: &NodeSpec,
    index: usize,
    mode: CompileMode,
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    if node.input_ports.len() < 2 {
        issues.push(issue(
            format!("graph.nodes[{index}].input_ports"),
            "invalid_ports",
            "union requires at least two explicit input ports",
        ));
    } else if let Ok(inputs) = configured_ports(node, true) {
        match UnionOperator::new(&node.id, inputs) {
            Err(error) => issues.push(issue(base, "invalid_operator", error.to_string())),
            Ok(operator) => validate_union_mode(&operator, mode, base, issues),
        }
    }
}

fn validate_union_mode(
    operator: &UnionOperator,
    mode: CompileMode,
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    if mode == CompileMode::Batch
        && let Err(error) = operator.validate_batch()
    {
        issues.push(issue(base, "unsupported_mode", error.to_string()));
    }
}

// Validation mirrors window construction while accumulating stable field-level
// diagnostics, so the operator matrix remains intentionally centralized.
// #lizard forgives
fn validate_window_operator(
    node: &NodeSpec,
    index: usize,
    spec: &WindowSpec,
    _mode: CompileMode,
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    let valid_input = matches!(
        node.input_ports.as_slice(),
        [input]
            if input.name == "input"
                && input.kind == BatchKind::Table
                && input.required
                && !input.schema.is_empty()
    );
    if !valid_input {
        issues.push(issue(
            format!("graph.nodes[{index}].input_ports"),
            "invalid_ports",
            "window requires one required table input named `input` with an exact schema",
        ));
    } else if let Ok(input) = port_from_spec(&node.input_ports[0])
        && let Some(schema) = input.schema().cloned()
        && let Err(error) = WindowAggregateOperator::new(&node.id, schema, spec.clone())
    {
        issues.push(issue(base, "invalid_operator", error.to_string()));
    }
}

// Rolling validation mirrors window construction while accumulating stable
// field-level diagnostics; the operator is available in both runtime modes.
// #lizard forgives
fn validate_rolling_operator(
    node: &NodeSpec,
    index: usize,
    spec: &RollingSpec,
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    let valid_input = matches!(
        node.input_ports.as_slice(),
        [input]
            if input.name == "input"
                && input.kind == BatchKind::Table
                && input.required
                && !input.schema.is_empty()
    );
    if !valid_input {
        issues.push(issue(
            format!("graph.nodes[{index}].input_ports"),
            "invalid_ports",
            "rolling requires one required table input named `input` with an exact schema",
        ));
    } else if let Ok(input) = port_from_spec(&node.input_ports[0])
        && let Some(schema) = input.schema().cloned()
    {
        match RollingOperator::new(&node.id, schema, spec.clone()) {
            Ok(operator)
                if matches!(spec.late_policy, crate::LatePolicySpec::SideOutput { .. }) =>
            {
                validate_late_output_ports(
                    node,
                    base,
                    crate::OperatorMetadata::output_ports(&operator),
                    issues,
                );
            }
            Ok(_) => {}
            Err(error) => issues.push(issue(base, "invalid_operator", error.to_string())),
        }
    }
}

// Cross-section validation mirrors rolling construction while accumulating
// stable issue paths.
fn cross_section_input_valid(node: &NodeSpec) -> bool {
    matches!(
        node.input_ports.as_slice(),
        [input]
            if input.name == "input"
                && input.kind == BatchKind::Table
                && input.required
                && !input.schema.is_empty()
    )
}

fn validate_cross_section_build(
    node: &NodeSpec,
    spec: &CrossSectionSpec,
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    if let Ok(input) = port_from_spec(&node.input_ports[0])
        && let Some(schema) = input.schema().cloned()
    {
        match CrossSectionOperator::new(&node.id, schema, spec.clone()) {
            Ok(operator)
                if matches!(spec.late_policy, crate::LatePolicySpec::SideOutput { .. }) =>
            {
                validate_late_output_ports(
                    node,
                    base,
                    crate::OperatorMetadata::output_ports(&operator),
                    issues,
                );
            }
            Ok(_) => {}
            Err(error) => issues.push(issue(base, "invalid_operator", error.to_string())),
        }
    }
}

fn validate_cross_section_operator(
    node: &NodeSpec,
    index: usize,
    spec: &CrossSectionSpec,
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    if !cross_section_input_valid(node) {
        issues.push(issue(
            format!("graph.nodes[{index}].input_ports"),
            "invalid_ports",
            "cross-section requires one required table input named `input` with an exact schema",
        ));
        return;
    }
    validate_cross_section_build(node, spec, base, issues);
}

fn validate_stream_join_operator(
    node: &NodeSpec,
    index: usize,
    spec: &StreamJoinSpec,
    _mode: CompileMode,
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    if !stream_join_inputs_valid(node) {
        issues.push(issue(
            format!("graph.nodes[{index}].input_ports"),
            "invalid_ports",
            "stream_join requires required exact-schema table inputs named left and right in that order",
        ));
        return;
    }
    validate_stream_join_build(node, spec, base, issues);
}

fn stream_join_inputs_valid(node: &NodeSpec) -> bool {
    node.input_ports.len() == 2 && stream_join_port_pair_valid(node)
}

fn stream_join_port_pair_valid(node: &NodeSpec) -> bool {
    let [left, right] = node.input_ports.as_slice() else {
        return false;
    };
    stream_join_port_valid(left, "left") && stream_join_port_valid(right, "right")
}

fn stream_join_port_valid(port: &PortSpec, name: &str) -> bool {
    port.name == name && port.kind == BatchKind::Table && port.required && !port.schema.is_empty()
}

fn validate_stream_join_build(
    node: &NodeSpec,
    spec: &StreamJoinSpec,
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    let spec_base = format!("{base}.spec");
    let base = spec_base.as_str();
    let reported = issues.len();
    let (left_schema, right_schema) = (&node.input_ports[0].schema, &node.input_ports[1].schema);
    validate_join_key_pairs(spec, left_schema, right_schema, base, issues);
    validate_join_event_times(spec, left_schema, right_schema, base, issues);
    validate_join_output_prefixes(spec, left_schema, right_schema, base, issues);
    if issues.len() == reported {
        validate_stream_join_operator_build(node, spec, base, issues);
    }
}

fn validate_join_key_pairs(
    spec: &StreamJoinSpec,
    left_schema: &[ArrowFieldSpec],
    right_schema: &[ArrowFieldSpec],
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    for (index, (left_key, right_key)) in spec.left_keys().iter().zip(spec.right_keys()).enumerate()
    {
        validate_join_key_pair(
            index,
            left_key,
            right_key,
            left_schema,
            right_schema,
            base,
            issues,
        );
    }
}

fn validate_join_key_pair(
    index: usize,
    left_key: &str,
    right_key: &str,
    left_schema: &[ArrowFieldSpec],
    right_schema: &[ArrowFieldSpec],
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    let sides = [
        ("left", left_key, unique_field(left_schema, left_key)),
        ("right", right_key, unique_field(right_schema, right_key)),
    ];
    let resolved = sides.map(|(side, key, field)| match field {
        None => {
            issues.push(issue(
                format!("{base}.{side}_keys[{index}]"),
                "invalid_join_keys",
                format!("{side}_keys[{index}] names missing or ambiguous column {key}"),
            ));
            None
        }
        Some(field) => Some((side, field)),
    });
    let [Some((_, left_field)), Some((_, right_field))] = resolved else {
        return;
    };
    let left_type = arrow_data_type(&left_field.data_type);
    let right_type = arrow_data_type(&right_field.data_type);
    let compatible = left_type
        .as_ref()
        .zip(right_type.as_ref())
        .is_some_and(|(left, right)| left == right && supported_key_type(left));
    if !compatible {
        issues.push(issue(
            format!("{base}.left_keys[{index}]"),
            "incompatible_key_type",
            format!(
                "join key pair {index} requires identical supported Arrow types; left is {} and right is {}",
                left_type
                    .as_ref()
                    .map_or_else(|| left_field.data_type.clone(), ToString::to_string),
                right_type
                    .as_ref()
                    .map_or_else(|| right_field.data_type.clone(), ToString::to_string),
            ),
        ));
    }
}

fn validate_join_event_times(
    spec: &StreamJoinSpec,
    left_schema: &[ArrowFieldSpec],
    right_schema: &[ArrowFieldSpec],
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    for (side, name, schema) in [
        ("left", spec.left_event_time(), left_schema),
        ("right", spec.right_event_time(), right_schema),
    ] {
        validate_join_event_time(side, name, schema, base, issues);
    }
}

fn validate_join_event_time(
    side: &str,
    name: &str,
    schema: &[ArrowFieldSpec],
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    let Some(field) = unique_field(schema, name) else {
        issues.push(issue(
            format!("{base}.{side}_event_time"),
            "invalid_event_time",
            format!("{side}_event_time names missing or ambiguous column {name}"),
        ));
        return;
    };
    let timestamp = arrow_data_type(&field.data_type).is_some_and(|data_type| match data_type {
        DataType::Timestamp(_, None) => true,
        DataType::Timestamp(_, Some(timezone)) => timezone.as_ref() == "UTC",
        _ => false,
    });
    if timestamp {
        return;
    }
    issues.push(issue(
        format!("{base}.{side}_event_time"),
        "invalid_event_time",
        format!(
            "{side}_event_time must be a timezone-naive or UTC Arrow timestamp; found {}",
            arrow_data_type(&field.data_type)
                .map_or_else(|| field.data_type.clone(), |value| value.to_string())
        ),
    ));
}

fn validate_join_output_prefixes(
    spec: &StreamJoinSpec,
    left_schema: &[ArrowFieldSpec],
    right_schema: &[ArrowFieldSpec],
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    let collision = spec.join_type() == crate::StreamJoinType::Inner
        && left_schema.iter().any(|field| {
            let prefixed = format!("{}__{}", spec.left_prefix(), field.name);
            right_schema
                .iter()
                .any(|other| format!("{}__{}", spec.right_prefix(), other.name) == prefixed)
        });
    if spec.left_prefix() == spec.right_prefix() || collision {
        issues.push(issue(
            format!("{base}.right_prefix"),
            "invalid_output_prefix",
            "right_prefix must differ from left_prefix and produce no output-field collision",
        ));
    }
}

fn validate_stream_join_operator_build(
    node: &NodeSpec,
    spec: &StreamJoinSpec,
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    let (left, right) = (
        port_from_spec(&node.input_ports[0]),
        port_from_spec(&node.input_ports[1]),
    );
    if let (Ok(left), Ok(right)) = (left, right)
        && let (Some(left_schema), Some(right_schema)) =
            (left.schema().cloned(), right.schema().cloned())
        && let Err(error) =
            StreamJoinOperator::new(&node.id, left_schema, right_schema, spec.clone())
    {
        issues.push(issue(base, "invalid_operator", error.to_string()));
    }
}

/// Resolves exactly one schema field by name, or `None` when missing/ambiguous.
fn unique_field<'a>(schema: &'a [ArrowFieldSpec], name: &str) -> Option<&'a ArrowFieldSpec> {
    let mut matches = schema.iter().filter(|field| field.name == name);
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

fn validate_external_operator(
    providers: &ProviderRegistry,
    mode: CompileMode,
    provider: &str,
    name: &str,
    version: &str,
    base: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    match ExternalOperatorSpec::new(provider, name, version, BTreeMap::new()) {
        Ok(_) if !provider_available(providers, mode, provider, name, version) => {
            issues.push(issue(
                base,
                "missing_provider",
                format!("provider {provider}:{name}@{version} is unavailable"),
            ));
        }
        Err(error) => issues.push(issue(base, "invalid_operator", error.to_string())),
        Ok(_) => {}
    }
}

fn provider_available(
    providers: &ProviderRegistry,
    mode: CompileMode,
    provider: &str,
    name: &str,
    version: &str,
) -> bool {
    match mode {
        CompileMode::Batch => providers.resolve_batch(provider, name, version).is_ok(),
        CompileMode::Stream => providers.resolve_stream(provider, name, version).is_ok(),
    }
}

fn validate_udfs(
    references: &[UdfReference],
    base: &str,
    udfs: &UdfRegistrySnapshot,
    issues: &mut Vec<ValidationIssue>,
) {
    for (index, reference) in references.iter().enumerate() {
        let exists = udfs.catalog().iter().any(|entry| {
            entry.provider == reference.provider()
                && entry.name == reference.name()
                && entry.version == reference.version()
                && entry.kind == reference.kind()
        });
        let native_exists =
            reference.kind() != UdfKind::DataFusionScalar || udfs.resolve_native(reference).is_ok();
        if !exists || !native_exists {
            issues.push(issue(
                format!("{base}.udfs[{index}]"),
                "missing_udf",
                format!(
                    "UDF {}:{}@{} is unavailable",
                    reference.provider(),
                    reference.name(),
                    reference.version()
                ),
            ));
        }
    }
}

fn validate_builtin_port_specs(
    ports: &[PortSpec],
    expected_names: &[&str],
    path: &str,
    inputs_must_be_required: bool,
    issues: &mut Vec<ValidationIssue>,
) {
    if ports.is_empty() {
        return;
    }
    let actual = ports
        .iter()
        .map(|port| port.name.as_str())
        .collect::<Vec<_>>();
    if actual != expected_names
        || ports.iter().any(|port| port.kind != BatchKind::Table)
        || (inputs_must_be_required && ports.iter().any(|port| !port.required))
    {
        issues.push(issue(
            path,
            "invalid_ports",
            format!("must be table ports {expected_names:?} in order"),
        ));
    }
}

fn validate_ports(ports: &[PortSpec], path: &str, issues: &mut Vec<ValidationIssue>) {
    let mut port_names = BTreeSet::new();
    for (port_index, port) in ports.iter().enumerate() {
        let base = format!("{path}[{port_index}]");
        if !port_names.insert(port.name.as_str()) {
            issues.push(issue(
                format!("{base}.name"),
                "duplicate_port",
                format!("duplicate port {:?}", port.name),
            ));
        }
        if Port::new(&port.name, port.kind, port.required, None).is_err() {
            issues.push(issue(
                format!("{base}.name"),
                "invalid_port",
                "port name must be a portable SQL identifier",
            ));
        }
        if port.kind != BatchKind::Table && !port.schema.is_empty() {
            issues.push(issue(
                format!("{base}.schema"),
                "array_schema",
                "only table ports may declare an Arrow schema",
            ));
        }
        validate_arrow_fields(&port.schema, &format!("{base}.schema"), issues);
    }
}

fn validate_arrow_fields(schema: &[ArrowFieldSpec], path: &str, issues: &mut Vec<ValidationIssue>) {
    let mut field_names = BTreeSet::new();
    for (field_index, field) in schema.iter().enumerate() {
        let field_base = format!("{path}[{field_index}]");
        if !field_names.insert(field.name.as_str()) {
            issues.push(issue(
                format!("{field_base}.name"),
                "duplicate_field",
                format!("duplicate Arrow field {:?}", field.name),
            ));
        }
        if !is_port_identifier(&field.name) {
            issues.push(issue(
                format!("{field_base}.name"),
                "invalid_field",
                "Arrow field name must be a portable SQL identifier",
            ));
        }
        if arrow_data_type(&field.data_type).is_none() {
            issues.push(issue(
                format!("{field_base}.data_type"),
                "unsupported_arrow_type",
                format!("unsupported Arrow type {:?}", field.data_type),
            ));
        }
    }
}

fn validate_edges(project: &ProjectSpec, issues: &mut Vec<ValidationIssue>) {
    let nodes = project
        .graph
        .nodes
        .iter()
        .map(|node| node.id.as_str())
        .collect::<BTreeSet<_>>();
    let mut unique = BTreeSet::new();
    let mut writers = BTreeMap::new();
    for (index, edge) in project.graph.edges.iter().enumerate() {
        let edge_key = (
            edge.source_node.as_str(),
            edge.source_port.as_str(),
            edge.target_node.as_str(),
            edge.target_port.as_str(),
        );
        let duplicate = !unique.insert(edge_key);
        if duplicate {
            issues.push(issue(
                format!("graph.edges[{index}]"),
                "duplicate_edge",
                "duplicates an earlier edge",
            ));
        } else if let Some(previous) = writers.insert(
            (edge.target_node.as_str(), edge.target_port.as_str()),
            index,
        ) {
            issues.push(issue(
                format!("graph.edges[{index}]"),
                "multiple_writers",
                format!("target input already has a writer at graph.edges[{previous}]"),
            ));
        }
        if !nodes.contains(edge.source_node.as_str()) || !nodes.contains(edge.target_node.as_str())
        {
            issues.push(issue(
                format!("graph.edges[{index}]"),
                "graph_compile",
                "edge references an unknown node",
            ));
        }
    }
}

fn validate_sources(project: &ProjectSpec, issues: &mut Vec<ValidationIssue>) {
    let mut ids = BTreeSet::new();
    let mut inputs = BTreeSet::new();
    for (index, source) in project.data_sources.iter().enumerate() {
        let base = format!("data_sources[{index}]");
        validate_id(&source.id, &format!("{base}.id"), issues);
        if !ids.insert(source.id.as_str()) {
            issues.push(issue(
                format!("{base}.id"),
                "duplicate_id",
                format!("duplicate source ID {:?}", source.id),
            ));
        }
        if source.input.is_empty() || source.input.len() > 160 {
            issues.push(issue(
                format!("{base}.input"),
                "invalid_input",
                "source input must contain 1 to 160 bytes",
            ));
        }
        if !inputs.insert(source.input.as_str()) {
            issues.push(issue(
                format!("{base}.input"),
                "duplicate_input",
                format!("duplicate source input {:?}", source.input),
            ));
        }
        if !matches!(
            source.format.as_str(),
            "inline_json" | "csv" | "json" | "arrow_ipc"
        ) {
            issues.push(issue(
                format!("{base}.format"),
                "unsupported_source_format",
                format!("unsupported source format {:?}", source.format),
            ));
        }
    }
}

fn validate_source_coverage<'a>(
    project: &ProjectSpec,
    expected: impl IntoIterator<Item = &'a str>,
    mode: CompileMode,
    issues: &mut Vec<ValidationIssue>,
) {
    let mut expected = expected.into_iter().collect::<BTreeSet<_>>();
    if mode == CompileMode::Batch {
        let native = project
            .static_inputs
            .iter()
            .filter(|spec| native_static::is_native(spec))
            .map(StaticInputSpec::name)
            .collect::<BTreeSet<_>>();
        expected.retain(|name| !native.contains(name));
    }
    let (configured, configured_len, path) = match mode {
        CompileMode::Batch => (
            project
                .data_sources
                .iter()
                .map(|source| source.input.as_str())
                .chain(project.sources.iter().map(|source| source.binding.as_str()))
                .collect::<BTreeSet<_>>(),
            project.data_sources.len() + project.sources.len(),
            if project.sources.is_empty() {
                "data_sources"
            } else {
                "sources"
            },
        ),
        CompileMode::Stream => (
            project
                .sources
                .iter()
                .map(|source| source.binding.as_str())
                .collect::<BTreeSet<_>>(),
            project.sources.len(),
            "sources",
        ),
    };
    if expected != configured || configured_len != expected.len() {
        issues.push(issue(
            path,
            "source_input_mismatch",
            format!("configured source inputs must be {expected:?}; configured {configured:?}"),
        ));
    }
}

fn validate_sink_coverage<'a>(
    project: &ProjectSpec,
    expected: impl IntoIterator<Item = &'a str>,
    issues: &mut Vec<ValidationIssue>,
) {
    let expected = expected.into_iter().collect::<BTreeSet<_>>();
    let configured = project
        .sinks
        .iter()
        .map(|sink| sink.binding.as_str())
        .collect::<BTreeSet<_>>();
    if expected != configured || project.sinks.len() != expected.len() {
        issues.push(issue(
            "sinks",
            "sink_output_mismatch",
            format!("configured sink outputs must be {expected:?}; configured {configured:?}"),
        ));
    }
}

fn validate_run_options(options: &RunOptions, issues: &mut Vec<ValidationIssue>) {
    validate_range(
        options.max_input_bytes,
        1,
        MAX_INPUT_BYTES,
        "runtime.options.max_input_bytes",
        issues,
    );
    validate_range(
        options.max_rows,
        1,
        MAX_ROWS,
        "runtime.options.max_rows",
        issues,
    );
    validate_range(
        options.timeout_seconds,
        1,
        MAX_TIMEOUT_SECONDS,
        "runtime.options.timeout_seconds",
        issues,
    );
    validate_range(
        options.memory_limit_mb,
        MIN_MEMORY_MB,
        MAX_MEMORY_MB,
        "runtime.options.memory_limit_mb",
        issues,
    );
    validate_range(
        options.output_rows,
        1,
        MAX_OUTPUT_ROWS,
        "runtime.options.output_rows",
        issues,
    );
}

fn validate_range<T>(
    value: T,
    minimum: T,
    maximum: T,
    path: &str,
    issues: &mut Vec<ValidationIssue>,
) where
    T: Copy + Ord + std::fmt::Display,
{
    if value < minimum || value > maximum {
        issues.push(issue(
            path,
            "out_of_range",
            format!("must be between {minimum} and {maximum}; received {value}"),
        ));
    }
}

fn validate_maximum<T>(value: T, maximum: T, path: &str, issues: &mut Vec<ValidationIssue>)
where
    T: Copy + Ord + std::fmt::Display,
{
    if value > maximum {
        issues.push(issue(
            path,
            "out_of_range",
            format!("must be at most {maximum}; received {value}"),
        ));
    }
}

fn validate_id(value: &str, path: &str, issues: &mut Vec<ValidationIssue>) {
    if !is_id(value) {
        issues.push(issue(
            path,
            "invalid_id",
            "must start with an ASCII letter and contain at most 64 letters, digits, '_' or '-'",
        ));
    }
}

fn validate_required(value: &str, path: &str, maximum: usize, issues: &mut Vec<ValidationIssue>) {
    if value.trim().is_empty() {
        issues.push(issue(path, "required", "must not be empty"));
    } else if value.len() > maximum {
        issues.push(issue(
            path,
            "out_of_range",
            format!("must contain at most {maximum} bytes"),
        ));
    }
}

fn is_id(value: &str) -> bool {
    value.len() <= 64
        && value
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

fn is_port_identifier(value: &str) -> bool {
    let mut bytes = value.bytes();
    bytes
        .next()
        .is_some_and(|first| first == b'_' || first.is_ascii_alphabetic())
        && bytes.all(|byte| byte == b'_' || byte.is_ascii_alphanumeric())
}

fn primitive_arrow_data_type(value: &str) -> Option<DataType> {
    Some(match value {
        "bool" => DataType::Boolean,
        "date32" => DataType::Date32,
        "date64" => DataType::Date64,
        "float32" => DataType::Float32,
        "float64" => DataType::Float64,
        "int8" => DataType::Int8,
        "int16" => DataType::Int16,
        "int32" => DataType::Int32,
        "int64" => DataType::Int64,
        "large_string" => DataType::LargeUtf8,
        "string" => DataType::Utf8,
        "time32[s]" => DataType::Time32(TimeUnit::Second),
        "time64[us]" => DataType::Time64(TimeUnit::Microsecond),
        "timestamp[ms]" => DataType::Timestamp(TimeUnit::Millisecond, None),
        "timestamp[us]" => DataType::Timestamp(TimeUnit::Microsecond, None),
        "timestamp[us, UTC]" => DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        "uint8" => DataType::UInt8,
        "uint16" => DataType::UInt16,
        "uint32" => DataType::UInt32,
        "uint64" => DataType::UInt64,
        _ => return None,
    })
}

struct ParsedArrowFieldType {
    data_type: DataType,
    dictionary_ordered: Option<bool>,
}

fn supported_decimal128(precision: u8, scale: i8) -> bool {
    (1..=38).contains(&precision) && u8::try_from(scale).is_ok_and(|scale| scale <= precision)
}

fn decimal128_data_type(value: &str) -> Option<DataType> {
    let (precision, scale) = value
        .strip_prefix("decimal128(")?
        .strip_suffix(')')?
        .split_once(", ")?;
    let precision: u8 = precision.parse().ok()?;
    let scale: i8 = scale.parse().ok()?;
    supported_decimal128(precision, scale).then_some(DataType::Decimal128(precision, scale))
}

fn parse_arrow_field_type(value: &str) -> Option<ParsedArrowFieldType> {
    if let Some(data_type) =
        primitive_arrow_data_type(value).or_else(|| decimal128_data_type(value))
    {
        return Some(ParsedArrowFieldType {
            data_type,
            dictionary_ordered: None,
        });
    }
    let dictionary = value.strip_prefix("dictionary<index=")?.strip_suffix('>')?;
    let (index, value_and_ordered) = dictionary.split_once(";value=")?;
    let (value, ordered) = value_and_ordered.split_once(";ordered=")?;
    let index = primitive_arrow_data_type(index)?;
    if !matches!(
        index,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
    ) {
        return None;
    }
    let value = primitive_arrow_data_type(value)?;
    let ordered = match ordered {
        "false" => false,
        "true" => true,
        _ => return None,
    };
    Some(ParsedArrowFieldType {
        data_type: DataType::Dictionary(Box::new(index), Box::new(value)),
        dictionary_ordered: Some(ordered),
    })
}

fn arrow_field(spec: &ArrowFieldSpec) -> Option<Field> {
    let parsed = parse_arrow_field_type(&spec.data_type)?;
    Some(
        Field::new(&spec.name, parsed.data_type, spec.nullable)
            .with_dict_is_ordered(parsed.dictionary_ordered.unwrap_or(false)),
    )
}

fn arrow_data_type(value: &str) -> Option<DataType> {
    parse_arrow_field_type(value).map(|parsed| parsed.data_type)
}

fn canonical_primitive_arrow_type(data_type: &DataType) -> Option<&'static str> {
    Some(match data_type {
        DataType::Boolean => "bool",
        DataType::Date32 => "date32",
        DataType::Date64 => "date64",
        DataType::Float32 => "float32",
        DataType::Float64 => "float64",
        DataType::Int8 => "int8",
        DataType::Int16 => "int16",
        DataType::Int32 => "int32",
        DataType::Int64 => "int64",
        DataType::LargeUtf8 => "large_string",
        DataType::Utf8 => "string",
        DataType::Time32(TimeUnit::Second) => "time32[s]",
        DataType::Time64(TimeUnit::Microsecond) => "time64[us]",
        DataType::Timestamp(TimeUnit::Millisecond, None) => "timestamp[ms]",
        DataType::Timestamp(TimeUnit::Microsecond, None) => "timestamp[us]",
        DataType::Timestamp(TimeUnit::Microsecond, Some(zone)) if zone.as_ref() == "UTC" => {
            "timestamp[us, UTC]"
        }
        DataType::UInt8 => "uint8",
        DataType::UInt16 => "uint16",
        DataType::UInt32 => "uint32",
        DataType::UInt64 => "uint64",
        _ => return None,
    })
}

pub(crate) fn canonical_arrow_field_type(field: &Field) -> Option<String> {
    if let DataType::Decimal128(precision, scale) = *field.data_type() {
        return supported_decimal128(precision, scale)
            .then(|| format!("decimal128({precision}, {scale})"));
    }
    let DataType::Dictionary(index, value) = field.data_type() else {
        return canonical_primitive_arrow_type(field.data_type()).map(str::to_owned);
    };
    let index = canonical_primitive_arrow_type(index)?;
    if !matches!(
        index,
        "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16" | "uint32" | "uint64"
    ) {
        return None;
    }
    let value = canonical_primitive_arrow_type(value)?;
    let ordered = field.dict_is_ordered()?;
    Some(format!(
        "dictionary<index={index};value={value};ordered={ordered}>"
    ))
}

fn operator_udfs(operator: &OperatorSpec) -> &[UdfReference] {
    match operator {
        OperatorSpec::Expression { udfs, .. }
        | OperatorSpec::Sql { udfs, .. }
        | OperatorSpec::SnapshotSql { udfs, .. }
        | OperatorSpec::AlignedSnapshotSql { udfs, .. } => udfs,
        OperatorSpec::Union
        | OperatorSpec::BoundedOver { .. }
        | OperatorSpec::BoundedOrder { .. }
        | OperatorSpec::Distinct { .. }
        | OperatorSpec::Window { .. }
        | OperatorSpec::Rolling { .. }
        | OperatorSpec::CrossSection { .. }
        | OperatorSpec::StreamJoin { .. }
        | OperatorSpec::StreamAsofJoin { .. }
        | OperatorSpec::External { .. } => &[],
    }
}

fn issue(
    path: impl Into<String>,
    code: impl Into<String>,
    message: impl Into<String>,
) -> ValidationIssue {
    ValidationIssue {
        path: path.into(),
        code: code.into(),
        message: message.into(),
    }
}

fn validation_error(issue: &ValidationIssue) -> CalcFlowError {
    CalcFlowError::Format {
        message: format!("{} [{}]: {}", issue.path, issue.code, issue.message),
    }
}

fn graph_error_path(project: &ProjectSpec, error: &CalcFlowError) -> String {
    let message = error.to_string();
    project
        .graph
        .edges
        .iter()
        .enumerate()
        .find(|(_, edge)| {
            message.contains(&edge.source_node)
                || message.contains(&edge.target_node)
                || message.contains(&edge.source_port)
                || message.contains(&edge.target_port)
        })
        .map_or_else(
            || "graph".into(),
            |(index, _)| format!("graph.edges[{index}]"),
        )
}

fn deserialize_format_version<'de, D>(deserializer: D) -> std::result::Result<u32, D::Error>
where
    D: Deserializer<'de>,
{
    let version = u32::deserialize(deserializer)?;
    if version == PROJECT_FORMAT_VERSION {
        Ok(version)
    } else {
        Err(D::Error::custom(format!(
            "project format version {version} is unsupported; expected {PROJECT_FORMAT_VERSION}"
        )))
    }
}

fn deserialize_finite<'de, D>(deserializer: D) -> std::result::Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    let value = f64::deserialize(deserializer)?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(D::Error::custom("position coordinate must be finite"))
    }
}

const fn default_true() -> bool {
    true
}

fn default_input() -> String {
    "input".into()
}

fn default_output() -> String {
    "output".into()
}

fn required_order_fetch<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<u64>, D::Error> {
    Option::<u64>::deserialize(deserializer)
}

struct OrderFetchSchema;
impl JsonSchema for OrderFetchSchema {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "OrderFetch".into()
    }
    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({"type":["integer","null"],"minimum":0,"maximum":4_294_967_295_u64})
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ArrowFieldSpec, CompileMode, ProjectBindingSecretResolver, ProjectSpec,
        canonical_arrow_field_type, field_from_spec, validate_join_event_time, validate_runtime,
    };
    use crate::{SecretReference, SecretResolver, SecretResolverKind};
    use std::collections::BTreeMap;

    #[test]
    fn cpu_project_stream_defaults_use_large_batch_without_implicit_byte_limit() {
        let defaults = super::StreamRunOptions::default();
        assert_eq!(defaults.max_batch_rows, 1_000_000);
        assert_eq!(defaults.max_batch_bytes, usize::MAX);
        let runtime = super::RuntimeSpec::Stream(defaults);
        let encoded = serde_json::to_value(&runtime).unwrap();
        assert_eq!(encoded["options"]["max_batch_rows"], 1_000_000);
        assert_eq!(encoded["options"]["max_batch_bytes"], usize::MAX);
        assert_eq!(
            serde_json::from_value::<super::RuntimeSpec>(encoded).unwrap(),
            runtime
        );
    }

    #[test]
    fn test_project_v3_empty_stream_options_preserve_historical_values() {
        let historical = serde_json::json!({
            "checkpoint_interval_ms": 30_000,
            "max_batch_rows": 10_000,
            "max_batch_bytes": 64 << 20,
        });
        for value in [
            serde_json::json!({"mode": "stream", "options": {}}),
            serde_json::json!({"mode": "stream", "options": historical}),
        ] {
            let runtime: super::RuntimeSpec = serde_json::from_value(value).unwrap();
            let encoded = serde_json::to_value(runtime).unwrap();
            assert_eq!(encoded["options"], historical);
        }
    }

    #[test]
    fn test_project_v3_missing_stream_options_remain_invalid() {
        let error = serde_json::from_value::<super::RuntimeSpec>(serde_json::json!({
            "mode": "stream",
        }))
        .unwrap_err();
        assert!(error.to_string().contains("missing field `options`"));
    }

    #[test]
    fn test_project_v3_partial_stream_options_preserve_explicit_values() {
        for (options, rows, bytes) in [
            (
                serde_json::json!({"max_batch_rows": 1_000_000}),
                1_000_000,
                64 << 20,
            ),
            (
                serde_json::json!({"max_batch_bytes": usize::MAX}),
                10_000,
                usize::MAX,
            ),
        ] {
            let parsed: super::StreamRunOptions = serde_json::from_value(options).unwrap();
            assert_eq!(parsed.checkpoint_interval_ms, 30_000);
            assert_eq!(parsed.max_batch_rows, rows);
            assert_eq!(parsed.max_batch_bytes, bytes);
        }
    }

    #[test]
    fn cpu_project_stream_accepts_address_space_byte_budget() {
        let project: ProjectSpec = serde_json::from_value(serde_json::json!({
            "format_version": 3,
            "id": "large-batch",
            "name": "large-batch",
            "runtime": {
                "mode": "stream",
                "options": {
                    "max_batch_rows": 1_000_000,
                    "max_batch_bytes": usize::MAX
                }
            },
            "graph": {"name": "large-batch", "nodes": []}
        }))
        .unwrap();
        let mut issues = Vec::new();
        validate_runtime(&project, CompileMode::Stream, &mut issues);
        assert!(issues.is_empty(), "{issues:?}");
    }

    #[test]
    fn declared_secret_slot_is_present_even_when_its_value_is_unavailable() {
        let reference = SecretReference::new(SecretResolverKind::Registered, "backing-secret")
            .expect("reference");
        let resolver = ProjectBindingSecretResolver::new(
            BTreeMap::from([("sasl_password".into(), reference)]),
            None,
        );
        let requested =
            SecretReference::new(SecretResolverKind::Registered, "sasl_password").expect("slot");
        assert_eq!(resolver.has_reference(&requested), Some(true));
        assert!(resolver.resolve(&requested).is_err());
        let absent =
            SecretReference::new(SecretResolverKind::Registered, "other").expect("absent slot");
        assert_eq!(resolver.has_reference(&absent), Some(false));
    }

    #[test]
    fn project_stream_runtime_accepts_explicit_large_batch_budget() {
        let project: ProjectSpec = serde_json::from_value(serde_json::json!({
            "format_version": 3,
            "id": "bounded",
            "name": "bounded",
            "runtime": {
                "mode": "stream",
                "options": {
                    "max_batch_rows": 5_000_000,
                    "max_batch_bytes": (256 << 20) + 1
                }
            },
            "graph": {"name": "bounded", "nodes": []}
        }))
        .unwrap();
        let mut issues = Vec::new();
        validate_runtime(&project, CompileMode::Stream, &mut issues);
        assert!(issues.is_empty(), "{issues:?}");
    }

    #[test]
    fn stream_join_event_time_accepts_naive_and_utc_timestamps() {
        for data_type in ["timestamp[us]", "timestamp[us, UTC]"] {
            let mut issues = Vec::new();
            validate_join_event_time(
                "left",
                "ts",
                &[ArrowFieldSpec {
                    name: "ts".into(),
                    data_type: data_type.into(),
                    nullable: false,
                }],
                "graph.nodes[0].operator.spec",
                &mut issues,
            );
            assert!(issues.is_empty(), "{data_type}: {issues:?}");
        }
    }

    #[test]
    fn fixed_decimal128_is_a_portable_exact_schema_type() {
        let spelling = "decimal128(38, 6)";
        let field = field_from_spec(&ArrowFieldSpec {
            name: "value".into(),
            data_type: spelling.into(),
            nullable: true,
        })
        .unwrap();
        assert_eq!(field.data_type(), &super::DataType::Decimal128(38, 6));
        assert_eq!(
            canonical_arrow_field_type(&field).as_deref(),
            Some(spelling)
        );
        for invalid in ["decimal128(0, 0)", "decimal128(39, 1)", "decimal128(3, 4)"] {
            assert!(super::arrow_data_type(invalid).is_none(), "{invalid}");
        }
    }

    #[test]
    fn dictionary_type_spellings_round_trip_all_frozen_combinations() {
        let indices = [
            "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
        ];
        let values = [
            "bool",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "float32",
            "float64",
            "string",
            "large_string",
            "date32",
            "date64",
            "time32[s]",
            "time64[us]",
            "timestamp[ms]",
            "timestamp[us]",
            "timestamp[us, UTC]",
        ];

        for index in indices {
            for value in values {
                for ordered in [false, true] {
                    let spelling =
                        format!("dictionary<index={index};value={value};ordered={ordered}>");
                    let field = field_from_spec(&ArrowFieldSpec {
                        name: "value".into(),
                        data_type: spelling.clone(),
                        nullable: true,
                    })
                    .unwrap();

                    assert_eq!(field.dict_is_ordered(), Some(ordered), "{spelling}");
                    assert_eq!(canonical_arrow_field_type(&field), Some(spelling));
                }
            }
        }
    }

    #[test]
    fn dictionary_type_parser_rejects_non_canonical_and_nested_spellings() {
        for spelling in [
            "dictionary<index=float32;value=string;ordered=false>",
            "dictionary<index=int32;value=binary;ordered=false>",
            "dictionary<index=int32;value=dictionary<index=int8;value=string;ordered=false>;ordered=false>",
            "dictionary<value=string;index=int32;ordered=false>",
            "dictionary<index=int32;value=string>",
            "dictionary<index=int32;value=string;ordered=False>",
            "dictionary<index=int32;value=string;ordered=false >",
            "dictionary<index=int32; value=string;ordered=false>",
        ] {
            assert!(
                field_from_spec(&ArrowFieldSpec {
                    name: "value".into(),
                    data_type: spelling.into(),
                    nullable: true,
                })
                .is_err(),
                "{spelling} must be rejected"
            );
        }
    }
}
