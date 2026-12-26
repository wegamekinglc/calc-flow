//! Calc Flow's Rust-native calculation engine.
//!
//! The public surface splits operators and plans by lifecycle (v3, plan
//! section 1.3): [`BatchOperator`] and [`BatchExecutionPlan`] run finite
//! one-shot graphs; [`StreamOperator`] and [`StreamExecutionPlan`] compile
//! continuously running graphs executed by the streaming runtime.
//!
//! The removed v2 continuous-runtime owners and checkpoint store are not
//! available after the A6 cutover. [`StreamSession`] is the supported
//! caller-driven push API; the removed `StreamingRunner::step` stays absent.
//!
//! ```compile_fail
//! use calc_flow::MicroBatchRunner;
//! ```
//!
//! ```compile_fail
//! use calc_flow::FileCheckpointStore;
//! ```
//!
//! ```compile_fail
//! use calc_flow::StreamingRunner;
//!
//! fn removed_push_step() {
//!     let _ = StreamingRunner::step;
//! }
//! ```

// Test builds hit a spanless false positive in clippy's `large_stack_arrays`
// (rust-lang/rust-clippy#12586): its stateful `vec!` suppression cache flips
// with unrelated test additions, reporting a phantom array at the crate root.
// Production targets keep the lint.
#![cfg_attr(test, allow(clippy::large_stack_arrays))]

pub mod array;

mod accumulate;
mod batch;
mod config;
mod connector;
mod context;
mod continuous;
pub mod dataframe;
mod datafusion;
mod datafusion_interval;
mod datafusion_predicate;
mod datafusion_rolling;
mod datafusion_template;
mod datafusion_window_sort;
mod error;
mod expression;
mod json;
mod operator;
mod pipeline;
pub mod program;
mod project_store;
mod query_analysis;
mod runtime;
pub mod sql;
mod state;
mod state_memory_pool;
mod static_input;
mod time;
mod udf;

pub use ::datafusion::arrow;
pub use batch::{
    Batch, BatchKind, BatchMetadata, ExternalPayload, StaticArraySnapshot, StaticArrayValues,
    TableBatch,
};
pub use config::{
    ArrowFieldSpec, BatchConnectorPlan, CompiledProjectSource, ConnectorRef, DataSourceSpec,
    DeliveryRequest, EdgeSpec, FormatRef, NodeSpec, OperatorSpec, PROJECT_FORMAT_VERSION,
    PipelineSpec, PortSpec, PositionSpec, ProjectSinkBinding, ProjectSourceBinding, ProjectSpec,
    ProjectWatermarkPolicy, RunOptions, RuntimeSpec, StateConfig, StreamRunOptions,
    ValidationIssue, ValidationReport, compile_batch_connector_project, compile_project,
    compile_stream_connector_results, compile_stream_project, compile_stream_project_graph,
    project_json_schema, validate_batch_connector_project, validate_project,
};
pub use connector::{
    ConnectorCapabilities, ConnectorDescriptor, ConnectorError, ConnectorFactories,
    ConnectorIdentity, ConnectorKind, ConnectorOperation, ConnectorRegistry,
    ConnectorRegistrySnapshot, ConnectorSinkFactory, ConnectorSourceFactory, DecodeBounds,
    DeliveryCapability, DeliveryParticipant, DeliveryProof, EnvironmentSecretResolver,
    FiniteSinkFactory, FiniteSourceFactory, FiniteWriteContext, FiniteWriteReceipt, FormatDecoder,
    FormatDescriptor, FormatEncoder, FormatIdentity, OpenedFiniteSource, ParticipantRole,
    ReplayCapability, SecretHandle, SecretReference, SecretResolver, SecretResolverKind,
    TransactionSupport, WatermarkSupport, validate_connector_options, validate_delivery_guarantee,
};
pub use context::{CancellationToken, RunContext};
pub use continuous::{
    CheckpointPhase, CheckpointPreflightReport, CheckpointStatus, ComponentKind, Cursor,
    DurableCursorAcknowledger, EdgeStatus, JobOutcome, JobState, JobStatus,
    ManagedCheckpointRuntime, NativeWatermarkCapability, OperatorStateValidation,
    OperatorStateValidationReport, OperatorStatus, OutputDeliveryStatus, ReplayPositioning,
    RollingCallbackMetrics, RollingMetrics, SinkBinding, SinkDelivery, SinkRecovery, SinkStatus,
    SourceBinding, SourceBoundedness, SourceCapabilities, SourceCheckpointGate,
    SourceDeliveryCapability, SourceEvent, SourceHistoryReplayFactory, SourceSchema, SourceStatus,
    StreamSink, StreamSource, StreamingError, StreamingErrorCategory, StreamingFailureReason,
    StreamingJob, StreamingRunner, StreamingRunnerOptions, TerminalCause, TransactionalStreamSink,
    VerifiedCheckpointPreflightReport, WatermarkPolicy,
};
pub use dataframe::{
    AggregateExpr, ColumnExpr, InputOptions, JoinOutputOrdering, LiteralValue, NamedAggregate,
    NamedExpr, TableExpr, count_rows, lit, table_input,
};
pub use datafusion::{
    DATAFUSION_ACTIVE_ENTITIES_METADATA_KEY, DataFusionConfig, DataFusionParallelismMode,
    DataFusionQueryMetric, DataFusionRuntime,
};
pub use error::{CalcFlowError, Result};
pub use json::{JsonMap, MAX_JSON_DEPTH, canonical_json};
pub(crate) use operator::HotProjection;
pub use operator::{
    AggregateFunction, AggregateSpec, AnalyticExpr, AsofJoinSide, AsofLatePolicy, AsofStateLimits,
    BatchOperator, BatchOperatorContext, BatchOperatorFactory, BoundedOrderOperator,
    CROSS_SECTION_CONFIGURATION_VERSION, CROSS_SECTION_STATE_LAYOUT_VERSION,
    CrossSectionGroupingSpec, CrossSectionOperator, CrossSectionOutputSpec, CrossSectionSpec,
    CrossSectionValuePolicy, DistinctHistory, DistinctOperator, DistinctSpec, EdgeCollector,
    ExpressionOperator, ExternalOperatorSpec, IngressProgress, IngressProgressSnapshot,
    IngressState, JoinStateLimits, JoinTimeBounds, LateErrorScope, LatePolicySpec,
    MAX_WINDOW_OVERLAP, MacdComponent, NodeOperator, NullPlacement, OperatorMetadata,
    OperatorStateSnapshot, OverOrder, OverSpec, OverWindow, Port, ProviderRegistry,
    ROLLING_COLUMNAR_STATE_LAYOUT_VERSION, ROLLING_CONFIGURATION_VERSION,
    ROLLING_CUMULATIVE_STATE_LAYOUT_VERSION, ROLLING_EWMA_STATE_LAYOUT_VERSION,
    ROLLING_INDICATOR_STATE_LAYOUT_VERSION, ROLLING_MACD_STATE_LAYOUT_VERSION,
    ROLLING_STATE_LAYOUT_VERSION, RankTieMethod, RollingFloatPrimitiveSpec, RollingFrameSpec,
    RollingOperator, RollingOutputSpec, RollingSpec, RollingValuePolicy, RowsFrame,
    STREAM_JOIN_MAX_SAFE_JSON_INTEGER, STREAM_JOIN_STATE_ROW_OVERHEAD_BYTES_V1,
    SnapshotSqlOperator, SortDirection, SortHistory, SortKey, SortSpec, SortTies, SortWindow,
    SqlAggregateOutputMode, SqlOperator, StateBudget, StateSegment, StreamAsofJoinOperator,
    StreamAsofJoinSideStatus, StreamAsofJoinSpec, StreamAsofJoinStatus, StreamCollector,
    StreamJoinOperator, StreamJoinSideStatus, StreamJoinSpec, StreamJoinStatus, StreamJoinType,
    StreamOperator, StreamOperatorContext, StreamOperatorFactory, StreamOperatorLifecycle,
    UnionOperator, WindowAggregateOperator, WindowGeometry, WindowSpec,
};
pub use pipeline::{
    BatchExecutionPlan, DeliveryGuarantee, Edge, EdgeBudget, ExecutionOptions, NodeTiming,
    PipelineBuilder, PortEndpoint, RunMetadata, RunResult, StreamExecutionPlan, StreamRequirements,
    StreamRuntimeConfig,
};
pub use program::{CompileMode, CompileOptions, Program, UpdateSemantics};
pub use project_store::{
    FileProjectStore, MAX_PROJECT_DOCUMENT_BYTES, ProjectStore, export_project_json,
    export_project_yaml, import_project_json, import_project_json_with_limit, import_project_yaml,
    import_project_yaml_with_limit,
};
pub use query_analysis::{
    AnalysisOptions, Comparison, ComparisonCutoff, ComparisonOrdering, HistoryScope,
    InputInterpretation, PortabilityRequest, QueryAnalysis, QueryDiagnostic, QueryEdgeFacts,
    QueryEdgeModeFacts, QueryFinality, QueryModeFacts, QueryNodeFacts, QueryOrderingFacts,
    QueryRowOrder, QuerySortKey, QueryTemporalIdentity, QueryTieOrder, SupportStatus, UpdateKind,
};
pub use runtime::{
    ChannelMetrics, EdgeReceiver, EdgeSender, EnvelopeCost, SessionOutput, SessionWatermark,
    StreamJobContext, StreamMessage, StreamMessageKind, StreamSession, StreamSessionOptions,
    edge_channel,
};
pub use state::{
    CheckpointManifest, CheckpointManifestFields, CheckpointVerificationStats, CursorManifestEntry,
    LocalStateBackend, MANIFEST_FORMAT_VERSION, MAX_MANIFEST_DOCUMENT_BYTES, ManifestExpectation,
    ManifestIngressState, OperatorIngressManifestEntry, OperatorManifestEntry, RecoveryStatus,
    RetentionClass, SOURCE_HISTORY_FORMAT_VERSION, SinkDeliveryManifest, SinkManifestEntry,
    SourceHistoryBytes, SourceHistoryContext, SourceHistoryLimits, SourceHistoryManifestEntry,
    SourceHistorySegmentHandle, SourceHistorySpec, SourceManifestEntry,
    SourceWatermarkManifestState, StateBackend, StateHandle, StateLineageBackend, StateLineageKey,
    export_checkpoint, inspect_checkpoint, verify_checkpoint,
};
pub use static_input::{
    STATIC_INPUT_DIGEST_VERSION, StaticInputDigest, StaticInputSpec, StaticMutability,
};
pub use time::{Epoch, EventTime};
pub use udf::{
    UdfCatalogEntry, UdfKind, UdfReference, UdfRegistry, UdfRegistrySnapshot,
    validate_selected_udfs,
};

/// The crate version used by project and package diagnostics.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
#[cfg(feature = "benchmark-internals")]
#[doc(hidden)]
pub mod benchmark_internals;

#[doc(hidden)]
pub use query_analysis::analyze_query_graph_json;
