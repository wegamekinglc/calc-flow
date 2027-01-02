//! Source-driven continuous streaming lifecycle.
//!
//! This module implements the crate-root A6 continuous runtime façade.
//!
//! The complete lifecycle owns connectors from binding through terminal
//! cleanup:
//!
//! ```no_run
//! use std::collections::BTreeMap;
//! use async_trait::async_trait;
//! use calc_flow::{
//!     Batch, ExpressionOperator, JsonMap, PipelineBuilder, Result, StreamRequirements,
//!     Cursor, ManagedCheckpointRuntime, NativeWatermarkCapability, ReplayPositioning,
//!     SinkBinding, SinkRecovery, SourceBinding, SourceCapabilities,
//!     SourceDeliveryCapability, SourceEvent, SourceSchema, StreamSource, StreamingRunner,
//!     TransactionalStreamSink, UdfRegistry,
//! };
//!
//! struct Orders;
//!
//! #[async_trait]
//! impl StreamSource for Orders {
//!     fn capabilities(&self) -> SourceCapabilities {
//!         SourceCapabilities {
//!             replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
//!             delivery: SourceDeliveryCapability::Lossless,
//!             max_batch_rows: 1,
//!             max_batch_bytes: 1024,
//!             schema: SourceSchema::DynamicOrUnknown,
//!             native_watermarks: NativeWatermarkCapability::EmitsNative,
//!         }
//!     }
//!     async fn open(&mut self, _: Option<Cursor>) -> Result<()> { Ok(()) }
//!     async fn next(&mut self) -> Result<Option<SourceEvent>> {
//!         std::future::pending().await
//!     }
//!     async fn close(&mut self) -> Result<()> { Ok(()) }
//! }
//!
//! struct Archive;
//!
//! #[async_trait]
//! impl TransactionalStreamSink for Archive {
//!     async fn open(&mut self) -> Result<()> { Ok(()) }
//!     async fn begin_epoch(&mut self, _: calc_flow::Epoch) -> Result<()> { Ok(()) }
//!     async fn write(&mut self, _: &Batch) -> Result<()> { Ok(()) }
//!     async fn pre_commit(&mut self, _: calc_flow::Epoch) -> Result<JsonMap> {
//!         Ok(JsonMap::new())
//!     }
//!     async fn commit(&mut self, _: calc_flow::Epoch, _: &JsonMap) -> Result<()> { Ok(()) }
//!     async fn abort(&mut self, _: calc_flow::Epoch, _: Option<&JsonMap>) -> Result<()> { Ok(()) }
//!     async fn recover(&mut self, _: &SinkRecovery) -> Result<()> { Ok(()) }
//!     async fn close(&mut self) -> Result<()> { Ok(()) }
//! }
//!
//! # #[tokio::main]
//! # async fn main() -> Result<()> {
//! let plan = PipelineBuilder::new("orders")?
//!     .add_node(
//!         "total",
//!         Box::new(ExpressionOperator::new(
//!             "total", "total = price * quantity", Vec::new(), None, Vec::new(),
//!         )?),
//!     )?
//!     .compile_stream(&UdfRegistry::new().snapshot(), &StreamRequirements::default())?;
//! let source_id = plan.source_binding_ids()[0].to_owned();
//! let output_id = plan.sink_binding_ids()[0].to_owned();
//! let runner = StreamingRunner::new(
//!     plan,
//!     BTreeMap::from([(source_id, SourceBinding::new(Orders))]),
//!     BTreeMap::from([(
//!         output_id,
//!         vec![SinkBinding::transactional("archive", Archive)?],
//!     )]),
//!     ManagedCheckpointRuntime::new(".calc-flow-continuous")?,
//! )?;
//! let job = runner.start().await?;
//! let completed_epoch = job.trigger_checkpoint().await?;
//! assert_eq!(job.status().checkpoint.last_completed_epoch, Some(completed_epoch));
//! let outcome = job.shutdown().await;
//! assert!(outcome.completed_epoch >= Some(completed_epoch));
//! # Ok(())
//! # }
//! ```
//!
//! A runner is a one-shot owner. Calling [`StreamingRunner::start`] consumes
//! it and returns the sole [`StreamingJob`] lifecycle owner.
//!
//! ```compile_fail
//! # async fn reuse(runner: calc_flow::StreamingRunner) {
//! let _first = runner.start().await;
//! let _second = runner.start().await; // the runner was moved
//! # }
//! ```
//!
//! A job is likewise the sole lifecycle owner and cannot be cloned.
//!
//! ```compile_fail
//! # fn clone_job(job: calc_flow::StreamingJob) {
//! let _second_owner = job.clone();
//! # }
//! ```
//!
//! Connector traits are object-safe and require `Send`; a connector that
//! retains non-`Send` state cannot be bound to the runtime.
//!
//! ```compile_fail
//! use std::rc::Rc;
//! use async_trait::async_trait;
//! use calc_flow::{Cursor, SourceCapabilities, SourceEvent, StreamSource};
//!
//! struct LocalOnly(Rc<()>);
//!
//! #[async_trait]
//! impl StreamSource for LocalOnly {
//!     fn capabilities(&self) -> SourceCapabilities { todo!() }
//!     async fn open(&mut self, _: Option<Cursor>) -> calc_flow::Result<()> { Ok(()) }
//!     async fn next(&mut self) -> calc_flow::Result<Option<SourceEvent>> { Ok(None) }
//!     async fn close(&mut self) -> calc_flow::Result<()> { Ok(()) }
//! }
//! ```

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    path::{Path, PathBuf},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;

#[cfg(test)]
use crate::runtime::streaming::runner::CheckpointMetrics;
use crate::{
    Batch, CalcFlowError, CancellationToken, Epoch, JsonMap, ManifestIngressState, Result,
    RetentionClass, StaticInputDigest, StreamExecutionPlan, StreamJobContext, StreamJoinStatus,
    StreamRuntimeConfig,
    runtime::streaming::{
        checkpoint::ManagedCheckpointRuntime as InternalManagedCheckpointRuntime,
        job::{
            ContinuousJobSpec, M2DeliveryMode, NamedSinkBinding, NamedSourceBinding,
            OrdinarySinkBinding, OrdinaryStreamSink, OwningContinuousJob,
            TransactionalStreamSink as InternalTransactionalStreamSink,
        },
        progress::{
            DeclaredSchema, NativeWatermarkCapability as InternalNativeWatermarkCapability,
            ReplayPositioningCapability, WatermarkPolicy as InternalWatermarkPolicy,
        },
        projection,
        runner::{OneShotContinuousRunner, StartFailure},
        source_task::{
            Cursor as InternalCursor,
            DurableCursorAcknowledger as InternalDurableCursorAcknowledger,
            SourceBinding as InternalSourceBinding,
            SourceCapabilities as InternalSourceCapabilities,
            SourceCheckpointGate as InternalSourceCheckpointGate,
            SourceDeliveryCapability as InternalSourceDeliveryCapability,
            SourceEvent as InternalSourceEvent, StreamSource as InternalStreamSource,
        },
    },
    state::{
        CheckpointVerificationStats, PreparedManifestIdentity, select_runner_checkpoint,
        v4::V4Manifest, verify_objects,
    },
};

pub use crate::operator::rolling_metrics::{RollingCallbackMetrics, RollingMetrics};
pub use crate::runtime::streaming::projection::{
    CheckpointPhase, CheckpointStatus, ComponentKind, EdgeStatus, JobOutcome, JobState, JobStatus,
    OperatorStatus, OutputDeliveryStatus, SinkDelivery, SinkStatus, SourceStatus, StreamingError,
    StreamingErrorCategory, StreamingFailureReason, TerminalCause,
};

static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

/// Source-defined position owned by one stable source binding.
#[derive(Clone, Eq, PartialEq)]
pub struct Cursor {
    inner: InternalCursor,
}

impl Cursor {
    pub(crate) fn from_internal(inner: InternalCursor) -> Self {
        Self { inner }
    }

    pub(crate) fn bind_to(self, source_id: &str) -> Result<Self> {
        self.inner.bind_to(source_id).map(Self::from_internal)
    }

    pub(crate) fn retained_bytes(&self) -> Result<usize> {
        self.inner.retained_bytes()
    }

    pub(crate) fn payload_bytes(&self) -> usize {
        self.inner.payload_bytes()
    }

    /// Constructs a cursor already owned by `source_id`.
    ///
    /// # Errors
    ///
    /// Returns a validation error when the source ID, order key, or payload is invalid.
    pub fn new(source_id: impl Into<String>, order: Vec<u8>, payload: JsonMap) -> Result<Self> {
        InternalCursor::new(&source_id.into(), order, payload).map(|inner| Self { inner })
    }

    /// Constructs a cursor whose owner is assigned during runner admission.
    ///
    /// # Errors
    ///
    /// Returns a validation error when the order key or payload is invalid.
    pub fn unbound(order: Vec<u8>, payload: JsonMap) -> Result<Self> {
        InternalCursor::unbound(order, payload).map(|inner| Self { inner })
    }

    /// Returns the stable source owner, when already assigned.
    pub fn source_id(&self) -> Option<&str> {
        self.inner.source_id()
    }

    /// Returns the connector-defined stable ordering key.
    pub fn order(&self) -> &[u8] {
        self.inner.order()
    }

    /// Returns the connector-defined bounded JSON position.
    pub fn payload(&self) -> &JsonMap {
        self.inner.payload()
    }
}

impl fmt::Debug for Cursor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Cursor")
            .field("source_id", &self.source_id())
            .field("position", &"<redacted>")
            .finish()
    }
}

/// Exact replay positioning offered by a source connector.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayPositioning {
    /// The source pauses, reports, and later seeks to the exact accepted cut.
    ExactPauseReportAndSeek,
    /// Exact recovery is unavailable.
    Unsupported,
}

/// Whether a source emits native watermarks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeWatermarkCapability {
    /// The connector never emits native watermarks.
    NeverEmits,
    /// The connector always emits native watermarks.
    EmitsNative,
    /// Native emission can be enabled or disabled by the runtime.
    RuntimeToggleable,
    /// The connector cannot prove its native watermark behavior.
    Unknown,
}

/// Whether admitted source data can be lost before runtime observation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceDeliveryCapability {
    /// Accepted events are retained until an exact cursor can replay them.
    Lossless,
    /// Accepted events may be lost before runtime observation.
    Lossy,
}

/// Schema evidence frozen before a source opens.
#[derive(Clone, Debug)]
pub enum SourceSchema {
    /// The connector emits exactly this Arrow schema.
    Exact(SchemaRef),
    /// The connector cannot freeze one exact schema before opening.
    DynamicOrUnknown,
}

/// Whether a connector promises a fixed finite input cut for this job.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceBoundedness {
    /// A fixed finite cut; recovery continues the same cut.
    Bounded,
    /// The source has no finite cut.
    Unbounded,
    /// No boundedness proof was declared.
    #[default]
    Unknown,
}

/// Complete source capability descriptor sampled once during preflight.
#[derive(Clone, Debug)]
pub struct SourceCapabilities {
    /// Exact replay protocol implemented by the connector.
    pub replay_positioning: ReplayPositioning,
    /// Whether the source can lose accepted events.
    pub delivery: SourceDeliveryCapability,
    /// Maximum rows in one emitted batch.
    pub max_batch_rows: usize,
    /// Maximum bytes in one emitted batch.
    pub max_batch_bytes: usize,
    /// Schema evidence frozen during preflight.
    pub schema: SourceSchema,
    /// Native watermark behavior frozen during preflight.
    pub native_watermarks: NativeWatermarkCapability,
}

/// One connector event; checkpoint barriers remain runtime-owned.
#[derive(Clone)]
pub enum SourceEvent {
    /// One data batch and its replay position.
    Data { batch: Batch, cursor: Cursor },
    /// A source-native event-time watermark.
    Watermark(crate::EventTime),
    /// A temporary idle observation that does not end the source.
    Idle,
}

impl fmt::Debug for SourceEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Data { batch, cursor } => formatter
                .debug_struct("Data")
                .field("kind", &batch.kind())
                .field("rows", &batch.num_rows())
                .field("cursor", cursor)
                .finish(),
            Self::Watermark(value) => formatter.debug_tuple("Watermark").field(value).finish(),
            Self::Idle => formatter.write_str("Idle"),
        }
    }
}

/// Watermark behavior attached immutably to one source binding.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum WatermarkPolicy {
    /// Accept source-native watermarks without runtime generation.
    #[default]
    SourceProvided,
    /// Generate watermarks from an event-time column and a bounded delay.
    ///
    /// A positive `emit_interval` emits on a phase-anchored runtime timer. A
    /// zero `emit_interval` arms no watermark timer and instead emits after
    /// every data batch that advances the observed event-time maximum, ordered
    /// behind that batch. `max_out_of_orderness` and any `idle_timeout` must be
    /// positive.
    BoundedOutOfOrderness {
        event_time_column: String,
        max_out_of_orderness: Duration,
        emit_interval: Duration,
        idle_timeout: Option<Duration>,
    },
    /// Disable watermark advancement, optionally tracking source idleness.
    Disabled { idle_timeout: Option<Duration> },
}

/// Async lifecycle contract for a continuous source connector.
#[async_trait]
pub trait StreamSource: Send {
    /// Declares a fixed finite cut independently of replay, schema and batch size.
    fn boundedness(&self) -> SourceBoundedness {
        SourceBoundedness::Unknown
    }
    /// Returns the descriptor that the runtime samples once before `open`.
    fn capabilities(&self) -> SourceCapabilities;
    /// Returns whether this source must be bound to managed checkpoint storage.
    ///
    /// Sources whose broker acknowledgement depends on a durable cursor can
    /// declare this requirement without opening the source.
    fn requires_managed_checkpoints(&self) -> bool {
        false
    }

    /// Reconciles a durable broker acknowledgement after terminal recovery.
    /// This hook runs without opening a data pump. Implementations must be
    /// idempotent and release temporary resources before returning.
    async fn recover_terminal_ack(&mut self, _cursor: &Cursor) -> Result<()> {
        Ok(())
    }

    /// Declares optional immutable managed input history before any I/O.
    fn history_spec(&self) -> Option<crate::SourceHistorySpec> {
        None
    }
    /// Declares an independent reader for the original archived data events.
    fn history_replay_factory(&self) -> Option<Arc<dyn SourceHistoryReplayFactory>> {
        None
    }
    /// Validates saved connector metadata before opening or terminal recovery.
    ///
    /// # Errors
    /// Returns a checkpoint mismatch for incompatible connector metadata.
    fn validate_history(&self, _history: &crate::SourceHistoryManifestEntry) -> Result<()> {
        Ok(())
    }
    /// Captures or attaches immutable history before `open`, then seals its descriptor.
    ///
    /// # Errors
    /// Returns a connector, storage, or budget error without opening the source.
    async fn prepare_history(&mut self, _history: crate::SourceHistoryContext) -> Result<()> {
        Err(CalcFlowError::InvalidArgument {
            field: "source_history".into(),
            message: "source does not implement managed history".into(),
        })
    }
    /// Opens at the beginning or at an exact owned recovery cursor.
    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()>;
    /// Produces the next event, or `None` when the source has ended.
    async fn next(&mut self) -> Result<Option<SourceEvent>>;
    /// Returns an optional job-independent handle that advances external
    /// source durability only after the checkpoint manifest is durable.
    ///
    /// The handle must be safe to call while [`Self::next`] is in flight. It
    /// must never acknowledge a position beyond the supplied cursor.
    fn durable_cursor_acknowledger(&self) -> Option<Arc<dyn DurableCursorAcknowledger>> {
        None
    }
    /// Returns an optional concurrent gate for connector-level atomic cuts.
    ///
    /// A source that emits one external transaction or consistent snapshot as
    /// several batches can keep this gate closed until the complete cut has
    /// entered the runtime. Checkpoint requests wait without pausing source
    /// admission, then take the normal exact cursor cut once the gate opens.
    fn checkpoint_gate(&self) -> Option<Arc<dyn SourceCheckpointGate>> {
        None
    }
    /// Releases connector resources.
    async fn close(&mut self) -> Result<()>;
}

/// Recreates data boundaries and metadata from immutable managed history.
///
/// Readers own their resources independently of the live source lifecycle.
pub trait SourceHistoryReplayFactory: Send + Sync {
    /// Constructs a reader without I/O; the runtime opens and closes it.
    ///
    /// # Errors
    /// Returns an error for incompatible history or decode configuration.
    fn create(&self, history: crate::SourceHistoryContext) -> Result<Box<dyn StreamSource>>;
}

/// Advances a connector-owned durable cursor after manifest publication.
///
/// Streaming sources such as logical replication slots use this hook to keep
/// external retention feedback behind Calc-Flow's durable checkpoint truth.
#[async_trait]
pub trait DurableCursorAcknowledger: Send + Sync {
    /// Acknowledges exactly the supplied durable cursor.
    ///
    /// # Errors
    ///
    /// Returns a safe connector error without advancing the external cursor
    /// when the ack cannot be applied.
    async fn acknowledge(&self, cursor: &Cursor) -> Result<()>;
}

/// Concurrent readiness gate for a connector-defined atomic checkpoint cut.
#[async_trait]
pub trait SourceCheckpointGate: Send + Sync {
    /// Waits until a checkpoint can cut the source without splitting its
    /// current external transaction or initial consistent snapshot.
    async fn wait_ready(&self) -> Result<()>;

    /// Rechecks the actual accepted cursor after admission pauses. This covers
    /// in-flight batches and terminal cuts that can race with readiness.
    fn accepts_cursor(&self, _cursor: &Cursor) -> bool {
        true
    }
}

struct SourceAdapter<S> {
    source: S,
    capabilities: OnceLock<SourceCapabilities>,
    boundedness: OnceLock<SourceBoundedness>,
}

impl<S: StreamSource> SourceAdapter<S> {
    fn capabilities(&self) -> &SourceCapabilities {
        self.capabilities.get_or_init(|| self.source.capabilities())
    }
}

#[async_trait]
impl<S: StreamSource> InternalStreamSource for SourceAdapter<S> {
    fn boundedness(&self) -> SourceBoundedness {
        *self.boundedness.get_or_init(|| self.source.boundedness())
    }
    fn history_spec(&self) -> Option<crate::SourceHistorySpec> {
        self.source.history_spec()
    }
    fn history_replay_factory(&self) -> Option<Arc<dyn SourceHistoryReplayFactory>> {
        self.source.history_replay_factory()
    }

    fn validate_history(&self, history: &crate::SourceHistoryManifestEntry) -> Result<()> {
        self.source.validate_history(history)
    }

    async fn prepare_history(&mut self, history: crate::SourceHistoryContext) -> Result<()> {
        self.source.prepare_history(history).await
    }
    async fn recover_terminal_ack(&mut self, cursor: InternalCursor) -> Result<()> {
        self.source
            .recover_terminal_ack(&Cursor { inner: cursor })
            .await
    }
    async fn open(&mut self, cursor: Option<InternalCursor>) -> Result<()> {
        self.source.open(cursor.map(|inner| Cursor { inner })).await
    }

    async fn next(&mut self) -> Result<Option<InternalSourceEvent>> {
        self.source.next().await.map(|event| {
            event.map(|event| match event {
                SourceEvent::Data { batch, cursor } => InternalSourceEvent::Data {
                    batch,
                    cursor: cursor.inner,
                },
                SourceEvent::Watermark(value) => InternalSourceEvent::Watermark(value),
                SourceEvent::Idle => InternalSourceEvent::Idle,
            })
        })
    }

    async fn close(&mut self) -> Result<()> {
        self.source.close().await
    }

    fn durable_cursor_acknowledger(&self) -> Option<Arc<dyn InternalDurableCursorAcknowledger>> {
        self.source.durable_cursor_acknowledger().map(|inner| {
            Arc::new(DurableCursorAcknowledgerAdapter { inner })
                as Arc<dyn InternalDurableCursorAcknowledger>
        })
    }

    fn checkpoint_gate(&self) -> Option<Arc<dyn InternalSourceCheckpointGate>> {
        self.source.checkpoint_gate().map(|inner| {
            Arc::new(SourceCheckpointGateAdapter { inner }) as Arc<dyn InternalSourceCheckpointGate>
        })
    }

    fn capabilities(&self) -> InternalSourceCapabilities {
        let capabilities = self.capabilities();
        InternalSourceCapabilities {
            replayable: capabilities.replay_positioning
                == ReplayPositioning::ExactPauseReportAndSeek,
            max_batch_rows: capabilities.max_batch_rows,
            max_batch_bytes: capabilities.max_batch_bytes,
        }
    }

    fn delivery_capability(&self) -> InternalSourceDeliveryCapability {
        match self.capabilities().delivery {
            SourceDeliveryCapability::Lossless => InternalSourceDeliveryCapability::Lossless,
            SourceDeliveryCapability::Lossy => InternalSourceDeliveryCapability::Lossy,
        }
    }

    fn declared_schema(&self) -> DeclaredSchema {
        match &self.capabilities().schema {
            SourceSchema::Exact(schema) => DeclaredSchema::Known(schema.clone()),
            SourceSchema::DynamicOrUnknown => DeclaredSchema::DynamicOrUnknown,
        }
    }

    fn native_watermark_capability(&self) -> InternalNativeWatermarkCapability {
        match self.capabilities().native_watermarks {
            NativeWatermarkCapability::NeverEmits => InternalNativeWatermarkCapability::NeverEmits,
            NativeWatermarkCapability::EmitsNative => {
                InternalNativeWatermarkCapability::EmitsNative
            }
            NativeWatermarkCapability::RuntimeToggleable => {
                InternalNativeWatermarkCapability::RuntimeToggleable
            }
            NativeWatermarkCapability::Unknown => InternalNativeWatermarkCapability::Unknown,
        }
    }

    fn replay_positioning_capability(&self) -> Option<ReplayPositioningCapability> {
        Some(match self.capabilities().replay_positioning {
            ReplayPositioning::ExactPauseReportAndSeek => {
                ReplayPositioningCapability::ExactPauseReportAndSeek
            }
            ReplayPositioning::Unsupported => ReplayPositioningCapability::Unsupported,
        })
    }
}

struct DurableCursorAcknowledgerAdapter {
    inner: Arc<dyn DurableCursorAcknowledger>,
}

struct SourceCheckpointGateAdapter {
    inner: Arc<dyn SourceCheckpointGate>,
}

#[async_trait]
impl InternalSourceCheckpointGate for SourceCheckpointGateAdapter {
    async fn wait_ready(&self) -> Result<()> {
        self.inner.wait_ready().await
    }

    fn accepts_cursor(&self, cursor: &InternalCursor) -> bool {
        self.inner.accepts_cursor(&Cursor {
            inner: cursor.clone(),
        })
    }
}

#[async_trait]
impl InternalDurableCursorAcknowledger for DurableCursorAcknowledgerAdapter {
    async fn acknowledge(&self, cursor: &InternalCursor) -> Result<()> {
        self.inner
            .acknowledge(&Cursor {
                inner: cursor.clone(),
            })
            .await
    }
}

/// Owned source connector plus its immutable watermark policy.
pub struct SourceBinding {
    inner: InternalSourceBinding,
    requires_managed_checkpoints: bool,
}

impl SourceBinding {
    pub(crate) fn require_natural_eof(&mut self) {
        self.inner.require_natural_eof = true;
    }

    /// Owns a source connector using the default source-provided watermark policy.
    pub fn new(source: impl StreamSource + 'static) -> Self {
        let requires_managed_checkpoints = source.requires_managed_checkpoints();
        let adapter = SourceAdapter {
            source,
            capabilities: OnceLock::new(),
            boundedness: OnceLock::new(),
        };
        let inner = InternalSourceBinding::unconfigured(Box::new(adapter));
        Self {
            inner,
            requires_managed_checkpoints,
        }
    }

    #[must_use]
    /// Replaces the immutable watermark policy owned by this binding.
    pub fn with_watermark_policy(mut self, policy: WatermarkPolicy) -> Self {
        self.inner = self.inner.with_watermark_policy(match policy {
            WatermarkPolicy::SourceProvided => InternalWatermarkPolicy::SourceProvided,
            WatermarkPolicy::BoundedOutOfOrderness {
                event_time_column,
                max_out_of_orderness,
                emit_interval,
                idle_timeout,
            } => InternalWatermarkPolicy::BoundedOutOfOrderness {
                event_time_column: event_time_column.into(),
                max_out_of_orderness,
                emit_interval,
                idle_timeout,
            },
            WatermarkPolicy::Disabled { idle_timeout } => {
                InternalWatermarkPolicy::Disabled { idle_timeout }
            }
        });
        self
    }
}

/// Async lifecycle contract for an ordinary at-least-once sink.
#[async_trait]
pub trait StreamSink: Send {
    /// Opens connector resources.
    async fn open(&mut self) -> Result<()>;
    /// Writes one admitted batch.
    async fn write(&mut self, batch: &Batch) -> Result<()>;
    /// Releases connector resources.
    async fn close(&mut self) -> Result<()>;
}

/// Sink-scoped recovery evidence created by the runtime.
#[derive(Clone, Eq, PartialEq)]
pub struct SinkRecovery {
    epoch: Epoch,
    terminal: bool,
    delivery: SinkDelivery,
    pre_commit: JsonMap,
    segments: BTreeMap<String, Vec<u8>>,
}

impl fmt::Debug for SinkRecovery {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SinkRecovery")
            .field("epoch", &self.epoch)
            .field("terminal", &self.terminal)
            .field("delivery", &self.delivery)
            .field("pre_commit", &"<redacted>")
            .field("segments", &self.segments.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl SinkRecovery {
    /// Assembles sink-scoped recovery evidence from its data-only parts.
    ///
    /// The runtime builds this value from the durable checkpoint
    /// manifest; the public constructor lets connector implementers and
    /// embedders exercise their `recover` contract against explicit
    /// evidence instead of forging checkpoints.
    #[must_use]
    pub fn from_parts(
        epoch: Epoch,
        terminal: bool,
        delivery: SinkDelivery,
        pre_commit: JsonMap,
    ) -> Self {
        Self {
            epoch,
            terminal,
            delivery,
            pre_commit,
            segments: BTreeMap::new(),
        }
    }
    /// Adds the connector-owned committed state-segment bytes used by a
    /// recovery test or embedding.
    #[must_use]
    pub fn with_segments(mut self, segments: BTreeMap<String, Vec<u8>>) -> Self {
        self.segments = segments;
        self
    }
    /// Returns the selected recovery epoch.
    pub const fn epoch(&self) -> Epoch {
        self.epoch
    }
    /// Returns whether the selected checkpoint represents terminal progress.
    pub const fn terminal(&self) -> bool {
        self.terminal
    }
    /// Returns this sink's frozen delivery evidence.
    pub const fn delivery(&self) -> &SinkDelivery {
        &self.delivery
    }
    /// Returns only this sink's connector-owned pre-commit value.
    pub const fn pre_commit(&self) -> &JsonMap {
        &self.pre_commit
    }
    /// Returns committed connector state segments by stable segment ID.
    pub const fn segments(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.segments
    }
}

/// Async transactional sink lifecycle.
#[async_trait]
pub trait TransactionalStreamSink: Send {
    /// Supplies a stable, opaque identity for an unpublished first epoch.
    /// Recovered durable evidence takes precedence over this initial identity.
    fn set_checkpoint_lineage(&mut self, _identity: [u8; 16]) {}
    /// Opens connector resources.
    async fn open(&mut self) -> Result<()>;
    /// Waits for any non-cancellable open work before release of job ownership.
    ///
    /// The default is immediate for connectors whose `open` future has no
    /// detached work. Implementations that start a bounded native operation
    /// must settle it even when the caller dropped the `open` future.
    async fn settle_open(&mut self) -> Result<()> {
        Ok(())
    }
    /// Starts one epoch transaction.
    async fn begin_epoch(&mut self, epoch: Epoch) -> Result<()>;
    /// Writes one batch into the active epoch.
    async fn write(&mut self, batch: &Batch) -> Result<()>;
    /// Produces bounded connector evidence before durable publication.
    async fn pre_commit(&mut self, epoch: Epoch) -> Result<JsonMap>;
    /// Produces bounded, connector-owned bytes that the runtime commits as
    /// immutable state segments before publishing the manifest.
    async fn pre_commit_segments(&mut self, _epoch: Epoch) -> Result<BTreeMap<String, Vec<u8>>> {
        Ok(BTreeMap::new())
    }
    /// Commits one durably published epoch.
    async fn commit(&mut self, epoch: Epoch, pre_commit: &JsonMap) -> Result<()>;
    /// Aborts an unpublished epoch when its outcome is known absent.
    async fn abort(&mut self, epoch: Epoch, pre_commit: Option<&JsonMap>) -> Result<()>;
    /// Reconciles this sink from its own scoped recovery evidence.
    async fn recover(&mut self, recovery: &SinkRecovery) -> Result<()>;
    /// Releases connector resources.
    async fn close(&mut self) -> Result<()>;
}

struct OrdinarySinkAdapter<S>(S);

#[async_trait]
impl<S: StreamSink> OrdinaryStreamSink for OrdinarySinkAdapter<S> {
    async fn open(&mut self) -> Result<()> {
        self.0.open().await
    }
    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.0.write(batch).await
    }
    async fn close(&mut self) -> Result<()> {
        self.0.close().await
    }
}

struct TransactionalSinkAdapter<S> {
    sink: S,
    sink_id: String,
    delivery: SinkDelivery,
}

#[async_trait]
impl<S: TransactionalStreamSink> InternalTransactionalStreamSink for TransactionalSinkAdapter<S> {
    fn set_checkpoint_lineage(&mut self, identity: [u8; 16]) {
        self.sink.set_checkpoint_lineage(identity);
    }
    async fn open(&mut self) -> Result<()> {
        self.sink.open().await
    }
    async fn settle_open(&mut self) -> Result<()> {
        self.sink.settle_open().await
    }
    async fn begin_epoch(&mut self, epoch: Epoch) -> Result<()> {
        self.sink.begin_epoch(epoch).await
    }
    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.sink.write(batch).await
    }
    async fn pre_commit(&mut self, epoch: Epoch) -> Result<JsonMap> {
        self.sink.pre_commit(epoch).await
    }
    async fn pre_commit_segments(&mut self, epoch: Epoch) -> Result<BTreeMap<String, Vec<u8>>> {
        self.sink.pre_commit_segments(epoch).await
    }
    async fn commit(&mut self, epoch: Epoch, state: &JsonMap) -> Result<()> {
        self.sink.commit(epoch, state).await
    }
    async fn abort(&mut self, epoch: Epoch, state: Option<&JsonMap>) -> Result<()> {
        self.sink.abort(epoch, state).await
    }
    async fn recover(&mut self, manifest: &crate::CheckpointManifest) -> Result<()> {
        self.recover_with_segments(manifest, BTreeMap::new()).await
    }
    async fn recover_with_segments(
        &mut self,
        manifest: &crate::CheckpointManifest,
        segments: BTreeMap<String, Vec<u8>>,
    ) -> Result<()> {
        let entry = manifest.sinks().get(&self.sink_id).ok_or_else(|| {
            CalcFlowError::CheckpointMismatch {
                message: "checkpoint is missing expected sink recovery evidence".into(),
            }
        })?;
        let recovery = SinkRecovery {
            epoch: manifest.epoch(),
            terminal: recovery_is_terminal(manifest)?,
            delivery: self.delivery.clone(),
            pre_commit: entry.pre_commit.clone().unwrap_or_default(),
            segments,
        };
        self.sink.recover(&recovery).await
    }
    async fn recover_scoped(&mut self, recovery: SinkRecovery) -> Result<()> {
        self.sink.recover(&recovery).await
    }
    async fn close(&mut self) -> Result<()> {
        self.sink.close().await
    }
}

fn recovery_is_terminal(manifest: &crate::CheckpointManifest) -> Result<bool> {
    let sources_terminal = manifest.sources().values().all(|source| source.ended);
    let operators_terminal = manifest.operators().values().all(|operator| {
        operator
            .progress
            .values()
            .all(|progress| progress.state == ManifestIngressState::Ended)
    });
    if sources_terminal != operators_terminal {
        return Err(CalcFlowError::CheckpointMismatch {
            message: "source and operator terminal recovery states disagree".into(),
        });
    }
    Ok(sources_terminal)
}

/// Stable sink identity, connector implementation, and delivery evidence.
pub struct SinkBinding {
    sink_id: String,
    delivery: SinkDelivery,
    inner: OrdinarySinkBinding,
}

impl SinkBinding {
    /// Binds an ordinary at-least-once sink under a stable ID.
    ///
    /// # Errors
    ///
    /// Returns a safe validation error when `sink_id` is not portable.
    pub fn ordinary(sink_id: &str, sink: impl StreamSink + 'static) -> Result<Self> {
        validate_sink_id(sink_id)?;
        Ok(Self {
            sink_id: sink_id.into(),
            delivery: SinkDelivery::Ordinary,
            inner: OrdinarySinkBinding::new(Box::new(OrdinarySinkAdapter(sink))),
        })
    }

    /// Binds a transactional sink under a stable ID.
    ///
    /// # Errors
    ///
    /// Returns a safe validation error when `sink_id` is not portable.
    pub fn transactional(
        sink_id: &str,
        sink: impl TransactionalStreamSink + 'static,
    ) -> Result<Self> {
        validate_sink_id(sink_id)?;
        let delivery = SinkDelivery::Transactional;
        let adapter = TransactionalSinkAdapter {
            sink,
            sink_id: sink_id.into(),
            delivery: delivery.clone(),
        };
        Ok(Self {
            sink_id: sink_id.into(),
            delivery,
            inner: OrdinarySinkBinding::new_transactional(Box::new(adapter)),
        })
    }

    /// Binds an epoch-idempotent sink and its retention evidence.
    ///
    /// # Errors
    ///
    /// Returns a safe validation error when the ID or capability evidence is invalid.
    pub fn epoch_idempotent(
        sink_id: &str,
        sink: impl TransactionalStreamSink + 'static,
        mechanism: &str,
        retention: RetentionClass,
    ) -> Result<Self> {
        validate_sink_id(sink_id)?;
        let delivery = SinkDelivery::EpochIdempotent {
            mechanism: mechanism.into(),
            retention,
        };
        let adapter = TransactionalSinkAdapter {
            sink,
            sink_id: sink_id.into(),
            delivery: delivery.clone(),
        };
        let inner =
            OrdinarySinkBinding::new_epoch_idempotent(Box::new(adapter), mechanism, retention)
                .map_err(safe_error)?;
        Ok(Self {
            sink_id: sink_id.into(),
            delivery,
            inner,
        })
    }

    /// Returns the globally unique stable sink ID.
    pub fn sink_id(&self) -> &str {
        &self.sink_id
    }
    /// Returns the frozen delivery evidence for this binding.
    pub const fn delivery(&self) -> &SinkDelivery {
        &self.delivery
    }
}

fn validate_sink_id(sink_id: &str) -> Result<()> {
    crate::runtime::streaming::job::StableSinkId::new(sink_id)
        .map(|_| ())
        .map_err(safe_error)
}

/// Single-root local state and manifest namespace owner.
pub struct ManagedCheckpointRuntime {
    inner: InternalManagedCheckpointRuntime,
    #[cfg(test)]
    fault: Option<(
        crate::runtime::streaming::runner::CheckpointFaultPoint,
        crate::runtime::streaming::runner::CheckpointFaultMode,
    )>,
}

impl ManagedCheckpointRuntime {
    /// Captures a managed root without creating or canonicalizing it.
    ///
    /// # Errors
    ///
    /// Returns a safe validation error when the lexical path is empty.
    pub fn new(managed_root: impl Into<PathBuf>) -> Result<Self> {
        InternalManagedCheckpointRuntime::new(managed_root)
            .map(|inner| Self {
                inner,
                #[cfg(test)]
                fault: None,
            })
            .map_err(safe_error)
    }

    pub(crate) async fn open(
        self,
        cancellation: &CancellationToken,
    ) -> Result<crate::runtime::streaming::checkpoint::OpenedManagedCheckpointRuntime> {
        self.inner.open(cancellation).await
    }

    #[cfg(test)]
    pub(crate) fn with_fault_for_test(
        mut self,
        point: crate::runtime::streaming::runner::CheckpointFaultPoint,
        mode: crate::runtime::streaming::runner::CheckpointFaultMode,
    ) -> Self {
        self.fault = Some((point, mode));
        self
    }
}

impl fmt::Debug for ManagedCheckpointRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ManagedCheckpointRuntime")
            .finish_non_exhaustive()
    }
}

/// Runtime tuning and storage for a new source-driven runner.
#[derive(Debug, Default)]
pub struct StreamingRunnerOptions {
    /// When absent, use default tuning and enable checkpointing if storage is supplied.
    pub config: Option<StreamRuntimeConfig>,
    /// Managed storage owned by this runner when checkpointing is enabled.
    pub checkpoints: Option<ManagedCheckpointRuntime>,
}

/// Identity of the highest retained checkpoint accepted for a configured runner.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CheckpointPreflightReport {
    /// The highest retained epoch.
    pub epoch: Epoch,
    /// The next epoch number calculated by recovery.
    pub next_epoch: Epoch,
    /// Whether the target runtime tuning differs from the saved tuning.
    pub runtime_config_changed: bool,
}

/// Runner identity and object integrity for the same selected v4 checkpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerifiedCheckpointPreflightReport {
    /// Selected checkpoint identity and the expected next epoch.
    pub identity: CheckpointPreflightReport,
    /// Verified physical objects referenced by that checkpoint.
    pub verification: CheckpointVerificationStats,
}

/// Offline decoding outcome for one compiled operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OperatorStateValidation {
    /// The isolated operator accepted the snapshot and its progress.
    Passed,
    /// The operator could not load or decode this snapshot under the target settings.
    Failed,
    /// The operator or its recovery mode requires startup for validation.
    NotCovered,
}

/// Offline validation of the state referenced by one verified runner checkpoint.
///
/// See [`StreamingRunner::validate_operator_state`] for an example.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OperatorStateValidationReport {
    /// Identity and integrity results for the same selected manifest.
    pub checkpoint: VerifiedCheckpointPreflightReport,
    /// Outcomes by compiled operator ID. Inspect each entry before upgrading.
    pub operators: BTreeMap<String, OperatorStateValidation>,
}

/// Unstarted one-shot continuous runtime owner.
pub struct StreamingRunner {
    plan: StreamExecutionPlan,
    sources: BTreeMap<String, SourceBinding>,
    sinks: BTreeMap<String, Vec<SinkBinding>>,
    checkpoints: Option<ManagedCheckpointRuntime>,
    config: StreamRuntimeConfig,
    static_inputs: BTreeMap<String, Batch>,
    window_key_sharding: bool,
}

impl StreamingRunner {
    /// Creates an unstarted owner after pure plan/binding shape validation.
    ///
    /// # Errors
    ///
    /// Returns a safe validation error when source or sink bindings do not exactly cover the plan.
    pub fn new(
        plan: StreamExecutionPlan,
        sources: BTreeMap<String, SourceBinding>,
        sinks: BTreeMap<String, Vec<SinkBinding>>,
        checkpoints: ManagedCheckpointRuntime,
    ) -> Result<Self> {
        Self::with_checkpoint_backend(plan, sources, sinks, Some(checkpoints))
    }

    /// Creates a runner without checkpoint storage or durable recovery.
    ///
    /// The job still owns source, operator, and ordinary sink cleanup. It does
    /// not capture periodic or terminal snapshots, or accept epoch-based sinks.
    /// Output delivery is best effort. The checkpoint mode is fixed at startup.
    ///
    /// ```no_run
    /// # use std::collections::BTreeMap;
    /// # use calc_flow::{Result, SinkBinding, SourceBinding, StreamExecutionPlan, StreamingRunner};
    /// # fn build(plan: StreamExecutionPlan, sources: BTreeMap<String, SourceBinding>,
    /// #     sinks: BTreeMap<String, Vec<SinkBinding>>) -> Result<StreamingRunner> {
    /// StreamingRunner::without_checkpoints(plan, sources, sinks)
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a safe validation error when source or sink bindings do not exactly cover the plan.
    pub fn without_checkpoints(
        plan: StreamExecutionPlan,
        sources: BTreeMap<String, SourceBinding>,
        sinks: BTreeMap<String, Vec<SinkBinding>>,
    ) -> Result<Self> {
        Self::with_checkpoint_backend(plan, sources, sinks, None)
    }

    /// Creates a runner with optional runtime tuning and checkpoint storage.
    ///
    /// ```no_run
    /// # use std::collections::BTreeMap;
    /// # use calc_flow::{Result, SinkBinding, SourceBinding, StreamExecutionPlan, StreamingRunner, StreamingRunnerOptions};
    /// # fn build(plan: StreamExecutionPlan, sources: BTreeMap<String, SourceBinding>,
    /// #     sinks: BTreeMap<String, Vec<SinkBinding>>) -> Result<StreamingRunner> {
    /// StreamingRunner::with_options(plan, sources, sinks, StreamingRunnerOptions::default())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects invalid bindings, runtime tuning, or a checkpoint mode that differs from
    /// the presence of managed storage.
    pub fn with_options(
        plan: StreamExecutionPlan,
        sources: BTreeMap<String, SourceBinding>,
        sinks: BTreeMap<String, Vec<SinkBinding>>,
        options: StreamingRunnerOptions,
    ) -> Result<Self> {
        let runner = Self::with_checkpoint_backend(plan, sources, sinks, options.checkpoints)?;
        if let Some(config) = options.config {
            runner.with_runtime_config(config)
        } else {
            Ok(runner)
        }
    }

    fn with_checkpoint_backend(
        mut plan: StreamExecutionPlan,
        mut sources: BTreeMap<String, SourceBinding>,
        mut sinks: BTreeMap<String, Vec<SinkBinding>>,
        checkpoints: Option<ManagedCheckpointRuntime>,
    ) -> Result<Self> {
        if let Some((project_sources, project_sinks)) = plan.take_project_bindings() {
            if !sources.is_empty() || (!project_sinks.is_empty() && !sinks.is_empty()) {
                return Err(safe_error(CalcFlowError::InvalidArgument {
                    field: "bindings".into(),
                    message: "project-v3 plans own their connector bindings; external bindings must be empty"
                        .into(),
                }));
            }
            sources = project_sources;
            if project_sinks.is_empty() {
                if sinks
                    .values()
                    .flatten()
                    .any(|sink| sink.delivery() != &SinkDelivery::Ordinary)
                {
                    return Err(safe_error(CalcFlowError::InvalidArgument {
                        field: "sinks".into(),
                        message: "project connector results require ordinary host sinks".into(),
                    }));
                }
            } else {
                sinks = project_sinks;
            }
        }
        validate_binding_shapes(&plan, &sources, &sinks).map_err(safe_error)?;
        validate_required_checkpoint_storage(&sources, checkpoints.is_some())?;
        Ok(Self {
            plan,
            sources,
            sinks,
            config: StreamRuntimeConfig {
                checkpointing: checkpoints.is_some(),
                ..StreamRuntimeConfig::default()
            },
            checkpoints,
            static_inputs: BTreeMap::new(),
            window_key_sharding: false,
        })
    }

    /// Attaches the immutable static input values for this job (SCE-11).
    ///
    /// The mapping is copied immediately. [`Self::start`] validates, latches,
    /// and computes digests before any source, operator, sink, or provider
    /// lifecycle runs.
    ///
    /// # Errors
    ///
    /// Reserved for future builder-time shape checks; static value
    /// validation is deliberately deferred to job start.
    #[must_use = "the runner owns the supplied static input handles"]
    pub fn with_static_inputs(mut self, inputs: BTreeMap<String, Batch>) -> Result<Self> {
        self.static_inputs = inputs;
        Ok(self)
    }

    /// Returns the runner with validated runtime tuning.
    ///
    /// # Errors
    ///
    /// Returns a safe validation error when tuning is invalid or the checkpoint
    /// mode differs from the storage mode selected at construction.
    #[must_use = "the validated runner contains the supplied runtime configuration"]
    pub fn with_runtime_config(mut self, config: StreamRuntimeConfig) -> Result<Self> {
        self.plan
            .validate_sql_budgets(&config)
            .map_err(safe_error)?;
        if config.checkpointing != self.checkpoints.is_some() {
            return Err(safe_error(CalcFlowError::InvalidArgument {
                field: "checkpointing".into(),
                message: "must match the runner's checkpoint storage mode".into(),
            }));
        }
        if config.retained_epochs == 0 {
            return Err(safe_error(CalcFlowError::InvalidArgument {
                field: "retained_epochs".into(),
                message: "must be greater than zero".into(),
            }));
        }
        self.config = config;
        Ok(self)
    }

    /// Requests the four-way key-sharded Window pilot.
    ///
    /// A supported runner connects one source to a grouped tumbling Window
    /// with one `Utf8` key and one `Float64` SUM, then to one ordinary sink.
    /// An exact terminal projection is also supported. Eligible large batches
    /// use four lanes when the runner has sufficient CPU and memory capacity.
    /// An ineligible nonempty batch selects serial execution for the rest of
    /// the job. Managed runners preserve the ordinary Window checkpoint
    /// format and may resume it with serial or sharded execution.
    ///
    /// # Errors
    /// Start rejects incompatible graph topology before opening connectors.
    ///
    /// ```no_run
    /// # use std::collections::BTreeMap;
    /// # use calc_flow::{Result, SinkBinding, SourceBinding, StreamExecutionPlan, StreamingRunner};
    /// # fn build(plan: StreamExecutionPlan, sources: BTreeMap<String, SourceBinding>,
    /// #     sinks: BTreeMap<String, Vec<SinkBinding>>) -> Result<StreamingRunner> {
    /// StreamingRunner::without_checkpoints(plan, sources, sinks)?.with_window_key_sharding()
    /// # }
    /// ```
    #[must_use = "the returned runner carries the Window pilot selection"]
    pub fn with_window_key_sharding(mut self) -> Result<Self> {
        self.window_key_sharding = true;
        Ok(self)
    }

    /// Checks retained manifest identities against this unstarted managed runner.
    ///
    /// Read the checkpoint from a stable, offline root. The explicit root
    /// selects the files for inspection while the runner supplies the target
    /// plan, binding IDs, runtime configuration, and static inputs. This
    /// method performs identity checks without connector callbacks, a storage
    /// lease, or checkpoint writes. Actual startup checks connector and
    /// operator recovery. The returned future is `Send`.
    ///
    /// # Errors
    ///
    /// Returns an error for a checkpoint-disabled runner, invalid static
    /// inputs, or missing, unreadable, unsupported, or incompatible manifests.
    ///
    /// ```no_run
    /// # use calc_flow::{Result, StreamingRunner};
    /// # async fn check(runner: &StreamingRunner) -> Result<()> {
    /// let report = runner.preflight_checkpoint("orders-backup").await?;
    /// println!("next checkpoint epoch {}", report.next_epoch.as_u64());
    /// # Ok(())
    /// # }
    /// ```
    pub fn preflight_checkpoint(
        &self,
        root: impl AsRef<Path>,
    ) -> impl Future<Output = Result<CheckpointPreflightReport>> + Send + '_ {
        self.preflight_checkpoint_with(root, |identity, _, _| Ok(identity))
    }

    /// Checks runner identity and verifies every object of the selected checkpoint.
    ///
    /// Pass a stable, offline v4 runner root. The method opens no connectors,
    /// takes no storage lease, and writes no files. It checks object integrity
    /// without decoding operator state or seeking sources. The runner remains
    /// available for normal startup.
    ///
    /// # Errors
    ///
    /// Returns the same identity errors as [`Self::preflight_checkpoint`] and
    /// rejects missing, unreadable, or corrupt objects in the selected checkpoint.
    ///
    /// ```no_run
    /// # use calc_flow::{Result, StreamingRunner};
    /// # async fn check(runner: &StreamingRunner) -> Result<()> {
    /// let report = runner.preflight_verified_checkpoint("orders-backup").await?;
    /// println!("verified {} bytes", report.verification.bytes);
    /// # Ok(())
    /// # }
    /// ```
    pub fn preflight_verified_checkpoint(
        &self,
        root: impl AsRef<Path>,
    ) -> impl Future<Output = Result<VerifiedCheckpointPreflightReport>> + Send + '_ {
        self.preflight_checkpoint_with(root, |identity, namespace, manifest| {
            Ok(VerifiedCheckpointPreflightReport {
                identity,
                verification: verify_objects(namespace, manifest, None)?,
            })
        })
    }

    /// Verifies one offline checkpoint and decodes supported state in isolation.
    ///
    /// Use a stable, offline managed runner root. Paged rolling means, snapshot
    /// SQL (including aligned cuts) and native ASOF state use the target budgets
    /// and restore decoders. Opaque rolling state, ASOF source replay and other
    /// unsupported operators return
    /// [`OperatorStateValidation::NotCovered`]. The check opens no connectors,
    /// takes no lease, writes no state and leaves the runner available for startup.
    /// Object verification streams the selected files. A known byte-budget
    /// violation skips loading that operator's blocks for decoding.
    ///
    /// Dropping the future does not interrupt a running blocking worker. It
    /// releases its files and isolated state when the work finishes. Keep the
    /// offline copy stable until then.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::preflight_verified_checkpoint`] and rejects
    /// incompatible opaque versions or inconsistent terminal progress.
    /// Decoder failures are reported as [`OperatorStateValidation::Failed`].
    ///
    /// ```no_run
    /// # use calc_flow::{Result, StreamingRunner};
    /// # async fn check(runner: &StreamingRunner) -> Result<()> {
    /// let report = runner.validate_operator_state("orders-backup").await?;
    /// for (id, status) in report.operators {
    ///     println!("{id} {status:?}");
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn validate_operator_state(
        &self,
        root: impl AsRef<Path>,
    ) -> impl Future<Output = Result<OperatorStateValidationReport>> + Send + '_ {
        let checks = crate::runtime::streaming::runner::operator_validation::prepare(
            self.plan.checkpoint_nodes(),
            self.config,
        );
        self.preflight_checkpoint_with(root, move |identity, namespace, manifest| {
            let operators = checks?;
            operators.validate_manifest(manifest)?;
            let checkpoint = VerifiedCheckpointPreflightReport {
                identity,
                verification: verify_objects(namespace, manifest, None)?,
            };
            Ok(OperatorStateValidationReport {
                checkpoint,
                operators: operators.decode(namespace, manifest),
            })
        })
    }

    fn preflight_checkpoint_with<T: Send + 'static>(
        &self,
        root: impl AsRef<Path>,
        finish: impl FnOnce(CheckpointPreflightReport, &Path, &V4Manifest) -> Result<T> + Send + 'static,
    ) -> impl Future<Output = Result<T>> + Send + '_ {
        let root = root.as_ref().to_path_buf();
        let identity = self.preflight_checkpoint_identity();
        let static_digests = self.preflight_static_digests();
        async move {
            let mut identity = identity?;
            identity.static_inputs = static_digests.await?;
            tokio::task::spawn_blocking(move || {
                let (namespace, manifest) = select_runner_checkpoint(&root, &identity)?;
                let report = CheckpointPreflightReport {
                    epoch: manifest.epoch(),
                    next_epoch: manifest.next_runner_epoch()?,
                    runtime_config_changed: manifest.runtime_config_hash
                        != identity.runtime_config_hash,
                };
                finish(report, &namespace, &manifest)
            })
            .await
            .map_err(|_| CalcFlowError::Internal {
                message: "checkpoint preflight could not complete".into(),
            })?
        }
    }

    fn preflight_checkpoint_identity(&self) -> Result<PreparedManifestIdentity> {
        if !self.config.checkpointing {
            return Err(safe_error(CalcFlowError::InvalidArgument {
                field: "checkpointing".into(),
                message: "checkpoint preflight requires a checkpoint-enabled runner".into(),
            }));
        }
        self.plan
            .validate_sql_budgets(&self.config)
            .map_err(safe_error)?;
        let config_hash = self
            .plan
            .runtime_config_hash(&self.config)
            .map_err(safe_error)?;
        Ok(PreparedManifestIdentity::new(
            self.plan.name(),
            self.plan.fingerprint(),
            config_hash,
            self.plan.source_binding_ids(),
            self.plan.checkpoint_operator_ids(),
            self.sinks.values().flatten().map(SinkBinding::sink_id),
            BTreeMap::new(),
        ))
    }

    fn preflight_static_digests(
        &self,
    ) -> impl Future<Output = Result<BTreeMap<String, StaticInputDigest>>> + Send + '_ {
        let native = self.plan.native_static_plan();
        let declared = self.plan.static_inputs();
        let supplied = &self.static_inputs;
        let copies = self.plan.native_context_copies();
        let fingerprint = self.plan.fingerprint();
        let checkpointing = self.config.checkpointing;
        async move {
            let context = StreamJobContext::new(
                0,
                fingerprint,
                JsonMap::new(),
                None,
                CancellationToken::new(),
            )
            .with_checkpointing(checkpointing);
            let pending = crate::array::Preparation::from_parts(Arc::new(supplied.clone()), None);
            let prepared = prepare_startup_statics(native, declared, pending, &context, copies?)
                .await
                .map_err(static_preflight_error)?;
            Ok(prepared.value().digests.clone())
        }
    }

    /// Starts the source-driven runtime and transfers ownership to a job.
    ///
    /// # Errors
    ///
    /// Returns a safe streaming error after all provisional runtime resources are settled.
    pub async fn start(self) -> Result<StreamingJob> {
        self.start_with_cleanup().0.await
    }

    /// Starts a job with an independent observer of its runner's complete teardown.
    ///
    /// This internal binding seam must be called within a Tokio runtime. The
    /// cleanup future observes completion without requesting cancellation or
    /// retaining an owning job handle. It includes managed storage handle release.
    ///
    /// # Errors
    ///
    /// The start future reports startup failures; the cleanup future reports
    /// a runner lifecycle join failure.
    #[doc(hidden)]
    pub fn start_with_cleanup(
        self,
    ) -> (
        impl Future<Output = Result<StreamingJob>> + Send,
        impl Future<Output = Result<()>> + Send,
    ) {
        let runner = OneShotContinuousRunner::new();
        let cleanup = runner.cleanup_observer();
        let (pending, receipt) = if self.plan.native_static_plan().needs_preparation() {
            let (lease, receipt) = crate::array::preparation_channel();
            (crate::array::Preparation::new(self, lease), Some(receipt))
        } else {
            (crate::array::Preparation::from_parts(self, None), None)
        };
        (Self::start_on(pending, runner), async move {
            if let Some(receipt) = receipt {
                receipt.await;
            }
            cleanup.await.map_err(safe_error)
        })
    }

    async fn start_on(
        pending: crate::array::Preparation<Self>,
        runner: OneShotContinuousRunner,
    ) -> Result<StreamingJob> {
        let (runner_inputs, lease) = pending.into_parts();
        let Self {
            plan,
            sources,
            sinks,
            checkpoints,
            config,
            static_inputs,
            window_key_sharding,
        } = runner_inputs;
        plan.validate_sql_budgets(&config).map_err(safe_error)?;
        let job_id = allocate_job_id()?;
        let context = StreamJobContext::new(
            job_id,
            plan.fingerprint().to_owned(),
            JsonMap::new(),
            None,
            CancellationToken::new(),
        )
        .with_checkpointing(config.checkpointing)
        .with_window_key_sharding(window_key_sharding);
        let pending_inputs = crate::array::Preparation::from_parts(Arc::new(static_inputs), lease);
        let copies = plan.native_context_copies()?;
        let mut prepared_static_inputs = prepare_startup_statics(
            plan.native_static_plan(),
            plan.static_inputs(),
            pending_inputs,
            &context,
            copies,
        )
        .await
        .map_err(static_preflight_error)?;
        let context = context
            .with_settings(static_input_settings(prepared_static_inputs.value()))
            .with_static_inputs(prepared_static_inputs.value().latched.clone());
        let sources = sources
            .into_iter()
            .map(|(binding_id, binding)| NamedSourceBinding {
                binding_id,
                binding: binding.inner,
            })
            .collect();
        let sinks = sinks
            .into_iter()
            .flat_map(|(output_id, bindings)| {
                bindings.into_iter().map(move |binding| NamedSinkBinding {
                    output_id: output_id.clone(),
                    sink_id: binding.sink_id,
                    binding: binding.inner,
                })
            })
            .collect();
        #[cfg(feature = "benchmark-internals")]
        let benchmark_context = context.clone();
        let spec = ContinuousJobSpec {
            context,
            plan,
            sources,
            sinks,
            edge_budget: config.edge_budget,
            delivery_mode: M2DeliveryMode::ProcessLocalOrdered,
            static_inputs: prepared_static_inputs.take_value(),
        };
        #[cfg(test)]
        let (start, fault_probe) = start_registered(runner, spec, checkpoints, config);
        #[cfg(not(test))]
        let start = start_registered(runner, spec, checkpoints, config);
        drop(prepared_static_inputs);
        start
            .await
            .map(|inner| StreamingJob {
                inner,
                #[cfg(feature = "benchmark-internals")]
                benchmark_context,
                #[cfg(test)]
                fault_probe,
            })
            .map_err(|failure| start_error(job_id, &failure))
    }
}

#[cfg(test)]
fn start_registered(
    runner: OneShotContinuousRunner,
    spec: ContinuousJobSpec,
    checkpoints: Option<ManagedCheckpointRuntime>,
    config: StreamRuntimeConfig,
) -> (
    crate::runtime::streaming::runner::OneShotStartObserver,
    Option<crate::runtime::streaming::runner::CheckpointFaultInjector>,
) {
    match checkpoints {
        Some(checkpoints) if checkpoints.fault.is_some() => {
            let (point, mode) = checkpoints.fault.expect("fault presence checked");
            let (start, probe) = runner.start_checkpointed_with_config_and_fault_probe(
                spec,
                checkpoints.inner,
                config,
                point,
                mode,
            );
            (start, Some(probe))
        }
        Some(checkpoints) => (
            runner.start_checkpointed_with_config(spec, checkpoints.inner, config),
            None,
        ),
        None => (runner.start_with_config(spec, config), None),
    }
}
#[cfg(not(test))]
fn start_registered(
    runner: OneShotContinuousRunner,
    spec: ContinuousJobSpec,
    checkpoints: Option<ManagedCheckpointRuntime>,
    config: StreamRuntimeConfig,
) -> crate::runtime::streaming::runner::OneShotStartObserver {
    match checkpoints {
        Some(checkpoints) => runner.start_checkpointed_with_config(spec, checkpoints.inner, config),
        None => runner.start_with_config(spec, config),
    }
}

async fn prepare_startup_statics(
    native: &crate::array::NativeStaticPlan,
    declared: &BTreeMap<String, crate::StaticInputSpec>,
    pending: crate::array::Preparation<Arc<BTreeMap<String, Batch>>>,
    context: &StreamJobContext,
    copies: usize,
) -> Result<crate::array::Preparation<crate::static_input::PreparedStaticInputs>> {
    native.validate_bindings()?;
    crate::static_input::validate_static_input_names(declared, pending.value())?;
    if !native.needs_preparation() {
        return pending
            .map(|supplied| crate::static_input::prepare_static_inputs(declared, &supplied))
            .transpose();
    }
    let legacy = prepare_legacy_statics(declared, pending.value())?;
    let scope = native.prepare_stream(pending, context, copies).await?;
    Ok(scope.map(move |scope| merge_native_statics(legacy, scope)))
}
fn prepare_legacy_statics(
    declared: &BTreeMap<String, crate::StaticInputSpec>,
    supplied: &BTreeMap<String, Batch>,
) -> Result<crate::static_input::PreparedStaticInputs> {
    let legacy=declared.iter().filter(|(_,spec)|!matches!(spec,crate::StaticInputSpec::Array{backend,..} if backend=="native")).map(|(name,spec)|(name.clone(),spec.clone())).collect::<BTreeMap<_,_>>();
    let values = legacy
        .keys()
        .map(|name| (name.clone(), supplied[name].clone()))
        .collect();
    crate::static_input::prepare_static_inputs(&legacy, &values)
}
fn merge_native_statics(
    mut legacy: crate::static_input::PreparedStaticInputs,
    scope: crate::array::NativeScope,
) -> crate::static_input::PreparedStaticInputs {
    legacy.latched.extend(scope.latched());
    legacy.digests.extend(scope.digests());
    legacy.native_scope = Some(Arc::new(scope));
    legacy
}

/// Sole owning handle for one running continuous job.
pub struct StreamingJob {
    inner: OwningContinuousJob,
    #[cfg(feature = "benchmark-internals")]
    benchmark_context: StreamJobContext,
    #[cfg(test)]
    fault_probe: Option<crate::runtime::streaming::runner::CheckpointFaultInjector>,
}

#[cfg(test)]
pub(crate) struct StreamingJobTestProbe {
    pub(crate) checkpoint_fault_triggers: usize,
    pub(crate) cancellation_triggers: usize,
    pub(crate) parent_sync_os_failures: usize,
    pub(crate) checkpoint_failures: u64,
    pub(crate) runner_registries: (usize, usize),
}

impl fmt::Debug for StreamingJob {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamingJob")
            .field("job_id", &self.id())
            .field("state", &self.status().state)
            .finish_non_exhaustive()
    }
}

impl StreamingJob {
    /// Returns the stable process-local job ID.
    pub fn id(&self) -> u64 {
        self.inner.id()
    }
    /// Returns a cloned, data-only status snapshot without blocking.
    pub fn status(&self) -> JobStatus {
        self.inner.status()
    }

    #[cfg(test)]
    pub(crate) fn status_with_checkpoint_metrics_for_test(&self) -> (JobStatus, CheckpointMetrics) {
        self.inner.status_with_checkpoint_metrics_for_test()
    }

    /// Returns each Join node's payload-free status keyed by stable node ID.
    ///
    /// Values are cloned numeric snapshots without keys, rows, cursors, or
    /// secrets. Jobs without Join nodes return an empty map.
    pub fn stream_join_status(&self) -> BTreeMap<String, StreamJoinStatus> {
        self.inner.stream_join_status()
    }

    /// Returns payload-free bounded ASOF diagnostics, keyed by operator node ID.
    #[must_use]
    pub fn stream_asof_join_status(&self) -> BTreeMap<String, crate::StreamAsofJoinStatus> {
        self.inner.stream_asof_join_status()
    }

    /// Returns payload-free Native rolling metrics keyed by operator node ID.
    ///
    /// These lifetime observations distinguish successful, failed, cancelled
    /// and interrupted callbacks. Active callbacks publish their work when
    /// they settle; this accessor does not wait for them. Jobs without Native
    /// rolling nodes return an empty map. Restored jobs start fresh counters.
    ///
    /// ```no_run
    /// # fn inspect(job: &calc_flow::StreamingJob) {
    /// for (node, metrics) in job.rolling_metrics() {
    ///     println!("{node}: {} completed data callbacks", metrics.data.succeeded);
    /// }
    /// # }
    /// ```
    #[must_use]
    pub fn rolling_metrics(&self) -> BTreeMap<String, RollingMetrics> {
        self.inner.rolling_metrics()
    }

    /// Requests a manual checkpoint and waits for durable completion.
    ///
    /// # Errors
    ///
    /// Returns a safe streaming error if the request cannot reach the completed point.
    pub async fn trigger_checkpoint(&self) -> Result<Epoch> {
        self.inner.trigger_checkpoint().await
    }

    /// Requests graceful shutdown and returns the immutable terminal outcome.
    pub async fn shutdown(&self) -> JobOutcome {
        let outcome = self.inner.shutdown().await;
        self.inner.public_outcome(&outcome)
    }

    /// Cancels the job and waits until owned runtime resources settle.
    pub async fn cancel(&self) -> JobOutcome {
        let outcome = self.inner.cancel().await;
        self.inner.public_outcome(&outcome)
    }

    /// Waits for and returns the immutable terminal outcome.
    pub async fn wait(&self) -> JobOutcome {
        let outcome = self.inner.wait().await;
        self.inner.public_outcome(&outcome)
    }

    #[cfg(test)]
    pub(crate) fn test_probe(&self) -> StreamingJobTestProbe {
        StreamingJobTestProbe {
            checkpoint_fault_triggers: self
                .fault_probe
                .as_ref()
                .map_or(0, crate::runtime::streaming::runner::CheckpointFaultInjector::trigger_count),
            cancellation_triggers: self.fault_probe.as_ref().map_or(
                0,
                crate::runtime::streaming::runner::CheckpointFaultInjector::cancellation_trigger_count,
            ),
            parent_sync_os_failures: {
                #[cfg(unix)]
                {
                    self.fault_probe.as_ref().map_or(
                        0,
                        crate::runtime::streaming::runner::CheckpointFaultInjector::parent_sync_os_failure_count,
                    )
                }
                #[cfg(not(unix))]
                {
                    0
                }
            },
            checkpoint_failures: self.inner.checkpoint_failure_count_for_test(),
            runner_registries: self.inner.runner_probe_for_test().registry_counts(),
        }
    }
}

fn static_preflight_error(error: CalcFlowError) -> CalcFlowError {
    let CalcFlowError::InvalidArgument { field, message } = error else {
        return safe_error(error);
    };
    CalcFlowError::Streaming(projection::validation_error(
        ComponentKind::Job,
        None,
        format!("{field}: {message}"),
    ))
}

/// Builds the payload-free static-input digest evidence carried on the job
/// context settings; operators observe it read-only from job start.
fn static_input_settings(prepared: &crate::static_input::PreparedStaticInputs) -> JsonMap {
    let evidence = prepared
        .digests
        .iter()
        .map(|(name, digest)| {
            (
                name.clone(),
                serde_json::json!({
                    "digest_version": digest.digest_version,
                    "sha256": digest.sha256,
                }),
            )
        })
        .collect::<serde_json::Map<_, _>>();
    BTreeMap::from([(
        "static_inputs".to_owned(),
        serde_json::Value::Object(evidence),
    )])
}

fn validate_binding_shapes(
    plan: &StreamExecutionPlan,
    sources: &BTreeMap<String, SourceBinding>,
    sinks: &BTreeMap<String, Vec<SinkBinding>>,
) -> Result<()> {
    validate_portable_binding_ids(sources, sinks)?;
    validate_source_binding_shape(plan, sources)?;
    validate_sink_binding_shape(plan, sinks)?;
    validate_unique_sink_ids(sinks)
}

fn validate_portable_binding_ids(
    sources: &BTreeMap<String, SourceBinding>,
    sinks: &BTreeMap<String, Vec<SinkBinding>>,
) -> Result<()> {
    if sources
        .keys()
        .any(|source_id| crate::json::validate_portable_identifier("source", source_id).is_err())
    {
        return Err(invalid_shape_id(
            ComponentKind::Source,
            "source binding ID is not a portable identifier",
        ));
    }
    if sinks
        .keys()
        .any(|output_id| crate::json::validate_portable_identifier("output", output_id).is_err())
    {
        return Err(invalid_shape_id(
            ComponentKind::Sink,
            "sink output ID is not a portable identifier",
        ));
    }
    Ok(())
}

fn validate_source_binding_shape(
    plan: &StreamExecutionPlan,
    sources: &BTreeMap<String, SourceBinding>,
) -> Result<()> {
    let expected_sources = plan
        .source_binding_ids()
        .into_iter()
        .collect::<BTreeSet<_>>();
    let actual_sources = sources.keys().map(String::as_str).collect::<BTreeSet<_>>();
    if let Some(source_id) = actual_sources.difference(&expected_sources).next() {
        return Err(shape_error(
            ComponentKind::Source,
            source_id,
            format!("source binding {source_id:?} does not match a compiled external input"),
        ));
    }
    if let Some(source_id) = expected_sources.difference(&actual_sources).next() {
        return Err(shape_error(
            ComponentKind::Source,
            source_id,
            format!("source bindings are missing external input {source_id:?}"),
        ));
    }
    Ok(())
}

fn validate_sink_binding_shape(
    plan: &StreamExecutionPlan,
    sinks: &BTreeMap<String, Vec<SinkBinding>>,
) -> Result<()> {
    let expected_outputs = plan.sink_binding_ids().into_iter().collect::<BTreeSet<_>>();
    let actual_outputs = sinks.keys().map(String::as_str).collect::<BTreeSet<_>>();
    if let Some(output_id) = actual_outputs.difference(&expected_outputs).next() {
        return Err(shape_error(
            ComponentKind::Sink,
            output_id,
            format!("sink route {output_id:?} does not match a compiled graph output"),
        ));
    }
    if let Some(output_id) = expected_outputs
        .difference(&actual_outputs)
        .copied()
        .next()
        .or_else(|| {
            sinks
                .iter()
                .find_map(|(output_id, bindings)| bindings.is_empty().then_some(output_id.as_str()))
        })
    {
        return Err(shape_error(
            ComponentKind::Sink,
            output_id,
            format!("sink bindings are missing graph output {output_id:?}"),
        ));
    }
    Ok(())
}

fn validate_unique_sink_ids(sinks: &BTreeMap<String, Vec<SinkBinding>>) -> Result<()> {
    let mut sink_ids = BTreeSet::new();
    if let Some(sink_id) = sinks
        .values()
        .flatten()
        .find_map(|sink| (!sink_ids.insert(sink.sink_id())).then(|| sink.sink_id().to_owned()))
    {
        return Err(shape_error(
            ComponentKind::Sink,
            &sink_id,
            format!("sink ID {sink_id:?} is configured for more than one graph output"),
        ));
    }
    Ok(())
}

fn validate_required_checkpoint_storage(
    sources: &BTreeMap<String, SourceBinding>,
    managed: bool,
) -> Result<()> {
    if !managed
        && let Some((binding_id, _)) = sources
            .iter()
            .find(|(_, binding)| binding.requires_managed_checkpoints)
    {
        return Err(shape_error(
            ComponentKind::Source,
            binding_id,
            "source requires managed checkpoints".into(),
        ));
    }
    Ok(())
}

fn shape_error(kind: ComponentKind, id: &str, message: String) -> CalcFlowError {
    CalcFlowError::Streaming(projection::validation_error(kind, Some(id), message))
}

fn invalid_shape_id(kind: ComponentKind, message: &str) -> CalcFlowError {
    CalcFlowError::Streaming(projection::validation_error(kind, None, message.into()))
}

pub(crate) fn allocate_job_id() -> Result<u64> {
    NEXT_JOB_ID
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
            value.checked_add(1)
        })
        .map_err(|_| {
            safe_error(CalcFlowError::Internal {
                message: "streaming job ID space is exhausted".into(),
            })
        })
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "the safe conversion seam owns and drops the raw error"
)]
fn safe_error(error: CalcFlowError) -> CalcFlowError {
    if matches!(error, CalcFlowError::Streaming(_)) {
        return error;
    }
    CalcFlowError::Streaming(projection::project_public_error(None, &error))
}

fn start_error(job_id: u64, failure: &StartFailure) -> CalcFlowError {
    CalcFlowError::Streaming(projection::project_start_failure(job_id, failure))
}

#[cfg(test)]
mod checkpointing_tests;
#[cfg(test)]
mod native_static_tests;
#[cfg(test)]
pub(crate) mod window_sharding_tests;

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, time::Duration};

    use async_trait::async_trait;

    use super::{
        Cursor, ManagedCheckpointRuntime, NativeWatermarkCapability, ReplayPositioning,
        SinkBinding, SinkRecovery, SourceBinding, SourceCapabilities, SourceDeliveryCapability,
        SourceEvent, SourceSchema, StreamSource, StreamingErrorCategory, StreamingRunner,
        TransactionalStreamSink,
    };
    use crate::{
        Batch, CalcFlowError, ExpressionOperator, JsonMap, PipelineBuilder, Result,
        StreamRequirements, UdfRegistry,
        runtime::streaming::runner::{CheckpointFaultMode, CheckpointFaultPoint},
    };

    struct PendingSource;

    #[async_trait]
    impl StreamSource for PendingSource {
        fn capabilities(&self) -> SourceCapabilities {
            SourceCapabilities {
                replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
                delivery: SourceDeliveryCapability::Lossless,
                max_batch_rows: 1,
                max_batch_bytes: 1024,
                schema: SourceSchema::DynamicOrUnknown,
                native_watermarks: NativeWatermarkCapability::EmitsNative,
            }
        }

        async fn open(&mut self, _cursor: Option<Cursor>) -> Result<()> {
            Ok(())
        }

        async fn next(&mut self) -> Result<Option<SourceEvent>> {
            std::future::pending().await
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct TransactionalSink;

    #[async_trait]
    impl TransactionalStreamSink for TransactionalSink {
        async fn open(&mut self) -> Result<()> {
            Ok(())
        }

        async fn begin_epoch(&mut self, _epoch: crate::Epoch) -> Result<()> {
            Ok(())
        }

        async fn write(&mut self, _batch: &Batch) -> Result<()> {
            Ok(())
        }

        async fn pre_commit(&mut self, _epoch: crate::Epoch) -> Result<JsonMap> {
            Ok(JsonMap::new())
        }

        async fn commit(&mut self, _epoch: crate::Epoch, _pre_commit: &JsonMap) -> Result<()> {
            Ok(())
        }

        async fn abort(
            &mut self,
            _epoch: crate::Epoch,
            _pre_commit: Option<&JsonMap>,
        ) -> Result<()> {
            Ok(())
        }

        async fn recover(&mut self, _recovery: &SinkRecovery) -> Result<()> {
            Ok(())
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn manual_checkpoint_io_fault_keeps_public_category_and_coordinates() {
        let plan = PipelineBuilder::new("checkpoint-io")
            .unwrap()
            .add_node(
                "operator",
                Box::new(
                    ExpressionOperator::new(
                        "operator",
                        "value = value",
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
            )
            .unwrap();
        let source_id = plan.source_binding_ids()[0].to_owned();
        let output_id = plan.sink_binding_ids()[0].to_owned();
        let directory = tempfile::tempdir().unwrap();
        let checkpoints = ManagedCheckpointRuntime::new(directory.path().join("managed"))
            .unwrap()
            .with_fault_for_test(CheckpointFaultPoint::ManifestWrite, CheckpointFaultMode::Io);
        let job = StreamingRunner::new(
            plan,
            BTreeMap::from([(source_id, SourceBinding::new(PendingSource))]),
            BTreeMap::from([(
                output_id,
                vec![SinkBinding::transactional("sink", TransactionalSink).unwrap()],
            )]),
            checkpoints,
        )
        .unwrap()
        .start()
        .await
        .unwrap();

        let error = tokio::time::timeout(Duration::from_secs(5), job.trigger_checkpoint())
            .await
            .expect("the injected checkpoint fault must settle")
            .unwrap_err();
        let CalcFlowError::Streaming(error) = error else {
            panic!("manual checkpoint failures must use the streaming boundary");
        };

        assert_eq!(error.category(), StreamingErrorCategory::Io);
        assert_eq!(error.epoch(), Some(crate::Epoch::INITIAL));
        assert_eq!(
            error.component_kind(),
            Some(super::ComponentKind::Checkpoint)
        );
        assert_eq!(error.job_id(), Some(job.id()));
        assert!(!format!("{error:?}").contains(directory.path().to_str().unwrap()));
        let status = job.status();
        assert_eq!(
            status.checkpoint.failure_category,
            Some(StreamingErrorCategory::Io)
        );
        assert_eq!(status.checkpoint.current_epoch, Some(crate::Epoch::INITIAL));
        let _ = job.wait().await;
    }
}

#[cfg(test)]
mod static_input_runner_tests {
    use std::{
        collections::BTreeMap,
        path::Path,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        time::Duration,
    };

    use async_trait::async_trait;
    use datafusion::arrow::{
        array::{ArrayRef, Float64Array},
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    };

    use super::{
        Cursor, ManagedCheckpointRuntime, NativeWatermarkCapability, ReplayPositioning,
        SinkBinding, SinkRecovery, SourceBinding, SourceCapabilities, SourceDeliveryCapability,
        SourceEvent, SourceSchema, StreamSource, StreamingErrorCategory, StreamingRunner,
        TransactionalStreamSink,
    };
    use crate::{
        ArrowFieldSpec, Batch, BatchKind, BatchMetadata, CalcFlowError, JsonMap, PipelineBuilder,
        Port, Result, StaticInputSpec, StaticMutability, StreamExecutionPlan, StreamRequirements,
        UdfRegistry, UnionOperator, static_input::digest_for_name,
    };

    struct OpeningProbeSource {
        opened: Arc<AtomicBool>,
    }

    #[async_trait]
    impl StreamSource for OpeningProbeSource {
        fn capabilities(&self) -> SourceCapabilities {
            SourceCapabilities {
                replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
                delivery: SourceDeliveryCapability::Lossless,
                max_batch_rows: 1,
                max_batch_bytes: 1024,
                schema: SourceSchema::DynamicOrUnknown,
                native_watermarks: NativeWatermarkCapability::EmitsNative,
            }
        }

        async fn open(&mut self, _cursor: Option<Cursor>) -> Result<()> {
            self.opened.store(true, Ordering::SeqCst);
            Ok(())
        }

        async fn next(&mut self) -> Result<Option<SourceEvent>> {
            std::future::pending().await
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct NoopSink;

    #[async_trait]
    impl TransactionalStreamSink for NoopSink {
        async fn open(&mut self) -> Result<()> {
            Ok(())
        }
        async fn begin_epoch(&mut self, _epoch: crate::Epoch) -> Result<()> {
            Ok(())
        }
        async fn write(&mut self, _batch: &Batch) -> Result<()> {
            Ok(())
        }
        async fn pre_commit(&mut self, _epoch: crate::Epoch) -> Result<JsonMap> {
            Ok(JsonMap::new())
        }
        async fn commit(&mut self, _epoch: crate::Epoch, _pre_commit: &JsonMap) -> Result<()> {
            Ok(())
        }
        async fn abort(
            &mut self,
            _epoch: crate::Epoch,
            _pre_commit: Option<&JsonMap>,
        ) -> Result<()> {
            Ok(())
        }
        async fn recover(&mut self, _recovery: &SinkRecovery) -> Result<()> {
            Ok(())
        }
        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    fn weights_table(values: &[f64]) -> Batch {
        Batch::table(
            vec![
                RecordBatch::try_new(
                    Arc::new(Schema::new(vec![Field::new(
                        "factor",
                        DataType::Float64,
                        false,
                    )])),
                    vec![Arc::new(Float64Array::from(values.to_vec())) as ArrayRef],
                )
                .unwrap(),
            ],
            BatchMetadata::default(),
        )
        .unwrap()
    }

    fn static_plan() -> StreamExecutionPlan {
        PipelineBuilder::new("static-inputs")
            .unwrap()
            .add_node(
                "merge",
                Box::new(
                    UnionOperator::new(
                        "merge",
                        vec![
                            Port::new("main", BatchKind::Table, true, None).unwrap(),
                            Port::new("weights", BatchKind::Table, true, None).unwrap(),
                        ],
                    )
                    .unwrap(),
                ),
            )
            .unwrap()
            .compile_stream(
                &UdfRegistry::new().snapshot(),
                &StreamRequirements::default(),
            )
            .unwrap()
            .with_static_input_specs(vec![StaticInputSpec::Table {
                name: "weights".into(),
                mutability: StaticMutability::Static,
                schema: vec![ArrowFieldSpec {
                    name: "factor".into(),
                    data_type: "float64".into(),
                    nullable: false,
                }],
            }])
            .unwrap()
    }

    fn runner_with(
        plan: StreamExecutionPlan,
        root: &Path,
        opened: Arc<AtomicBool>,
        static_inputs: BTreeMap<String, Batch>,
    ) -> Result<StreamingRunner> {
        StreamingRunner::new(
            plan,
            BTreeMap::from([(
                "main".into(),
                SourceBinding::new(OpeningProbeSource { opened }),
            )]),
            BTreeMap::from([(
                "output".into(),
                vec![SinkBinding::transactional("sink", NoopSink).unwrap()],
            )]),
            ManagedCheckpointRuntime::new(root.join("managed")).unwrap(),
        )
        .unwrap()
        .with_static_inputs(static_inputs)
    }

    async fn start_with(
        plan: StreamExecutionPlan,
        root: &Path,
        opened: Arc<AtomicBool>,
        static_inputs: BTreeMap<String, Batch>,
    ) -> Result<super::StreamingJob> {
        runner_with(plan, root, opened, static_inputs)?
            .start()
            .await
    }

    #[test]
    fn static_input_payloads_do_not_enter_the_semantic_fingerprint() {
        let first_payload = weights_table(&[1.0, 2.0, 3.0]);
        let second_payload = weights_table(&[9.0, 9.0, 9.0]);
        assert_ne!(
            digest_for_name("weights", &first_payload).unwrap(),
            digest_for_name("weights", &second_payload).unwrap()
        );
        let first_directory = tempfile::tempdir().unwrap();
        let second_directory = tempfile::tempdir().unwrap();
        let first = runner_with(
            static_plan(),
            first_directory.path(),
            Arc::new(AtomicBool::new(false)),
            BTreeMap::from([("weights".into(), first_payload)]),
        )
        .unwrap();
        let second = runner_with(
            static_plan(),
            second_directory.path(),
            Arc::new(AtomicBool::new(false)),
            BTreeMap::from([("weights".into(), second_payload)]),
        )
        .unwrap();

        assert_eq!(first.plan.fingerprint(), second.plan.fingerprint());
    }

    #[tokio::test]
    async fn static_input_preflight_fails_before_any_source_opens() {
        let opened = Arc::new(AtomicBool::new(false));
        let directory = tempfile::tempdir().unwrap();
        let error = start_with(
            static_plan(),
            directory.path(),
            Arc::clone(&opened),
            BTreeMap::new(),
        )
        .await
        .unwrap_err();
        let CalcFlowError::Streaming(error) = error else {
            panic!("static preflight failures must use the streaming boundary");
        };
        assert_eq!(error.category(), StreamingErrorCategory::Validation);
        assert!(
            error
                .to_string()
                .contains("static_inputs.weights: required static input is missing"),
            "{}",
            error
        );
        assert!(
            !opened.load(Ordering::SeqCst),
            "preflight must fail before the source opens"
        );
    }

    #[tokio::test]
    async fn static_input_recovery_rejects_a_changed_value_before_source_open() {
        let directory = tempfile::tempdir().unwrap();
        let opened = Arc::new(AtomicBool::new(false));
        let job = start_with(
            static_plan(),
            directory.path(),
            Arc::clone(&opened),
            BTreeMap::from([("weights".into(), weights_table(&[1.0, 2.0, 3.0]))]),
        )
        .await
        .expect("the first launch must start with the declared static input");
        let epoch = tokio::time::timeout(Duration::from_secs(10), job.trigger_checkpoint())
            .await
            .expect("checkpoint must settle")
            .unwrap();
        let outcome = tokio::time::timeout(Duration::from_secs(10), job.shutdown())
            .await
            .expect("shutdown must settle");
        assert!(outcome.completed_epoch >= Some(epoch));

        let reopened = Arc::new(AtomicBool::new(false));
        let error = start_with(
            static_plan(),
            directory.path(),
            Arc::clone(&reopened),
            BTreeMap::from([("weights".into(), weights_table(&[9.0, 9.0, 9.0]))]),
        )
        .await
        .unwrap_err();
        let CalcFlowError::Streaming(error) = error else {
            panic!("recovery mismatches must use the streaming boundary");
        };
        assert_eq!(error.category(), StreamingErrorCategory::CheckpointMismatch);
        let stored = digest_for_name("weights", &weights_table(&[1.0, 2.0, 3.0]))
            .unwrap()
            .sha256;
        let prepared = digest_for_name("weights", &weights_table(&[9.0, 9.0, 9.0]))
            .unwrap()
            .sha256;
        assert_eq!(
            error.to_string(),
            format!(
                "static_inputs.weights.digest: checkpoint digest {stored} does not match prepared digest {prepared} for calc_flow.static_input.digest.v1"
            )
        );
        assert!(
            !reopened.load(Ordering::SeqCst),
            "recovery mismatch must fail before the source opens"
        );

        // The graceful shutdown wrote a terminal manifest, so the identical
        // restart recovers to the terminal outcome without reopening sources
        // (D11); the comparison itself must simply succeed.
        let terminal_opened = Arc::new(AtomicBool::new(false));
        let job = start_with(
            static_plan(),
            directory.path(),
            Arc::clone(&terminal_opened),
            BTreeMap::from([("weights".into(), weights_table(&[1.0, 2.0, 3.0]))]),
        )
        .await
        .expect("restart with the identical value must pass the digest comparison");
        let outcome = tokio::time::timeout(Duration::from_secs(10), job.wait())
            .await
            .expect("terminal recovery must settle");
        assert!(
            outcome.completed_epoch >= Some(epoch),
            "terminal recovery keeps the completed epoch"
        );
    }
}

#[cfg(feature = "benchmark-internals")]
mod benchmark_trace;
