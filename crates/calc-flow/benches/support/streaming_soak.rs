#[path = "streaming_soak/contracts.rs"]
mod contracts;
use crate as engine;
use contracts::*;

#[cfg(target_os = "linux")]
#[path = "streaming_soak/reporting.rs"]
mod reporting;
#[cfg(target_os = "linux")]
use reporting::*;

pub(super) mod diagnostics;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{File, OpenOptions},
    hint::black_box,
    io::Read as _,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use chrono::{TimeZone, Utc};
use criterion::{BatchSize, Criterion};
use datafusion::arrow::{
    array::{Int64Array, StringArray, TimestampMicrosecondArray},
    datatypes::Field,
    record_batch::RecordBatch,
};
use parking_lot::Mutex;
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{
    StreamJobContext,
    job::{
        ContinuousJobSpec, M2DeliveryMode, NamedSinkBinding, NamedSourceBinding,
        OrdinarySinkBinding, OrdinaryStreamSink, TransactionalStreamSink,
    },
    progress::{
        BindingIdentity, DeclaredSchema, DurableSourceCut, LiveProgressCoordinator,
        NativeWatermarkCapability, ReplayPositioningCapability, SourceBindingSpec,
        SourceDescriptor, StreamProgressRuntimeConfig, WatermarkPolicy, prepare_stream_job,
    },
    runner::{
        CheckpointFaultMode, CheckpointFaultPoint, CheckpointRuntimeSpec,
        CheckpointStartedTestGate, ContinuousJobState, ContinuousRunner, TerminalCause,
    },
    source_task::{
        AcceptedSequenceRecorder, Cursor, DurableCursorAcknowledger, SourceBinding,
        SourceCapabilities, SourceEvent, StreamSource,
    },
};
use crate::{
    AggregateFunction, Batch, BatchKind, BatchMetadata, CalcFlowError, CancellationToken,
    CheckpointPhase as PublicCheckpointPhase, ComponentKind as PublicComponentKind,
    Cursor as PublicCursor, CursorManifestEntry, Edge, EdgeBudget, Epoch, EventTime,
    JobState as PublicJobState, JsonMap, LocalStateBackend,
    ManagedCheckpointRuntime as PublicManagedCheckpointRuntime,
    NativeWatermarkCapability as PublicNativeWatermarkCapability, OperatorMetadata,
    OperatorStateSnapshot, PipelineBuilder, Port, PortEndpoint,
    ReplayPositioning as PublicReplayPositioning, Result, SinkBinding as PublicSinkBinding,
    SinkRecovery as PublicSinkRecovery, SourceBinding as PublicSourceBinding,
    SourceCapabilities as PublicSourceCapabilities,
    SourceDeliveryCapability as PublicSourceDeliveryCapability, SourceEvent as PublicSourceEvent,
    SourceSchema as PublicSourceSchema, SourceWatermarkManifestState, StateBackend,
    StateLineageBackend, StateLineageKey, StreamCollector, StreamOperator, StreamOperatorContext,
    StreamRequirements, StreamRuntimeConfig, StreamSink as PublicStreamSink,
    StreamSource as PublicStreamSource, StreamingErrorCategory as PublicStreamingErrorCategory,
    StreamingJob as PublicStreamingJob, StreamingRunner as PublicStreamingRunner,
    TerminalCause as PublicTerminalCause, TransactionalStreamSink as PublicTransactionalStreamSink,
    UdfRegistry, UnionOperator, WindowAggregateOperator, WindowSpec,
    state::{ManifestTransaction, PreparedManifestIdentity},
};

const SMOKE_SINK_DELAY: Duration = Duration::from_millis(5);

const EDGE_BUDGET: EdgeBudget = EdgeBudget {
    max_rows: 64,
    max_bytes: 1 << 20,
};
// Final-only output must stay frequent enough for the slow sink to govern
// source admission; otherwise the lossless M3 trace can outrun backpressure.

const CHECKPOINT_SOAK_MAX_RETAINED_EPOCHS: usize = 64;
const _: () = assert!(CHECKPOINT_SOAK_SAMPLE_COUNT.is_multiple_of(CHECKPOINT_SOAK_GENERATIONS));

// This bounds the OS/test-harness startup omitted by the child-local clock,
// plus report publication and parent polling after the child finishes.

// Smoke wait bounds are harness budgets, not behavioral assertions: debug-profile
// operator cost, fsync latency, and deep-retention per-epoch checkpoint cost
// (DAL-164) all scale with machine speed and load, so the bounds must stay far
// above the 50 ms smoke interval to avoid load-sensitive flakes.
const CHECKPOINT_SOAK_SMOKE_WAIT_MILLIS: u64 = 180_000;
const CHECKPOINT_SOAK_SMOKE_CHECKPOINT_WAIT: Duration =
    Duration::from_millis(CHECKPOINT_SOAK_SMOKE_WAIT_MILLIS);

// Fault cases assert terminal phase and cleanup separately. Their test watchdog
// must allow settlement after the five-second checkpoint deadline under I/O load.
const CHECKPOINT_FAULT_SETTLE_TIMEOUT: Duration = Duration::from_secs(30);

// Process-level smoke runs compete for the same host CPU and filesystem budget,
// so parallel test-harness execution can manufacture checkpoint timeouts.
static CHECKPOINT_SOAK_SMOKE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
// Why: the engine legitimately allows one checkpoint to occupy up to the plan
// timeout, so the smoke wait must dominate target x timeout (DAL-151).
const _: () = assert!(
    CHECKPOINT_SOAK_SMOKE_WAIT_MILLIS
        >= CHECKPOINT_SOAK_SMOKE_TARGET_CHECKPOINTS * CHECKPOINT_SOAK_CHECKPOINT_TIMEOUT_MILLIS,
);
// Why: the parent generation cap must enclose the child's own wait and settle
// budgets, or the watchdog kills a generation that is still inside contract.
const _: () = assert!(
    CHECKPOINT_SOAK_SMOKE_GENERATION_TIMEOUT.as_secs()
        > CHECKPOINT_SOAK_SMOKE_CHECKPOINT_WAIT.as_secs()
            + CHECKPOINT_SOAK_SETTLE_TIMEOUT.as_secs(),
);

const CHECKPOINT_BENCHMARK_WARM_UP: Duration = Duration::from_secs(1);
const CHECKPOINT_BENCHMARK_MEASUREMENT: Duration = Duration::from_secs(3);
const PRIVATE_BENCHMARK_SOURCE_COMMIT: Option<&str> =
    option_env!("CALC_FLOW_M5_PRIVATE_SOURCE_COMMIT");
const PRIVATE_BENCHMARK_SOURCE_TREE: Option<&str> = option_env!("CALC_FLOW_M5_PRIVATE_SOURCE_TREE");

type SourceOpenHistory = Arc<Mutex<Vec<(String, Option<Vec<u8>>)>>>;

struct SoakSource {
    source_id: &'static str,
    sequence: u64,
    pending_watermark: Option<EventTime>,
    opened: Arc<AtomicUsize>,
    closed: Arc<AtomicUsize>,
}

#[async_trait]
impl StreamSource for SoakSource {
    async fn open(&mut self, _cursor: Option<Cursor>) -> Result<()> {
        self.opened.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if let Some(watermark) = self.pending_watermark.take() {
            return Ok(Some(SourceEvent::Watermark(watermark)));
        }
        let sequence = self.sequence;
        self.sequence = sequence
            .checked_add(1)
            .expect("the twenty-minute soak cannot exhaust source sequence space");
        self.pending_watermark = Some(EventTime::from_micros(
            i64::try_from(self.sequence)
                .expect("the twenty-minute soak cannot exhaust event-time space"),
        ));
        let batch = soak_batch(self.source_id, sequence)?;
        let cursor = Cursor::new(
            self.source_id,
            sequence.to_be_bytes().to_vec(),
            JsonMap::new(),
        )?;
        Ok(Some(SourceEvent::Data { batch, cursor }))
    }

    async fn close(&mut self) -> Result<()> {
        self.closed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 256,
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct WindowSoakProbe {
    checkpoints: u64,
    compactions: u64,
    total_segment_bytes: u64,
    max_new_segments: usize,
    max_retained_segments: usize,
    live_keys: usize,
    max_live_keys: usize,
    terminal_live_keys: Option<usize>,
}

struct SoakWindowOperator {
    inner: WindowAggregateOperator,
    probe: Arc<Mutex<WindowSoakProbe>>,
    live_keys: BTreeSet<(i64, i64, String)>,
    processed_batches: u64,
    next_epoch: u64,
}

impl SoakWindowOperator {
    fn new(probe: Arc<Mutex<WindowSoakProbe>>) -> Self {
        let spec = WindowSpec::tumbling(
            "event_time",
            Duration::from_micros(
                u64::try_from(SOAK_WINDOW_MICROS).expect("the soak window is positive"),
            ),
        )
        .expect("the soak window geometry is valid")
        .group_by(["group"])
        .expect("the soak group declaration is valid")
        .aggregate(AggregateFunction::Sum, "value", "sum_value")
        .expect("the soak aggregate declaration is valid");
        Self {
            inner: WindowAggregateOperator::new("window", soak_schema(), spec)
                .expect("the soak window compiles"),
            probe,
            live_keys: BTreeSet::new(),
            processed_batches: 0,
            next_epoch: 1,
        }
    }

    fn input_keys(batch: &Batch) -> Vec<(i64, i64, String)> {
        batch
            .table_payload()
            .expect("the soak source always emits table batches")
            .batches()
            .iter()
            .flat_map(|record| {
                let event_times = record
                    .column_by_name("event_time")
                    .expect("the soak schema has event_time")
                    .as_any()
                    .downcast_ref::<TimestampMicrosecondArray>()
                    .expect("the soak event time has its declared type");
                let groups = record
                    .column_by_name("group")
                    .expect("the soak schema has group")
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .expect("the soak group has its declared type");
                (0..record.num_rows()).map(move |row| {
                    let start =
                        event_times.value(row).div_euclid(SOAK_WINDOW_MICROS) * SOAK_WINDOW_MICROS;
                    (
                        start,
                        start + SOAK_WINDOW_MICROS,
                        groups.value(row).to_owned(),
                    )
                })
            })
            .collect()
    }

    fn refresh_live_key_probe(&self, terminal: bool) {
        let mut probe = self.probe.lock();
        probe.live_keys = self.live_keys.len();
        probe.max_live_keys = probe.max_live_keys.max(probe.live_keys);
        if terminal {
            probe.terminal_live_keys = Some(probe.live_keys);
        }
    }

    fn capture_prepared_state(&mut self) -> Result<()> {
        let epoch =
            Epoch::new(self.next_epoch).expect("the twenty-minute soak never captures epoch zero");
        self.next_epoch = self
            .next_epoch
            .checked_add(1)
            .expect("the twenty-minute soak cannot exhaust epochs");
        let snapshot = self.inner.checkpoint(epoch)?;
        let retained_segments = snapshot_inventory_len(&snapshot)?;
        let segment_bytes = snapshot
            .segments
            .values()
            .try_fold(0_u64, |total, segment| {
                total.checked_add(u64::try_from(segment.bytes().len()).ok()?)
            })
            .expect("the bounded soak cannot overflow segment byte accounting");
        let mut probe = self.probe.lock();
        probe.checkpoints = probe
            .checkpoints
            .checked_add(1)
            .expect("the twenty-minute soak cannot exhaust checkpoint counts");
        probe.total_segment_bytes = probe
            .total_segment_bytes
            .checked_add(segment_bytes)
            .expect("the twenty-minute soak cannot exhaust segment byte accounting");
        probe.max_new_segments = probe.max_new_segments.max(snapshot.segments.len());
        probe.max_retained_segments = probe.max_retained_segments.max(retained_segments);
        if snapshot
            .segments
            .keys()
            .any(|segment_id| segment_id.starts_with("base-"))
        {
            probe.compactions = probe
                .compactions
                .checked_add(1)
                .expect("the twenty-minute soak cannot exhaust compaction counts");
        }
        Ok(())
    }
}

fn snapshot_inventory_len(snapshot: &OperatorStateSnapshot) -> Result<usize> {
    snapshot
        .inline_metadata
        .get("segment_inventory")
        .and_then(serde_json::Value::as_array)
        .map(Vec::len)
        .ok_or_else(|| CalcFlowError::Internal {
            message: "window snapshot omitted its segment inventory".into(),
        })
}

impl OperatorMetadata for SoakWindowOperator {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn input_ports(&self) -> &[Port] {
        self.inner.input_ports()
    }

    fn output_ports(&self) -> &[Port] {
        self.inner.output_ports()
    }

    fn configuration(&self) -> JsonMap {
        self.inner.configuration()
    }
}

#[async_trait]
impl StreamOperator for SoakWindowOperator {
    async fn process_data(
        &mut self,
        ingress: &str,
        batch: Batch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let new_keys = Self::input_keys(&batch);
        // This wrapper exercises operator-local snapshots with manual epochs.
        let checkpoint_job = context.job().clone().with_checkpointing(true);
        let context = context.with_test_job(&checkpoint_job);
        self.inner
            .process_data(ingress, batch, &context, output)
            .await?;
        self.live_keys.extend(new_keys);
        self.processed_batches = self
            .processed_batches
            .checked_add(1)
            .expect("the twenty-minute soak cannot exhaust batch counts");
        if self
            .processed_batches
            .is_multiple_of(SOAK_CHECKPOINT_BATCH_INTERVAL)
        {
            self.capture_prepared_state()?;
        }
        self.refresh_live_key_probe(false);
        Ok(())
    }

    async fn on_watermark(
        &mut self,
        watermark: EventTime,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let checkpoint_job = context.job().clone().with_checkpointing(true);
        let context = context.with_test_job(&checkpoint_job);
        self.inner.on_watermark(watermark, &context, output).await?;
        self.live_keys
            .retain(|(_, end, _)| *end > watermark.as_micros());
        self.refresh_live_key_probe(false);
        Ok(())
    }

    async fn on_end(
        &mut self,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        let checkpoint_job = context.job().clone().with_checkpointing(true);
        let context = context.with_test_job(&checkpoint_job);
        self.inner.on_end(&context, output).await?;
        self.live_keys.clear();
        self.capture_prepared_state()?;
        self.refresh_live_key_probe(true);
        Ok(())
    }

    fn checkpoint(&mut self, epoch: Epoch) -> Result<OperatorStateSnapshot> {
        self.inner.checkpoint(epoch)
    }

    fn restore(&mut self, snapshot: &OperatorStateSnapshot) -> Result<()> {
        self.inner.restore(snapshot)
    }

    fn reset(&mut self) -> Result<()> {
        self.live_keys.clear();
        self.processed_batches = 0;
        self.next_epoch = 1;
        self.refresh_live_key_probe(false);
        self.inner.reset()
    }
}

#[derive(Default)]
struct DeliveryState {
    next_sequence: u64,
    rows: BTreeMap<(i64, i64, String), i64>,
    total: u64,
    error: Option<String>,
}

impl DeliveryState {
    fn observe(&mut self, batch: &Batch) {
        let row_count = batch
            .table_payload()
            .expect("the soak window emits table batches")
            .batches()
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>();
        if row_count == 0 && self.error.is_none() {
            self.error = Some("window output emitted an empty batch".into());
            return;
        }
        let sequence = batch.metadata().sequence();
        if batch.metadata().source() != "window" && self.error.is_none() {
            self.error = Some("window output used an unexpected source ID".into());
        }
        if sequence != self.next_sequence && self.error.is_none() {
            self.error = Some(format!(
                "window output expected sequence {}, observed {sequence}",
                self.next_sequence
            ));
        }
        self.next_sequence = self
            .next_sequence
            .checked_add(1)
            .expect("the twenty-minute soak cannot exhaust sink sequence space");
        self.total = self
            .total
            .checked_add(1)
            .expect("the twenty-minute soak cannot exhaust sink delivery space");

        for record in batch
            .table_payload()
            .expect("the soak window emits table batches")
            .batches()
        {
            let starts = record
                .column_by_name("window_start")
                .expect("the soak output has window_start")
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .expect("the soak output start type is stable");
            let ends = record
                .column_by_name("window_end")
                .expect("the soak output has window_end")
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .expect("the soak output end type is stable");
            let groups = record
                .column_by_name("group")
                .expect("the soak output has group")
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("the soak output group type is stable");
            let sums = record
                .column_by_name("sum_value")
                .expect("the soak output has sum_value")
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("the soak output sum type is stable");
            for row in 0..record.num_rows() {
                let key = (
                    starts.value(row),
                    ends.value(row),
                    groups.value(row).to_owned(),
                );
                if self.rows.insert(key, sums.value(row)).is_some() && self.error.is_none() {
                    self.error = Some("window output emitted a duplicate final row".into());
                }
            }
        }
    }
}

struct SlowSoakSink {
    deliveries: Arc<Mutex<DeliveryState>>,
    opened: Arc<AtomicUsize>,
    closed: Arc<AtomicUsize>,
    write_delay: Duration,
}

#[async_trait]
impl OrdinaryStreamSink for SlowSoakSink {
    async fn open(&mut self) -> Result<()> {
        self.opened.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        tokio::time::sleep(self.write_delay).await;
        self.deliveries.lock().observe(batch);
        Ok(())
    }

    async fn close(&mut self) -> Result<()> {
        self.closed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

fn command_output(program: &str, arguments: &[&str]) -> String {
    Command::new(program)
        .args(arguments)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map_or_else(
            || "unavailable".into(),
            |output| String::from_utf8_lossy(&output.stdout).trim().to_owned(),
        )
}

fn assert_edge_budgets(status: &super::runner::ContinuousJobStatus) {
    for (edge, metrics) in &status.edges {
        let runtime = status
            .metrics
            .edges
            .get(edge)
            .expect("every soak channel has private runtime metrics");
        assert!(
            metrics.queue_depth <= runtime.message_slot_limit
                && metrics.high_water_depth <= runtime.message_slot_limit
                && metrics.charged_rows <= EDGE_BUDGET.max_rows
                && metrics.charged_bytes <= EDGE_BUDGET.max_bytes
                && metrics.high_water_rows <= EDGE_BUDGET.max_rows
                && metrics.high_water_bytes <= EDGE_BUDGET.max_bytes,
            "edge {edge:?} exceeded its budget: {metrics:?}"
        );
    }
}

fn assert_public_edge_budgets(status: &crate::JobStatus) {
    for (edge, metrics) in &status.edges {
        assert!(
            metrics.current_envelopes <= metrics.envelope_limit
                && metrics.high_water_envelopes <= metrics.envelope_limit
                && metrics.current_rows <= metrics.row_limit
                && metrics.current_bytes <= metrics.byte_limit
                && metrics.high_water_rows <= metrics.row_limit
                && metrics.high_water_bytes <= metrics.byte_limit,
            "public edge {edge:?} exceeded its budget: {metrics:?}"
        );
    }
}

fn soak_queue_sample(
    edge: &str,
    channel: &super::ChannelMetrics,
    runtime: &super::metrics::EdgeRuntimeMetrics,
) -> serde_json::Value {
    json!({
        "edge": edge,
        "message_slot_limit": runtime.message_slot_limit,
        "queue_depth": channel.queue_depth,
        "charged_rows": channel.charged_rows,
        "charged_bytes": channel.charged_bytes,
        "high_water_depth": channel.high_water_depth,
        "high_water_rows": channel.high_water_rows,
        "high_water_bytes": channel.high_water_bytes,
        "blocked_sends": channel.blocked_sends,
        "blocked_duration_micros": channel.blocked_duration.as_micros(),
    })
}

fn assert_delivery_conservation(
    accepted: &BTreeMap<String, Vec<u64>>,
    sink: &DeliveryState,
    sink_name: &str,
) {
    assert_eq!(
        delivery_conservation_issue(accepted, sink),
        None,
        "{sink_name} did not conserve the independent accepted oracle"
    );
}

fn expected_window_rows(
    accepted: &BTreeMap<String, Vec<u64>>,
) -> BTreeMap<(i64, i64, String), i64> {
    let mut expected = BTreeMap::new();
    for (source, sequences) in accepted {
        for sequence in sequences {
            if sequence % 4 == 0 {
                continue;
            }
            let event_time = i64::try_from(*sequence)
                .expect("the twenty-minute soak cannot exhaust event-time space");
            let start = event_time.div_euclid(SOAK_WINDOW_MICROS) * SOAK_WINDOW_MICROS;
            let key = (
                start,
                start + SOAK_WINDOW_MICROS,
                format!("{source}-{:02}", sequence % 64),
            );
            expected
                .entry(key)
                .and_modify(|sum: &mut i64| {
                    *sum = sum
                        .checked_add(event_time)
                        .expect("the twenty-minute soak cannot overflow aggregate state");
                })
                .or_insert(event_time);
        }
    }
    expected
}

fn delivery_conservation_issue(
    accepted: &BTreeMap<String, Vec<u64>>,
    sink: &DeliveryState,
) -> Option<&'static str> {
    if sink.error.is_some() {
        Some("order or duplicate failure")
    } else if sink.rows != expected_window_rows(accepted) {
        Some("missing or incorrect final window state")
    } else {
        None
    }
}

#[test]
fn independent_accepted_oracle_exposes_commit_after_downstream_drop() {
    let accepted = AcceptedSequenceRecorder::default();
    accepted.record_committed_for_test("left", 1);
    let sink_after_injected_drop = DeliveryState::default();

    assert_eq!(
        delivery_conservation_issue(&accepted.snapshot(), &sink_after_injected_drop),
        Some("missing or incorrect final window state")
    );
}

#[test]
fn delivery_oracle_rejects_an_empty_window_output_batch() {
    let mut deliveries = DeliveryState::default();
    deliveries.observe(&soak_batch("window", 0).unwrap());

    assert_eq!(
        deliveries.error.as_deref(),
        Some("window output emitted an empty batch")
    );
}

#[allow(
    clippy::too_many_arguments,
    reason = "the soak topology receives explicit lifecycle probes, delivery oracles, and delay"
)]
fn soak_spec(
    source_opened: &Arc<AtomicUsize>,
    source_closed: &Arc<AtomicUsize>,
    sink_opened: &Arc<AtomicUsize>,
    sink_closed: &Arc<AtomicUsize>,
    sink_a: &Arc<Mutex<DeliveryState>>,
    sink_b: &Arc<Mutex<DeliveryState>>,
    window_probe: &Arc<Mutex<WindowSoakProbe>>,
    accepted: &AcceptedSequenceRecorder,
    sink_write_delay: Duration,
) -> ContinuousJobSpec {
    let input_fields = soak_schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect::<Vec<_>>();
    let union = UnionOperator::new(
        "merge",
        vec![
            Port::new("left", BatchKind::Table, true, Some(input_fields.clone())).unwrap(),
            Port::new("right", BatchKind::Table, true, Some(input_fields)).unwrap(),
        ],
    )
    .unwrap();
    let plan = PipelineBuilder::new("continuous-runtime-soak")
        .unwrap()
        .add_node("merge", Box::new(union))
        .unwrap()
        .add_node(
            "window",
            Box::new(SoakWindowOperator::new(Arc::clone(window_probe))) as Box<dyn StreamOperator>,
        )
        .unwrap()
        .connect(Edge::new(
            PortEndpoint::new("merge", "output").unwrap(),
            PortEndpoint::new("window", "input").unwrap(),
        ))
        .unwrap()
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
        )
        .unwrap();
    let sources = ["left", "right"]
        .into_iter()
        .map(|source_id| {
            let binding = SourceBinding::new(
                Box::new(SoakSource {
                    source_id,
                    sequence: 0,
                    pending_watermark: None,
                    opened: Arc::clone(source_opened),
                    closed: Arc::clone(source_closed),
                }),
                None,
                0,
            )
            .unwrap()
            .with_accepted_sequence_recorder(accepted.clone());
            NamedSourceBinding {
                binding_id: source_id.into(),
                binding,
            }
        })
        .collect();
    let sinks = [("sink-a", sink_a), ("sink-b", sink_b)]
        .into_iter()
        .map(|(sink_id, deliveries)| NamedSinkBinding {
            output_id: "output".into(),
            sink_id: sink_id.into(),
            binding: OrdinarySinkBinding::new(Box::new(SlowSoakSink {
                deliveries: Arc::clone(deliveries),
                opened: Arc::clone(sink_opened),
                closed: Arc::clone(sink_closed),
                write_delay: sink_write_delay,
            })),
        })
        .collect();
    ContinuousJobSpec {
        context: StreamJobContext::new(
            1,
            plan.fingerprint(),
            JsonMap::new(),
            None,
            CancellationToken::new(),
        ),
        plan,
        sources,
        sinks,
        edge_budget: EDGE_BUDGET,
        delivery_mode: M2DeliveryMode::ProcessLocalOrdered,
        static_inputs: crate::static_input::PreparedStaticInputs::default(),
    }
}

struct CheckpointMatrixSource {
    source_id: &'static str,
    next_sequence: u64,
    pending_watermark: bool,
    ended: bool,
    eof: CheckpointMatrixEof,
    poll_delay: Duration,
    opened_with: SourceOpenHistory,
    closed: Arc<AtomicUsize>,
}

enum CheckpointMatrixEof {
    Ready,
    Paused,
    AfterDurableCursor(Arc<CheckpointMatrixCursorAck>),
}

impl CheckpointMatrixEof {
    async fn wait(&self) {
        match self {
            Self::Ready => {}
            Self::Paused => std::future::pending().await,
            Self::AfterDurableCursor(ack) => ack.received.notified().await,
        }
    }
}

struct CheckpointMatrixCursorAck {
    order: Vec<u8>,
    received: tokio::sync::Notify,
}

#[async_trait]
impl DurableCursorAcknowledger for CheckpointMatrixCursorAck {
    async fn acknowledge(&self, cursor: &Cursor) -> Result<()> {
        assert_eq!(cursor.order(), self.order);
        self.received.notify_one();
        Ok(())
    }
}

fn checkpoint_matrix_batch(source_id: &str) -> Result<Batch> {
    let value = if source_id == "left" { 1 } else { 10 };
    // The second row's far-future window stays open across every checkpoint,
    // so the window operator always stages live state; only the near window
    // closes at the source watermark.
    let record = RecordBatch::try_new(
        soak_schema(),
        vec![
            Arc::new(TimestampMicrosecondArray::from(vec![0, 1_000_000]).with_timezone("UTC")),
            Arc::new(StringArray::from(vec![source_id, source_id])),
            Arc::new(Int64Array::from(vec![value, value])),
        ],
    )
    .map_err(|error| CalcFlowError::Internal {
        message: format!("checkpoint matrix batch construction failed: {error}"),
    })?;
    Batch::table(
        vec![record],
        BatchMetadata::new(source_id, 0, BTreeMap::new())?,
    )
}

fn checkpoint_matrix_cursor_order(source_id: &str) -> Vec<u8> {
    match source_id {
        "left" => 41_u64,
        "right" => 73_u64,
        _ => panic!("unexpected checkpoint matrix source {source_id:?}"),
    }
    .to_be_bytes()
    .to_vec()
}

#[async_trait]
impl StreamSource for CheckpointMatrixSource {
    fn durable_cursor_acknowledger(&self) -> Option<Arc<dyn DurableCursorAcknowledger>> {
        match &self.eof {
            CheckpointMatrixEof::AfterDurableCursor(ack) => Some(ack.clone()),
            _ => None,
        }
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        self.opened_with.lock().push((
            self.source_id.into(),
            cursor.as_ref().map(|cursor| cursor.order().to_vec()),
        ));
        if let Some(cursor) = cursor {
            let bytes: [u8; 8] =
                cursor
                    .order()
                    .try_into()
                    .map_err(|_| CalcFlowError::CheckpointMismatch {
                        message: "checkpoint matrix cursor order is not a u64".into(),
                    })?;
            self.next_sequence = u64::from_be_bytes(bytes).checked_add(1).ok_or_else(|| {
                CalcFlowError::CheckpointMismatch {
                    message: "checkpoint matrix cursor exhausted u64".into(),
                }
            })?;
        }
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if self.next_sequence != 0 && !self.poll_delay.is_zero() {
            tokio::time::sleep(self.poll_delay).await;
        }
        if self.pending_watermark {
            self.pending_watermark = false;
            return Ok(Some(SourceEvent::Watermark(EventTime::from_micros(1))));
        }
        if self.next_sequence == 0 {
            self.next_sequence = 1;
            self.pending_watermark = true;
            return Ok(Some(SourceEvent::Data {
                batch: checkpoint_matrix_batch(self.source_id)?,
                cursor: Cursor::new(
                    self.source_id,
                    checkpoint_matrix_cursor_order(self.source_id),
                    JsonMap::new(),
                )?,
            }));
        }
        self.eof.wait().await;
        self.ended = true;
        Ok(None)
    }

    async fn close(&mut self) -> Result<()> {
        self.closed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1 << 20,
        }
    }
}

#[async_trait]
impl PublicStreamSource for CheckpointMatrixSource {
    fn capabilities(&self) -> PublicSourceCapabilities {
        PublicSourceCapabilities {
            replay_positioning: PublicReplayPositioning::ExactPauseReportAndSeek,
            delivery: PublicSourceDeliveryCapability::Lossless,
            max_batch_rows: 1,
            max_batch_bytes: 1 << 20,
            schema: PublicSourceSchema::Exact(soak_schema()),
            native_watermarks: PublicNativeWatermarkCapability::EmitsNative,
        }
    }

    async fn open(&mut self, cursor: Option<PublicCursor>) -> Result<()> {
        self.opened_with.lock().push((
            self.source_id.into(),
            cursor.as_ref().map(|cursor| cursor.order().to_vec()),
        ));
        if let Some(cursor) = cursor {
            let bytes: [u8; 8] =
                cursor
                    .order()
                    .try_into()
                    .map_err(|_| CalcFlowError::CheckpointMismatch {
                        message: "checkpoint matrix cursor order is not a u64".into(),
                    })?;
            self.next_sequence = u64::from_be_bytes(bytes).checked_add(1).ok_or_else(|| {
                CalcFlowError::CheckpointMismatch {
                    message: "checkpoint matrix cursor exhausted u64".into(),
                }
            })?;
        }
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<PublicSourceEvent>> {
        if self.next_sequence != 0 && !self.poll_delay.is_zero() {
            tokio::time::sleep(self.poll_delay).await;
        }
        if self.pending_watermark {
            self.pending_watermark = false;
            return Ok(Some(PublicSourceEvent::Watermark(EventTime::from_micros(
                1,
            ))));
        }
        if self.next_sequence == 0 {
            self.next_sequence = 1;
            self.pending_watermark = true;
            return Ok(Some(PublicSourceEvent::Data {
                batch: checkpoint_matrix_batch(self.source_id)?,
                cursor: PublicCursor::new(
                    self.source_id,
                    checkpoint_matrix_cursor_order(self.source_id),
                    JsonMap::new(),
                )?,
            }));
        }
        self.eof.wait().await;
        self.ended = true;
        Ok(None)
    }

    async fn close(&mut self) -> Result<()> {
        self.closed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

struct CheckpointRestartSoakSource {
    source_id: &'static str,
    next_sequence: u64,
    pending_watermark: Option<EventTime>,
    poll_delay: Duration,
    stop: Arc<AtomicUsize>,
    opened_with: SourceOpenHistory,
    closed: Arc<AtomicUsize>,
}

fn checkpoint_restart_soak_batch(source_id: &str, sequence: u64) -> Result<Batch> {
    let event_time = i64::try_from(sequence).map_err(|_| CalcFlowError::Internal {
        message: "checkpoint soak event time exhausted i64".into(),
    })?;
    let value = event_time
        .checked_add(1)
        .ok_or_else(|| CalcFlowError::Internal {
            message: "checkpoint soak value exhausted i64".into(),
        })?;
    // A far-future window per batch stays open across every checkpoint, so
    // the window operator's durable state evidence does not depend on whether
    // the latest close beat the barrier.
    let record = RecordBatch::try_new(
        soak_schema(),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from(vec![event_time, 1_000_000]).with_timezone("UTC"),
            ),
            Arc::new(StringArray::from(vec![source_id, source_id])),
            Arc::new(Int64Array::from(vec![value, value])),
        ],
    )
    .map_err(|error| CalcFlowError::Internal {
        message: format!("checkpoint soak batch construction failed: {error}"),
    })?;
    Batch::table(
        vec![record],
        BatchMetadata::new(source_id, sequence, BTreeMap::new())?,
    )
}

#[async_trait]
impl StreamSource for CheckpointRestartSoakSource {
    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        self.opened_with.lock().push((
            self.source_id.into(),
            cursor.as_ref().map(|cursor| cursor.order().to_vec()),
        ));
        if let Some(cursor) = cursor {
            let bytes: [u8; 8] =
                cursor
                    .order()
                    .try_into()
                    .map_err(|_| CalcFlowError::CheckpointMismatch {
                        message: "checkpoint soak cursor order is not a u64".into(),
                    })?;
            self.next_sequence = u64::from_be_bytes(bytes).checked_add(1).ok_or_else(|| {
                CalcFlowError::CheckpointMismatch {
                    message: "checkpoint soak cursor exhausted u64".into(),
                }
            })?;
        }
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if let Some(watermark) = self.pending_watermark.take() {
            return Ok(Some(SourceEvent::Watermark(watermark)));
        }
        if self.stop.load(Ordering::SeqCst) != 0 {
            return Ok(None);
        }
        tokio::time::sleep(self.poll_delay).await;
        let sequence = self.next_sequence;
        self.next_sequence = sequence
            .checked_add(1)
            .ok_or_else(|| CalcFlowError::Internal {
                message: "checkpoint soak source exhausted u64".into(),
            })?;
        let watermark_micros =
            i64::try_from(self.next_sequence).map_err(|_| CalcFlowError::Internal {
                message: "checkpoint soak watermark exhausted i64".into(),
            })?;
        self.pending_watermark = Some(EventTime::from_micros(watermark_micros));
        Ok(Some(SourceEvent::Data {
            batch: checkpoint_restart_soak_batch(self.source_id, sequence)?,
            cursor: Cursor::new(
                self.source_id,
                sequence.to_be_bytes().to_vec(),
                JsonMap::new(),
            )?,
        }))
    }

    async fn close(&mut self) -> Result<()> {
        self.closed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replayable: true,
            max_batch_rows: 1,
            max_batch_bytes: 1 << 20,
        }
    }
}

#[async_trait]
impl PublicStreamSource for CheckpointRestartSoakSource {
    fn capabilities(&self) -> PublicSourceCapabilities {
        PublicSourceCapabilities {
            replay_positioning: PublicReplayPositioning::ExactPauseReportAndSeek,
            delivery: PublicSourceDeliveryCapability::Lossless,
            max_batch_rows: 1,
            max_batch_bytes: 1 << 20,
            schema: PublicSourceSchema::Exact(soak_schema()),
            native_watermarks: PublicNativeWatermarkCapability::EmitsNative,
        }
    }

    async fn open(&mut self, cursor: Option<PublicCursor>) -> Result<()> {
        self.opened_with.lock().push((
            self.source_id.into(),
            cursor.as_ref().map(|cursor| cursor.order().to_vec()),
        ));
        if let Some(cursor) = cursor {
            let bytes: [u8; 8] =
                cursor
                    .order()
                    .try_into()
                    .map_err(|_| CalcFlowError::CheckpointMismatch {
                        message: "checkpoint soak cursor order is not a u64".into(),
                    })?;
            self.next_sequence = u64::from_be_bytes(bytes).checked_add(1).ok_or_else(|| {
                CalcFlowError::CheckpointMismatch {
                    message: "checkpoint soak cursor exhausted u64".into(),
                }
            })?;
        }
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<PublicSourceEvent>> {
        if let Some(watermark) = self.pending_watermark.take() {
            return Ok(Some(PublicSourceEvent::Watermark(watermark)));
        }
        if self.stop.load(Ordering::SeqCst) != 0 {
            return Ok(None);
        }
        tokio::time::sleep(self.poll_delay).await;
        let sequence = self.next_sequence;
        self.next_sequence = sequence
            .checked_add(1)
            .ok_or_else(|| CalcFlowError::Internal {
                message: "checkpoint soak source exhausted u64".into(),
            })?;
        let watermark_micros =
            i64::try_from(self.next_sequence).map_err(|_| CalcFlowError::Internal {
                message: "checkpoint soak watermark exhausted i64".into(),
            })?;
        self.pending_watermark = Some(EventTime::from_micros(watermark_micros));
        Ok(Some(PublicSourceEvent::Data {
            batch: checkpoint_restart_soak_batch(self.source_id, sequence)?,
            cursor: PublicCursor::new(
                self.source_id,
                sequence.to_be_bytes().to_vec(),
                JsonMap::new(),
            )?,
        }))
    }

    async fn close(&mut self) -> Result<()> {
        self.closed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

struct CheckpointMatrixForward {
    inputs: [Port; 1],
    outputs: [Port; 1],
}

impl CheckpointMatrixForward {
    fn new(fields: Vec<Field>) -> Self {
        Self {
            inputs: [Port::new("input", BatchKind::Table, true, Some(fields.clone())).unwrap()],
            outputs: [Port::new("output", BatchKind::Table, true, Some(fields)).unwrap()],
        }
    }
}

impl OperatorMetadata for CheckpointMatrixForward {
    fn name(&self) -> &'static str {
        "checkpoint-matrix-forward"
    }

    fn input_ports(&self) -> &[Port] {
        &self.inputs
    }

    fn output_ports(&self) -> &[Port] {
        &self.outputs
    }

    fn configuration(&self) -> JsonMap {
        JsonMap::new()
    }
}

#[async_trait]
impl StreamOperator for CheckpointMatrixForward {
    async fn process_data(
        &mut self,
        _ingress: &str,
        batch: Batch,
        _context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        output.emit("output", batch).await
    }

    async fn on_watermark(
        &mut self,
        _watermark: EventTime,
        _context: &StreamOperatorContext<'_>,
        _output: &mut dyn StreamCollector,
    ) -> Result<()> {
        Ok(())
    }

    async fn on_end(
        &mut self,
        _context: &StreamOperatorContext<'_>,
        _output: &mut dyn StreamCollector,
    ) -> Result<()> {
        Ok(())
    }
}

struct CheckpointMatrixSink {
    sink_id: &'static str,
    root: PathBuf,
    epoch: Option<Epoch>,
    pending: Vec<String>,
    prepared_write: Option<tokio::task::JoinHandle<Result<()>>>,
    written_records: Arc<AtomicUsize>,
    closed: Arc<AtomicUsize>,
    write_delay: Duration,
    lifecycle: Arc<CheckpointMatrixOutputProbe>,
}

#[derive(Default)]
struct CheckpointMatrixOutputProbe {
    ordinary_records: Mutex<Vec<String>>,
    ordinary_closed: AtomicUsize,
    transactional_commits: AtomicUsize,
    transactional_aborts: AtomicUsize,
    transactional_recovers: AtomicUsize,
}

struct CheckpointMatrixOrdinarySink {
    probe: Arc<CheckpointMatrixOutputProbe>,
}

fn checkpoint_matrix_output_records(batch: &Batch) -> Result<Vec<String>> {
    let mut output = Vec::new();
    for record in batch
        .table_payload()
        .map_err(|error| CalcFlowError::CheckpointMismatch {
            message: format!("checkpoint matrix sink received a non-table batch: {error}"),
        })?
        .batches()
    {
        let starts = record
            .column_by_name("window_start")
            .and_then(|array| array.as_any().downcast_ref::<TimestampMicrosecondArray>())
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: "checkpoint matrix output omitted window_start".into(),
            })?;
        let ends = record
            .column_by_name("window_end")
            .and_then(|array| array.as_any().downcast_ref::<TimestampMicrosecondArray>())
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: "checkpoint matrix output omitted window_end".into(),
            })?;
        let groups = record
            .column_by_name("group")
            .and_then(|array| array.as_any().downcast_ref::<StringArray>())
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: "checkpoint matrix output omitted group".into(),
            })?;
        let sums = record
            .column_by_name("sum_value")
            .and_then(|array| array.as_any().downcast_ref::<Int64Array>())
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: "checkpoint matrix output omitted sum_value".into(),
            })?;
        output.extend((0..record.num_rows()).map(|row| {
            format!(
                "{}|{}|{}|{}",
                starts.value(row),
                ends.value(row),
                groups.value(row),
                sums.value(row)
            )
        }));
    }
    Ok(output)
}

#[async_trait]
impl PublicStreamSink for CheckpointMatrixOrdinarySink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.probe
            .ordinary_records
            .lock()
            .extend(checkpoint_matrix_output_records(batch)?);
        Ok(())
    }

    async fn close(&mut self) -> Result<()> {
        self.probe.ordinary_closed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

impl CheckpointMatrixSink {
    async fn settle_prepared_write(&mut self) -> Result<()> {
        let Some(write) = self.prepared_write.as_mut() else {
            return Ok(());
        };
        let result = write.await;
        self.prepared_write = None;
        result.map_err(|error| CalcFlowError::Internal {
            message: format!("checkpoint matrix prepared write task failed: {error}"),
        })?
    }

    fn prepared_path(&self, epoch: Epoch) -> PathBuf {
        self.root
            .join(format!("prepared-{:020}.json", epoch.as_u64()))
    }

    fn visible_epoch_path(&self, epoch: Epoch) -> PathBuf {
        self.root
            .join(format!("visible-{:020}.json", epoch.as_u64()))
    }

    async fn read_visible_records(&self) -> Result<Vec<String>> {
        read_checkpoint_matrix_sink_visible(&self.root).await
    }

    async fn prepared_records(&self, epoch: Epoch) -> Result<Vec<String>> {
        let bytes = tokio::fs::read(self.prepared_path(epoch))
            .await
            .map_err(|error| CalcFlowError::CheckpointMismatch {
                message: format!(
                    "sink {:?} original prepared artifact for epoch {} is unavailable: {error}",
                    self.sink_id,
                    epoch.as_u64()
                ),
            })?;
        serde_json::from_slice::<JsonMap>(&bytes)
            .map_err(|error| CalcFlowError::CheckpointMismatch {
                message: format!(
                    "sink {:?} prepared artifact is invalid: {error}",
                    self.sink_id
                ),
            })?
            .get("records")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: format!(
                    "sink {:?} prepared artifact records are missing",
                    self.sink_id
                ),
            })?
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                        message: format!(
                            "sink {:?} pre-commit record is not a string",
                            self.sink_id
                        ),
                    })
            })
            .collect()
    }

    async fn commit_prepared(&self, epoch: Epoch, state: &JsonMap) -> Result<()> {
        if state
            .get("artifact_epoch")
            .and_then(serde_json::Value::as_u64)
            != Some(epoch.as_u64())
        {
            return Err(CalcFlowError::CheckpointMismatch {
                message: format!("sink {:?} prepared artifact identity changed", self.sink_id),
            });
        }
        let visible_path = self.visible_epoch_path(epoch);
        match tokio::fs::read(&visible_path).await {
            Ok(bytes) => {
                serde_json::from_slice::<Vec<String>>(&bytes).map_err(|error| {
                    CalcFlowError::Internal {
                        message: format!(
                            "checkpoint matrix visible epoch state is invalid: {error}"
                        ),
                    }
                })?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let records = self.prepared_records(epoch).await?;
                let bytes =
                    serde_json::to_vec(&records).map_err(|error| CalcFlowError::Internal {
                        message: format!("checkpoint matrix visible state encode failed: {error}"),
                    })?;
                let temporary = self
                    .root
                    .join(format!(".visible-{:020}.tmp", epoch.as_u64()));
                tokio::fs::write(&temporary, bytes).await.map_err(|error| {
                    CalcFlowError::Internal {
                        message: format!("checkpoint matrix visible state write failed: {error}"),
                    }
                })?;
                tokio::fs::rename(&temporary, &visible_path)
                    .await
                    .map_err(|error| CalcFlowError::Internal {
                        message: format!("checkpoint matrix visible state rename failed: {error}"),
                    })?;
            }
            Err(error) => {
                return Err(CalcFlowError::Internal {
                    message: format!("checkpoint matrix visible state read failed: {error}"),
                });
            }
        }
        match tokio::fs::remove_file(self.prepared_path(epoch)).await {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(CalcFlowError::Internal {
                    message: format!("checkpoint matrix prepared cleanup failed: {error}"),
                });
            }
        }
        Ok(())
    }
}

#[async_trait]
impl TransactionalStreamSink for CheckpointMatrixSink {
    async fn open(&mut self) -> Result<()> {
        tokio::fs::create_dir_all(&self.root)
            .await
            .map_err(|error| CalcFlowError::Internal {
                message: format!("checkpoint matrix sink open failed: {error}"),
            })
    }

    async fn begin_epoch(&mut self, epoch: Epoch) -> Result<()> {
        self.epoch = Some(epoch);
        self.pending.clear();
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        if !self.write_delay.is_zero() {
            tokio::time::sleep(self.write_delay).await;
        }
        let records = checkpoint_matrix_output_records(batch)?;
        self.written_records
            .fetch_add(records.len(), Ordering::SeqCst);
        self.pending.extend(
            records
                .into_iter()
                .map(|record| format!("{}|{record}", self.sink_id)),
        );
        Ok(())
    }

    async fn pre_commit(&mut self, epoch: Epoch) -> Result<JsonMap> {
        if self.epoch != Some(epoch) {
            return Err(CalcFlowError::CheckpointMismatch {
                message: format!("sink {:?} pre-committed the wrong epoch", self.sink_id),
            });
        }
        let state: JsonMap = BTreeMap::from([("records".into(), json!(self.pending))]);
        let bytes = serde_json::to_vec(&state).map_err(|error| CalcFlowError::Internal {
            message: format!("checkpoint matrix prepared state encode failed: {error}"),
        })?;
        self.settle_prepared_write().await?;
        let path = self.prepared_path(epoch);
        self.prepared_write = Some(tokio::spawn(async move {
            tokio::fs::write(path, bytes)
                .await
                .map_err(|error| CalcFlowError::Internal {
                    message: format!("checkpoint matrix prepared state write failed: {error}"),
                })
        }));
        self.settle_prepared_write().await?;
        Ok(BTreeMap::from([(
            "artifact_epoch".into(),
            json!(epoch.as_u64()),
        )]))
    }

    async fn commit(&mut self, epoch: Epoch, state: &JsonMap) -> Result<()> {
        self.commit_prepared(epoch, state).await?;
        self.lifecycle
            .transactional_commits
            .fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn abort(&mut self, epoch: Epoch, _state: Option<&JsonMap>) -> Result<()> {
        let write_result = self.settle_prepared_write().await;
        match tokio::fs::remove_file(self.prepared_path(epoch)).await {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(CalcFlowError::Internal {
                    message: format!("checkpoint matrix abort failed: {error}"),
                });
            }
        }
        self.pending.clear();
        self.epoch = None;
        self.lifecycle
            .transactional_aborts
            .fetch_add(1, Ordering::SeqCst);
        write_result
    }

    async fn recover(&mut self, manifest: &crate::CheckpointManifest) -> Result<()> {
        let state = manifest
            .sinks()
            .get(self.sink_id)
            .and_then(|entry| entry.pre_commit.clone())
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: format!("sink {:?} recovery state is missing", self.sink_id),
            })?;
        self.commit_prepared(manifest.epoch(), &state).await?;
        self.lifecycle
            .transactional_recovers
            .fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn recover_scoped(&mut self, recovery: crate::SinkRecovery) -> Result<()> {
        self.commit_prepared(recovery.epoch(), recovery.pre_commit())
            .await?;
        self.lifecycle
            .transactional_recovers
            .fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn close(&mut self) -> Result<()> {
        self.settle_prepared_write().await?;
        self.closed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[async_trait]
impl PublicTransactionalStreamSink for CheckpointMatrixSink {
    async fn open(&mut self) -> Result<()> {
        <Self as TransactionalStreamSink>::open(self).await
    }

    async fn begin_epoch(&mut self, epoch: Epoch) -> Result<()> {
        <Self as TransactionalStreamSink>::begin_epoch(self, epoch).await
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        <Self as TransactionalStreamSink>::write(self, batch).await
    }

    async fn pre_commit(&mut self, epoch: Epoch) -> Result<JsonMap> {
        <Self as TransactionalStreamSink>::pre_commit(self, epoch).await
    }

    async fn commit(&mut self, epoch: Epoch, state: &JsonMap) -> Result<()> {
        <Self as TransactionalStreamSink>::commit(self, epoch, state).await
    }

    async fn abort(&mut self, epoch: Epoch, state: Option<&JsonMap>) -> Result<()> {
        <Self as TransactionalStreamSink>::abort(self, epoch, state).await
    }

    async fn recover(&mut self, recovery: &PublicSinkRecovery) -> Result<()> {
        self.commit_prepared(recovery.epoch(), recovery.pre_commit())
            .await?;
        self.lifecycle
            .transactional_recovers
            .fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn close(&mut self) -> Result<()> {
        <Self as TransactionalStreamSink>::close(self).await
    }
}

fn checkpoint_matrix_window() -> WindowAggregateOperator {
    let spec = WindowSpec::tumbling("event_time", Duration::from_micros(1))
        .unwrap()
        .group_by(["group"])
        .unwrap()
        .aggregate(AggregateFunction::Sum, "value", "sum_value")
        .unwrap();
    WindowAggregateOperator::new("window", soak_schema(), spec).unwrap()
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the public restart matrix owns its complete connector and durability probes"
)]
fn checkpoint_matrix_public_runner(
    managed_root: &Path,
    sink_root: &Path,
    source_opened_with: &SourceOpenHistory,
    source_closed: &Arc<AtomicUsize>,
    sink_closed: &Arc<AtomicUsize>,
    sink_writes: &Arc<AtomicUsize>,
    output_probe: &Arc<CheckpointMatrixOutputProbe>,
    source_poll_delay: Duration,
    pause_before_eof: bool,
    config: StreamRuntimeConfig,
    fault: Option<(CheckpointFaultPoint, CheckpointFaultMode)>,
) -> PublicStreamingRunner {
    let input_fields = soak_schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect::<Vec<_>>();
    let union = UnionOperator::new(
        "merge",
        vec![
            Port::new("left", BatchKind::Table, true, Some(input_fields.clone())).unwrap(),
            Port::new("right", BatchKind::Table, true, Some(input_fields)).unwrap(),
        ],
    )
    .unwrap();
    let window = checkpoint_matrix_window();
    let window_fields = window.output_ports()[0]
        .schema()
        .unwrap()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect::<Vec<_>>();
    let plan = PipelineBuilder::new("checkpoint-restart-fault-matrix")
        .unwrap()
        .add_node("merge", Box::new(union))
        .unwrap()
        .add_node("window", Box::new(window))
        .unwrap()
        .add_checkpoint_capable_node(
            "branch_a",
            Box::new(CheckpointMatrixForward::new(window_fields.clone()))
                as Box<dyn StreamOperator>,
        )
        .unwrap()
        .add_checkpoint_capable_node(
            "branch_b",
            Box::new(CheckpointMatrixForward::new(window_fields)) as Box<dyn StreamOperator>,
        )
        .unwrap()
        .connect(Edge::new(
            PortEndpoint::new("merge", "output").unwrap(),
            PortEndpoint::new("window", "input").unwrap(),
        ))
        .unwrap()
        .connect(Edge::new(
            PortEndpoint::new("window", "output").unwrap(),
            PortEndpoint::new("branch_a", "input").unwrap(),
        ))
        .unwrap()
        .connect(Edge::new(
            PortEndpoint::new("window", "output").unwrap(),
            PortEndpoint::new("branch_b", "input").unwrap(),
        ))
        .unwrap()
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements {
                delivery: BTreeMap::from([(
                    "branch_a.output".into(),
                    crate::DeliveryGuarantee::ExactlyOnce,
                )]),
            },
        )
        .unwrap();
    let sources = ["left", "right"]
        .into_iter()
        .map(|source_id| {
            (
                source_id.into(),
                PublicSourceBinding::new(CheckpointMatrixSource {
                    source_id,
                    next_sequence: 0,
                    pending_watermark: false,
                    ended: false,
                    eof: if pause_before_eof {
                        CheckpointMatrixEof::Paused
                    } else {
                        CheckpointMatrixEof::Ready
                    },
                    poll_delay: source_poll_delay,
                    opened_with: Arc::clone(source_opened_with),
                    closed: Arc::clone(source_closed),
                }),
            )
        })
        .collect();
    let sinks = BTreeMap::from([
        (
            "branch_a.output".into(),
            ["sink-a", "sink-b"]
                .into_iter()
                .map(|sink_id| {
                    PublicSinkBinding::transactional(
                        sink_id,
                        CheckpointMatrixSink {
                            sink_id,
                            root: sink_root.join(sink_id),
                            epoch: None,
                            pending: Vec::new(),
                            prepared_write: None,
                            written_records: Arc::clone(sink_writes),
                            closed: Arc::clone(sink_closed),
                            write_delay: Duration::ZERO,
                            lifecycle: Arc::clone(output_probe),
                        },
                    )
                    .unwrap()
                })
                .collect(),
        ),
        (
            "branch_b.output".into(),
            vec![
                PublicSinkBinding::ordinary(
                    "ordinary-sink",
                    CheckpointMatrixOrdinarySink {
                        probe: Arc::clone(output_probe),
                    },
                )
                .unwrap(),
            ],
        ),
    ]);
    let checkpoints = PublicManagedCheckpointRuntime::new(managed_root).unwrap();
    let checkpoints = match fault {
        Some((point, mode)) => checkpoints.with_fault_for_test(point, mode),
        None => checkpoints,
    };
    PublicStreamingRunner::new(plan, sources, sinks, checkpoints)
        .unwrap()
        .with_runtime_config(config)
        .unwrap()
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the restart matrix passes explicit durable roots and lifecycle probes"
)]
fn checkpoint_matrix_spec(
    job_id: u64,
    sink_root: &Path,
    source_opened_with: &SourceOpenHistory,
    source_closed: &Arc<AtomicUsize>,
    sink_closed: &Arc<AtomicUsize>,
    sink_writes: &Arc<AtomicUsize>,
    source_poll_delay: Duration,
    wait_for_durable_cursor: bool,
    cancellation: CancellationToken,
    exactly_once: bool,
) -> ContinuousJobSpec {
    let input_fields = soak_schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect::<Vec<_>>();
    let union = UnionOperator::new(
        "merge",
        vec![
            Port::new("left", BatchKind::Table, true, Some(input_fields.clone())).unwrap(),
            Port::new("right", BatchKind::Table, true, Some(input_fields)).unwrap(),
        ],
    )
    .unwrap();
    let window = checkpoint_matrix_window();
    let window_fields = window.output_ports()[0]
        .schema()
        .unwrap()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect::<Vec<_>>();
    let plan = PipelineBuilder::new("checkpoint-restart-fault-matrix")
        .unwrap()
        .add_node("merge", Box::new(union))
        .unwrap()
        .add_node("window", Box::new(window))
        .unwrap()
        .add_checkpoint_capable_node(
            "branch_a",
            Box::new(CheckpointMatrixForward::new(window_fields)) as Box<dyn StreamOperator>,
        )
        .unwrap()
        .connect(Edge::new(
            PortEndpoint::new("merge", "output").unwrap(),
            PortEndpoint::new("window", "input").unwrap(),
        ))
        .unwrap()
        .connect(Edge::new(
            PortEndpoint::new("window", "output").unwrap(),
            PortEndpoint::new("branch_a", "input").unwrap(),
        ))
        .unwrap()
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &if exactly_once {
                StreamRequirements {
                    delivery: BTreeMap::from([(
                        "output".into(),
                        crate::DeliveryGuarantee::ExactlyOnce,
                    )]),
                }
            } else {
                StreamRequirements::default()
            },
        )
        .unwrap();
    let sources = ["left", "right"]
        .into_iter()
        .map(|source_id| NamedSourceBinding {
            binding_id: source_id.into(),
            binding: SourceBinding::new(
                Box::new(CheckpointMatrixSource {
                    source_id,
                    next_sequence: 0,
                    pending_watermark: false,
                    ended: false,
                    eof: if wait_for_durable_cursor {
                        CheckpointMatrixEof::AfterDurableCursor(Arc::new(
                            CheckpointMatrixCursorAck {
                                order: checkpoint_matrix_cursor_order(source_id),
                                received: tokio::sync::Notify::new(),
                            },
                        ))
                    } else {
                        CheckpointMatrixEof::Ready
                    },
                    poll_delay: source_poll_delay,
                    opened_with: Arc::clone(source_opened_with),
                    closed: Arc::clone(source_closed),
                }),
                None,
                0,
            )
            .unwrap(),
        })
        .collect();
    let sinks = [("output", "sink-a"), ("output", "sink-b")]
        .into_iter()
        .map(|(output_id, sink_id)| NamedSinkBinding {
            output_id: output_id.into(),
            sink_id: sink_id.into(),
            binding: OrdinarySinkBinding::new_transactional(Box::new(CheckpointMatrixSink {
                sink_id,
                root: sink_root.join(sink_id),
                epoch: None,
                pending: Vec::new(),
                prepared_write: None,
                written_records: Arc::clone(sink_writes),
                closed: Arc::clone(sink_closed),
                write_delay: Duration::ZERO,
                lifecycle: Arc::new(CheckpointMatrixOutputProbe::default()),
            })),
        })
        .collect();
    ContinuousJobSpec {
        context: StreamJobContext::new(
            job_id,
            plan.fingerprint(),
            JsonMap::new(),
            None,
            cancellation,
        ),
        plan,
        sources,
        sinks,
        edge_budget: EdgeBudget {
            max_rows: 2,
            max_bytes: 1 << 20,
        },
        delivery_mode: M2DeliveryMode::ProcessLocalOrdered,
        static_inputs: crate::static_input::PreparedStaticInputs::default(),
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "each public soak generation owns the same durable and lifecycle probes"
)]
fn checkpoint_restart_soak_public_runner(
    managed_root: &Path,
    sink_root: &Path,
    stop: &Arc<AtomicUsize>,
    source_opened_with: &SourceOpenHistory,
    source_closed: &Arc<AtomicUsize>,
    sink_closed: &Arc<AtomicUsize>,
    config: StreamRuntimeConfig,
    sink_write_delay: Duration,
) -> PublicStreamingRunner {
    let input_fields = soak_schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect::<Vec<_>>();
    let union = UnionOperator::new(
        "merge",
        vec![
            Port::new("left", BatchKind::Table, true, Some(input_fields.clone())).unwrap(),
            Port::new("right", BatchKind::Table, true, Some(input_fields)).unwrap(),
        ],
    )
    .unwrap();
    // Net per-epoch deltas accumulate one segment per epoch, so the soak
    // lowers the compaction threshold to keep compaction-across-restart
    // coverage inside a smoke-scale epoch count.
    let mut window = checkpoint_matrix_window();
    window.set_delta_compaction_threshold(3);
    let window_fields = window.output_ports()[0]
        .schema()
        .unwrap()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect::<Vec<_>>();
    let plan = PipelineBuilder::new("checkpoint-restart-soak")
        .unwrap()
        .add_node("merge", Box::new(union))
        .unwrap()
        .add_node("window", Box::new(window))
        .unwrap()
        .add_checkpoint_capable_node(
            "branch_a",
            Box::new(CheckpointMatrixForward::new(window_fields.clone()))
                as Box<dyn StreamOperator>,
        )
        .unwrap()
        .add_checkpoint_capable_node(
            "branch_b",
            Box::new(CheckpointMatrixForward::new(window_fields)) as Box<dyn StreamOperator>,
        )
        .unwrap()
        .connect(Edge::new(
            PortEndpoint::new("merge", "output").unwrap(),
            PortEndpoint::new("window", "input").unwrap(),
        ))
        .unwrap()
        .connect(Edge::new(
            PortEndpoint::new("window", "output").unwrap(),
            PortEndpoint::new("branch_a", "input").unwrap(),
        ))
        .unwrap()
        .connect(Edge::new(
            PortEndpoint::new("window", "output").unwrap(),
            PortEndpoint::new("branch_b", "input").unwrap(),
        ))
        .unwrap()
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements {
                delivery: BTreeMap::from([
                    (
                        "branch_a.output".into(),
                        crate::DeliveryGuarantee::ExactlyOnce,
                    ),
                    (
                        "branch_b.output".into(),
                        crate::DeliveryGuarantee::ExactlyOnce,
                    ),
                ]),
            },
        )
        .unwrap();
    let sources = ["left", "right"]
        .into_iter()
        .map(|source_id| {
            (
                source_id.into(),
                PublicSourceBinding::new(CheckpointRestartSoakSource {
                    source_id,
                    next_sequence: 0,
                    pending_watermark: None,
                    poll_delay: Duration::from_millis(2),
                    stop: Arc::clone(stop),
                    opened_with: Arc::clone(source_opened_with),
                    closed: Arc::clone(source_closed),
                }),
            )
        })
        .collect();
    let sink_writes = Arc::new(AtomicUsize::new(0));
    let sinks = [("branch_a.output", "sink-a"), ("branch_b.output", "sink-b")]
        .into_iter()
        .map(|(output_id, sink_id)| {
            (
                output_id.into(),
                vec![
                    PublicSinkBinding::transactional(
                        sink_id,
                        CheckpointMatrixSink {
                            sink_id,
                            root: sink_root.join(sink_id),
                            epoch: None,
                            pending: Vec::new(),
                            prepared_write: None,
                            written_records: Arc::clone(&sink_writes),
                            closed: Arc::clone(sink_closed),
                            write_delay: sink_write_delay,
                            lifecycle: Arc::new(CheckpointMatrixOutputProbe::default()),
                        },
                    )
                    .unwrap(),
                ],
            )
        })
        .collect();
    PublicStreamingRunner::new(
        plan,
        sources,
        sinks,
        PublicManagedCheckpointRuntime::new(managed_root).unwrap(),
    )
    .unwrap()
    .with_runtime_config(config)
    .unwrap()
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "the fault matrix report keeps independently asserted recovery dimensions"
)]
struct CheckpointFaultMatrixReport {
    manual_observation: CheckpointManualObservation,
    selected_before_restart: Option<Epoch>,
    prepared_artifacts_after_failure: usize,
    prepared_output_preserved: bool,
    committed_sinks_before_restart: BTreeSet<String>,
    prepared_sinks_before_restart: BTreeSet<String>,
    restart_source_opens: Vec<(String, Option<Vec<u8>>)>,
    final_manifest_cursors: BTreeMap<String, CursorManifestEntry>,
    restored_epoch: Option<Epoch>,
    restored_cursor_orders: BTreeMap<String, Vec<u8>>,
    sources_ended: bool,
    watermarks_restored: bool,
    final_source_sequences: BTreeMap<String, Option<u64>>,
    final_source_idle: BTreeMap<String, bool>,
    window_checkpoint_persisted: bool,
    visible_records: usize,
    duplicate_records: usize,
    missing_records: usize,
    transactional_output: BTreeSet<String>,
    ordinary_output: Vec<String>,
    temporary_artifacts: usize,
    terminal_tasks: usize,
    terminal_charged_edges: usize,
    terminal_registries: (usize, usize),
    fault_trigger_count: usize,
    parent_sync_os_failures: usize,
    cancellation_requested: bool,
    deterministic_terminal_error: bool,
}

#[derive(Debug, Eq, PartialEq)]
enum CheckpointManualObservation {
    Completed(Epoch),
    Failed {
        category: PublicStreamingErrorCategory,
        epoch: Option<Epoch>,
        phase: Option<PublicCheckpointPhase>,
        component_kind: Option<PublicComponentKind>,
        component_id: Option<String>,
    },
}

fn checkpoint_manual_observation(result: Result<Epoch>) -> CheckpointManualObservation {
    match result {
        Ok(epoch) => CheckpointManualObservation::Completed(epoch),
        Err(CalcFlowError::Streaming(error)) => CheckpointManualObservation::Failed {
            category: error.category(),
            epoch: error.epoch(),
            phase: error.checkpoint_phase(),
            component_kind: error.component_kind(),
            component_id: error.component_id().map(str::to_owned),
        },
        Err(error) => panic!("manual checkpoint escaped the public streaming boundary: {error:?}"),
    }
}

async fn wait_for_checkpoint_matrix_sources(
    job: &PublicStreamingJob,
    output_probe: &CheckpointMatrixOutputProbe,
) {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if job
                .status()
                .sources
                .values()
                .all(|source| source.next_sequence == Some(1))
                && output_probe.ordinary_records.lock().len() == 2
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("matrix sources did not reach the manual checkpoint cut");
}

const fn checkpoint_fault_expected_phase(point: CheckpointFaultPoint) -> PublicCheckpointPhase {
    match point {
        CheckpointFaultPoint::SourceAdmission | CheckpointFaultPoint::SourceCut => {
            PublicCheckpointPhase::Requested
        }
        CheckpointFaultPoint::PartialAlignment => PublicCheckpointPhase::SourcesCut,
        CheckpointFaultPoint::StateStage => PublicCheckpointPhase::Requested,
        CheckpointFaultPoint::SinkPreCommit => PublicCheckpointPhase::OperatorsSnapshotted,
        CheckpointFaultPoint::ManifestWrite | CheckpointFaultPoint::ManifestRename => {
            PublicCheckpointPhase::SinksPrecommitted
        }
        CheckpointFaultPoint::ManifestParentSync
        | CheckpointFaultPoint::PartialSinkCommit
        | CheckpointFaultPoint::CompletedCommit => PublicCheckpointPhase::ManifestDurable,
        CheckpointFaultPoint::Retention | CheckpointFaultPoint::Compaction => {
            PublicCheckpointPhase::SinksCommitted
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
struct PrivateCheckpointBenchmarkReport {
    completed_jobs: usize,
    failed_jobs: usize,
    visible_records: usize,
    manifest_count: usize,
    restored_epoch: Option<Epoch>,
}

fn private_benchmark_build_identity_hash(provenance: &PrivateBenchmarkProvenance) -> String {
    sha256_bytes(
        &serde_json::to_vec(&json!([
            "calc-flow.m5-private-build-identity.v1",
            provenance.commit,
            provenance.tree,
            provenance.executable_sha256,
            provenance.toolchain_hash,
            provenance.harness_hash,
            provenance.config_hash,
            provenance.environment_hash,
        ]))
        .unwrap(),
    )
}

fn strict_command_output(program: &str, arguments: &[&str]) -> Result<String> {
    let output = Command::new(program)
        .args(arguments)
        .output()
        .map_err(|source| CalcFlowError::Io {
            path: program.into(),
            source,
        })?;
    if !output.status.success() {
        return Err(CalcFlowError::Internal {
            message: format!(
                "private benchmark command {program:?} failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn private_benchmark_harness_hash() -> String {
    sha256_bytes(
        &serde_json::to_vec(&json!({
            "version": 3,
            "cases": M5_PRIVATE_BENCHMARK_CASES,
            "private_paths": [
                "LiveProgressCoordinator::checkpoint_cut",
                "async OperatorBarrierAlignment pass-through/window",
                "ManifestTransaction::stage_operator_state",
                "ManifestTransaction::publish",
                "WindowAggregateOperator::restore compacted base plus deltas",
                "single/multi TransactionalStreamSink::commit",
                "ContinuousRunner no-checkpoint/terminal-only/periodic",
            ],
            "topology": {
                "sources": 2,
                "operators": ["union", "final_window", "two_forward_branches"],
                "sinks": 2,
            },
        }))
        .unwrap(),
    )
}

fn private_benchmark_config_hash() -> String {
    sha256_bytes(
        &serde_json::to_vec(&json!({
            "criterion": {
                "sample_size": CHECKPOINT_BENCHMARK_SAMPLE_SIZE,
                "warm_up_millis": CHECKPOINT_BENCHMARK_WARM_UP.as_millis(),
                "measurement_millis": CHECKPOINT_BENCHMARK_MEASUREMENT.as_millis(),
            },
            "workload": {
                "case_count": M5_PRIVATE_BENCHMARK_CASES.len(),
                "barrier_sources": [1, 2],
                "barrier_fan_out": [1, 2],
                "restore_epochs": 35,
                "transactional_sink_counts": [1, 2],
                "full_runner_source_count": 2,
                "full_runner_sink_count": 2,
            },
        }))
        .unwrap(),
    )
}

fn current_private_benchmark_provenance() -> Result<PrivateBenchmarkProvenance> {
    let commit = strict_command_output("git", &["rev-parse", "HEAD"])?;
    let tree = strict_command_output("git", &["rev-parse", "HEAD^{tree}"])?;
    let clean = strict_command_output("git", &["status", "--porcelain=v1"])?.is_empty();
    let executable = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .map_err(|source| CalcFlowError::Io {
            path: "current benchmark executable".into(),
            source,
        })?;
    let executable_bytes = std::fs::read(&executable).map_err(|source| CalcFlowError::Io {
        path: executable.display().to_string(),
        source,
    })?;
    let executable_sha256 = sha256_bytes(&executable_bytes);
    let toolchain = strict_command_output("rustc", &["-vV"])?;
    let toolchain_hash = sha256_bytes(toolchain.as_bytes());
    let environment = json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "kernel": command_output("uname", &["-srvmo"]),
        "rustc_host": toolchain.lines().find(|line| line.starts_with("host: ")),
        "rustflags": std::env::var("RUSTFLAGS").unwrap_or_default(),
        "cargo_encoded_rustflags": std::env::var("CARGO_ENCODED_RUSTFLAGS")
            .unwrap_or_default()
            .split('\u{1f}')
            .map(|flag| {
                flag.split_once('=')
                    .filter(|(name, _)| *name == "--remap-path-prefix")
                    .map_or_else(|| flag.to_owned(), |(name, mapping)| {
                        let destination = mapping.rsplit_once('=').map_or(mapping, |(_, value)| value);
                        format!("{name}=<workspace>={destination}")
                    })
            })
            .collect::<Vec<_>>(),
    });
    let environment_hash = sha256_bytes(&serde_json::to_vec(&environment).unwrap());
    let harness_hash = private_benchmark_harness_hash();
    let config_hash = private_benchmark_config_hash();
    let mut provenance = PrivateBenchmarkProvenance {
        commit,
        tree,
        clean,
        harness_hash,
        config_hash,
        executable,
        executable_sha256,
        build_identity_hash: String::new(),
        toolchain_hash,
        environment_hash,
    };
    provenance.build_identity_hash = private_benchmark_build_identity_hash(&provenance);
    Ok(provenance)
}

fn private_checkpoint_benchmark_target_root() -> PathBuf {
    let configured =
        PathBuf::from(std::env::var_os("CARGO_TARGET_DIR").unwrap_or_else(|| "target".into()));
    if configured.is_absolute() {
        configured
    } else {
        std::env::current_dir().unwrap().join(configured)
    }
}

fn checkpoint_manifest_count(root: &Path) -> usize {
    match std::fs::read_dir(root.join("lineage/manifests")) {
        Ok(entries) => entries
            .filter_map(std::result::Result::ok)
            .filter(|entry| {
                entry.file_name().to_str().is_some_and(|name| {
                    name.starts_with("epoch-")
                        && Path::new(name)
                            .extension()
                            .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
                })
            })
            .count(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
        Err(error) => panic!("failed to enumerate benchmark manifests: {error}"),
    }
}

const PRIVATE_BENCHMARK_PIPELINE_FINGERPRINT: &str =
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const PRIVATE_BENCHMARK_RUNTIME_HASH: &str =
    "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";

fn private_benchmark_source(binding_id: &str) -> SourceBindingSpec {
    SourceBindingSpec {
        descriptor: SourceDescriptor::new(
            BindingIdentity::new(binding_id).unwrap(),
            DeclaredSchema::DynamicOrUnknown,
            NativeWatermarkCapability::NeverEmits,
            ReplayPositioningCapability::ExactPauseReportAndSeek,
            None,
        ),
        watermark_policy: WatermarkPolicy::Disabled { idle_timeout: None },
    }
}

struct PrivateBarrierCutFixture {
    coordinator: LiveProgressCoordinator,
    cuts: BTreeMap<BindingIdentity, DurableSourceCut>,
    receivers: Vec<crate::EdgeReceiver>,
    cancellation: CancellationToken,
}

fn prepare_private_barrier_cut_benchmark(
    source_ids: &[&str],
    fan_out: usize,
) -> PrivateBarrierCutFixture {
    let sources = source_ids
        .iter()
        .map(|source_id| private_benchmark_source(source_id))
        .collect::<Vec<_>>();
    let prepared = Arc::new(
        prepare_stream_job(
            "m5-private-barrier-cut",
            &sources,
            StreamProgressRuntimeConfig::default(),
        )
        .unwrap(),
    );
    let budget = EdgeBudget {
        max_rows: 4,
        max_bytes: 1 << 20,
    };
    let mut receivers = Vec::new();
    let outputs = source_ids
        .iter()
        .map(|source_id| {
            let senders = (0..fan_out)
                .map(|branch| {
                    let edge_id = format!("{source_id}-{branch}");
                    let (sender, receiver) = crate::edge_channel(edge_id, budget).unwrap();
                    receivers.push(receiver);
                    sender
                })
                .collect::<Vec<_>>();
            ((*source_id).into(), senders)
        })
        .collect();
    let cancellation = CancellationToken::new();
    let coordinator =
        LiveProgressCoordinator::new(&prepared, outputs, cancellation.clone()).unwrap();
    let cuts = source_ids
        .iter()
        .enumerate()
        .map(|(index, source_id)| {
            (
                BindingIdentity::new(*source_id).unwrap(),
                DurableSourceCut {
                    history: None,
                    cursor: Some(CursorManifestEntry {
                        order: format!("{:02x}", index + 1),
                        payload: BTreeMap::new(),
                    }),
                    next_sequence: 0,
                    ended: false,
                },
            )
        })
        .collect();
    PrivateBarrierCutFixture {
        coordinator,
        cuts,
        receivers,
        cancellation,
    }
}

impl PrivateBarrierCutFixture {
    async fn measure(mut self) -> usize {
        self.coordinator
            .checkpoint_cut(Epoch::INITIAL, &self.cuts, &self.cancellation)
            .await
            .unwrap();
        let mut barriers = 0;
        for receiver in &mut self.receivers {
            let message = receiver.recv().await.unwrap().unwrap();
            assert_eq!(message.as_barrier(), Some(Epoch::INITIAL));
            barriers += 1;
        }
        barriers
    }
}

struct PrivateWindowAlignmentOperator {
    inputs: [Port; 2],
    outputs: [Port; 1],
    window: WindowAggregateOperator,
}

impl PrivateWindowAlignmentOperator {
    fn new() -> Self {
        let window = checkpoint_matrix_window();
        let fields = soak_schema()
            .fields()
            .iter()
            .map(|field| field.as_ref().clone())
            .collect::<Vec<_>>();
        Self {
            inputs: [
                Port::new("left", BatchKind::Table, true, Some(fields.clone())).unwrap(),
                Port::new("right", BatchKind::Table, true, Some(fields)).unwrap(),
            ],
            outputs: [window.output_ports()[0].clone()],
            window,
        }
    }
}

impl OperatorMetadata for PrivateWindowAlignmentOperator {
    fn name(&self) -> &'static str {
        "private-window-alignment"
    }

    fn input_ports(&self) -> &[Port] {
        &self.inputs
    }

    fn output_ports(&self) -> &[Port] {
        &self.outputs
    }

    fn configuration(&self) -> JsonMap {
        self.window.configuration()
    }
}

#[async_trait]
impl StreamOperator for PrivateWindowAlignmentOperator {
    async fn process_data(
        &mut self,
        _ingress: &str,
        batch: Batch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        self.window
            .process_data("input", batch, context, output)
            .await
    }

    async fn on_watermark(
        &mut self,
        watermark: EventTime,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        self.window.on_watermark(watermark, context, output).await
    }

    async fn on_end(
        &mut self,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        self.window.on_end(context, output).await
    }

    fn checkpoint(&mut self, epoch: Epoch) -> Result<OperatorStateSnapshot> {
        self.window.checkpoint(epoch)
    }

    fn restore(&mut self, snapshot: &OperatorStateSnapshot) -> Result<()> {
        self.window.restore(snapshot)
    }
}

fn private_benchmark_identity(operator_ids: BTreeSet<String>) -> PreparedManifestIdentity {
    PreparedManifestIdentity {
        pipeline_name: "m5-private-benchmark".into(),
        pipeline_fingerprint: PRIVATE_BENCHMARK_PIPELINE_FINGERPRINT.into(),
        runtime_config_hash: PRIVATE_BENCHMARK_RUNTIME_HASH.into(),
        source_ids: BTreeSet::new(),
        operator_ids,
        sink_ids: BTreeSet::new(),
        static_inputs: BTreeMap::new(),
    }
}

async fn private_benchmark_transaction(
    operator_ids: BTreeSet<String>,
) -> (
    tempfile::TempDir,
    ManifestTransaction,
    PreparedManifestIdentity,
) {
    let directory = tempfile::tempdir().unwrap();
    let backend = LocalStateBackend::new(directory.path().join("state"))
        .await
        .unwrap();
    let key = StateLineageKey::new(
        "m5-private-benchmark",
        PRIVATE_BENCHMARK_PIPELINE_FINGERPRINT,
    )
    .unwrap();
    let lineage: Arc<dyn StateLineageBackend> =
        Arc::from(backend.open_lineage(&key).await.unwrap());
    let transaction =
        ManifestTransaction::open(lineage, &key, directory.path().join("manifests"), 2)
            .await
            .unwrap();
    let identity = private_benchmark_identity(operator_ids);
    (directory, transaction, identity)
}

#[derive(Default)]
struct PrivateDiscardCollector {
    batches: usize,
}

#[async_trait]
impl StreamCollector for PrivateDiscardCollector {
    async fn emit(&mut self, _port: &str, _batch: Batch) -> Result<()> {
        self.batches += 1;
        Ok(())
    }
}

async fn private_dirty_window_snapshot(epoch: Epoch) -> OperatorStateSnapshot {
    let mut window = checkpoint_matrix_window();
    let job = StreamJobContext::new(
        31_000,
        PRIVATE_BENCHMARK_PIPELINE_FINGERPRINT,
        JsonMap::new(),
        None,
        CancellationToken::new(),
    );
    let context = StreamOperatorContext::new(&job, "window", None);
    let mut output = PrivateDiscardCollector::default();
    for (source_id, sequence) in [("left", 0), ("right", 0)] {
        window
            .process_data(
                "input",
                checkpoint_restart_soak_batch(source_id, sequence).unwrap(),
                &context,
                &mut output,
            )
            .await
            .unwrap();
    }
    let snapshot = window.checkpoint(epoch).unwrap();
    assert!(!snapshot.inline_metadata.is_empty());
    assert!(!snapshot.segments.is_empty());
    snapshot
}

fn private_benchmark_union() -> UnionOperator {
    let fields = soak_schema()
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect::<Vec<_>>();
    UnionOperator::new(
        "private-alignment-union",
        vec![
            Port::new("left", BatchKind::Table, true, Some(fields.clone())).unwrap(),
            Port::new("right", BatchKind::Table, true, Some(fields)).unwrap(),
        ],
    )
    .unwrap()
}

#[derive(Clone, Copy)]
enum PrivateAlignmentKind {
    PassThrough,
    Window,
}

struct PrivateAlignmentFixture {
    _directory: Option<tempfile::TempDir>,
    inner: super::operator_task::tests::BenchmarkAlignmentFixture,
    kind: PrivateAlignmentKind,
}

async fn prepare_private_alignment_benchmark(
    kind: PrivateAlignmentKind,
) -> PrivateAlignmentFixture {
    let batches = [
        checkpoint_restart_soak_batch("left", 0).unwrap(),
        checkpoint_restart_soak_batch("right", 0).unwrap(),
        checkpoint_restart_soak_batch("left", 1).unwrap(),
    ];
    let (directory, transaction, operator): (_, _, Box<dyn StreamOperator>) = match kind {
        PrivateAlignmentKind::PassThrough => (None, None, Box::new(private_benchmark_union())),
        PrivateAlignmentKind::Window => {
            let (directory, transaction, _identity) =
                private_benchmark_transaction(BTreeSet::from(["window".into()])).await;
            (
                Some(directory),
                Some(Arc::new(transaction)),
                Box::new(PrivateWindowAlignmentOperator::new()),
            )
        }
    };
    let inner = super::operator_task::tests::prepare_benchmark_alignment_fixture(
        operator,
        match kind {
            PrivateAlignmentKind::PassThrough => {
                crate::pipeline::OperatorCheckpointCapability::Stateless
            }
            PrivateAlignmentKind::Window => {
                crate::pipeline::OperatorCheckpointCapability::CheckpointedStateful {
                    state_version: crate::operator::WINDOW_STATE_LAYOUT_VERSION,
                }
            }
        },
        transaction,
        batches,
    )
    .await;
    PrivateAlignmentFixture {
        _directory: directory,
        inner,
        kind,
    }
}

impl PrivateAlignmentFixture {
    async fn measure(self) -> usize {
        let report = self.inner.measure().await.unwrap();
        assert_eq!(report.barriers, 1);
        match self.kind {
            PrivateAlignmentKind::PassThrough => {
                assert_eq!(report.data_before_barrier, 2);
                assert_eq!(report.state_segments, 0);
            }
            PrivateAlignmentKind::Window => {
                assert_eq!(report.data_before_barrier, 0);
                assert!(report.state_segments > 0);
            }
        }
        report.barriers + report.state_segments
    }
}

struct PrivateStateStageFixture {
    _directory: tempfile::TempDir,
    store: crate::state::v4::V4Store,
    snapshot: OperatorStateSnapshot,
}

async fn prepare_private_state_stage_benchmark() -> PrivateStateStageFixture {
    let directory = tempfile::tempdir().unwrap();
    let store = crate::state::v4::V4Store::new(directory.path().join("manifests/lineage"));
    let snapshot = private_dirty_window_snapshot(Epoch::INITIAL).await;
    PrivateStateStageFixture {
        _directory: directory,
        store,
        snapshot,
    }
}

impl PrivateStateStageFixture {
    async fn measure(mut self) -> usize {
        crate::state::v4::V4OpaqueAdapter::from_snapshot("window", &self.snapshot)
            .persist(&mut self.store, 1)
            .await
            .unwrap()
            .1
            .len()
    }
}

struct PrivateManifestPublicationFixture {
    directory: tempfile::TempDir,
    store: crate::state::v4::V4Store,
    manifest: crate::state::v4::V4Manifest,
}

async fn prepare_private_manifest_publication_benchmark() -> PrivateManifestPublicationFixture {
    let directory = tempfile::tempdir().unwrap();
    let mut store = crate::state::v4::V4Store::new(directory.path().join("manifests/lineage"));
    let snapshot = private_dirty_window_snapshot(Epoch::INITIAL).await;
    let (operator, _) = crate::state::v4::V4OpaqueAdapter::from_snapshot("window", &snapshot)
        .persist(&mut store, 1)
        .await
        .unwrap();
    let mut manifest = crate::state::v4::V4Manifest {
        format_version: 4,
        pipeline_name: "m5-private-benchmark".into(),
        pipeline_fingerprint: PRIVATE_BENCHMARK_PIPELINE_FINGERPRINT.into(),
        runtime_config_hash: PRIVATE_BENCHMARK_RUNTIME_HASH.into(),
        epoch: 1,
        created_at: Utc.with_ymd_and_hms(2026, 8, 9, 8, 0, 0).unwrap(),
        recovery_status: "final".into(),
        job_kind: crate::state::v4::JobKind::Session,
        recovery_fingerprint: PRIVATE_BENCHMARK_PIPELINE_FINGERPRINT.into(),
        sources: BTreeMap::from([(
            "source".into(),
            crate::state::v4::SourceV4 {
                cursor: None,
                identity_hash: "benchmark".into(),
                next_sequence: 0,
                ended: false,
                watermark_policy: SourceWatermarkManifestState::Disabled { idle: false },
                session_ordered_max: None,
                session_watermark: None,
                history: None,
            },
        )]),
        operators: BTreeMap::from([("window".into(), operator)]),
        sinks: BTreeMap::new(),
        static_inputs: BTreeMap::new(),
        manifest_fingerprint: String::new(),
    };
    manifest.manifest_fingerprint = crate::state::v4::manifest_fingerprint(&manifest).unwrap();
    PrivateManifestPublicationFixture {
        directory,
        store,
        manifest,
    }
}

impl PrivateManifestPublicationFixture {
    fn measure(mut self) -> usize {
        let path = self.store.publish_manifest(&self.manifest).unwrap();
        let bytes = std::fs::read(path).unwrap();
        assert!(bytes.len() > 2);
        checkpoint_manifest_count(&self.directory.path().join("manifests"))
    }
}

struct PrivateRestoreFixture {
    snapshot: OperatorStateSnapshot,
    window: WindowAggregateOperator,
}

async fn prepare_private_retained_restore_benchmark() -> PrivateRestoreFixture {
    let mut window = checkpoint_matrix_window();
    let job = StreamJobContext::new(
        31_001,
        PRIVATE_BENCHMARK_PIPELINE_FINGERPRINT,
        JsonMap::new(),
        None,
        CancellationToken::new(),
    );
    let context = StreamOperatorContext::new(&job, "window", None);
    let mut output = PrivateDiscardCollector::default();
    let mut retained_bytes = BTreeMap::new();
    let mut final_snapshot = None;
    for raw_epoch in 1..=35 {
        let epoch = Epoch::new(raw_epoch).unwrap();
        window
            .process_data(
                "input",
                checkpoint_restart_soak_batch("left", raw_epoch).unwrap(),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        let snapshot = window.checkpoint(epoch).unwrap();
        retained_bytes.extend(snapshot.segments.clone());
        final_snapshot = Some(snapshot);
    }
    let mut snapshot = final_snapshot.unwrap();
    let retained_ids = snapshot.inline_metadata["segment_inventory"]
        .as_array()
        .unwrap()
        .iter()
        .map(|descriptor| {
            descriptor["handle"]["segment_id"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect::<BTreeSet<_>>();
    retained_bytes.retain(|segment_id, _| retained_ids.contains(segment_id));
    snapshot.segments = retained_bytes;
    PrivateRestoreFixture {
        snapshot,
        window: checkpoint_matrix_window(),
    }
}

impl PrivateRestoreFixture {
    fn measure(mut self) -> usize {
        let kinds = self.snapshot.inline_metadata["segment_inventory"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|descriptor| descriptor["kind"].as_str())
            .collect::<BTreeSet<_>>();
        assert_eq!(kinds, BTreeSet::from(["base", "delta"]));
        self.window.restore(&self.snapshot).unwrap();
        self.snapshot.segments.len()
    }
}

struct PrivateSinkCommitFixture {
    _directory: tempfile::TempDir,
    sinks: Vec<(CheckpointMatrixSink, JsonMap)>,
}

async fn prepare_private_sink_commit_benchmark(sink_count: usize) -> PrivateSinkCommitFixture {
    let directory = tempfile::tempdir().unwrap();
    let mut sinks = Vec::new();
    for index in 0..sink_count {
        let sink_id = if index == 0 { "sink-a" } else { "sink-b" };
        let mut sink = CheckpointMatrixSink {
            sink_id,
            root: directory.path().join(sink_id),
            epoch: None,
            pending: Vec::new(),
            prepared_write: None,
            written_records: Arc::new(AtomicUsize::new(0)),
            closed: Arc::new(AtomicUsize::new(0)),
            write_delay: Duration::ZERO,
            lifecycle: Arc::new(CheckpointMatrixOutputProbe::default()),
        };
        TransactionalStreamSink::open(&mut sink).await.unwrap();
        TransactionalStreamSink::begin_epoch(&mut sink, Epoch::INITIAL)
            .await
            .unwrap();
        sink.pending.push(format!("{sink_id}|0|1|left|1"));
        let state = TransactionalStreamSink::pre_commit(&mut sink, Epoch::INITIAL)
            .await
            .unwrap();
        sinks.push((sink, state));
    }
    PrivateSinkCommitFixture {
        _directory: directory,
        sinks,
    }
}

impl PrivateSinkCommitFixture {
    async fn measure(mut self) -> usize {
        let sink_count = self.sinks.len();
        for (sink, state) in &mut self.sinks {
            TransactionalStreamSink::commit(sink, Epoch::INITIAL, state)
                .await
                .unwrap();
        }
        let mut visible = 0;
        for (sink, _) in &self.sinks {
            visible += sink.read_visible_records().await.unwrap().len();
        }
        assert_eq!(visible, sink_count);
        visible
    }
}

async fn run_private_checkpoint_path_benchmark_smoke() -> BTreeMap<&'static str, usize> {
    BTreeMap::from([
        (
            M5_PRIVATE_BENCHMARK_CASES[0],
            prepare_private_barrier_cut_benchmark(&["source"], 1)
                .measure()
                .await,
        ),
        (
            M5_PRIVATE_BENCHMARK_CASES[1],
            prepare_private_barrier_cut_benchmark(&["left", "right"], 2)
                .measure()
                .await,
        ),
        (
            M5_PRIVATE_BENCHMARK_CASES[2],
            prepare_private_alignment_benchmark(PrivateAlignmentKind::PassThrough)
                .await
                .measure()
                .await,
        ),
        (
            M5_PRIVATE_BENCHMARK_CASES[3],
            prepare_private_alignment_benchmark(PrivateAlignmentKind::Window)
                .await
                .measure()
                .await,
        ),
        (
            M5_PRIVATE_BENCHMARK_CASES[4],
            prepare_private_state_stage_benchmark()
                .await
                .measure()
                .await,
        ),
        (
            M5_PRIVATE_BENCHMARK_CASES[5],
            prepare_private_manifest_publication_benchmark()
                .await
                .measure(),
        ),
        (
            M5_PRIVATE_BENCHMARK_CASES[6],
            prepare_private_retained_restore_benchmark().await.measure(),
        ),
        (
            M5_PRIVATE_BENCHMARK_CASES[7],
            prepare_private_sink_commit_benchmark(1)
                .await
                .measure()
                .await,
        ),
        (
            M5_PRIVATE_BENCHMARK_CASES[8],
            prepare_private_sink_commit_benchmark(2)
                .await
                .measure()
                .await,
        ),
    ])
}

struct PrivateFullRunnerFixture {
    directory: tempfile::TempDir,
    sink_root: PathBuf,
    source_closed: Arc<AtomicUsize>,
    sink_closed: Arc<AtomicUsize>,
    sink_writes: Arc<AtomicUsize>,
    runner: ContinuousRunner,
    spec: Option<ContinuousJobSpec>,
    checkpoint: Option<CheckpointRuntimeSpec>,
    mode: PrivateFullRunnerMode,
}

struct PrivateFullRunnerOrdinarySink {
    written_records: Arc<AtomicUsize>,
    closed: Arc<AtomicUsize>,
}

#[async_trait]
impl OrdinaryStreamSink for PrivateFullRunnerOrdinarySink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.written_records.fetch_add(
            checkpoint_matrix_output_records(batch)?.len(),
            Ordering::SeqCst,
        );
        Ok(())
    }

    async fn close(&mut self) -> Result<()> {
        self.closed.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

async fn prepare_private_full_runner_benchmark(
    mode: PrivateFullRunnerMode,
) -> PrivateFullRunnerFixture {
    let directory = tempfile::tempdir().unwrap();
    let sink_root = directory.path().join("sinks");
    let source_opens = Arc::new(Mutex::new(Vec::new()));
    let source_closed = Arc::new(AtomicUsize::new(0));
    let sink_closed = Arc::new(AtomicUsize::new(0));
    let sink_writes = Arc::new(AtomicUsize::new(0));
    let checkpointed = !matches!(mode, PrivateFullRunnerMode::NoCheckpoint);
    let spec = checkpoint_matrix_spec(
        30_000,
        &sink_root,
        &source_opens,
        &source_closed,
        &sink_closed,
        &sink_writes,
        private_full_runner_sink_delay(mode),
        matches!(mode, PrivateFullRunnerMode::CheckpointEnabled),
        CancellationToken::new(),
        checkpointed,
    );
    let spec = if checkpointed {
        spec
    } else {
        ContinuousJobSpec {
            sinks: spec
                .sinks
                .into_iter()
                .map(|sink| NamedSinkBinding {
                    binding: OrdinarySinkBinding::new(Box::new(PrivateFullRunnerOrdinarySink {
                        written_records: Arc::clone(&sink_writes),
                        closed: Arc::clone(&sink_closed),
                    })),
                    ..sink
                })
                .collect(),
            ..spec
        }
    };
    let checkpoint = if checkpointed {
        let backend = Arc::new(
            LocalStateBackend::new(directory.path().join("state"))
                .await
                .unwrap(),
        );
        Some(
            CheckpointRuntimeSpec::new(
                backend,
                directory.path().join("manifests"),
                StreamRuntimeConfig {
                    checkpoint_interval: if matches!(mode, PrivateFullRunnerMode::CheckpointEnabled)
                    {
                        Duration::from_millis(1)
                    } else {
                        Duration::from_hours(1)
                    },
                    checkpoint_timeout: Duration::from_secs(5),
                    retained_epochs: 2,
                    ..StreamRuntimeConfig::default()
                },
            )
            .unwrap(),
        )
    } else {
        None
    };
    PrivateFullRunnerFixture {
        directory,
        sink_root,
        source_closed,
        sink_closed,
        sink_writes,
        runner: ContinuousRunner::new(),
        spec: Some(spec),
        checkpoint,
        mode,
    }
}

impl PrivateFullRunnerFixture {
    async fn measure(mut self) -> PrivateCheckpointBenchmarkReport {
        let spec = self.spec.take().unwrap();
        let job = if let Some(checkpoint) = self.checkpoint.take() {
            self.runner
                .start_checkpointed(spec, checkpoint)
                .await
                .unwrap()
        } else {
            self.runner.start(spec).await.unwrap()
        };
        let outcome = tokio::time::timeout(Duration::from_secs(5), job.wait())
            .await
            .expect("private full-runner benchmark case hung");
        assert_eq!(outcome.state, ContinuousJobState::Completed);
        let restored_epoch = job
            .status()
            .checkpoint
            .and_then(|checkpoint| checkpoint.last_completed_epoch);
        drop(job);
        self.runner.shutdown().await.unwrap();
        assert_eq!(self.runner.registry_counts(), (0, 0));
        assert_eq!(self.source_closed.load(Ordering::SeqCst), 2);
        assert_eq!(self.sink_closed.load(Ordering::SeqCst), 2);
        let manifests = self.directory.path().join("manifests");
        let manifest_count = checkpoint_manifest_count(&manifests);
        let visible_records = if matches!(self.mode, PrivateFullRunnerMode::NoCheckpoint) {
            self.sink_writes.load(Ordering::SeqCst)
        } else {
            read_checkpoint_matrix_visible(&self.sink_root)
                .await
                .values()
                .map(Vec::len)
                .sum()
        };
        assert_eq!(visible_records, 8);
        match self.mode {
            PrivateFullRunnerMode::NoCheckpoint => assert_eq!(manifest_count, 0),
            PrivateFullRunnerMode::CheckpointDisabled => assert_eq!(manifest_count, 1),
            PrivateFullRunnerMode::CheckpointEnabled => {
                assert!(
                    manifest_count >= 2,
                    "checkpoint-enabled case produced {manifest_count} manifests \
                     (last completed epoch: {restored_epoch:?}); mid-run auto \
                     checkpoints did not happen"
                );
            }
        }
        PrivateCheckpointBenchmarkReport {
            completed_jobs: 1,
            failed_jobs: 0,
            visible_records,
            manifest_count,
            restored_epoch,
        }
    }
}

async fn read_checkpoint_matrix_visible(root: &Path) -> BTreeMap<String, Vec<String>> {
    let mut visible = BTreeMap::new();
    for sink_id in ["sink-a", "sink-b"] {
        let sink_root = root.join(sink_id);
        visible.insert(
            sink_id.into(),
            read_checkpoint_matrix_sink_visible(&sink_root)
                .await
                .unwrap(),
        );
    }
    visible
}

async fn read_checkpoint_matrix_sink_visible(root: &Path) -> Result<Vec<String>> {
    let mut paths = Vec::new();
    let mut entries = match tokio::fs::read_dir(root).await {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(CalcFlowError::Internal {
                message: format!("checkpoint matrix visible directory read failed: {error}"),
            });
        }
    };
    while let Some(entry) = entries
        .next_entry()
        .await
        .map_err(|error| CalcFlowError::Internal {
            message: format!("checkpoint matrix visible entry read failed: {error}"),
        })?
    {
        if is_canonical_checkpoint_sink_output(&entry.path()) {
            paths.push(entry.path());
        }
    }
    paths.sort();
    let mut records = Vec::new();
    for path in paths {
        let bytes = tokio::fs::read(&path)
            .await
            .map_err(|error| CalcFlowError::Internal {
                message: format!("checkpoint matrix visible epoch read failed: {error}"),
            })?;
        let mut epoch_records: Vec<String> =
            serde_json::from_slice(&bytes).map_err(|error| CalcFlowError::Internal {
                message: format!("checkpoint matrix visible epoch is invalid: {error}"),
            })?;
        records.append(&mut epoch_records);
    }
    Ok(records)
}

fn checkpoint_matrix_sink_has_visible(root: &Path) -> bool {
    std::fs::read_dir(root).is_ok_and(|entries| {
        entries
            .filter_map(std::result::Result::ok)
            .any(|entry| is_canonical_checkpoint_sink_output(&entry.path()))
    })
}

fn checkpoint_matrix_temporary_artifacts(
    state_root: &Path,
    manifest_root: &Path,
    sink_root: &Path,
) -> usize {
    inspect_checkpoint_temporary_artifacts(state_root, manifest_root, sink_root).total()
}

#[allow(
    clippy::too_many_lines,
    reason = "one restart case owns the failure, durable selection, replay, and output oracle"
)]
async fn run_checkpoint_restart_fault_case(
    point: CheckpointFaultPoint,
    mode: CheckpointFaultMode,
) -> CheckpointFaultMatrixReport {
    let directory = tempfile::tempdir().unwrap();
    let state_root = directory.path().join("state");
    let manifest_root = directory.path().join("manifests");
    let sink_root = directory.path().join("sinks");
    let config = StreamRuntimeConfig {
        checkpoint_interval: Duration::from_hours(1),
        checkpoint_timeout: Duration::from_secs(5),
        retained_epochs: 2,
        ..StreamRuntimeConfig::default()
    };

    let first_source_opens = Arc::new(Mutex::new(Vec::new()));
    let first_source_closed = Arc::new(AtomicUsize::new(0));
    let first_sink_closed = Arc::new(AtomicUsize::new(0));
    let first_sink_writes = Arc::new(AtomicUsize::new(0));
    let output_probe = Arc::new(CheckpointMatrixOutputProbe::default());
    let first_runner = checkpoint_matrix_public_runner(
        directory.path(),
        &sink_root,
        &first_source_opens,
        &first_source_closed,
        &first_sink_closed,
        &first_sink_writes,
        &output_probe,
        if point == CheckpointFaultPoint::PartialAlignment {
            Duration::from_millis(5)
        } else {
            Duration::ZERO
        },
        true,
        config,
        Some((point, mode)),
    );
    let first_job = first_runner.start().await.unwrap_or_else(|failure| {
        panic!("fault case {point:?}/{mode:?} failed to start: {failure:?}")
    });
    wait_for_checkpoint_matrix_sources(&first_job, &output_probe).await;
    let (manual, first_outcome) = tokio::time::timeout(CHECKPOINT_FAULT_SETTLE_TIMEOUT, async {
        tokio::join!(first_job.trigger_checkpoint(), first_job.wait())
    })
    .await
    .unwrap_or_else(|error| {
        let probe = first_job.test_probe();
        panic!(
            "fault case {point:?}/{mode:?} hung: {error}; status={:?}, fault_triggers={}, cancellation_triggers={}",
            first_job.status(), probe.checkpoint_fault_triggers, probe.cancellation_triggers
        )
    });
    let manual_observation = checkpoint_manual_observation(manual);
    let first_status = first_job.status();
    let first_probe = first_job.test_probe();
    let exact_error = |category, epoch, phase, component_kind, component_id: Option<&str>| {
        first_outcome.errors.iter().any(|error| {
            error.category() == category
                && error.epoch() == epoch
                && error.checkpoint_phase() == phase
                && error.component_kind() == component_kind
                && error.component_id() == component_id
        })
    };
    let prepared_output_preserved = point == CheckpointFaultPoint::SinkPreCommit
        && mode == CheckpointFaultMode::Panic
        && exact_error(
            PublicStreamingErrorCategory::Connector,
            None,
            None,
            Some(PublicComponentKind::Sink),
            Some("branch_a.output"),
        );
    let expected_phase = checkpoint_fault_expected_phase(point);
    let checkpoint_status_matches = first_status.checkpoint.current_epoch == Some(Epoch::INITIAL)
        && first_status.checkpoint.phase == Some(expected_phase);
    let deterministic_terminal_error = match (point, mode) {
        (
            CheckpointFaultPoint::ManifestRename | CheckpointFaultPoint::ManifestParentSync,
            CheckpointFaultMode::Io | CheckpointFaultMode::Cancel | CheckpointFaultMode::Restart,
        ) => {
            first_outcome.state == PublicJobState::RecoveryRequired
                && first_outcome.cause
                    == if mode == CheckpointFaultMode::Cancel {
                        PublicTerminalCause::ExplicitCancel
                    } else {
                        PublicTerminalCause::Failure
                    }
                && exact_error(
                    PublicStreamingErrorCategory::CheckpointPublicationUnknown,
                    Some(Epoch::INITIAL),
                    Some(PublicCheckpointPhase::ManifestInstalled),
                    Some(PublicComponentKind::Checkpoint),
                    None,
                )
                && first_status.checkpoint.installed_unknown_epoch == Some(Epoch::INITIAL)
        }
        (CheckpointFaultPoint::PartialSinkCommit, CheckpointFaultMode::Cancel) => {
            first_outcome.state == PublicJobState::RecoveryRequired
                && first_outcome.cause == PublicTerminalCause::ExplicitCancel
                && checkpoint_status_matches
                && exact_error(
                    PublicStreamingErrorCategory::Internal,
                    None,
                    None,
                    None,
                    None,
                )
        }
        (CheckpointFaultPoint::PartialSinkCommit, _) => {
            first_outcome.state == PublicJobState::RecoveryRequired
                && first_outcome.cause == PublicTerminalCause::Failure
                && checkpoint_status_matches
                && exact_error(
                    PublicStreamingErrorCategory::Connector,
                    Some(Epoch::INITIAL),
                    Some(PublicCheckpointPhase::ManifestDurable),
                    Some(PublicComponentKind::Sink),
                    Some("sink-a"),
                )
        }
        (CheckpointFaultPoint::SinkPreCommit, CheckpointFaultMode::Panic) => {
            let sink_settled = if prepared_output_preserved {
                first_outcome.state == PublicJobState::RecoveryRequired
                    && output_probe.transactional_aborts.load(Ordering::SeqCst) == 0
            } else {
                (first_outcome.state == PublicJobState::Failed
                    || first_outcome.state == PublicJobState::RecoveryRequired
                        && exact_error(
                            PublicStreamingErrorCategory::Connector,
                            None,
                            None,
                            Some(PublicComponentKind::Sink),
                            Some("branch_b.output"),
                        ))
                    && output_probe.transactional_aborts.load(Ordering::SeqCst) == 2
            };
            sink_settled
                && first_outcome.cause == PublicTerminalCause::Failure
                && checkpoint_status_matches
                && exact_error(
                    PublicStreamingErrorCategory::TaskPanicked,
                    None,
                    None,
                    None,
                    None,
                )
        }
        (
            CheckpointFaultPoint::ManifestWrite
            | CheckpointFaultPoint::ManifestRename
            | CheckpointFaultPoint::ManifestParentSync,
            CheckpointFaultMode::Panic,
        ) => {
            first_outcome.state == PublicJobState::RecoveryRequired
                && first_outcome.cause == PublicTerminalCause::Failure
                && first_status.checkpoint.phase == Some(PublicCheckpointPhase::SinksPrecommitted)
                && exact_error(
                    PublicStreamingErrorCategory::TaskPanicked,
                    None,
                    None,
                    None,
                    None,
                )
        }
        (
            CheckpointFaultPoint::CompletedCommit,
            CheckpointFaultMode::Io | CheckpointFaultMode::Restart,
        ) => {
            first_outcome.state == PublicJobState::RecoveryRequired
                && first_outcome.cause == PublicTerminalCause::Failure
                && checkpoint_status_matches
                && exact_error(
                    PublicStreamingErrorCategory::Internal,
                    None,
                    None,
                    None,
                    None,
                )
        }
        (
            CheckpointFaultPoint::Retention | CheckpointFaultPoint::Compaction,
            CheckpointFaultMode::Cancel,
        ) => {
            first_outcome.state == PublicJobState::Cancelled
                && first_outcome.cause == PublicTerminalCause::ExplicitCancel
                && first_status.checkpoint.phase == Some(PublicCheckpointPhase::SinksCommitted)
                && first_status.checkpoint.failure_category
                    == Some(PublicStreamingErrorCategory::Internal)
                && exact_error(
                    PublicStreamingErrorCategory::Internal,
                    Some(Epoch::INITIAL),
                    Some(PublicCheckpointPhase::SinksCommitted),
                    Some(PublicComponentKind::Checkpoint),
                    None,
                )
        }
        (_, CheckpointFaultMode::Cancel) => {
            let cancel_phase = match point {
                CheckpointFaultPoint::PartialAlignment => PublicCheckpointPhase::Requested,
                CheckpointFaultPoint::ManifestParentSync => PublicCheckpointPhase::SinksCommitted,
                _ => expected_phase,
            };
            first_outcome.state == PublicJobState::Cancelled
                && first_outcome.cause == PublicTerminalCause::ExplicitCancel
                && first_outcome.errors.is_empty()
                && first_status.checkpoint.current_epoch == Some(Epoch::INITIAL)
                && first_status.checkpoint.phase == Some(cancel_phase)
                && first_status.checkpoint.failure_category
                    == Some(PublicStreamingErrorCategory::Internal)
                && first_probe.cancellation_triggers == 1
        }
        (
            CheckpointFaultPoint::StateStage | CheckpointFaultPoint::PartialAlignment,
            CheckpointFaultMode::Panic,
        ) => {
            first_outcome.state == PublicJobState::Failed
                && first_outcome.cause == PublicTerminalCause::Failure
                && checkpoint_status_matches
                && exact_error(
                    PublicStreamingErrorCategory::TaskPanicked,
                    None,
                    None,
                    None,
                    None,
                )
        }
        (CheckpointFaultPoint::StateStage, _) => {
            let category = if mode == CheckpointFaultMode::Io {
                PublicStreamingErrorCategory::Io
            } else {
                PublicStreamingErrorCategory::Internal
            };
            first_outcome.state == PublicJobState::Failed
                && first_outcome.cause == PublicTerminalCause::Failure
                && checkpoint_status_matches
                && first_status.checkpoint.failure_category == Some(category)
                && first_outcome.errors.len() == 1
                && exact_error(
                    category,
                    Some(Epoch::INITIAL),
                    Some(PublicCheckpointPhase::Requested),
                    Some(PublicComponentKind::Checkpoint),
                    None,
                )
        }
        (CheckpointFaultPoint::PartialAlignment, _) => {
            first_outcome.state == PublicJobState::Failed
                && first_outcome.cause == PublicTerminalCause::Failure
                && checkpoint_status_matches
                && first_status.checkpoint.failure_category
                    == Some(PublicStreamingErrorCategory::Internal)
                && first_outcome.errors.len() == 1
                && exact_error(
                    PublicStreamingErrorCategory::Operator,
                    None,
                    None,
                    Some(PublicComponentKind::Operator),
                    Some("merge"),
                )
        }
        (
            CheckpointFaultPoint::Compaction | CheckpointFaultPoint::Retention,
            CheckpointFaultMode::Io,
        )
        | (_, CheckpointFaultMode::Restart) => {
            first_outcome.state == PublicJobState::Failed
                && first_outcome.cause == PublicTerminalCause::Failure
                && checkpoint_status_matches
                && first_status.checkpoint.failure_category
                    == Some(PublicStreamingErrorCategory::Internal)
                && exact_error(
                    PublicStreamingErrorCategory::Internal,
                    Some(Epoch::INITIAL),
                    Some(expected_phase),
                    Some(PublicComponentKind::Checkpoint),
                    None,
                )
        }
        (_, CheckpointFaultMode::Io) => {
            first_outcome.state == PublicJobState::Failed
                && first_outcome.cause == PublicTerminalCause::Failure
                && checkpoint_status_matches
                && first_status.checkpoint.failure_category
                    == Some(PublicStreamingErrorCategory::Io)
                && exact_error(
                    PublicStreamingErrorCategory::Io,
                    Some(Epoch::INITIAL),
                    Some(expected_phase),
                    Some(PublicComponentKind::Checkpoint),
                    None,
                )
        }
        (_, CheckpointFaultMode::Panic) => {
            first_outcome.state == PublicJobState::Failed
                && first_outcome.cause == PublicTerminalCause::Failure
                && first_status.checkpoint.current_epoch == Some(Epoch::INITIAL)
                && first_status.checkpoint.phase == Some(expected_phase)
                && exact_error(
                    PublicStreamingErrorCategory::TaskPanicked,
                    None,
                    None,
                    None,
                    None,
                )
        }
    };
    assert!(
        deterministic_terminal_error,
        "fault case {point:?}/{mode:?} had an unexpected public terminal oracle: outcome={first_outcome:?}, status={first_status:?}, fault_triggers={}, cancellation_triggers={}",
        first_probe.checkpoint_fault_triggers, first_probe.cancellation_triggers,
    );
    let manifest_path = manifest_root.join("lineage/manifests/epoch-1.json");
    let selected_before_restart_manifest = if manifest_path.exists() {
        Some(
            crate::state::v4::V4Manifest::from_bytes(
                &tokio::fs::read(&manifest_path).await.unwrap(),
            )
            .unwrap(),
        )
    } else {
        None
    };
    let selected_before_restart = selected_before_restart_manifest
        .as_ref()
        .map(|manifest| Epoch::new(manifest.epoch).unwrap());
    // The window operator encodes net per-epoch deltas, so its entry may
    // carry zero segments when every window opened and closed inside the
    // epoch; the entry itself proves the window's epoch metadata persisted.
    let window_checkpoint_persisted = selected_before_restart_manifest
        .as_ref()
        .and_then(|manifest| manifest.operators.get("window"))
        .is_some();
    drop(first_job);
    assert_eq!(first_source_closed.load(Ordering::SeqCst), 2);
    assert_eq!(first_sink_closed.load(Ordering::SeqCst), 2);
    let prepared_artifacts_after_failure = ["sink-a", "sink-b"]
        .into_iter()
        .filter(|sink_id| {
            sink_root
                .join(sink_id)
                .join("prepared-00000000000000000001.json")
                .exists()
        })
        .count();
    let prepared_sinks_before_restart = ["sink-a", "sink-b"]
        .into_iter()
        .filter(|sink_id| {
            sink_root
                .join(sink_id)
                .join("prepared-00000000000000000001.json")
                .exists()
        })
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
    if prepared_output_preserved {
        assert_eq!(
            prepared_sinks_before_restart,
            BTreeSet::from(["sink-a".into(), "sink-b".into()])
        );
        for sink_id in &prepared_sinks_before_restart {
            let path = sink_root
                .join(sink_id)
                .join("prepared-00000000000000000001.json");
            let state: JsonMap =
                serde_json::from_slice(&tokio::fs::read(path).await.unwrap()).unwrap();
            assert_eq!(
                state["records"],
                json!([
                    format!("{sink_id}|0|1|left|1"),
                    format!("{sink_id}|0|1|right|10")
                ])
            );
        }
    }
    let committed_sinks_before_restart = ["sink-a", "sink-b"]
        .into_iter()
        .filter(|sink_id| checkpoint_matrix_sink_has_visible(&sink_root.join(sink_id)))
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();

    if prepared_output_preserved {
        assert!(committed_sinks_before_restart.is_empty());
        assert!(selected_before_restart.is_none());
    }

    let restart_source_opens = Arc::new(Mutex::new(Vec::new()));
    let restart_source_closed = Arc::new(AtomicUsize::new(0));
    let restart_sink_closed = Arc::new(AtomicUsize::new(0));
    let restart_sink_writes = Arc::new(AtomicUsize::new(0));
    let restart_runner = checkpoint_matrix_public_runner(
        directory.path(),
        &sink_root,
        &restart_source_opens,
        &restart_source_closed,
        &restart_sink_closed,
        &restart_sink_writes,
        &output_probe,
        Duration::ZERO,
        false,
        StreamRuntimeConfig {
            checkpoint_interval: Duration::from_hours(1),
            ..config
        },
        None,
    );
    let restart_job = restart_runner.start().await.unwrap_or_else(|failure| {
        panic!("restart case {point:?}/{mode:?} failed to start: {failure:?}")
    });
    let restart_outcome = tokio::time::timeout(CHECKPOINT_FAULT_SETTLE_TIMEOUT, restart_job.wait())
        .await
        .unwrap_or_else(|error| {
            panic!(
                "restart case {point:?}/{mode:?} hung: {error}; status={:?}",
                restart_job.status()
            )
        });
    assert_eq!(
        restart_outcome.state,
        PublicJobState::Completed,
        "restart case {point:?}/{mode:?} failed: {restart_outcome:?}"
    );
    let terminal_status = restart_job.status();
    let terminal_probe = restart_job.test_probe();
    let terminal_tasks = terminal_status.task_count;
    let terminal_charged_edges = terminal_status
        .edges
        .values()
        .filter(|edge| {
            edge.current_envelopes != 0 || edge.current_rows != 0 || edge.current_bytes != 0
        })
        .count();
    drop(restart_job);

    let manifests = checkpoint_manifest_documents(&manifest_root).await;
    let manifest = manifests
        .last()
        .expect("restart matrix published no final manifest");
    let final_manifest_cursors = manifest
        .sources()
        .iter()
        .map(|(source_id, entry)| {
            (
                source_id.clone(),
                entry.cursor.clone().expect("matrix source cursor is final"),
            )
        })
        .collect();
    let restored_cursor_orders = manifest
        .sources()
        .iter()
        .map(|(source_id, entry)| {
            (
                source_id.clone(),
                hex::decode(entry.cursor.as_ref().unwrap().order.as_bytes()).unwrap(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let sources_ended = manifest.sources().values().all(|entry| entry.ended);
    let watermarks_restored = manifest.sources().values().all(|entry| {
        matches!(
            entry.watermark_policy,
            SourceWatermarkManifestState::SourceProvided {
                last_emitted_micros: Some(watermark),
                idle: false,
            } if watermark == EventTime::from_micros(1)
        )
    });
    let final_source_sequences = terminal_status
        .sources
        .iter()
        .map(|(source_id, source)| (source_id.clone(), source.next_sequence))
        .collect();
    let final_source_idle = manifest
        .sources()
        .iter()
        .map(|(source_id, entry)| {
            let idle = matches!(
                entry.watermark_policy,
                SourceWatermarkManifestState::SourceProvided { idle: true, .. }
            );
            (source_id.clone(), idle)
        })
        .collect();
    let visible = read_checkpoint_matrix_visible(&sink_root).await;
    let observed = visible.values().flatten().cloned().collect::<Vec<_>>();
    let unique = observed.iter().cloned().collect::<BTreeSet<_>>();
    let expected = ["sink-a", "sink-b"]
        .into_iter()
        .flat_map(|sink_id| {
            [
                format!("{sink_id}|0|1|left|1"),
                format!("{sink_id}|0|1|right|10"),
                format!("{sink_id}|1000000|1000001|left|1"),
                format!("{sink_id}|1000000|1000001|right|10"),
            ]
        })
        .collect::<BTreeSet<_>>();
    let duplicate_records = observed.len().saturating_sub(unique.len());
    let missing_records = expected.difference(&unique).count();
    let ordinary_output = output_probe.ordinary_records.lock().clone();

    let mut restart_source_open_events = restart_source_opens.lock().clone();
    restart_source_open_events.sort_by(|left, right| left.0.cmp(&right.0));
    CheckpointFaultMatrixReport {
        manual_observation,
        selected_before_restart,
        prepared_artifacts_after_failure,
        prepared_output_preserved,
        committed_sinks_before_restart,
        prepared_sinks_before_restart,
        restart_source_opens: restart_source_open_events,
        final_manifest_cursors,
        restored_epoch: Some(manifest.epoch()),
        restored_cursor_orders,
        sources_ended,
        watermarks_restored,
        final_source_sequences,
        final_source_idle,
        window_checkpoint_persisted,
        visible_records: observed.len(),
        duplicate_records,
        missing_records,
        transactional_output: unique,
        ordinary_output,
        temporary_artifacts: checkpoint_matrix_temporary_artifacts(
            &state_root,
            &manifest_root,
            &sink_root,
        ),
        terminal_tasks,
        terminal_charged_edges,
        terminal_registries: terminal_probe.runner_registries,
        fault_trigger_count: first_probe.checkpoint_fault_triggers,
        parent_sync_os_failures: first_probe.parent_sync_os_failures,
        cancellation_requested: first_probe.cancellation_triggers == 1,
        deterministic_terminal_error,
    }
}

fn checkpoint_soak_test_executable() -> Result<PathBuf> {
    let executable = std::env::current_exe().map_err(|source| CalcFlowError::Io {
        path: "current checkpoint soak test executable".into(),
        source,
    })?;
    let executable = executable
        .canonicalize()
        .map_err(|source| CalcFlowError::Io {
            path: executable.display().to_string(),
            source,
        })?;
    let metadata = std::fs::symlink_metadata(&executable).map_err(|source| CalcFlowError::Io {
        path: executable.display().to_string(),
        source,
    })?;
    if !executable.is_absolute() || metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(checkpoint_soak_process_error(
            "test executable must resolve to an absolute regular file",
        ));
    }
    Ok(executable)
}

fn checkpoint_soak_file_sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(|source| CalcFlowError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 16 * 1_024];
    loop {
        let read = file.read(&mut buffer).map_err(|source| CalcFlowError::Io {
            path: path.display().to_string(),
            source,
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn checkpoint_soak_plan_path(plan: &CheckpointSoakProcessPlan) -> PathBuf {
    plan.run_root
        .join("evidence")
        .join("plans")
        .join(format!("generation-{}.json", plan.generation))
}

fn checkpoint_soak_report_path(plan: &CheckpointSoakProcessPlan) -> PathBuf {
    plan.run_root
        .join("evidence")
        .join("reports")
        .join(format!("generation-{}.json", plan.generation))
}

fn validate_checkpoint_soak_plan(plan: &CheckpointSoakProcessPlan) -> Result<()> {
    let expected_ranges = match plan.mode {
        CheckpointSoakProcessMode::Smoke => [0..0, 0..0, 0..0],
        CheckpointSoakProcessMode::Standard => [0..40, 40..80, 80..120],
    };
    let expected = expected_ranges.get(plan.generation).ok_or_else(|| {
        checkpoint_soak_process_error("checkpoint soak generation is out of range")
    })?;
    let root = plan
        .run_root
        .canonicalize()
        .map_err(|source| CalcFlowError::Io {
            path: plan.run_root.display().to_string(),
            source,
        })?;
    let executable = checkpoint_soak_test_executable()?;
    let current_commit = strict_command_output("git", &["rev-parse", "HEAD"])?;
    if plan.schema != CHECKPOINT_SOAK_PLAN_SCHEMA
        || plan.run_root != root
        || plan.commit != current_commit
        || plan.executable_sha256 != checkpoint_soak_file_sha256(&executable)?
        || plan.parent_pid == 0
        || plan.parent_pid == std::process::id()
        || plan.sample_start != expected.start
        || plan.sample_end != expected.end
        || plan.retained_epochs == 0
        || plan.retained_epochs > CHECKPOINT_SOAK_MAX_RETAINED_EPOCHS
        || plan.final_generation != (plan.generation + 1 == CHECKPOINT_SOAK_GENERATIONS)
        || plan.config_hash != checkpoint_soak_plan_hash(plan)
    {
        return Err(checkpoint_soak_process_error(
            "checkpoint soak child plan identity or schedule is invalid",
        ));
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "each soak generation receives the same explicit durable and lifecycle state"
)]
async fn start_checkpoint_restart_generation(
    managed_root: &Path,
    sink_root: &Path,
    stop: &Arc<AtomicUsize>,
    opened_with: &SourceOpenHistory,
    source_closed: &Arc<AtomicUsize>,
    sink_closed: &Arc<AtomicUsize>,
    config: StreamRuntimeConfig,
    sink_write_delay: Duration,
) -> PublicStreamingJob {
    checkpoint_restart_soak_public_runner(
        managed_root,
        sink_root,
        stop,
        opened_with,
        source_closed,
        sink_closed,
        config,
        sink_write_delay,
    )
    .start()
    .await
    .unwrap_or_else(|failure| panic!("checkpoint soak generation failed: {failure:?}"))
}

async fn wait_for_completed_checkpoints(job: &PublicStreamingJob, expected: u64) {
    let mut last_running_status = job.status();
    let mut last_running_sample = std::time::Instant::now();
    let baseline = last_running_status
        .checkpoint
        .last_completed_epoch
        .map_or(0, Epoch::as_u64);
    let target = baseline
        .checked_add(expected)
        .expect("checkpoint soak smoke target epoch overflowed");
    diagnostics::wait_started(baseline, target);
    let completed = tokio::time::timeout(CHECKPOINT_SOAK_SMOKE_CHECKPOINT_WAIT, async {
        loop {
            let status = job.status();
            assert_eq!(
                status.state,
                PublicJobState::Running,
                "checkpoint soak generation terminated before {expected} checkpoints \
                 (baseline={baseline}, target={target}); last running sample age={:?}: \
                 {last_running_status:?}; terminal status: {status:?}; outcome: {:?}",
                last_running_sample.elapsed(),
                {
                    diagnostics::observation("wait_observed_non_running", &status);
                    job.wait().await
                }
            );
            if status
                .checkpoint
                .last_completed_epoch
                .is_some_and(|epoch| epoch.as_u64() >= target)
            {
                diagnostics::observation("wait_target_reached", &status);
                break;
            }
            last_running_status = status;
            last_running_sample = std::time::Instant::now();
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await;
    assert!(
        completed.is_ok(),
        "checkpoint soak generation did not complete {expected} checkpoints: {:?}",
        {
            let status = job.status();
            diagnostics::observation("wait_timeout", &status);
            status
        }
    );
}

fn checkpoint_soak_manifest_cursors(
    manifest: &crate::state::v4::V4Manifest,
) -> BTreeMap<String, String> {
    manifest
        .sources()
        .iter()
        .map(|(source_id, entry)| {
            (
                source_id.clone(),
                entry.cursor.as_ref().unwrap().order.clone(),
            )
        })
        .collect()
}

fn checkpoint_soak_open_cursors(
    opened_with: &SourceOpenHistory,
) -> BTreeMap<String, Option<String>> {
    opened_with
        .lock()
        .iter()
        .map(|(source_id, cursor)| (source_id.clone(), cursor.as_ref().map(hex::encode)))
        .collect()
}

fn checkpoint_soak_restore_evidence(
    selected: Option<&crate::state::v4::V4Manifest>,
) -> (bool, bool, bool) {
    let Some(manifest) = selected else {
        return (false, false, false);
    };
    let window = manifest.operators().get("window");
    let window_state = window.is_some_and(|entry| !entry.opaque_metadata().unwrap().1);
    let watermarks = window.is_some_and(|entry| {
        !entry.progress().is_empty()
            && entry
                .progress()
                .values()
                .all(|progress| progress.watermark.is_some())
    });
    let progress = manifest.sources().values().all(|entry| {
        entry.cursor.is_some()
            && entry.next_sequence > 0
            && matches!(
                entry.watermark_policy,
                SourceWatermarkManifestState::SourceProvided {
                    last_emitted_micros: Some(_),
                    ..
                }
            )
    });
    (window_state, watermarks, progress)
}

#[cfg(target_os = "linux")]
async fn checkpoint_soak_process_rss_kib() -> Result<u64> {
    let process_status = tokio::fs::read_to_string("/proc/self/status")
        .await
        .map_err(|source| CalcFlowError::Io {
            path: "/proc/self/status".into(),
            source,
        })?;
    parse_vm_rss_kib(&process_status)
        .ok_or_else(|| checkpoint_soak_process_error("Linux checkpoint soak status omitted VmRSS"))
}

#[cfg(not(target_os = "linux"))]
#[cfg_attr(
    not(target_os = "linux"),
    allow(
        clippy::unused_async,
        reason = "non-Linux stub keeps the Linux async signature so await sites stay platform-agnostic"
    )
)]
async fn checkpoint_soak_process_rss_kib() -> Result<u64> {
    Err(checkpoint_soak_process_error(
        "standard checkpoint soak RSS evidence requires Linux",
    ))
}

async fn checkpoint_soak_process_sample(
    job: &PublicStreamingJob,
    state_root: &Path,
    manifest_root: &Path,
    index: usize,
    elapsed_micros: u64,
    completed_baseline: u64,
) -> Result<CheckpointSoakProcessSample> {
    let status = job.status();
    if status.state != PublicJobState::Running || status.task_errors != 0 {
        return Err(checkpoint_soak_process_error(format!(
            "checkpoint soak child terminated before sample {index}"
        )));
    }
    assert_public_edge_budgets(&status);
    let maximum_queue_depth = status
        .edges
        .values()
        .map(|edge| edge.current_envelopes)
        .max()
        .unwrap_or(0);
    let maximum_charged_rows = status
        .edges
        .values()
        .map(|edge| edge.current_rows)
        .max()
        .unwrap_or(0);
    let maximum_charged_bytes = status
        .edges
        .values()
        .map(|edge| edge.current_bytes)
        .max()
        .unwrap_or(0);
    let completed_checkpoints = status
        .checkpoint
        .last_completed_epoch
        .map_or(0, Epoch::as_u64)
        .saturating_sub(completed_baseline);
    Ok(CheckpointSoakProcessSample {
        index,
        elapsed_micros,
        rss_kib: checkpoint_soak_process_rss_kib().await?,
        task_count: status.task_count,
        maximum_queue_depth,
        maximum_charged_rows,
        maximum_charged_bytes,
        completed_checkpoints,
        failed_checkpoints: job.test_probe().checkpoint_failures,
        manifest_count: checkpoint_manifest_documents(manifest_root).await.len(),
        state_bytes: directory_regular_file_bytes(state_root).await,
    })
}

struct CheckpointSoakTerminalEvidence {
    cause: &'static str,
    completed_checkpoints: u64,
    failed_checkpoints: u64,
    terminal_tasks: usize,
    terminal_charged_edges: usize,
    terminal_registries: (usize, usize),
}

async fn wait_for_checkpoint_soak_cancel_window(job: &PublicStreamingJob) -> Result<()> {
    let previous_completed = job.status().checkpoint.last_completed_epoch;
    let deadline = tokio::time::Instant::now() + CHECKPOINT_SOAK_CANCEL_ALIGNMENT_TIMEOUT;
    loop {
        let status = job.status();
        if status.state != PublicJobState::Running
            || status.checkpoint.failure_category.is_some()
            || job.test_probe().checkpoint_failures != 0
        {
            return Err(checkpoint_soak_process_error(
                "checkpoint soak failed while waiting to cancel after sampling",
            ));
        }
        if checkpoint_soak_fresh_checkpoint_idle(&status.checkpoint, previous_completed) {
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(checkpoint_soak_process_error(
                "checkpoint soak did not complete a fresh checkpoint before cancel",
            ));
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn settle_checkpoint_soak_process(
    job: PublicStreamingJob,
    stop: &AtomicUsize,
    final_generation: bool,
    completed_baseline: u64,
) -> Result<CheckpointSoakTerminalEvidence> {
    let outcome = if final_generation {
        stop.store(1, Ordering::SeqCst);
        tokio::time::timeout(CHECKPOINT_SOAK_SETTLE_TIMEOUT, job.wait())
            .await
            .map_err(|_| checkpoint_soak_process_error("terminal checkpoint timed out"))?
    } else {
        job.cancel().await
    };
    let expected_state = if final_generation {
        PublicJobState::Completed
    } else {
        PublicJobState::Cancelled
    };
    let expected_cause = if final_generation {
        PublicTerminalCause::NaturalEnd
    } else {
        PublicTerminalCause::ExplicitCancel
    };
    if outcome.state != expected_state || outcome.cause != expected_cause {
        return Err(checkpoint_soak_process_error(format!(
            "checkpoint soak child terminated unexpectedly: {outcome:?}"
        )));
    }
    let status = job.status();
    let terminal_tasks = status.task_count;
    let terminal_charged_edges = status
        .edges
        .values()
        .filter(|edge| {
            edge.current_envelopes != 0 || edge.current_rows != 0 || edge.current_bytes != 0
        })
        .count();
    let completed_checkpoints = status
        .checkpoint
        .last_completed_epoch
        .map_or(0, Epoch::as_u64)
        .saturating_sub(completed_baseline);
    let probe = job.test_probe();
    let failed_checkpoints = probe.checkpoint_failures;
    drop(job);
    Ok(CheckpointSoakTerminalEvidence {
        cause: if final_generation {
            "natural_end"
        } else {
            "explicit_cancel"
        },
        completed_checkpoints,
        failed_checkpoints,
        terminal_tasks,
        terminal_charged_edges,
        terminal_registries: probe.runner_registries,
    })
}

async fn checkpoint_manifest_documents(root: &Path) -> Vec<crate::state::v4::V4Manifest> {
    let mut manifests = Vec::new();
    let mut entries = match tokio::fs::read_dir(root.join("lineage/manifests")).await {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return manifests,
        Err(error) => panic!("checkpoint soak could not scan manifests: {error}"),
    };
    while let Some(entry) = entries.next_entry().await.unwrap() {
        let name = entry.file_name();
        if name.to_string_lossy().starts_with("epoch-")
            && let Ok(bytes) = tokio::fs::read(entry.path()).await
            && let Ok(manifest) = crate::state::v4::V4Manifest::from_bytes(&bytes)
        {
            manifests.push(manifest);
        }
    }
    manifests.sort_by_key(|manifest| manifest.epoch);
    manifests
}

#[allow(
    clippy::too_many_lines,
    reason = "one child owns its independent runtime, durable restore, samples, and terminal report"
)]
async fn run_checkpoint_soak_child(
    plan: &CheckpointSoakProcessPlan,
) -> Result<CheckpointSoakProcessReport> {
    let generation_started = tokio::time::Instant::now();
    let generation_started_micros = plan.parent_launch_offset_micros;
    validate_checkpoint_soak_plan(plan)?;
    let state_root = plan.run_root.join("state");
    let manifest_root = plan.run_root.join("manifests");
    let sink_root = plan.run_root.join("sinks");
    let before = checkpoint_manifest_documents(&manifest_root).await;
    let selected = before.last();
    let restored_epoch = selected.map(|manifest| manifest.epoch);
    diagnostics::restored(restored_epoch);
    let restored_cursor_orders = selected.map_or_else(
        || BTreeMap::from([("left".into(), None), ("right".into(), None)]),
        |manifest| {
            checkpoint_soak_manifest_cursors(manifest)
                .into_iter()
                .map(|(source_id, order)| (source_id, Some(order)))
                .collect()
        },
    );
    let (restored_window_state, restored_watermarks, restored_progress) =
        checkpoint_soak_restore_evidence(selected);
    let stop = Arc::new(AtomicUsize::new(0));
    let opened_with = Arc::new(Mutex::new(Vec::new()));
    let source_closed = Arc::new(AtomicUsize::new(0));
    let sink_closed = Arc::new(AtomicUsize::new(0));
    let config = StreamRuntimeConfig {
        checkpointing: true,
        checkpoint_interval: Duration::from_millis(plan.checkpoint_interval_millis),
        checkpoint_timeout: Duration::from_millis(plan.checkpoint_timeout_millis),
        retained_epochs: plan.retained_epochs,
        checkpoint_inflight_max_bytes: 1 << 30,
        edge_budget: EdgeBudget {
            max_rows: 8,
            max_bytes: 1 << 20,
        },
        sql_state_budget: None,
        sql_compact_state_budget: None,
        sql_snapshot_state_budget: None,
        sql_replacement_state_budget: None,
    };
    let job = start_checkpoint_restart_generation(
        &plan.run_root,
        &sink_root,
        &stop,
        &opened_with,
        &source_closed,
        &sink_closed,
        config,
        Duration::from_millis(plan.sink_write_delay_millis),
    )
    .await;
    let initial_status = job.status();
    let completed_baseline = initial_status
        .checkpoint
        .last_completed_epoch
        .map_or(0, Epoch::as_u64);
    if initial_status.task_count == 0
        || checkpoint_soak_open_cursors(&opened_with) != restored_cursor_orders
    {
        return Err(checkpoint_soak_process_error(
            "checkpoint soak child did not restore the durable source cursors",
        ));
    }
    assert_public_edge_budgets(&initial_status);
    let sampling_started = tokio::time::Instant::now();
    let sampling_started_micros = generation_started_micros
        .checked_add(checkpoint_soak_parent_elapsed_micros(
            generation_started.elapsed(),
        )?)
        .ok_or_else(|| checkpoint_soak_process_error("checkpoint soak sample clock overflowed"))?;

    let mut samples = Vec::with_capacity(plan.sample_end - plan.sample_start);
    if plan.mode == CheckpointSoakProcessMode::Smoke {
        wait_for_completed_checkpoints(&job, plan.target_checkpoints).await;
    } else {
        for (local_index, index) in (plan.sample_start..plan.sample_end).enumerate() {
            let sample_number = u32::try_from(local_index + 1).unwrap();
            tokio::time::sleep_until(sampling_started + CHECKPOINT_SOAK_CADENCE * sample_number)
                .await;
            let elapsed_micros = generation_started_micros
                .checked_add(checkpoint_soak_parent_elapsed_micros(
                    generation_started.elapsed(),
                )?)
                .ok_or_else(|| {
                    checkpoint_soak_process_error("checkpoint soak sample clock overflowed")
                })?;
            samples.push(
                checkpoint_soak_process_sample(
                    &job,
                    &state_root,
                    &manifest_root,
                    index,
                    elapsed_micros,
                    completed_baseline,
                )
                .await?,
            );
        }
    }
    if plan.mode == CheckpointSoakProcessMode::Standard && !plan.final_generation {
        wait_for_checkpoint_soak_cancel_window(&job).await?;
    }
    let before_terminal = job.status();
    let steady_task_count = initial_status.task_count;
    if before_terminal.task_count != steady_task_count
        || before_terminal.checkpoint.failure_category.is_some()
    {
        return Err(checkpoint_soak_process_error(
            "checkpoint soak child task or checkpoint metrics drifted",
        ));
    }
    let terminal =
        settle_checkpoint_soak_process(job, &stop, plan.final_generation, completed_baseline)
            .await?;
    let manifests = checkpoint_manifest_documents(&manifest_root).await;
    let selected_terminal = manifests.last().ok_or_else(|| {
        checkpoint_soak_process_error("checkpoint soak child published no terminal manifest")
    })?;
    let terminal_cursor_orders = checkpoint_soak_manifest_cursors(selected_terminal);
    let compacted_epochs = manifests
        .iter()
        .filter(|manifest| manifest_has_compacted_window(manifest))
        .map(|manifest| manifest.epoch().as_u64())
        .collect::<Vec<_>>();
    let maximum_manifest_count = samples
        .iter()
        .map(|sample| sample.manifest_count)
        .max()
        .unwrap_or(0)
        .max(manifests.len());
    let maximum_state_bytes = samples
        .iter()
        .map(|sample| sample.state_bytes)
        .max()
        .unwrap_or(0)
        .max(directory_regular_file_bytes(&state_root).await)
        .max(directory_regular_file_bytes(&manifest_root.join("lineage")).await);
    let visible = read_checkpoint_matrix_visible(&sink_root).await;
    let observed = visible.values().flatten().cloned().collect::<Vec<_>>();
    let unique = observed.iter().cloned().collect::<BTreeSet<_>>();
    let expected = checkpoint_soak_expected_records(selected_terminal);
    let generation_finished_micros = generation_started_micros
        .checked_add(checkpoint_soak_parent_elapsed_micros(
            generation_started.elapsed(),
        )?)
        .ok_or_else(|| checkpoint_soak_process_error("checkpoint soak child clock overflowed"))?;
    Ok(CheckpointSoakProcessReport {
        schema: CHECKPOINT_SOAK_PROCESS_SCHEMA.into(),
        commit: plan.commit.clone(),
        executable_sha256: plan.executable_sha256.clone(),
        config_hash: plan.config_hash.clone(),
        run_root: plan.run_root.clone(),
        parent_pid: plan.parent_pid,
        pid: std::process::id(),
        generation: plan.generation,
        sample_start: plan.sample_start,
        sample_end: plan.sample_end,
        generation_started_micros,
        sampling_started_micros,
        generation_finished_micros,
        restored_epoch,
        restored_cursor_orders,
        terminal_epoch: selected_terminal.epoch().as_u64(),
        terminal_cursor_orders,
        restored_window_state,
        restored_watermarks,
        restored_progress,
        samples,
        compacted_epochs,
        maximum_manifest_count,
        maximum_state_bytes,
        completed_checkpoints: terminal.completed_checkpoints,
        failed_checkpoints: terminal.failed_checkpoints,
        source_open_events: opened_with.lock().len(),
        source_close_events: source_closed.load(Ordering::SeqCst),
        sink_close_events: sink_closed.load(Ordering::SeqCst),
        terminal_cause: terminal.cause.into(),
        terminal_tasks: terminal.terminal_tasks,
        terminal_charged_edges: terminal.terminal_charged_edges,
        terminal_registries: terminal.terminal_registries,
        source_records: expected.len() / 2,
        output_records: observed.len(),
        duplicate_records: observed.len().saturating_sub(unique.len()),
        missing_records: expected.difference(&unique).count(),
        temporary_artifacts: checkpoint_matrix_temporary_artifacts(
            &state_root,
            &manifest_root,
            &sink_root,
        ),
    })
}

fn checkpoint_soak_log_excerpt(path: &Path) -> String {
    std::fs::read(path).map_or_else(
        |error| format!("unavailable: {error}"),
        |bytes| {
            let start = bytes.len().saturating_sub(8 * 1_024);
            String::from_utf8_lossy(&bytes[start..]).into_owned()
        },
    )
}

fn run_checkpoint_soak_process_blocking(
    executable: &Path,
    plan_path: &Path,
    stdout_path: &Path,
    stderr_path: &Path,
    timeout: Duration,
) -> Result<i32> {
    let stdout = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(stdout_path)
        .map_err(|source| CalcFlowError::Io {
            path: stdout_path.display().to_string(),
            source,
        })?;
    let stderr = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(stderr_path)
        .map_err(|source| CalcFlowError::Io {
            path: stderr_path.display().to_string(),
            source,
        })?;
    let mut child = checkpoint_soak_child_command(executable, plan_path)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr))
        .spawn()
        .map_err(|source| CalcFlowError::Io {
            path: executable.display().to_string(),
            source,
        })?;
    let started = std::time::Instant::now();
    loop {
        if let Some(status) = child.try_wait().map_err(|source| CalcFlowError::Io {
            path: executable.display().to_string(),
            source,
        })? {
            return status.code().ok_or_else(|| {
                checkpoint_soak_process_error("checkpoint soak child exited without a status code")
            });
        }
        if started.elapsed() >= timeout {
            child.kill().map_err(|source| CalcFlowError::Io {
                path: executable.display().to_string(),
                source,
            })?;
            let _ = child.wait();
            return Err(checkpoint_soak_process_error(format!(
                "checkpoint soak child exceeded {timeout:?}"
            )));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

async fn spawn_checkpoint_soak_process(
    executable: &Path,
    plan: &CheckpointSoakProcessPlan,
) -> Result<(i32, CheckpointSoakProcessReport)> {
    let plan_path = checkpoint_soak_plan_path(plan);
    write_checkpoint_soak_document(&plan_path, plan)?;
    let log_root = plan.run_root.join("evidence").join("logs");
    std::fs::create_dir_all(&log_root).map_err(|source| CalcFlowError::Io {
        path: log_root.display().to_string(),
        source,
    })?;
    let stdout_path = log_root.join(format!("generation-{}.stdout", plan.generation));
    let stderr_path = log_root.join(format!("generation-{}.stderr", plan.generation));
    let timeout = checkpoint_soak_process_timeout(plan);
    let executable = executable.to_path_buf();
    let blocking_plan = plan_path.clone();
    let blocking_stdout = stdout_path.clone();
    let blocking_stderr = stderr_path.clone();
    let exit_result = tokio::task::spawn_blocking(move || {
        run_checkpoint_soak_process_blocking(
            &executable,
            &blocking_plan,
            &blocking_stdout,
            &blocking_stderr,
            timeout,
        )
    })
    .await
    .map_err(|error| CalcFlowError::Internal {
        message: format!("checkpoint soak child owner task failed: {error}"),
    })
    .and_then(|result| result);
    diagnostics::process_exit(plan, &exit_result);
    let exit_code = exit_result?;
    if exit_code != 0 {
        return Err(checkpoint_soak_process_error(format!(
            "checkpoint soak child generation {} exited {exit_code}; stderr: {}",
            plan.generation,
            checkpoint_soak_log_excerpt(&stderr_path)
        )));
    }
    let report = read_checkpoint_soak_document(&checkpoint_soak_report_path(plan))?;
    validate_checkpoint_soak_report(plan, &report, exit_code)?;
    Ok((exit_code, report))
}

async fn run_checkpoint_soak_processes_with_retention(
    run_root: &Path,
    mode: CheckpointSoakProcessMode,
    retained_epochs: usize,
) -> Result<CheckpointSoakProcessEvidence> {
    let run_root = run_root
        .canonicalize()
        .map_err(|source| CalcFlowError::Io {
            path: run_root.display().to_string(),
            source,
        })?;
    let executable = checkpoint_soak_test_executable()?;
    let executable_sha256 = checkpoint_soak_file_sha256(&executable)?;
    let commit = strict_command_output("git", &["rev-parse", "HEAD"])?;
    let mut plans = checkpoint_soak_process_plans_with_retention(
        &run_root,
        &commit,
        &executable_sha256,
        mode,
        retained_epochs,
    );
    let mut reports = Vec::with_capacity(plans.len());
    let mut exit_codes = Vec::with_capacity(plans.len());
    let mut parent_timings = Vec::with_capacity(plans.len());
    let parent_started = std::time::Instant::now();
    for plan in &mut plans {
        bind_checkpoint_soak_parent_launch(plan, parent_started.elapsed())?;
        let launch_micros = plan.parent_launch_offset_micros;
        let (exit_code, report) = spawn_checkpoint_soak_process(&executable, plan).await?;
        parent_timings.push(CheckpointSoakParentTiming {
            generation: plan.generation,
            launch_micros,
            finish_micros: checkpoint_soak_parent_elapsed_micros(parent_started.elapsed())?,
        });
        exit_codes.push(exit_code);
        reports.push(report);
    }
    validate_checkpoint_soak_process_set(&plans, &reports, &exit_codes, &parent_timings)?;
    Ok(aggregate_checkpoint_soak_processes(
        plans,
        reports,
        exit_codes,
        parent_timings,
    ))
}

fn manifest_has_compacted_window(manifest: &crate::state::v4::V4Manifest) -> bool {
    manifest
        .operators()
        .get("window")
        .and_then(|entry| entry.opaque_metadata().unwrap().0.get("segment_inventory"))
        .and_then(serde_json::Value::as_array)
        .is_some_and(|inventory| {
            inventory
                .iter()
                .any(|descriptor| descriptor["kind"] == "base")
        })
}

async fn directory_regular_file_bytes(root: &Path) -> u64 {
    let mut total = 0_u64;
    let mut directories = vec![root.to_path_buf()];
    while let Some(directory) = directories.pop() {
        let mut entries = match tokio::fs::read_dir(&directory).await {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => panic!("checkpoint soak could not inspect state directory: {error}"),
        };
        while let Some(entry) = entries.next_entry().await.unwrap() {
            let metadata = match entry.metadata().await {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => panic!("checkpoint soak could not inspect state entry: {error}"),
            };
            if metadata.is_dir() {
                directories.push(entry.path());
            } else if metadata.is_file() {
                total = total
                    .checked_add(metadata.len())
                    .expect("checkpoint soak state byte count overflowed");
            }
        }
    }
    total
}

fn checkpoint_soak_expected_records(manifest: &crate::state::v4::V4Manifest) -> BTreeSet<String> {
    let cursors = manifest
        .sources()
        .iter()
        .map(|(source_id, entry)| {
            let order = hex::decode(entry.cursor.as_ref().unwrap().order.as_bytes()).unwrap();
            let bytes: [u8; 8] = order.try_into().unwrap();
            (source_id.as_str(), u64::from_be_bytes(bytes))
        })
        .collect::<Vec<_>>();
    ["sink-a", "sink-b"]
        .into_iter()
        .flat_map(|sink_id| {
            cursors.iter().flat_map(move |(source_id, last)| {
                // Every batch carries the far-future row, so the far window's
                // terminal sum is the triangular number over the sequence.
                let far_total = (last + 1) * (last + 2) / 2;
                (0..=*last)
                    .map(move |sequence| {
                        format!(
                            "{sink_id}|{sequence}|{}|{source_id}|{}",
                            sequence + 1,
                            sequence + 1
                        )
                    })
                    .chain(std::iter::once(format!(
                        "{sink_id}|1000000|1000001|{source_id}|{far_total}"
                    )))
            })
        })
        .collect()
}

async fn run_checkpoint_restart_soak_smoke() -> CheckpointRestartSoakReport {
    run_checkpoint_restart_soak_smoke_with_retention(CHECKPOINT_SOAK_RETAINED_EPOCHS).await
}

async fn run_checkpoint_restart_soak_smoke_with_retention(
    retained_epochs: usize,
) -> CheckpointRestartSoakReport {
    let _exclusive_smoke = CHECKPOINT_SOAK_SMOKE_LOCK.lock().await;
    let directory = diagnostics::run_directory(retained_epochs);
    run_checkpoint_soak_processes_with_retention(
        &directory,
        CheckpointSoakProcessMode::Smoke,
        retained_epochs,
    )
    .await
    .unwrap()
    .report
}

#[cfg(target_os = "linux")]
fn checkpoint_soak_evidence_directory() -> tempfile::TempDir {
    let target_root = std::env::var_os("CARGO_TARGET_DIR").map_or_else(
        || {
            PathBuf::from(strict_command_output("git", &["rev-parse", "--show-toplevel"]).unwrap())
                .join("target")
        },
        PathBuf::from,
    );
    std::fs::create_dir_all(&target_root).unwrap();
    tempfile::Builder::new()
        .prefix("m5-checkpoint-soak-")
        .tempdir_in(target_root)
        .unwrap()
}

#[cfg(target_os = "linux")]
async fn run_checkpoint_restart_linux_soak() {
    let directory = checkpoint_soak_evidence_directory();
    let commit = strict_command_output("git", &["rev-parse", "HEAD"]).unwrap();
    let executable = checkpoint_soak_test_executable().unwrap();
    let executable_sha256 = checkpoint_soak_file_sha256(&executable).unwrap();
    let rustc_verbose = strict_command_output("rustc", &["-vV"]).unwrap();
    let target = rustc_verbose
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .expect("rustc -vV must report its host target");
    let libc = strict_command_output("ldd", &["--version"])
        .unwrap()
        .lines()
        .next()
        .expect("ldd --version must report libc")
        .to_owned();
    let metadata = checkpoint_restart_soak_metadata(
        &commit,
        &executable_sha256,
        &command_output("uname", &["-sr"]),
        &command_output("rustc", &["--version"]),
        target,
        &libc,
    );
    println!("{metadata}");
    let evidence = match run_checkpoint_soak_processes_with_retention(
        directory.path(),
        CheckpointSoakProcessMode::Standard,
        CHECKPOINT_SOAK_RETAINED_EPOCHS,
    )
    .await
    {
        Ok(evidence) => evidence,
        Err(error) => {
            let retained = directory.keep();
            panic!(
                "checkpoint soak evidence retained at {}: {error}",
                retained.display()
            );
        }
    };
    let evidence_root = directory.keep();
    let report = &evidence.report;
    assert_eq!(report.restarts, 2);
    assert_eq!(report.generation_process_ids.len(), 3);
    assert!(report.generation_exit_codes.iter().all(|code| *code == 0));
    assert!(report.compacted_window_epochs > 0);
    assert!(report.maximum_manifest_count <= 3);
    assert_eq!(report.duplicate_records, 0);
    assert_eq!(report.missing_records, 0);
    assert_eq!(report.temporary_artifacts, 0);
    assert_eq!(report.terminal_tasks, 0);
    assert_eq!(report.terminal_charged_edges, 0);
    assert_eq!(report.terminal_registries, (0, 0));
    assert_eq!(observed_timeline_issue(&evidence.rss_samples), None);
    let rss_gate = evaluate_checkpoint_restart_rss_gate(&evidence.rss_process_samples)
        .expect("checkpoint soak RSS samples incomplete");
    assert!(
        rss_gate.passed,
        "checkpoint soak RSS guard failed: {rss_gate:?}"
    );
    let summary = checkpoint_soak_process_summary(&commit, &evidence, &rss_gate);
    publish_checkpoint_soak_evidence(&evidence_root, &metadata, &summary, &evidence).unwrap();
    println!(
        "{}",
        json!({
            "schema": "calc-flow.m5-checkpoint-soak-evidence-root.v3",
            "type": "calc_flow_m5_checkpoint_soak_evidence_root",
            "commit": &commit,
            "path": &evidence_root,
            "metadata": "evidence/metadata.json",
            "summary": "evidence/summary.json",
            "bundle": "evidence/bundle.json",
        })
    );
    println!("{summary}");
}

#[cfg(not(target_os = "linux"))]
#[cfg_attr(
    not(target_os = "linux"),
    allow(
        clippy::unused_async,
        reason = "non-Linux stub keeps the Linux async signature so await sites stay platform-agnostic"
    )
)]
async fn run_checkpoint_restart_linux_soak() {
    panic!("checkpoint restart soak evidence requires Linux /proc")
}

#[cfg(target_os = "linux")]
#[allow(
    clippy::too_many_lines,
    reason = "the ignored soak keeps its runtime topology, samples, and convergence assertions together"
)]
async fn run_linux_soak() {
    let source_opened = Arc::new(AtomicUsize::new(0));
    let source_closed = Arc::new(AtomicUsize::new(0));
    let sink_opened = Arc::new(AtomicUsize::new(0));
    let sink_closed = Arc::new(AtomicUsize::new(0));
    let sink_a = Arc::new(Mutex::new(DeliveryState::default()));
    let sink_b = Arc::new(Mutex::new(DeliveryState::default()));
    let window_probe = Arc::new(Mutex::new(WindowSoakProbe::default()));
    let accepted = AcceptedSequenceRecorder::default();
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start(soak_spec(
            &source_opened,
            &source_closed,
            &sink_opened,
            &sink_closed,
            &sink_a,
            &sink_b,
            &window_probe,
            &accepted,
            STANDARD_SOAK_SINK_DELAY,
        ))
        .await
        .expect("real continuous runtime soak must launch");

    let commit = command_output("git", &["rev-parse", "HEAD"]);
    println!(
        "{}",
        soak_metadata(
            &commit,
            &command_output("uname", &["-sr"]),
            &command_output("rustc", &["--version"]),
        )
    );

    let initial_status = job.status();
    let steady_task_count = initial_status.tasks.len();
    assert!(steady_task_count > 0, "supervisor task registry is empty");
    assert_edge_budgets(&initial_status);
    let mut samples = Vec::with_capacity(SAMPLE_COUNT);
    let sampling_started = tokio::time::Instant::now();
    for index in 0..SAMPLE_COUNT {
        let elapsed_seconds = wait_for_sample_deadline(sampling_started, index).await;
        let process_status = tokio::fs::read_to_string("/proc/self/status")
            .await
            .expect("Linux soak could not read /proc/self/status");
        let rss_kib = parse_vm_rss_kib(&process_status).expect("Linux status omitted VmRSS");
        samples.push(RssSample {
            elapsed_seconds,
            rss_kib,
        });
        let status = job.status();
        assert_edge_budgets(&status);
        assert_eq!(
            status.tasks.len(),
            steady_task_count,
            "supervisor task count changed"
        );
        let queues = status
            .edges
            .iter()
            .map(|(edge, metrics)| {
                let runtime = status
                    .metrics
                    .edges
                    .get(edge)
                    .expect("every soak channel has private runtime metrics");
                soak_queue_sample(edge, metrics, runtime)
            })
            .collect::<Vec<_>>();
        let state = window_probe.lock().clone();
        println!(
            "{}",
            json!({
                "type": "calc_flow_stream_soak_sample",
                "index": index,
                "scheduled_elapsed_seconds": elapsed_at_sample(index),
                "elapsed_seconds": elapsed_seconds,
                "vmrss_kib": rss_kib,
                "task_count": steady_task_count,
                "queues": queues,
                "state": {
                    "checkpoints": state.checkpoints,
                    "compactions": state.compactions,
                    "total_segment_bytes": state.total_segment_bytes,
                    "max_new_segments": state.max_new_segments,
                    "max_retained_segments": state.max_retained_segments,
                    "live_keys": state.live_keys,
                    "max_live_keys": state.max_live_keys,
                },
            })
        );
    }
    assert_eq!(
        observed_timeline_issue(&samples),
        None,
        "soak sample timeline did not satisfy its machine-readable contract"
    );

    let outcome = job.shutdown().await;
    assert_eq!(
        outcome.state,
        ContinuousJobState::Completed,
        "graceful soak smoke failed: {outcome:?}"
    );
    assert_eq!(outcome.cause, TerminalCause::GracefulShutdown);
    let terminal_status = job.status();
    let progress = terminal_status
        .progress
        .as_ref()
        .expect("M4 soak status omitted progress evidence");
    assert!(
        terminal_status.tasks.is_empty(),
        "supervised tasks did not converge"
    );
    assert!(
        terminal_status.edges.values().all(|metrics| {
            metrics.queue_depth == 0 && metrics.charged_rows == 0 && metrics.charged_bytes == 0
        }),
        "edge charges did not converge: {:?}",
        terminal_status.edges
    );
    assert_eq!(progress.current.unsettled_receipts, 0);
    assert!(progress.maximum_unsettled_receipts > 0);
    assert_eq!(progress.current.counters.immediate_rejections, 0);
    assert_eq!(progress.current.counters.transaction_error_settlements, 0);
    assert_eq!(progress.current.counters.post_end_tail_settlements, 0);
    assert_eq!(progress.current.counters.cancelled_settlements, 0);
    assert_eq!(progress.current.counters.fatal_settlements, 0);
    assert_eq!(progress.current.counters.driver_phase_failures, 0);
    assert_eq!(
        progress.current.counters.accepted_envelopes,
        progress.current.counters.settlement_attempts
    );
    assert_eq!(progress.current.terminal_gate_cuts.len(), 2);
    assert!(progress.current.counters.trace_records > 0);
    assert!(progress.current.counters.maximum_inbox_fences_per_drain > 0);
    assert!(progress.current.counters.maximum_selected_items_per_drain > 0);
    let gate_cuts = progress
        .current
        .terminal_gate_cuts
        .iter()
        .map(|(binding, close)| {
            (
                binding.as_str().to_owned(),
                json!({
                    "close_ordinal": close.close_ordinal.get(),
                    "cause": format!("{:?}", close.cause),
                    "old_generation": close.old_generation.get(),
                    "new_generation": close.new_generation.get(),
                    "closed_state": format!("{:?}", close.closed_state),
                    "next_inbox_sequence_cut": close.next_inbox_sequence_cut.get(),
                }),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let saturated_edges = terminal_status
        .edges
        .iter()
        .filter(|(edge, channel)| {
            terminal_status.metrics.edges[*edge].message_slot_limit == channel.high_water_depth
        })
        .count();
    let blocked_edges = terminal_status
        .edges
        .values()
        .filter(|channel| channel.blocked_sends > 0)
        .count();
    assert!(
        saturated_edges > 0,
        "soak never saturated a message-slot limit"
    );
    assert!(
        blocked_edges > 0,
        "soak never observed producer backpressure"
    );
    let accepted = accepted.snapshot();
    let (zero_cost_batches, accepted_total) = zero_cost_batch_counts(&accepted);
    let expected_rows = expected_window_rows(&accepted);
    assert!(zero_cost_batches > 0, "soak accepted no zero-cost data");
    drop(job);
    runner.shutdown().await.unwrap();
    let registry_counts = runner.registry_counts();
    assert_eq!(registry_counts, (0, 0));
    assert_eq!(source_opened.load(Ordering::SeqCst), 2);
    assert_eq!(source_closed.load(Ordering::SeqCst), 2);
    assert_eq!(sink_opened.load(Ordering::SeqCst), 2);
    assert_eq!(sink_closed.load(Ordering::SeqCst), 2);

    let sink_a = sink_a.lock();
    let sink_b = sink_b.lock();
    assert_delivery_conservation(&accepted, &sink_a, "sink A");
    assert_delivery_conservation(&accepted, &sink_b, "sink B");
    let state = window_probe.lock().clone();
    assert!(state.checkpoints > 0, "soak captured no window state");
    assert!(state.compactions > 0, "soak exercised no state compaction");
    assert!(
        state.total_segment_bytes > 0,
        "soak produced no Arrow state segments"
    );
    assert!(state.max_live_keys > 0, "soak observed no live window keys");
    assert!(
        state.max_retained_segments > 0,
        "soak observed no retained window inventory"
    );
    assert_eq!(state.terminal_live_keys, Some(0));
    assert!(
        state.max_retained_segments
            <= 32
                + usize::try_from(SOAK_CHECKPOINT_BATCH_INTERVAL)
                    .expect("the checkpoint interval fits usize"),
        "window state inventory grew beyond its checkpoint interval bound: {state:?}"
    );

    let gate = evaluate_rss_gate(&samples).expect("soak RSS sample set was incomplete");
    println!(
        "{}",
        json!({
            "schema": "calc-flow.m4-soak-log.v1",
            "type": "calc_flow_stream_soak_result",
            "commit": commit,
            "target_duration_seconds": TARGET_DURATION.as_secs(),
            "samples": samples.len(),
            "observed_timeline": {
                "validated": true,
                "first_elapsed_seconds": samples.first().map(|sample| sample.elapsed_seconds),
                "last_elapsed_seconds": samples.last().map(|sample| sample.elapsed_seconds),
            },
            "slope_mib_per_hour": gate.slope_mib_per_hour,
            "first_post_warmup_five_minute_median_kib": gate.first_median_kib,
            "final_five_minute_median_kib": gate.final_median_kib,
            "passed": gate.passed,
            "progress": {
                "deterministic_seed": "sequential-two-source-window-v1",
                "admission_attempts": progress.current.counters.admission_attempts,
                "accepted_envelopes": progress.current.counters.accepted_envelopes,
                "immediate_rejections": progress.current.counters.immediate_rejections,
                "drain_epochs": progress.current.counters.drain_epochs,
                "inbox_fences": progress.current.counters.inbox_fences,
                "due_timers": progress.current.counters.due_timers,
                "terminal_transitions": progress.current.counters.terminal_transitions,
                "gate_transitions": progress.current.counters.gate_transitions,
                "settlements": {
                    "total": progress.current.counters.settlement_attempts,
                    "commit_success": progress.current.counters.commit_success_settlements,
                    "transaction_error": progress
                        .current
                        .counters
                        .transaction_error_settlements,
                    "post_end_tail": progress.current.counters.post_end_tail_settlements,
                    "cancelled": progress.current.counters.cancelled_settlements,
                    "fatal": progress.current.counters.fatal_settlements,
                },
                "maximum_unsettled_receipts": progress.maximum_unsettled_receipts,
                "terminal_unsettled_receipts": progress.current.unsettled_receipts,
                "progress_emissions": progress.current.counters.progress_emissions,
                "terminal_timer_entries": progress.current.counters.timer_entries,
                "maximum_timer_entries": progress.maximum_timer_entries,
                "trace_records": progress.current.counters.trace_records,
                "maximum_trace_records": progress.maximum_trace_records,
                "maximum_inbox_fences_per_drain": progress
                    .current
                    .counters
                    .maximum_inbox_fences_per_drain,
                "maximum_selected_items_per_drain": progress
                    .current
                    .counters
                    .maximum_selected_items_per_drain,
                "maximum_due_timers_per_drain": progress
                    .current
                    .counters
                    .maximum_due_timers_per_drain,
                "maximum_settlement_latency_micros": progress
                    .maximum_settlement_latency_micros,
                "terminal_gate_cuts": gate_cuts,
                "driver_phase_failures": progress.current.counters.driver_phase_failures,
                "driver_phase": format!("{:?}", progress.current.phase),
            },
            "boundedness": {
                "all_edges_within_limits": true,
                "saturated_edges": saturated_edges,
                "blocked_edges": blocked_edges,
                "zero_cost_backpressure_exercised": zero_cost_batches > 0
                    && saturated_edges > 0
                    && blocked_edges > 0,
            },
            "conservation": {
                "accepted_batches": accepted_total,
                "accepted_zero_cost_batches": zero_cost_batches,
                "sink_a_batches": sink_a.total,
                "sink_b_batches": sink_b.total,
                "expected_window_rows": expected_rows.len(),
                "sink_a_window_rows": sink_a.rows.len(),
                "sink_b_window_rows": sink_b.rows.len(),
                "missing": 0,
                "duplicate": 0,
            },
            "state": {
                "checkpoints": state.checkpoints,
                "compactions": state.compactions,
                "total_segment_bytes": state.total_segment_bytes,
                "max_new_segments": state.max_new_segments,
                "max_retained_segments": state.max_retained_segments,
                "max_live_keys": state.max_live_keys,
                "terminal_live_keys": state.terminal_live_keys,
            },
            "convergence": {
                "steady_task_count": steady_task_count,
                "terminal_task_count": terminal_status.tasks.len(),
                "terminal_queue_depth": terminal_status
                    .edges
                    .values()
                    .map(|metrics| metrics.queue_depth)
                    .sum::<usize>(),
                "terminal_charged_rows": terminal_status
                    .edges
                    .values()
                    .map(|metrics| metrics.charged_rows)
                    .sum::<usize>(),
                "terminal_charged_bytes": terminal_status
                    .edges
                    .values()
                    .map(|metrics| metrics.charged_bytes)
                    .sum::<usize>(),
                "runner_live_jobs": registry_counts.0,
                "runner_reaper_jobs": registry_counts.1,
            },
            "lifecycle": {
                "source_opened": source_opened.load(Ordering::SeqCst),
                "source_closed": source_closed.load(Ordering::SeqCst),
                "sink_opened": sink_opened.load(Ordering::SeqCst),
                "sink_closed": sink_closed.load(Ordering::SeqCst),
            },
            "outcome": {
                "state": format!("{:?}", outcome.state),
                "cause": format!("{:?}", outcome.cause),
                "primary_error": null,
                "resource_errors": [],
            },
        })
    );
    assert!(gate.passed, "RSS guard failed: {gate:?}");
}

#[tokio::test]
#[ignore = "twenty-minute opt-in streaming soak; set CALC_FLOW_STREAM_SOAK=1"]
async fn twenty_minute_two_source_slow_sink() {
    if std::env::var("CALC_FLOW_STREAM_SOAK").as_deref() != Ok("1") {
        println!(
            "{}",
            json!({
                "type": "calc_flow_stream_soak_skip",
                "reason": "opt_in_required",
                "required_environment": "CALC_FLOW_STREAM_SOAK=1",
            })
        );
        return;
    }
    #[cfg(target_os = "linux")]
    run_linux_soak().await;
    #[cfg(not(target_os = "linux"))]
    println!(
        "{}",
        json!({
            "type": "calc_flow_stream_soak_skip",
            "reason": "unsupported_platform",
            "required_platform": "linux",
        })
    );
}

#[tokio::test]
async fn real_soak_topology_smoke_converges_through_the_reaper() {
    let source_opened = Arc::new(AtomicUsize::new(0));
    let source_closed = Arc::new(AtomicUsize::new(0));
    let sink_opened = Arc::new(AtomicUsize::new(0));
    let sink_closed = Arc::new(AtomicUsize::new(0));
    let sink_a = Arc::new(Mutex::new(DeliveryState::default()));
    let sink_b = Arc::new(Mutex::new(DeliveryState::default()));
    let window_probe = Arc::new(Mutex::new(WindowSoakProbe::default()));
    let accepted = AcceptedSequenceRecorder::default();
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start(soak_spec(
            &source_opened,
            &source_closed,
            &sink_opened,
            &sink_closed,
            &sink_a,
            &sink_b,
            &window_probe,
            &accepted,
            SMOKE_SINK_DELAY,
        ))
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(30)).await;
    let status = job.status();
    assert!(!status.tasks.is_empty());
    assert_edge_budgets(&status);

    let outcome = job.wait();
    drop(job);
    assert_eq!(outcome.await.cause, TerminalCause::ExplicitCancel);
    runner.shutdown().await.unwrap();

    assert_eq!(source_opened.load(Ordering::SeqCst), 2);
    assert_eq!(source_closed.load(Ordering::SeqCst), 2);
    assert_eq!(sink_opened.load(Ordering::SeqCst), 2);
    assert_eq!(sink_closed.load(Ordering::SeqCst), 2);
    assert_eq!(sink_a.lock().error, None);
    assert_eq!(sink_b.lock().error, None);
}

#[tokio::test]
async fn real_soak_topology_graceful_smoke_conserves_every_accepted_sequence() {
    let source_opened = Arc::new(AtomicUsize::new(0));
    let source_closed = Arc::new(AtomicUsize::new(0));
    let sink_opened = Arc::new(AtomicUsize::new(0));
    let sink_closed = Arc::new(AtomicUsize::new(0));
    let sink_a = Arc::new(Mutex::new(DeliveryState::default()));
    let sink_b = Arc::new(Mutex::new(DeliveryState::default()));
    let window_probe = Arc::new(Mutex::new(WindowSoakProbe::default()));
    let accepted = AcceptedSequenceRecorder::default();
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start(soak_spec(
            &source_opened,
            &source_closed,
            &sink_opened,
            &sink_closed,
            &sink_a,
            &sink_b,
            &window_probe,
            &accepted,
            SMOKE_SINK_DELAY,
        ))
        .await
        .unwrap();
    let checkpoint_progress = tokio::time::timeout(Duration::from_secs(10), async {
        while window_probe.lock().total_segment_bytes == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await;

    let outcome = job.shutdown().await;

    assert_eq!(
        outcome.state,
        ContinuousJobState::Completed,
        "graceful soak smoke failed: {outcome:?}"
    );
    assert_eq!(outcome.cause, TerminalCause::GracefulShutdown);
    assert!(
        checkpoint_progress.is_ok(),
        "the soak did not capture nonempty operator state before shutdown"
    );
    let accepted = accepted.snapshot();
    assert_delivery_conservation(&accepted, &sink_a.lock(), "sink A");
    assert_delivery_conservation(&accepted, &sink_b.lock(), "sink B");
    let probe = window_probe.lock().clone();
    assert!(probe.checkpoints > 0);
    assert!(probe.total_segment_bytes > 0);
    assert!(probe.max_live_keys > 0);
    assert!(probe.max_retained_segments > 0);
    assert_eq!(probe.terminal_live_keys, Some(0));
    assert_eq!(source_opened.load(Ordering::SeqCst), 2);
    assert_eq!(source_closed.load(Ordering::SeqCst), 2);
    assert_eq!(sink_opened.load(Ordering::SeqCst), 2);
    assert_eq!(sink_closed.load(Ordering::SeqCst), 2);
    drop(job);
    runner.shutdown().await.unwrap();
}

#[test]
fn soak_queue_sample_reports_slots_payload_and_backpressure() {
    let channel = super::ChannelMetrics {
        queue_depth: 7,
        charged_rows: 3,
        charged_bytes: 24,
        high_water_depth: 8,
        high_water_rows: 4,
        high_water_bytes: 32,
        blocked_sends: 5,
        blocked_duration: Duration::from_micros(9),
    };
    let runtime = super::metrics::EdgeRuntimeMetrics {
        message_slot_limit: 8,
        channel: channel.clone(),
        ..super::metrics::EdgeRuntimeMetrics::default()
    };

    let sample = soak_queue_sample("left->merge", &channel, &runtime);

    assert_eq!(sample["message_slot_limit"], 8);
    assert_eq!(sample["queue_depth"], 7);
    assert_eq!(sample["charged_rows"], 3);
    assert_eq!(sample["charged_bytes"], 24);
    assert_eq!(sample["high_water_depth"], 8);
    assert_eq!(sample["blocked_sends"], 5);
    assert_eq!(sample["blocked_duration_micros"], 9);
}

#[tokio::test]
async fn checkpoint_soak_cancel_window_preserves_clean_terminal_metrics() {
    let _guard = CHECKPOINT_SOAK_SMOKE_LOCK.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let stop = Arc::new(AtomicUsize::new(0));
    let opened_with: SourceOpenHistory = Arc::new(Mutex::new(Vec::new()));
    let source_closed = Arc::new(AtomicUsize::new(0));
    let sink_closed = Arc::new(AtomicUsize::new(0));
    let config = StreamRuntimeConfig {
        checkpointing: true,
        checkpoint_interval: Duration::from_secs(2),
        checkpoint_timeout: Duration::from_secs(10),
        retained_epochs: CHECKPOINT_SOAK_RETAINED_EPOCHS,
        checkpoint_inflight_max_bytes: 1 << 30,
        edge_budget: EdgeBudget {
            max_rows: 8,
            max_bytes: 1 << 20,
        },
        sql_state_budget: None,
        sql_compact_state_budget: None,
        sql_snapshot_state_budget: None,
        sql_replacement_state_budget: None,
    };
    let job = start_checkpoint_restart_generation(
        directory.path(),
        &directory.path().join("sinks"),
        &stop,
        &opened_with,
        &source_closed,
        &sink_closed,
        config,
        Duration::from_millis(20),
    )
    .await;
    let completed_baseline = job
        .status()
        .checkpoint
        .last_completed_epoch
        .map_or(0, Epoch::as_u64);
    wait_for_checkpoint_soak_cancel_window(&job).await.unwrap();
    let terminal = settle_checkpoint_soak_process(job, &stop, false, completed_baseline)
        .await
        .unwrap();
    assert!(terminal.completed_checkpoints >= 1);
    assert_eq!(terminal.failed_checkpoints, 0);
}

#[tokio::test]
async fn checkpoint_restart_soak_generation_child_process() {
    let Some(plan_path) = std::env::var_os(CHECKPOINT_SOAK_CHILD_ENV).map(PathBuf::from) else {
        return;
    };
    let plan: CheckpointSoakProcessPlan = read_checkpoint_soak_document(&plan_path).unwrap();
    let _diagnostics = diagnostics::Session::start(&plan);
    let report = run_checkpoint_soak_child(&plan).await.unwrap();
    write_checkpoint_soak_document(&checkpoint_soak_report_path(&plan), &report).unwrap();
}

#[tokio::test]
async fn checkpoint_restart_soak_smoke_exercises_retention_and_compaction() {
    let report = run_checkpoint_restart_soak_smoke().await;

    assert_eq!(report.restarts, 2);
    assert_eq!(report.generation_process_ids.len(), 3);
    assert_eq!(report.generation_exit_codes, [0, 0, 0]);
    assert_eq!(
        report
            .generation_process_ids
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .len(),
        3,
        "every restart generation must run in a distinct OS process"
    );
    assert!(
        report
            .generation_process_ids
            .iter()
            .all(|pid| *pid != std::process::id()),
        "the parent test process must not execute a soak generation"
    );
    assert!(report.completed_epochs >= 12);
    assert!(report.compacted_window_epochs > 0);
    assert!(report.maximum_manifest_count <= 3);
    assert!(report.maximum_state_bytes > 0);
    assert_eq!(report.duplicate_records, 0);
    assert_eq!(report.missing_records, 0);
    assert_eq!(report.terminal_tasks, 0);
    assert_eq!(report.terminal_charged_edges, 0);
    assert_eq!(report.terminal_registries, (0, 0));
    assert_eq!(report.temporary_artifacts, 0);
}

// DAL-164 regression: deep retention must not stretch per-epoch checkpoint
// cost beyond the smoke budget after process restarts.
#[tokio::test]
async fn checkpoint_restart_soak_smoke_retains_max_epochs_without_stall() {
    let report =
        run_checkpoint_restart_soak_smoke_with_retention(CHECKPOINT_SOAK_MAX_RETAINED_EPOCHS).await;

    assert_eq!(report.restarts, 2);
    assert_eq!(report.generation_process_ids.len(), 3);
    assert_eq!(report.generation_exit_codes, [0, 0, 0]);
    assert!(report.completed_epochs >= 12);
    assert!(report.compacted_window_epochs > 0);
    assert!(
        report.maximum_manifest_count > 3,
        "deep retention must accumulate manifests beyond the default bound"
    );
    assert!(report.maximum_manifest_count <= CHECKPOINT_SOAK_MAX_RETAINED_EPOCHS + 1);
    assert!(report.maximum_state_bytes > 0);
    assert_eq!(report.duplicate_records, 0);
    assert_eq!(report.missing_records, 0);
    assert_eq!(report.terminal_tasks, 0);
    assert_eq!(report.terminal_charged_edges, 0);
    assert_eq!(report.terminal_registries, (0, 0));
    assert_eq!(report.temporary_artifacts, 0);
}

#[tokio::test]
async fn private_benchmark_smoke_runs_twelve_honest_cases() {
    let private_paths = run_private_checkpoint_path_benchmark_smoke().await;
    assert_eq!(
        private_paths,
        BTreeMap::from([
            ("m5/private_path/barrier_cut_single_source", 1),
            ("m5/private_path/barrier_cut_two_source_fan_out", 4),
            ("m5/private_path/pass_through_two_input_alignment", 1),
            ("m5/private_path/window_two_input_alignment", 2),
            ("m5/private_path/dirty_window_state_stage", 1),
            ("m5/private_path/non_empty_manifest_publication", 1),
            ("m5/private_path/retained_delta_compacted_base_restore", 3),
            ("m5/private_path/single_transactional_sink_commit", 1),
            ("m5/private_path/multi_transactional_sink_commit", 2),
        ])
    );

    for (mode, expected_manifests) in [
        (PrivateFullRunnerMode::NoCheckpoint, 0),
        (PrivateFullRunnerMode::CheckpointDisabled, 1),
        (PrivateFullRunnerMode::CheckpointEnabled, 2),
    ] {
        let mut fixture = prepare_private_full_runner_benchmark(mode).await;
        if matches!(mode, PrivateFullRunnerMode::CheckpointEnabled) {
            // Exercise a periodic tick later than the source's normal EOF.
            let checkpoint = fixture.checkpoint.as_mut().unwrap();
            checkpoint.config.checkpoint_interval = Duration::from_millis(100);
        }
        let report = fixture.measure().await;
        assert_eq!(report.completed_jobs, 1);
        assert_eq!(report.failed_jobs, 0);
        assert_eq!(report.visible_records, 8);
        if expected_manifests == 2 {
            assert!(report.manifest_count >= expected_manifests);
        } else {
            assert_eq!(report.manifest_count, expected_manifests);
        }
    }
}

#[tokio::test(start_paused = true)]
#[allow(
    clippy::too_many_lines,
    reason = "the late periodic race proves one epoch across live completion and terminal restart"
)]
async fn late_periodic_cut_promotes_the_same_epoch_to_terminal() {
    let directory = tempfile::tempdir().unwrap();
    let sink_root = directory.path().join("sinks");
    let manifest_root = directory.path().join("manifests");
    let backend = Arc::new(
        LocalStateBackend::new(directory.path().join("state"))
            .await
            .unwrap(),
    );
    let source_opens = Arc::new(Mutex::new(Vec::new()));
    let source_closed = Arc::new(AtomicUsize::new(0));
    let sink_closed = Arc::new(AtomicUsize::new(0));
    let sink_writes = Arc::new(AtomicUsize::new(0));
    let gate = CheckpointStartedTestGate::default();
    let config = StreamRuntimeConfig {
        checkpoint_interval: Duration::from_millis(1),
        checkpoint_timeout: Duration::from_secs(10),
        retained_epochs: 2,
        ..StreamRuntimeConfig::default()
    };
    let spec = checkpoint_matrix_spec(
        30_001,
        &sink_root,
        &source_opens,
        &source_closed,
        &sink_closed,
        &sink_writes,
        Duration::from_secs(1),
        false,
        CancellationToken::new(),
        true,
    );
    let checkpoint = CheckpointRuntimeSpec::new(
        Arc::clone(&backend) as Arc<dyn StateBackend>,
        &manifest_root,
        config,
    )
    .unwrap()
    .with_started_gate(gate.clone());
    let mut runner = ContinuousRunner::new();
    let job = runner.start_checkpointed(spec, checkpoint).await.unwrap();

    tokio::task::yield_now().await;
    for _ in 0..5 {
        if gate.has_entered() {
            break;
        }
        tokio::time::advance(Duration::from_millis(1)).await;
        tokio::task::yield_now().await;
    }
    assert!(
        gate.has_entered(),
        "periodic Started boundary was not reached"
    );
    let started = job.status();
    let started_checkpoint = started.checkpoint.as_ref().unwrap();
    assert_eq!(started_checkpoint.current_epoch, Some(Epoch::INITIAL));
    assert!(!started_checkpoint.terminal);
    assert!(!started.sources.values().all(|source| source.ended));
    for _ in 0..3 {
        tokio::time::advance(Duration::from_secs(1)).await;
        tokio::task::yield_now().await;
    }
    assert!(job.status().sources.values().all(|source| source.ended));
    tokio::time::resume();
    gate.release();

    let outcome = tokio::time::timeout(Duration::from_secs(5), job.wait())
        .await
        .expect("the promoted terminal checkpoint hung");
    assert_eq!(outcome.state, ContinuousJobState::Completed);
    let status = job.status();
    let checkpoint = status.checkpoint.as_ref().unwrap();
    assert_eq!(checkpoint.current_epoch, None);
    assert_eq!(checkpoint.phase, None);
    assert!(!checkpoint.terminal);
    assert_eq!(checkpoint.last_completed_epoch, Some(Epoch::INITIAL));
    assert_eq!(status.metrics.checkpoints.requested, 1);
    assert_eq!(status.metrics.checkpoints.terminal_requested, 1);
    assert_eq!(status.metrics.checkpoints.completed, 1);
    assert_eq!(status.metrics.checkpoints.terminal_completed, 1);
    assert_eq!(status.metrics.checkpoints.failed, 0);
    assert!(status.tasks.is_empty());
    assert!(status.edges.values().all(|edge| edge.queue_depth == 0));
    drop(job);
    runner.shutdown().await.unwrap();
    assert_eq!(runner.registry_counts(), (0, 0));

    let manifests = checkpoint_manifest_documents(&manifest_root).await;
    assert_eq!(manifests.len(), 1);
    let manifest = &manifests[0];
    assert_eq!(manifest.epoch(), Epoch::INITIAL);
    assert!(manifest.sources().values().all(|source| source.ended));
    assert!(manifest.operators().values().all(|operator| {
        operator
            .progress()
            .values()
            .all(|ingress| matches!(ingress.state, crate::ManifestIngressState::Ended))
    }));
    assert_eq!(
        read_checkpoint_matrix_visible(&sink_root)
            .await
            .values()
            .map(Vec::len)
            .sum::<usize>(),
        8,
    );
    assert_eq!(source_opens.lock().len(), 2);
    assert_eq!(source_closed.load(Ordering::SeqCst), 2);
    assert_eq!(sink_closed.load(Ordering::SeqCst), 2);

    let restart_spec = checkpoint_matrix_spec(
        30_002,
        &sink_root,
        &source_opens,
        &source_closed,
        &sink_closed,
        &sink_writes,
        Duration::ZERO,
        false,
        CancellationToken::new(),
        true,
    );
    let restart_checkpoint =
        CheckpointRuntimeSpec::new(backend as Arc<dyn StateBackend>, &manifest_root, config)
            .unwrap();
    let mut restart_runner = ContinuousRunner::new();
    let restart_job = restart_runner
        .start_checkpointed(restart_spec, restart_checkpoint)
        .await
        .unwrap();
    let restart_outcome = tokio::time::timeout(Duration::from_secs(5), restart_job.wait())
        .await
        .expect("terminal restart hung");
    assert_eq!(restart_outcome.state, ContinuousJobState::Completed);
    assert_eq!(source_opens.lock().len(), 2);
    assert_eq!(source_closed.load(Ordering::SeqCst), 2);
    assert_eq!(sink_closed.load(Ordering::SeqCst), 4);
    assert_eq!(checkpoint_manifest_documents(&manifest_root).await.len(), 1);
    assert_eq!(
        read_checkpoint_matrix_visible(&sink_root)
            .await
            .values()
            .map(Vec::len)
            .sum::<usize>(),
        8,
    );
    drop(restart_job);
    restart_runner.shutdown().await.unwrap();
    assert_eq!(restart_runner.registry_counts(), (0, 0));
}

#[test]
#[ignore = "opt-in private M5 absolute benchmark; set CALC_FLOW_M5_CHECKPOINT_BENCHMARK=1"]
#[allow(
    clippy::too_many_lines,
    reason = "the opt-in benchmark keeps one immutable candidate-only evidence transaction"
)]
fn private_m5_epoch_checkpoint_absolute_benchmark() {
    assert_eq!(
        std::env::var("CALC_FLOW_M5_CHECKPOINT_BENCHMARK").as_deref(),
        Ok("1"),
        "set CALC_FLOW_M5_CHECKPOINT_BENCHMARK=1 for candidate-only absolute evidence",
    );
    let run_id = std::env::var("CALC_FLOW_M5_CHECKPOINT_BENCHMARK_RUN_ID")
        .expect("set a unique CALC_FLOW_M5_CHECKPOINT_BENCHMARK_RUN_ID");
    assert!(
        !run_id.is_empty()
            && run_id.len() <= 64
            && run_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')),
        "private benchmark run ID must contain only ASCII letters, digits, '-' or '_'"
    );
    let target_root = private_checkpoint_benchmark_target_root();
    std::fs::create_dir_all(&target_root).unwrap();
    let provenance = current_private_benchmark_provenance().unwrap();
    assert!(provenance.clean, "benchmark evidence requires a clean tree");
    validate_private_benchmark_source_identity(
        &provenance,
        PRIVATE_BENCHMARK_SOURCE_COMMIT,
        PRIVATE_BENCHMARK_SOURCE_TREE,
    )
    .unwrap();
    let criterion_root = target_root
        .join("m5-checkpoint-criterion")
        .join("runs")
        .join(format!(
            "{}-{}-{run_id}",
            provenance.commit,
            &provenance.build_identity_hash[..16]
        ));
    assert!(
        !criterion_root.exists(),
        "private benchmark run path already exists; evidence is immutable"
    );
    let mut criterion = Criterion::default()
        .sample_size(CHECKPOINT_BENCHMARK_SAMPLE_SIZE)
        .warm_up_time(CHECKPOINT_BENCHMARK_WARM_UP)
        .measurement_time(CHECKPOINT_BENCHMARK_MEASUREMENT)
        .output_directory(&criterion_root)
        .without_plots()
        .save_baseline(provenance.commit.clone());
    let runtime = tokio::runtime::Runtime::new().unwrap();

    criterion.bench_function(M5_PRIVATE_BENCHMARK_CASES[0], |bencher| {
        bencher.iter_batched(
            || prepare_private_barrier_cut_benchmark(&["source"], 1),
            |fixture| black_box(runtime.block_on(fixture.measure())),
            BatchSize::SmallInput,
        );
    });
    criterion.bench_function(M5_PRIVATE_BENCHMARK_CASES[1], |bencher| {
        bencher.iter_batched(
            || prepare_private_barrier_cut_benchmark(&["left", "right"], 2),
            |fixture| black_box(runtime.block_on(fixture.measure())),
            BatchSize::SmallInput,
        );
    });
    criterion.bench_function(M5_PRIVATE_BENCHMARK_CASES[2], |bencher| {
        bencher.iter_batched(
            || {
                runtime.block_on(prepare_private_alignment_benchmark(
                    PrivateAlignmentKind::PassThrough,
                ))
            },
            |fixture| black_box(runtime.block_on(fixture.measure())),
            BatchSize::SmallInput,
        );
    });
    criterion.bench_function(M5_PRIVATE_BENCHMARK_CASES[3], |bencher| {
        bencher.iter_batched(
            || {
                runtime.block_on(prepare_private_alignment_benchmark(
                    PrivateAlignmentKind::Window,
                ))
            },
            |fixture| black_box(runtime.block_on(fixture.measure())),
            BatchSize::SmallInput,
        );
    });
    criterion.bench_function(M5_PRIVATE_BENCHMARK_CASES[4], |bencher| {
        bencher.iter_batched(
            || runtime.block_on(prepare_private_state_stage_benchmark()),
            |fixture| black_box(runtime.block_on(fixture.measure())),
            BatchSize::SmallInput,
        );
    });
    criterion.bench_function(M5_PRIVATE_BENCHMARK_CASES[5], |bencher| {
        bencher.iter_batched(
            || runtime.block_on(prepare_private_manifest_publication_benchmark()),
            |fixture| black_box(fixture.measure()),
            BatchSize::SmallInput,
        );
    });
    criterion.bench_function(M5_PRIVATE_BENCHMARK_CASES[6], |bencher| {
        bencher.iter_batched(
            || runtime.block_on(prepare_private_retained_restore_benchmark()),
            |fixture| black_box(fixture.measure()),
            BatchSize::SmallInput,
        );
    });
    criterion.bench_function(M5_PRIVATE_BENCHMARK_CASES[7], |bencher| {
        bencher.iter_batched(
            || runtime.block_on(prepare_private_sink_commit_benchmark(1)),
            |fixture| black_box(runtime.block_on(fixture.measure())),
            BatchSize::SmallInput,
        );
    });
    criterion.bench_function(M5_PRIVATE_BENCHMARK_CASES[8], |bencher| {
        bencher.iter_batched(
            || runtime.block_on(prepare_private_sink_commit_benchmark(2)),
            |fixture| black_box(runtime.block_on(fixture.measure())),
            BatchSize::SmallInput,
        );
    });
    criterion.bench_function(M5_PRIVATE_BENCHMARK_CASES[9], |bencher| {
        bencher.iter_batched(
            || {
                runtime.block_on(prepare_private_full_runner_benchmark(
                    PrivateFullRunnerMode::NoCheckpoint,
                ))
            },
            |fixture| black_box(runtime.block_on(fixture.measure())),
            BatchSize::SmallInput,
        );
    });
    criterion.bench_function(M5_PRIVATE_BENCHMARK_CASES[10], |bencher| {
        bencher.iter_batched(
            || {
                runtime.block_on(prepare_private_full_runner_benchmark(
                    PrivateFullRunnerMode::CheckpointDisabled,
                ))
            },
            |fixture| black_box(runtime.block_on(fixture.measure())),
            BatchSize::SmallInput,
        );
    });
    criterion.bench_function(M5_PRIVATE_BENCHMARK_CASES[11], |bencher| {
        bencher.iter_batched(
            || {
                runtime.block_on(prepare_private_full_runner_benchmark(
                    PrivateFullRunnerMode::CheckpointEnabled,
                ))
            },
            |fixture| black_box(runtime.block_on(fixture.measure())),
            BatchSize::SmallInput,
        );
    });
    criterion.final_summary();

    let measurements = M5_PRIVATE_BENCHMARK_CASES
        .into_iter()
        .map(|case| {
            let measurement = private_benchmark_absolute_measurement(
                case,
                &provenance.commit,
                &criterion_root,
                &target_root,
            )?;
            validate_private_benchmark_artifacts(&measurement, &target_root)?;
            Ok(measurement)
        })
        .collect::<Result<Vec<_>>>()
        .unwrap();
    let criterion_reference = criterion_root.strip_prefix(&target_root).unwrap();
    let metadata =
        private_checkpoint_benchmark_metadata(&provenance, criterion_reference, &measurements);
    let report_path = write_private_checkpoint_benchmark_metadata(
        &target_root,
        &provenance.commit,
        &run_id,
        &metadata,
    )
    .unwrap();
    println!("{}", report_path.display());
    println!("{metadata}");
}

#[tokio::test]
#[ignore = "twenty-minute opt-in M5 checkpoint restart soak; requires Linux /proc and CALC_FLOW_M5_CHECKPOINT_SOAK=1"]
async fn twenty_minute_epoch_checkpoint_restart() {
    assert_eq!(
        std::env::var("CALC_FLOW_M5_CHECKPOINT_SOAK").as_deref(),
        Ok("1"),
        "set CALC_FLOW_M5_CHECKPOINT_SOAK=1 to run the exact M5 soak"
    );
    run_checkpoint_restart_linux_soak().await;
}

fn manifest_parent_sync_io_support() -> ManifestParentSyncIoSupport {
    #[cfg(unix)]
    {
        let capability_root = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("parent-sync capability root failed: {error}"));
        let permission_denied =
            crate::state::parent_sync_permission_failure_supported_for_test(capability_root.path())
                .unwrap_or_else(|error| panic!("parent-sync capability probe failed: {error}"));
        classify_manifest_parent_sync_io_support(true, permission_denied)
    }
    #[cfg(not(unix))]
    {
        classify_manifest_parent_sync_io_support(false, false)
    }
}

#[cfg(unix)]
#[tokio::test]
#[allow(
    clippy::too_many_lines,
    reason = "the public proof owns both retained and lost installed-manifest recovery outcomes"
)]
async fn public_parent_directory_sync_os_failure_requires_recovery() {
    if let ManifestParentSyncIoSupport::Unsupported(reason) = manifest_parent_sync_io_support() {
        eprintln!("skipping public parent-directory sync OS failure proof: {reason}");
        return;
    }
    for manifest_retained in [true, false] {
        let directory = tempfile::tempdir().unwrap();
        let state_root = directory.path().join("state");
        let manifest_root = directory.path().join("manifests");
        let sink_root = directory.path().join("sinks");
        let source_opens = Arc::new(Mutex::new(Vec::new()));
        let source_closed = Arc::new(AtomicUsize::new(0));
        let sink_closed = Arc::new(AtomicUsize::new(0));
        let sink_writes = Arc::new(AtomicUsize::new(0));
        let output_probe = Arc::new(CheckpointMatrixOutputProbe::default());
        let config = StreamRuntimeConfig {
            checkpoint_interval: Duration::from_hours(1),
            checkpoint_timeout: Duration::from_secs(5),
            retained_epochs: 2,
            ..StreamRuntimeConfig::default()
        };
        let runner = checkpoint_matrix_public_runner(
            directory.path(),
            &sink_root,
            &source_opens,
            &source_closed,
            &sink_closed,
            &sink_writes,
            &output_probe,
            Duration::ZERO,
            true,
            config,
            Some((
                CheckpointFaultPoint::ManifestParentSync,
                CheckpointFaultMode::Io,
            )),
        );
        let job = runner.start().await.unwrap();
        wait_for_checkpoint_matrix_sources(&job, &output_probe).await;

        let (manual, outcome) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(job.trigger_checkpoint(), job.wait())
        })
        .await
        .expect("real parent-directory sync failure did not converge");

        let CalcFlowError::Streaming(error) = manual.unwrap_err() else {
            panic!("manual parent-directory sync failure must use the streaming boundary");
        };
        assert_eq!(
            error.category(),
            PublicStreamingErrorCategory::CheckpointPublicationUnknown
        );
        assert_eq!(error.epoch(), Some(Epoch::INITIAL));
        assert_eq!(outcome.state, PublicJobState::RecoveryRequired);
        let status = job.status();
        assert_eq!(status.state, PublicJobState::RecoveryRequired);
        assert_eq!(status.checkpoint.last_completed_epoch, None);
        assert_eq!(
            status.checkpoint.installed_unknown_epoch,
            Some(Epoch::INITIAL)
        );
        assert_eq!(
            job.test_probe().parent_sync_os_failures,
            1,
            "the public recovery result must be caused by a real parent-directory sync OS failure"
        );
        let manifest_path = manifest_root.join("lineage/manifests/epoch-1.json");
        assert!(manifest_path.is_file());
        assert_eq!(output_probe.transactional_commits.load(Ordering::SeqCst), 0);
        assert_eq!(output_probe.transactional_aborts.load(Ordering::SeqCst), 0);
        assert_eq!(
            ["sink-a", "sink-b"]
                .into_iter()
                .filter(|sink_id| sink_root
                    .join(sink_id)
                    .join("prepared-00000000000000000001.json")
                    .is_file())
                .count(),
            2
        );
        assert!(
            ["sink-a", "sink-b"]
                .into_iter()
                .all(|sink_id| !checkpoint_matrix_sink_has_visible(&sink_root.join(sink_id)))
        );
        drop(job);

        if !manifest_retained {
            std::fs::remove_file(&manifest_path).unwrap();
        }
        let restart_source_opens = Arc::new(Mutex::new(Vec::new()));
        let restart_source_closed = Arc::new(AtomicUsize::new(0));
        let restart_sink_closed = Arc::new(AtomicUsize::new(0));
        let restart_sink_writes = Arc::new(AtomicUsize::new(0));
        let restart = checkpoint_matrix_public_runner(
            directory.path(),
            &sink_root,
            &restart_source_opens,
            &restart_source_closed,
            &restart_sink_closed,
            &restart_sink_writes,
            &output_probe,
            Duration::ZERO,
            false,
            config,
            None,
        )
        .start()
        .await
        .unwrap();
        let restarted = tokio::time::timeout(Duration::from_secs(5), restart.wait())
            .await
            .expect("rebuilt public runner did not converge");
        assert_eq!(restarted.state, PublicJobState::Completed);
        assert_eq!(
            restarted.completed_epoch,
            Some(if manifest_retained {
                Epoch::INITIAL.next().unwrap()
            } else {
                Epoch::INITIAL
            })
        );
        let mut opened = restart_source_opens.lock().clone();
        opened.sort_by(|left, right| left.0.cmp(&right.0));
        assert_eq!(
            opened,
            ["left", "right"]
                .into_iter()
                .map(|source_id| (
                    source_id.into(),
                    manifest_retained.then(|| checkpoint_matrix_cursor_order(source_id)),
                ))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            output_probe.transactional_recovers.load(Ordering::SeqCst),
            if manifest_retained { 2 } else { 0 }
        );
        assert_eq!(output_probe.transactional_commits.load(Ordering::SeqCst), 2);
        assert_eq!(output_probe.transactional_aborts.load(Ordering::SeqCst), 0);
        assert_eq!(
            output_probe.ordinary_records.lock().len(),
            if manifest_retained { 4 } else { 6 }
        );
        assert_eq!(
            checkpoint_matrix_temporary_artifacts(&state_root, &manifest_root, &sink_root),
            0
        );
        assert_eq!(source_closed.load(Ordering::SeqCst), 2);
        assert_eq!(sink_closed.load(Ordering::SeqCst), 2);
        assert_eq!(restart_source_closed.load(Ordering::SeqCst), 2);
        assert_eq!(restart_sink_closed.load(Ordering::SeqCst), 2);
        assert_eq!(output_probe.ordinary_closed.load(Ordering::SeqCst), 2);
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "each named fault case asserts the complete restart and recovery oracle"
)]
async fn assert_named_checkpoint_fault_case(
    case_id: &str,
    point: CheckpointFaultPoint,
    mode: CheckpointFaultMode,
) {
    if point == CheckpointFaultPoint::ManifestParentSync
        && mode == CheckpointFaultMode::Io
        && let ManifestParentSyncIoSupport::Unsupported(reason) = manifest_parent_sync_io_support()
    {
        eprintln!("skipping named checkpoint fault case {case_id}: {reason}");
        return;
    }
    let report = run_checkpoint_restart_fault_case(point, mode).await;
    let durable_before_restart = matches!(
        point,
        CheckpointFaultPoint::ManifestRename
            | CheckpointFaultPoint::ManifestParentSync
            | CheckpointFaultPoint::PartialSinkCommit
            | CheckpointFaultPoint::CompletedCommit
            | CheckpointFaultPoint::Retention
            | CheckpointFaultPoint::Compaction
    );
    let expected_manual = match (point, mode) {
        (
            CheckpointFaultPoint::ManifestRename,
            CheckpointFaultMode::Io | CheckpointFaultMode::Cancel | CheckpointFaultMode::Restart,
        )
        | (CheckpointFaultPoint::ManifestParentSync, CheckpointFaultMode::Io) => {
            CheckpointManualObservation::Failed {
                category: PublicStreamingErrorCategory::CheckpointPublicationUnknown,
                epoch: Some(Epoch::INITIAL),
                phase: Some(PublicCheckpointPhase::ManifestInstalled),
                component_kind: Some(PublicComponentKind::Checkpoint),
                component_id: None,
            }
        }
        (CheckpointFaultPoint::PartialSinkCommit, CheckpointFaultMode::Cancel)
        | (
            CheckpointFaultPoint::StateStage
            | CheckpointFaultPoint::SourceAdmission
            | CheckpointFaultPoint::SourceCut
            | CheckpointFaultPoint::SinkPreCommit
            | CheckpointFaultPoint::ManifestParentSync
            | CheckpointFaultPoint::ManifestWrite
            | CheckpointFaultPoint::ManifestRename,
            CheckpointFaultMode::Panic,
        ) => CheckpointManualObservation::Failed {
            category: PublicStreamingErrorCategory::Internal,
            epoch: None,
            phase: None,
            component_kind: Some(PublicComponentKind::Checkpoint),
            component_id: None,
        },
        (CheckpointFaultPoint::PartialSinkCommit, _) => CheckpointManualObservation::Failed {
            category: PublicStreamingErrorCategory::Connector,
            epoch: Some(Epoch::INITIAL),
            phase: Some(PublicCheckpointPhase::ManifestDurable),
            component_kind: Some(PublicComponentKind::Sink),
            component_id: Some("sink-a".into()),
        },
        (
            CheckpointFaultPoint::PartialAlignment,
            CheckpointFaultMode::Io | CheckpointFaultMode::Restart,
        ) => CheckpointManualObservation::Failed {
            category: PublicStreamingErrorCategory::Operator,
            epoch: Some(Epoch::INITIAL),
            phase: Some(PublicCheckpointPhase::SourcesCut),
            component_kind: Some(PublicComponentKind::Operator),
            component_id: Some("merge".into()),
        },
        (
            CheckpointFaultPoint::StateStage,
            CheckpointFaultMode::Io | CheckpointFaultMode::Restart,
        ) => CheckpointManualObservation::Failed {
            category: if mode == CheckpointFaultMode::Io {
                PublicStreamingErrorCategory::Io
            } else {
                PublicStreamingErrorCategory::Internal
            },
            epoch: Some(Epoch::INITIAL),
            phase: Some(PublicCheckpointPhase::Requested),
            component_kind: Some(PublicComponentKind::Checkpoint),
            component_id: None,
        },
        (CheckpointFaultPoint::PartialAlignment, CheckpointFaultMode::Panic) => {
            CheckpointManualObservation::Failed {
                category: PublicStreamingErrorCategory::TaskPanicked,
                epoch: Some(Epoch::INITIAL),
                phase: Some(PublicCheckpointPhase::SourcesCut),
                component_kind: None,
                component_id: None,
            }
        }
        (
            CheckpointFaultPoint::ManifestParentSync,
            CheckpointFaultMode::Cancel | CheckpointFaultMode::Restart,
        ) => CheckpointManualObservation::Failed {
            category: PublicStreamingErrorCategory::CheckpointPublicationUnknown,
            epoch: Some(Epoch::INITIAL),
            phase: Some(PublicCheckpointPhase::ManifestInstalled),
            component_kind: Some(PublicComponentKind::Checkpoint),
            component_id: None,
        },
        (CheckpointFaultPoint::CompletedCommit, _) => CheckpointManualObservation::Failed {
            category: PublicStreamingErrorCategory::Internal,
            epoch: (mode != CheckpointFaultMode::Panic).then_some(Epoch::INITIAL),
            phase: (mode != CheckpointFaultMode::Panic)
                .then_some(PublicCheckpointPhase::ManifestDurable),
            component_kind: (mode != CheckpointFaultMode::Panic)
                .then_some(PublicComponentKind::Checkpoint),
            component_id: None,
        },
        (CheckpointFaultPoint::Retention | CheckpointFaultPoint::Compaction, _) => {
            CheckpointManualObservation::Completed(Epoch::INITIAL)
        }
        _ => CheckpointManualObservation::Failed {
            category: if mode == CheckpointFaultMode::Io {
                PublicStreamingErrorCategory::Io
            } else {
                PublicStreamingErrorCategory::Internal
            },
            epoch: Some(Epoch::INITIAL),
            phase: Some(match (point, mode) {
                (CheckpointFaultPoint::PartialAlignment, CheckpointFaultMode::Cancel) => {
                    PublicCheckpointPhase::Requested
                }
                (CheckpointFaultPoint::ManifestParentSync, CheckpointFaultMode::Cancel) => {
                    PublicCheckpointPhase::SinksCommitted
                }
                _ => checkpoint_fault_expected_phase(point),
            }),
            component_kind: Some(PublicComponentKind::Checkpoint),
            component_id: None,
        },
    };
    // At partial sink commit, cancellation and the sink's structured failure
    // can race to complete the manual waiter. Both outcomes retain the same
    // durable epoch and require recovery.
    let cancellation_raced_sink_failure = point == CheckpointFaultPoint::PartialSinkCommit
        && mode == CheckpointFaultMode::Cancel
        && report.manual_observation
            == CheckpointManualObservation::Failed {
                category: PublicStreamingErrorCategory::Internal,
                epoch: Some(Epoch::INITIAL),
                phase: Some(PublicCheckpointPhase::ManifestDurable),
                component_kind: Some(PublicComponentKind::Checkpoint),
                component_id: None,
            };
    assert!(
        report.manual_observation == expected_manual || cancellation_raced_sink_failure,
        "{case_id}: public manual observer classification mismatch: actual={:?}, expected={expected_manual:?}",
        report.manual_observation,
    );
    assert_eq!(
        report.selected_before_restart,
        durable_before_restart.then_some(Epoch::INITIAL),
        "{case_id}: selected epoch mismatch"
    );
    assert_eq!(
        report.prepared_artifacts_after_failure,
        match point {
            point
                if matches!(
                    point,
                    CheckpointFaultPoint::ManifestRename | CheckpointFaultPoint::ManifestParentSync
                ) || (point == CheckpointFaultPoint::ManifestWrite
                    && mode == CheckpointFaultMode::Panic) =>
            {
                2
            }
            CheckpointFaultPoint::PartialSinkCommit => 1,
            CheckpointFaultPoint::SinkPreCommit
                if mode == CheckpointFaultMode::Panic && report.prepared_output_preserved =>
                2,
            _ => 0,
        },
        "{case_id}: prepared-artifact preservation mismatch"
    );
    if point == CheckpointFaultPoint::PartialSinkCommit {
        assert_eq!(
            report.committed_sinks_before_restart,
            BTreeSet::from(["sink-a".into()]),
            "{case_id}: the first sink must commit before the injected fault"
        );
        assert_eq!(
            report.prepared_sinks_before_restart,
            BTreeSet::from(["sink-b".into()]),
            "{case_id}: the second sink must remain prepared for forward recovery"
        );
    }
    assert_eq!(
        report.restored_epoch,
        Some(if durable_before_restart {
            Epoch::INITIAL.next().unwrap()
        } else {
            Epoch::INITIAL
        }),
        "{case_id}: final epoch mismatch"
    );
    assert_eq!(
        report.restart_source_opens,
        vec![
            (
                "left".into(),
                durable_before_restart.then(|| 41_u64.to_be_bytes().to_vec()),
            ),
            (
                "right".into(),
                durable_before_restart.then(|| 73_u64.to_be_bytes().to_vec()),
            ),
        ],
        "{case_id}: restart connectors must open once at their exact durable cursors"
    );
    assert_eq!(
        report.restored_cursor_orders,
        BTreeMap::from([
            ("left".into(), 41_u64.to_be_bytes().to_vec()),
            ("right".into(), 73_u64.to_be_bytes().to_vec()),
        ]),
        "{case_id}: restored source cursor mismatch"
    );
    assert_eq!(
        report.final_manifest_cursors["left"].order,
        hex::encode(41_u64.to_be_bytes()),
        "{case_id}: final left cursor order mismatch"
    );
    assert!(report.final_manifest_cursors["left"].payload.is_empty());
    assert_eq!(
        report.final_manifest_cursors["right"].order,
        hex::encode(73_u64.to_be_bytes()),
        "{case_id}: final right cursor order mismatch"
    );
    assert!(report.final_manifest_cursors["right"].payload.is_empty());
    assert!(report.sources_ended, "{case_id}: sources not ended");
    assert!(
        report.watermarks_restored,
        "{case_id}: watermarks not restored"
    );
    assert_eq!(
        report.final_source_sequences,
        BTreeMap::from([("left".into(), Some(1)), ("right".into(), Some(1))]),
        "{case_id}: frozen public source sequences"
    );
    assert_eq!(
        report.final_source_idle,
        BTreeMap::from([("left".into(), false), ("right".into(), false)]),
        "{case_id}: frozen source idle state"
    );
    assert_eq!(
        report.window_checkpoint_persisted, durable_before_restart,
        "{case_id}: window checkpoint persistence mismatch"
    );
    assert_eq!(report.visible_records, 8, "{case_id}: visible record count");
    assert_eq!(report.duplicate_records, 0, "{case_id}: duplicate records");
    assert_eq!(report.missing_records, 0, "{case_id}: missing records");
    assert_eq!(
        report.transactional_output,
        BTreeSet::from([
            "sink-a|0|1|left|1".into(),
            "sink-a|0|1|right|10".into(),
            "sink-a|1000000|1000001|left|1".into(),
            "sink-a|1000000|1000001|right|10".into(),
            "sink-b|0|1|left|1".into(),
            "sink-b|0|1|right|10".into(),
            "sink-b|1000000|1000001|left|1".into(),
            "sink-b|1000000|1000001|right|10".into(),
        ]),
        "{case_id}: transactional output oracle"
    );
    let mut ordinary_output = report.ordinary_output;
    ordinary_output.sort();
    let mut expected_ordinary = vec![
        "0|1|left|1".to_owned(),
        "0|1|right|10".to_owned(),
        "1000000|1000001|left|1".to_owned(),
        "1000000|1000001|right|10".to_owned(),
    ];
    if !durable_before_restart {
        // The far windows never emitted before the restart, so replay only
        // duplicates the near windows that closed pre-fault.
        expected_ordinary.extend(["0|1|left|1".to_owned(), "0|1|right|10".to_owned()]);
        expected_ordinary.sort();
    }
    assert_eq!(
        ordinary_output, expected_ordinary,
        "{case_id}: ordinary output oracle"
    );
    assert_eq!(
        report.temporary_artifacts, 0,
        "{case_id}: temporary artifacts"
    );
    assert_eq!(report.terminal_tasks, 0, "{case_id}: terminal tasks");
    assert_eq!(
        report.terminal_charged_edges, 0,
        "{case_id}: charged terminal edges"
    );
    assert_eq!(
        report.terminal_registries,
        (0, 0),
        "{case_id}: terminal one-shot registries"
    );
    assert_eq!(
        report.fault_trigger_count, 1,
        "{case_id}: injected fault trigger count"
    );
    assert_eq!(
        report.parent_sync_os_failures,
        usize::from(
            point == CheckpointFaultPoint::ManifestParentSync && mode == CheckpointFaultMode::Io
        ),
        "{case_id}: real parent-directory sync OS failure count"
    );
    assert_eq!(
        report.cancellation_requested,
        mode == CheckpointFaultMode::Cancel,
        "{case_id}: cancellation token mismatch"
    );
    assert!(
        report.deterministic_terminal_error,
        "{case_id}: terminal error mismatch"
    );
}

macro_rules! named_checkpoint_fault_case {
    ($test_name:ident, $case_id:literal, $point:ident, $mode:ident) => {
        #[tokio::test]
        async fn $test_name() {
            assert_named_checkpoint_fault_case(
                $case_id,
                CheckpointFaultPoint::$point,
                CheckpointFaultMode::$mode,
            )
            .await;
        }
    };
}

named_checkpoint_fault_case!(
    m5_fault_source_admission_io,
    "m5_fault/source_admission/io",
    SourceAdmission,
    Io
);
named_checkpoint_fault_case!(
    m5_fault_source_admission_panic,
    "m5_fault/source_admission/panic",
    SourceAdmission,
    Panic
);
named_checkpoint_fault_case!(
    m5_fault_source_admission_cancel,
    "m5_fault/source_admission/cancel",
    SourceAdmission,
    Cancel
);
named_checkpoint_fault_case!(
    m5_fault_source_admission_restart,
    "m5_fault/source_admission/restart",
    SourceAdmission,
    Restart
);
named_checkpoint_fault_case!(
    m5_fault_source_cut_io,
    "m5_fault/source_cut/io",
    SourceCut,
    Io
);
named_checkpoint_fault_case!(
    m5_fault_source_cut_panic,
    "m5_fault/source_cut/panic",
    SourceCut,
    Panic
);
named_checkpoint_fault_case!(
    m5_fault_source_cut_cancel,
    "m5_fault/source_cut/cancel",
    SourceCut,
    Cancel
);
named_checkpoint_fault_case!(
    m5_fault_source_cut_restart,
    "m5_fault/source_cut/restart",
    SourceCut,
    Restart
);
named_checkpoint_fault_case!(
    m5_fault_partial_alignment_io,
    "m5_fault/partial_alignment/io",
    PartialAlignment,
    Io
);
named_checkpoint_fault_case!(
    m5_fault_partial_alignment_panic,
    "m5_fault/partial_alignment/panic",
    PartialAlignment,
    Panic
);
named_checkpoint_fault_case!(
    m5_fault_partial_alignment_cancel,
    "m5_fault/partial_alignment/cancel",
    PartialAlignment,
    Cancel
);
named_checkpoint_fault_case!(
    m5_fault_partial_alignment_restart,
    "m5_fault/partial_alignment/restart",
    PartialAlignment,
    Restart
);
named_checkpoint_fault_case!(
    m5_fault_state_stage_io,
    "m5_fault/state_stage/io",
    StateStage,
    Io
);
named_checkpoint_fault_case!(
    m5_fault_state_stage_panic,
    "m5_fault/state_stage/panic",
    StateStage,
    Panic
);
named_checkpoint_fault_case!(
    m5_fault_state_stage_cancel,
    "m5_fault/state_stage/cancel",
    StateStage,
    Cancel
);
named_checkpoint_fault_case!(
    m5_fault_state_stage_restart,
    "m5_fault/state_stage/restart",
    StateStage,
    Restart
);
named_checkpoint_fault_case!(
    m5_fault_sink_pre_commit_io,
    "m5_fault/sink_pre_commit/io",
    SinkPreCommit,
    Io
);
named_checkpoint_fault_case!(
    m5_fault_sink_pre_commit_panic,
    "m5_fault/sink_pre_commit/panic",
    SinkPreCommit,
    Panic
);
named_checkpoint_fault_case!(
    m5_fault_sink_pre_commit_cancel,
    "m5_fault/sink_pre_commit/cancel",
    SinkPreCommit,
    Cancel
);
named_checkpoint_fault_case!(
    m5_fault_sink_pre_commit_restart,
    "m5_fault/sink_pre_commit/restart",
    SinkPreCommit,
    Restart
);
named_checkpoint_fault_case!(
    m5_fault_manifest_write_io,
    "m5_fault/manifest_write/io",
    ManifestWrite,
    Io
);
named_checkpoint_fault_case!(
    m5_fault_manifest_write_panic,
    "m5_fault/manifest_write/panic",
    ManifestWrite,
    Panic
);
named_checkpoint_fault_case!(
    m5_fault_manifest_write_cancel,
    "m5_fault/manifest_write/cancel",
    ManifestWrite,
    Cancel
);
named_checkpoint_fault_case!(
    m5_fault_manifest_write_restart,
    "m5_fault/manifest_write/restart",
    ManifestWrite,
    Restart
);
named_checkpoint_fault_case!(
    m5_fault_manifest_rename_io,
    "m5_fault/manifest_rename/io",
    ManifestRename,
    Io
);
named_checkpoint_fault_case!(
    m5_fault_manifest_rename_panic,
    "m5_fault/manifest_rename/panic",
    ManifestRename,
    Panic
);
named_checkpoint_fault_case!(
    m5_fault_manifest_rename_cancel,
    "m5_fault/manifest_rename/cancel",
    ManifestRename,
    Cancel
);
named_checkpoint_fault_case!(
    m5_fault_manifest_rename_restart,
    "m5_fault/manifest_rename/restart",
    ManifestRename,
    Restart
);
named_checkpoint_fault_case!(
    m5_fault_manifest_parent_sync_io,
    "m5_fault/manifest_parent_sync/io",
    ManifestParentSync,
    Io
);
named_checkpoint_fault_case!(
    m5_fault_manifest_parent_sync_panic,
    "m5_fault/manifest_parent_sync/panic",
    ManifestParentSync,
    Panic
);
named_checkpoint_fault_case!(
    m5_fault_manifest_parent_sync_cancel,
    "m5_fault/manifest_parent_sync/cancel",
    ManifestParentSync,
    Cancel
);
named_checkpoint_fault_case!(
    m5_fault_manifest_parent_sync_restart,
    "m5_fault/manifest_parent_sync/restart",
    ManifestParentSync,
    Restart
);
named_checkpoint_fault_case!(
    m5_fault_partial_sink_commit_io,
    "m5_fault/partial_sink_commit/io",
    PartialSinkCommit,
    Io
);
named_checkpoint_fault_case!(
    m5_fault_partial_sink_commit_panic,
    "m5_fault/partial_sink_commit/panic",
    PartialSinkCommit,
    Panic
);
named_checkpoint_fault_case!(
    m5_fault_partial_sink_commit_cancel,
    "m5_fault/partial_sink_commit/cancel",
    PartialSinkCommit,
    Cancel
);
named_checkpoint_fault_case!(
    m5_fault_partial_sink_commit_restart,
    "m5_fault/partial_sink_commit/restart",
    PartialSinkCommit,
    Restart
);
named_checkpoint_fault_case!(
    m5_fault_completed_commit_io,
    "m5_fault/completed_commit/io",
    CompletedCommit,
    Io
);
named_checkpoint_fault_case!(
    m5_fault_completed_commit_panic,
    "m5_fault/completed_commit/panic",
    CompletedCommit,
    Panic
);
named_checkpoint_fault_case!(
    m5_fault_completed_commit_cancel,
    "m5_fault/completed_commit/cancel",
    CompletedCommit,
    Cancel
);
named_checkpoint_fault_case!(
    m5_fault_completed_commit_restart,
    "m5_fault/completed_commit/restart",
    CompletedCommit,
    Restart
);
named_checkpoint_fault_case!(
    m5_fault_retention_io,
    "m5_fault/retention/io",
    Retention,
    Io
);
named_checkpoint_fault_case!(
    m5_fault_retention_panic,
    "m5_fault/retention/panic",
    Retention,
    Panic
);
named_checkpoint_fault_case!(
    m5_fault_retention_cancel,
    "m5_fault/retention/cancel",
    Retention,
    Cancel
);
named_checkpoint_fault_case!(
    m5_fault_retention_restart,
    "m5_fault/retention/restart",
    Retention,
    Restart
);
named_checkpoint_fault_case!(
    m5_fault_compaction_io,
    "m5_fault/compaction/io",
    Compaction,
    Io
);
named_checkpoint_fault_case!(
    m5_fault_compaction_panic,
    "m5_fault/compaction/panic",
    Compaction,
    Panic
);
named_checkpoint_fault_case!(
    m5_fault_compaction_cancel,
    "m5_fault/compaction/cancel",
    Compaction,
    Cancel
);
named_checkpoint_fault_case!(
    m5_fault_compaction_restart,
    "m5_fault/compaction/restart",
    Compaction,
    Restart
);

#[tokio::test]
async fn checkpoint_matrix_sink_abort_cleans_partial_prepared_write_failure() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("sink-a");
    let mut sink = CheckpointMatrixSink {
        sink_id: "sink-a",
        root,
        epoch: Some(Epoch::INITIAL),
        pending: vec!["pending".into()],
        prepared_write: None,
        written_records: Arc::new(AtomicUsize::new(0)),
        closed: Arc::new(AtomicUsize::new(0)),
        write_delay: Duration::ZERO,
        lifecycle: Arc::new(CheckpointMatrixOutputProbe::default()),
    };
    TransactionalStreamSink::open(&mut sink).await.unwrap();
    let prepared_path = sink.prepared_path(Epoch::INITIAL);
    let write_path = prepared_path.clone();
    sink.prepared_write = Some(tokio::spawn(async move {
        tokio::fs::write(write_path, b"partial").await.unwrap();
        Err(CalcFlowError::Internal {
            message: "injected prepared write failure".into(),
        })
    }));
    let error = TransactionalStreamSink::abort(&mut sink, Epoch::INITIAL, None)
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        CalcFlowError::Internal { message } if message == "injected prepared write failure"
    ));
    assert!(!tokio::fs::try_exists(&prepared_path).await.unwrap());
    assert!(sink.prepared_write.is_none());
    assert!(sink.pending.is_empty());
    assert_eq!(sink.epoch, None);
    assert_eq!(
        sink.lifecycle.transactional_aborts.load(Ordering::SeqCst),
        1
    );
}

#[tokio::test]
async fn checkpoint_matrix_sink_abort_waits_for_cancelled_prepared_write() {
    assert_checkpoint_matrix_prepared_write_settles(true).await;
}

#[tokio::test]
async fn checkpoint_matrix_sink_close_waits_for_cancelled_prepared_write() {
    assert_checkpoint_matrix_prepared_write_settles(false).await;
}

async fn assert_checkpoint_matrix_prepared_write_settles(abort: bool) {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("sink-a");
    let mut sink = CheckpointMatrixSink {
        sink_id: "sink-a",
        root: root.clone(),
        epoch: None,
        pending: Vec::new(),
        prepared_write: None,
        written_records: Arc::new(AtomicUsize::new(0)),
        closed: Arc::new(AtomicUsize::new(0)),
        write_delay: Duration::ZERO,
        lifecycle: Arc::new(CheckpointMatrixOutputProbe::default()),
    };
    TransactionalStreamSink::open(&mut sink).await.unwrap();
    TransactionalStreamSink::begin_epoch(&mut sink, Epoch::INITIAL)
        .await
        .unwrap();
    let prepared_path = sink.prepared_path(Epoch::INITIAL);
    let write_path = prepared_path.clone();
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let write_started = Arc::clone(&started);
    let write_release = Arc::clone(&release);
    sink.prepared_write = Some(tokio::spawn(async move {
        write_started.notify_one();
        write_release.notified().await;
        tokio::fs::write(write_path, br#"{"records":["pending"]}"#)
            .await
            .unwrap();
        Ok(())
    }));
    started.notified().await;
    {
        let pending_write = sink.prepared_write.as_mut().unwrap();
        tokio::select! {
            biased;
            result = pending_write => panic!("prepared write completed before release: {result:?}"),
            () = tokio::task::yield_now() => {}
        }
    }
    let mut settle = Box::pin(async {
        if abort {
            TransactionalStreamSink::abort(&mut sink, Epoch::INITIAL, None).await
        } else {
            TransactionalStreamSink::close(&mut sink).await
        }
    });
    tokio::select! {
        biased;
        result = &mut settle => panic!("sink settled before its prepared write: {result:?}"),
        () = tokio::time::sleep(Duration::from_millis(20)) => {}
    }
    release.notify_one();
    tokio::time::timeout(Duration::from_secs(2), settle)
        .await
        .expect("sink did not settle its prepared write")
        .unwrap();
    assert!(sink.prepared_write.is_none());
    assert_eq!(tokio::fs::try_exists(&prepared_path).await.unwrap(), !abort);
    assert_eq!(
        sink.lifecycle.transactional_aborts.load(Ordering::SeqCst),
        usize::from(abort)
    );
    assert_eq!(sink.closed.load(Ordering::SeqCst), usize::from(!abort));
}

#[tokio::test]
async fn checkpoint_matrix_sink_commits_bounded_epoch_files() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("sink-a");
    let mut sink = CheckpointMatrixSink {
        sink_id: "sink-a",
        root: root.clone(),
        epoch: None,
        pending: Vec::new(),
        prepared_write: None,
        written_records: Arc::new(AtomicUsize::new(0)),
        closed: Arc::new(AtomicUsize::new(0)),
        write_delay: Duration::ZERO,
        lifecycle: Arc::new(CheckpointMatrixOutputProbe::default()),
    };
    TransactionalStreamSink::open(&mut sink).await.unwrap();
    let epochs = [Epoch::INITIAL, Epoch::INITIAL.next().unwrap()];
    for (epoch, record) in epochs.into_iter().zip(["first", "second"]) {
        TransactionalStreamSink::begin_epoch(&mut sink, epoch)
            .await
            .unwrap();
        sink.pending.push(record.into());
        let state = TransactionalStreamSink::pre_commit(&mut sink, epoch)
            .await
            .unwrap();
        TransactionalStreamSink::commit(&mut sink, epoch, &state)
            .await
            .unwrap();
    }

    assert!(!root.join("visible.json").exists());
    assert!(root.join("visible-00000000000000000001.json").exists());
    assert!(root.join("visible-00000000000000000002.json").exists());
    assert_eq!(
        read_checkpoint_matrix_visible(directory.path()).await["sink-a"],
        ["first", "second"]
    );
}
