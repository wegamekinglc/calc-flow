use std::{
    collections::{BTreeMap, VecDeque},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use datafusion::arrow::{
    array::{Array, Float64Array, StringArray, TimestampMicrosecondArray},
    datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit},
    record_batch::RecordBatch,
};
use parking_lot::Mutex;
use tokio::sync::Notify;

use crate::{
    AggregateFunction, Batch, BatchMetadata, ComponentKind, Cursor, Epoch, EventTime, JobOutcome,
    JobState, JobStatus, JsonMap, ManagedCheckpointRuntime, NativeWatermarkCapability,
    PipelineBuilder, ReplayPositioning, Result, SinkBinding, SourceBinding, SourceBoundedness,
    SourceCapabilities, SourceDeliveryCapability, SourceEvent, SourceSchema, StateBudget,
    StreamRequirements, StreamRuntimeConfig, StreamSink, StreamSource, StreamingJob,
    StreamingRunner, TerminalCause, UdfRegistry, WatermarkPolicy, WindowAggregateOperator,
    WindowSpec,
};

tokio::task_local! {
    pub(crate) static WINDOW_SHARD_WORK: Arc<[AtomicUsize; 4]>;
    pub(crate) static WINDOW_ROUTE_PROBE: Arc<WindowRouteProbe>;
    pub(crate) static WINDOW_MORSEL_WIDTH: MorselWidthProbe;
}

const KEYS: usize = 64;
const PILOT_ROWS: usize = 262_144;
const MANAGED_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Default)]
pub(crate) struct WindowRouteProbe {
    pub(crate) tile_comparisons: AtomicUsize,
    pub(crate) hashes: AtomicUsize,
    pub(crate) records: Mutex<Vec<RouteObservation>>,
}

pub(crate) struct MorselWidthProbe {
    pub(crate) available: usize,
    pub(crate) configured: Arc<AtomicUsize>,
}

pub(crate) struct RouteObservation {
    pub(crate) hashes: usize,
    pub(crate) ordinals: [Vec<usize>; 4],
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        Field::new("entity", DataType::Utf8, true),
        Field::new("value", DataType::Float64, true),
    ]))
}

fn record(rows: impl IntoIterator<Item = (Option<i64>, usize, Option<f64>)>) -> RecordBatch {
    let (mut times, mut keys, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for (time, key, value) in rows {
        times.push(time);
        keys.push(format!("K{key:03}"));
        values.push(value);
    }
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(TimestampMicrosecondArray::from(times)),
            Arc::new(StringArray::from_iter_values(keys.iter())),
            Arc::new(Float64Array::from(values)),
        ],
    )
    .unwrap()
}

fn data(sequence: u64, records: Vec<RecordBatch>) -> SourceEvent {
    SourceEvent::Data {
        batch: Batch::table(
            records,
            BatchMetadata::new("source", sequence, JsonMap::new()).unwrap(),
        )
        .unwrap(),
        cursor: Cursor::unbound(sequence.to_be_bytes().to_vec(), JsonMap::new()).unwrap(),
    }
}

fn watermark(micros: i64) -> SourceEvent {
    SourceEvent::Watermark(EventTime::from_micros(micros))
}

struct Source {
    events: VecDeque<SourceEvent>,
    first_delivery: Option<Arc<Notify>>,
}

#[async_trait]
impl StreamSource for Source {
    fn boundedness(&self) -> SourceBoundedness {
        SourceBoundedness::Bounded
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::Unsupported,
            delivery: SourceDeliveryCapability::Lossless,
            max_batch_rows: PILOT_ROWS,
            max_batch_bytes: 32 << 20,
            schema: SourceSchema::Exact(schema()),
            native_watermarks: NativeWatermarkCapability::EmitsNative,
        }
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        assert!(cursor.is_none());
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        let event = self.events.pop_front();
        if matches!(&event, Some(SourceEvent::Data { batch, .. }) if batch.metadata().sequence() == 1)
            && let Some(first_delivery) = self.first_delivery.take()
        {
            first_delivery.notified().await;
        }
        Ok(event)
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

#[derive(Debug, PartialEq)]
struct Delivery {
    metadata: BatchMetadata,
    records: Vec<RecordBatch>,
}

struct Sink {
    output: Arc<Mutex<Vec<Delivery>>>,
    first_delivery: Arc<Notify>,
}

#[async_trait]
impl StreamSink for Sink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        let mut output = self.output.lock();
        output.push(Delivery {
            metadata: batch.metadata().clone(),
            records: batch.table_payload()?.batches().to_vec(),
        });
        if output.len() == 1 {
            self.first_delivery.notify_one();
        }
        Ok(())
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

async fn run_window(
    events: impl Into<VecDeque<SourceEvent>>,
    max_state_rows: u64,
    worker_rows: Option<Arc<[AtomicUsize; 4]>>,
) -> (JobOutcome, JobStatus, Vec<Delivery>) {
    run_window_with_pilot(events, max_state_rows, worker_rows, false).await
}

async fn run_window_with_pilot(
    events: impl Into<VecDeque<SourceEvent>>,
    max_state_rows: u64,
    worker_rows: Option<Arc<[AtomicUsize; 4]>>,
    pilot: bool,
) -> (JobOutcome, JobStatus, Vec<Delivery>) {
    let plan = window_plan(max_state_rows);
    let source_id = plan.source_binding_ids()[0].to_owned();
    let output_id = plan.sink_binding_ids()[0].to_owned();
    let output = Arc::new(Mutex::new(Vec::new()));
    let first_delivery = Arc::new(Notify::new());
    let source = Source {
        events: events.into(),
        first_delivery: Some(first_delivery.clone()),
    };
    let sink = Sink {
        output: output.clone(),
        first_delivery,
    };
    let runner = StreamingRunner::without_checkpoints(
        plan,
        BTreeMap::from([(source_id, SourceBinding::new(source))]),
        BTreeMap::from([(
            output_id,
            vec![SinkBinding::ordinary("sink", sink).unwrap()],
        )]),
    )
    .unwrap();
    let runner = if pilot {
        runner.with_window_key_sharding().unwrap()
    } else {
        runner
    };
    let start = runner.start();
    let job = match worker_rows {
        Some(rows) => WINDOW_SHARD_WORK.scope(rows, start).await,
        None => start.await,
    }
    .unwrap();
    let outcome = tokio::time::timeout(Duration::from_secs(5), job.wait())
        .await
        .expect("window job settled");
    let deliveries = std::mem::take(&mut *output.lock());
    (outcome, job.status(), deliveries)
}

fn window_plan(max_state_rows: u64) -> crate::StreamExecutionPlan {
    let spec = WindowSpec::tumbling("ts", Duration::from_micros(10))
        .unwrap()
        .group_by(["entity"])
        .unwrap()
        .aggregate(AggregateFunction::Sum, "value", "total")
        .unwrap();
    let mut window = WindowAggregateOperator::new("window", schema(), spec).unwrap();
    window
        .set_state_budget(StateBudget::new(max_state_rows, 1 << 20).unwrap())
        .unwrap();
    PipelineBuilder::new("window-sharding")
        .unwrap()
        .add_node("window", window)
        .unwrap()
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
        )
        .unwrap()
}

fn groups(time: i64) -> RecordBatch {
    record((0..KEYS).map(|key| (Some(time), key, Some(1.0))))
}

fn pilot_record(start: i64, end: i64, fragmented: bool) -> RecordBatch {
    let names: [String; KEYS] = std::array::from_fn(|key| format!("K{key:03}"));
    let times = TimestampMicrosecondArray::from_iter_values(
        (0..PILOT_ROWS).map(|row| if row < PILOT_ROWS / 2 { start } else { end }),
    );
    let keys = StringArray::from_iter_values((0..PILOT_ROWS).map(|row| {
        let shift = usize::from(fragmented && !(row / 512).is_multiple_of(2));
        names[(row + shift) % KEYS].as_str()
    }));
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(times),
            Arc::new(keys),
            Arc::new(Float64Array::from_value(1.0, PILOT_ROWS)),
        ],
    )
    .unwrap()
}

struct ManagedSource {
    remaining: VecDeque<SourceEvent>,
    cut: Option<Arc<Notify>>,
}

#[async_trait]
impl StreamSource for ManagedSource {
    fn boundedness(&self) -> SourceBoundedness {
        SourceBoundedness::Bounded
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
            delivery: SourceDeliveryCapability::Lossless,
            max_batch_rows: PILOT_ROWS,
            max_batch_bytes: 32 << 20,
            schema: SourceSchema::Exact(schema()),
            native_watermarks: NativeWatermarkCapability::NeverEmits,
        }
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        if let Some(cursor) = cursor {
            let offset = u64::from_be_bytes(cursor.order().try_into().unwrap());
            drop(self.remaining.drain(..usize::try_from(offset).unwrap()));
        }
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if let Some(event) = self.remaining.pop_front() {
            return Ok(Some(event));
        }
        if let Some(cut) = &self.cut {
            cut.notify_one();
            return std::future::pending().await;
        }
        Ok(None)
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

async fn start_managed_window(
    root: &Path,
    events: &[SourceEvent],
    cut: Option<Arc<Notify>>,
    work: Option<Arc<[AtomicUsize; 4]>>,
    output: Arc<Mutex<Vec<Delivery>>>,
) -> StreamingJob {
    let plan = window_plan(3 * KEYS as u64);
    let source_id = plan.source_binding_ids()[0].to_owned();
    let output_id = plan.sink_binding_ids()[0].to_owned();
    let source = SourceBinding::new(ManagedSource {
        remaining: events.iter().cloned().collect(),
        cut,
    })
    .with_watermark_policy(WatermarkPolicy::BoundedOutOfOrderness {
        event_time_column: "ts".into(),
        max_out_of_orderness: Duration::from_micros(1),
        emit_interval: Duration::ZERO,
        idle_timeout: None,
    });
    let sink = Sink {
        output,
        first_delivery: Arc::new(Notify::new()),
    };
    let runner = StreamingRunner::new(
        plan,
        BTreeMap::from([(source_id, source)]),
        BTreeMap::from([(
            output_id,
            vec![SinkBinding::ordinary("sink", sink).unwrap()],
        )]),
        ManagedCheckpointRuntime::new(root).unwrap(),
    )
    .unwrap()
    .with_runtime_config(StreamRuntimeConfig {
        checkpoint_interval: Duration::from_hours(1),
        ..StreamRuntimeConfig::default()
    })
    .unwrap();
    let start = async {
        match work {
            Some(work) => {
                WINDOW_SHARD_WORK
                    .scope(work, runner.with_window_key_sharding().unwrap().start())
                    .await
            }
            None => runner.start().await,
        }
    };
    tokio::time::timeout(MANAGED_TIMEOUT, start)
        .await
        .unwrap()
        .unwrap()
}

async fn commit_window_cut(job: &StreamingJob, cut: &Notify, expected_epoch: Epoch) {
    tokio::time::timeout(MANAGED_TIMEOUT, cut.notified())
        .await
        .unwrap();
    assert_eq!(
        tokio::time::timeout(MANAGED_TIMEOUT, job.trigger_checkpoint())
            .await
            .unwrap()
            .unwrap(),
        expected_epoch,
    );
    let cancelled = tokio::time::timeout(MANAGED_TIMEOUT, job.cancel())
        .await
        .unwrap();
    assert_eq!(cancelled.state, JobState::Cancelled);
    assert_eq!(cancelled.completed_epoch, Some(expected_epoch));
}

async fn assert_canonical_window_cut(root: &Path, epoch: Epoch, offset: u64) {
    let path = root
        .join("manifests/lineage/manifests")
        .join(format!("epoch-{}.json", epoch.as_u64()));
    let manifest: serde_json::Value =
        serde_json::from_slice(&tokio::fs::read(path).await.unwrap()).unwrap();
    assert_eq!(manifest["format_version"], 4);
    assert_eq!(manifest["operators"].as_object().unwrap().len(), 1);
    let window = &manifest["operators"]["window"];
    assert_eq!(window["kind"], "opaque");
    assert_eq!(window["inline_metadata"]["state_layout_version"], 2);
    let source = manifest["sources"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap();
    assert_eq!(source["next_sequence"], offset);
}

fn compensated_pilot_record(after_cut: bool) -> RecordBatch {
    let (start, end) = if after_cut { (11, 21) } else { (1, 11) };
    let reference = pilot_record(start, end, false);
    let values = (0..PILOT_ROWS).map(|row| compensated_pilot_value(row, after_cut));
    let mut columns = reference.columns().to_vec();
    columns[2] = Arc::new(Float64Array::from_iter_values(values));
    RecordBatch::try_new(reference.schema(), columns).unwrap()
}

fn compensated_pilot_value(row: usize, after_cut: bool) -> f64 {
    if after_cut {
        if row < KEYS {
            -1e16
        } else if row < PILOT_ROWS / 2 {
            0.0
        } else {
            1.0
        }
    } else if (PILOT_ROWS / 2..PILOT_ROWS / 2 + KEYS).contains(&row) {
        1e16
    } else {
        1.0
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_managed_window_sharding_restores_canonical_cut() {
    let fragmented = record([(Some(31), 0, Some(1.0)), (Some(31), 1, Some(2.0))]);
    let mut columns = fragmented.columns().to_vec();
    columns[1] = Arc::new(StringArray::from(vec![None, Some("K001")]));
    let events = [
        data(1, vec![compensated_pilot_record(false)]),
        data(2, vec![compensated_pilot_record(true)]),
        data(
            3,
            vec![RecordBatch::try_new(fragmented.schema(), columns).unwrap()],
        ),
        data(4, vec![groups(32)]),
    ];
    let directory = tempfile::tempdir().unwrap();
    let output = Arc::new(Mutex::new(Vec::new()));
    let work = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let cut = Arc::new(Notify::new());
    let first = start_managed_window(
        directory.path(),
        &events[..1],
        Some(cut.clone()),
        Some(work.clone()),
        output.clone(),
    )
    .await;
    commit_window_cut(&first, &cut, Epoch::INITIAL).await;
    drop(first);
    assert!(work.iter().all(|lane| lane.load(Ordering::SeqCst) > 0));
    assert_canonical_window_cut(directory.path(), Epoch::INITIAL, 1).await;

    let work = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let cut = Arc::new(Notify::new());
    let resumed = start_managed_window(
        directory.path(),
        &events[..3],
        Some(cut.clone()),
        Some(work.clone()),
        output.clone(),
    )
    .await;
    let second_epoch = Epoch::INITIAL.next().unwrap();
    commit_window_cut(&resumed, &cut, second_epoch).await;
    drop(resumed);
    assert!(work.iter().all(|lane| lane.load(Ordering::SeqCst) > 0));
    assert_canonical_window_cut(directory.path(), second_epoch, 3).await;

    let tail = start_managed_window(directory.path(), &events, None, None, output.clone()).await;
    assert_eq!(
        tokio::time::timeout(MANAGED_TIMEOUT, tail.wait())
            .await
            .unwrap()
            .state,
        JobState::Completed
    );
    let reference_root = tempfile::tempdir().unwrap();
    let reference_output = Arc::new(Mutex::new(Vec::new()));
    let reference = start_managed_window(
        reference_root.path(),
        &events,
        None,
        None,
        reference_output.clone(),
    )
    .await;
    assert_eq!(
        tokio::time::timeout(MANAGED_TIMEOUT, reference.wait())
            .await
            .unwrap()
            .state,
        JobState::Completed
    );
    assert_eq!(*output.lock(), *reference_output.lock());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_window_sharding_pilot_demotes_with_live_state_and_preserves_progress() {
    let events = [
        data(0, vec![pilot_record(1, 11, false)]),
        watermark(10),
        SourceEvent::Idle,
        data(
            1,
            vec![record([
                (Some(9), 0, Some(99.0)),
                (None, 0, Some(99.0)),
                (Some(12), 0, Some(2.0)),
            ])],
        ),
        watermark(20),
        data(2, vec![pilot_record(21, 21, false)]),
    ];
    let work = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let (reference, reference_status, expected) =
        run_window(events.clone(), 3 * KEYS as u64, None).await;
    let (candidate, status, actual) =
        run_window_with_pilot(events, 3 * KEYS as u64, Some(work.clone()), true).await;
    assert_eq!(reference.state, JobState::Completed);
    assert_eq!(candidate, reference);
    assert_eq!(actual, expected);
    assert_eq!(actual.len(), 3);
    assert_eq!(status.watermark, reference_status.watermark);
    assert_eq!(status.task_count, reference_status.task_count);
    assert!(
        status
            .operators
            .keys()
            .eq(reference_status.operators.keys())
    );
    let metrics = &status.operators["window"];
    let reference_metrics = &reference_status.operators["window"];
    assert!(metrics.ended);
    assert_eq!(metrics.input_batches, reference_metrics.input_batches);
    assert_eq!(metrics.input_rows, reference_metrics.input_rows);
    assert_eq!(metrics.late_rows, 1);
    assert_eq!(metrics.null_event_time_rows, 1);
    assert_eq!(metrics.fanned_out_batches, 3);
    let rows = work.each_ref().map(|count| count.load(Ordering::SeqCst));
    assert!(rows.iter().all(|&count| count > 0));
    assert_eq!(
        rows.iter().sum::<usize>(),
        PILOT_ROWS,
        "only the first data may shard"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_window_sharding_pilot_keeps_initial_fragmented_data_serial() {
    let events = [
        data(0, vec![pilot_record(1, 1, true)]),
        watermark(10),
        data(1, vec![pilot_record(11, 11, false)]),
    ];
    let work = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let (reference, _, expected) = run_window(events.clone(), 3 * KEYS as u64, None).await;
    let (candidate, _, actual) =
        run_window_with_pilot(events, 3 * KEYS as u64, Some(work.clone()), true).await;
    assert_eq!(reference.state, JobState::Completed);
    assert_eq!(candidate, reference);
    assert_eq!(actual, expected);
    assert_eq!(
        work.each_ref().map(|count| count.load(Ordering::SeqCst)),
        [0; 4]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_window_sharding_pilot_rejects_batch_against_global_live_budget() {
    let next = pilot_record(21, 31, false);
    let times = (0..PILOT_ROWS).map(|row| match row {
        0 => Some(9),
        1 => None,
        row if row < PILOT_ROWS / 2 => Some(21),
        _ => Some(31),
    });
    let mut columns = next.columns().to_vec();
    columns[0] = Arc::new(times.collect::<TimestampMicrosecondArray>());
    let next = RecordBatch::try_new(next.schema(), columns).unwrap();
    let events = [
        data(0, vec![pilot_record(1, 11, false)]),
        watermark(10),
        data(1, vec![next]),
    ];
    let work = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let budget = 2 * KEYS as u64;
    let (reference, _, expected) = run_window(events.clone(), budget, None).await;
    let (candidate, status, actual) =
        run_window_with_pilot(events, budget, Some(work.clone()), true).await;
    assert_eq!(candidate.state, JobState::Failed);
    assert_eq!(candidate.cause, TerminalCause::Failure);
    assert_eq!(candidate.errors.len(), 1, "{:?}", candidate.errors);
    assert_eq!(
        candidate.errors[0].category(),
        reference.errors[0].category()
    );
    assert_eq!(candidate.errors[0].message(), reference.errors[0].message());
    assert_eq!(candidate.errors[0].component_id(), Some("window"));
    assert_eq!(actual, expected);
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0].metadata.sequence(), 0);
    let metrics = &status.operators["window"];
    assert_eq!(metrics.fanned_out_batches, 1);
    assert_eq!(metrics.late_rows, 0);
    assert_eq!(metrics.null_event_time_rows, 0);
    let worker_rows = work.iter().map(|count| count.load(Ordering::SeqCst));
    assert_eq!(worker_rows.sum::<usize>(), 2 * PILOT_ROWS);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn test_window_sharding_pilot_keeps_one_worker_serial() {
    let events = [data(0, vec![pilot_record(1, 1, false)]), watermark(10)];
    let work = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let (reference, _, expected) = run_window(events.clone(), 3 * KEYS as u64, None).await;
    let configured = Arc::new(AtomicUsize::new(0));
    let (candidate, _, actual) = WINDOW_MORSEL_WIDTH
        .scope(
            MorselWidthProbe {
                available: 12,
                configured: configured.clone(),
            },
            run_window_with_pilot(events, 3 * KEYS as u64, Some(work.clone()), true),
        )
        .await;
    assert_eq!(configured.load(Ordering::SeqCst), 12);
    assert_eq!(reference.state, JobState::Completed);
    assert_eq!(candidate, reference);
    assert_eq!(actual, expected);
    assert_eq!(
        work.each_ref().map(|count| count.load(Ordering::SeqCst)),
        [0; 4]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_window_sharding_pilot_caps_the_pipeline_morsel_pool_at_four() {
    let events = [data(0, vec![pilot_record(1, 1, false)]), watermark(10)];
    let configured = Arc::new(AtomicUsize::new(0));
    let base = WINDOW_MORSEL_WIDTH
        .scope(
            MorselWidthProbe {
                available: 12,
                configured: configured.clone(),
            },
            run_window(events.clone(), 3 * KEYS as u64, None),
        )
        .await;
    assert_eq!(base.0.state, JobState::Completed);
    assert_eq!(configured.load(Ordering::SeqCst), 12);

    let work = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let pilot = WINDOW_MORSEL_WIDTH
        .scope(
            MorselWidthProbe {
                available: 12,
                configured: configured.clone(),
            },
            run_window_with_pilot(events, 3 * KEYS as u64, Some(work.clone()), true),
        )
        .await;
    assert_eq!(pilot.0, base.0);
    assert_eq!(pilot.2, base.2);
    assert!(work.iter().all(|rows| rows.load(Ordering::SeqCst) > 0));
    assert_eq!(configured.load(Ordering::SeqCst), 4);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_window_sharding_pilot_declines_a_last_tile_mismatch_before_scanning() {
    const TILE: usize = 512;
    let original = pilot_record(1, 1, false);
    let keys = string_keys(&original);
    let tile_start = PILOT_ROWS - TILE;
    let keys = StringArray::from_iter_values((0..PILOT_ROWS).map(|row| {
        let ordinal = match row {
            row if row == tile_start => row + 1,
            row if row == tile_start + 1 => row - 1,
            row => row,
        };
        keys.value(ordinal)
    }));
    let mut columns = original.columns().to_vec();
    columns[1] = Arc::new(keys);
    let fragmented = RecordBatch::try_new(original.schema(), columns).unwrap();
    let reference = run_window(
        [data(0, vec![original]), watermark(10)],
        3 * KEYS as u64,
        None,
    )
    .await;
    let probe = Arc::new(WindowRouteProbe::default());
    let work = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let pilot = WINDOW_ROUTE_PROBE
        .scope(
            probe.clone(),
            run_window_with_pilot(
                [data(0, vec![fragmented]), watermark(10)],
                3 * KEYS as u64,
                Some(work.clone()),
                true,
            ),
        )
        .await;
    assert_eq!(reference.0.state, JobState::Completed);
    assert_eq!(pilot.0, reference.0);
    assert_eq!(pilot.2, reference.2);
    assert!(work.iter().all(|rows| rows.load(Ordering::SeqCst) == 0));
    assert_eq!(probe.tile_comparisons.load(Ordering::SeqCst), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_key_sharded_window_executes_disjoint_work_and_preserves_logical_messages() {
    let events = [
        data(
            0,
            vec![
                record((0..KEYS).map(|key| (Some(1), key, Some(1e16)))),
                record(
                    (0..KEYS)
                        .flat_map(|key| [(Some(2), key, Some(1.0)), (Some(2), key, Some(-1e16))]),
                ),
            ],
        ),
        watermark(10),
        SourceEvent::Idle,
        data(
            1,
            vec![record(
                [(Some(9), 0, Some(99.0)), (None, 0, Some(99.0))]
                    .into_iter()
                    .chain((0..126).map(|_| (Some(12), 0, Some(1.0)))),
            )],
        ),
        watermark(20),
        data(2, vec![groups(25)]),
    ];
    let work = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let (reference, reference_status, expected) =
        run_window(events.clone(), 2 * KEYS as u64, None).await;
    let (candidate, status, actual) = run_window(events, 2 * KEYS as u64, Some(work.clone())).await;
    assert_eq!(
        reference.state,
        JobState::Completed,
        "{:?}",
        reference.errors
    );
    assert_eq!(candidate, reference);
    assert_eq!(candidate.cause, TerminalCause::NaturalEnd);
    assert_eq!(candidate.completed_epoch, None);
    assert_eq!(status.watermark, reference_status.watermark);
    assert_eq!(status.task_count, reference_status.task_count);
    assert_eq!(actual, expected);
    assert_eq!(actual.len(), 3);
    for (sequence, (delivery, rows)) in actual.iter().zip([KEYS, 1, KEYS]).enumerate() {
        assert_eq!(delivery.metadata.source(), "window");
        assert_eq!(delivery.metadata.sequence(), sequence as u64);
        assert_eq!(delivery.records.len(), 1);
        let record = &delivery.records[0];
        assert_eq!(record.num_rows(), rows);
        let totals = record
            .column(3)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let expected_total: f64 = if sequence == 1 { 126.0 } else { 1.0 };
        assert!(
            totals
                .iter()
                .all(|value| value.map(f64::to_bits) == Some(expected_total.to_bits()))
        );
    }
    let metrics = &status.operators["window"];
    assert!(metrics.ended);
    assert_eq!(metrics.input_batches, 3);
    assert_eq!(metrics.fanned_out_batches, 3);
    assert_eq!(metrics.late_rows, 1);
    assert_eq!(metrics.late_affected_batches, 1);
    assert_eq!(metrics.null_event_time_rows, 1);
    assert_eq!(metrics.null_event_time_batches, 1);
    let rows = std::array::from_fn::<_, 4, _>(|index| work[index].load(Ordering::SeqCst));
    assert!(
        rows.iter().all(|&rows| rows > 0),
        "window shard worker rows: {rows:?}"
    );
    assert_eq!(rows.iter().sum::<usize>(), 4 * KEYS);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_key_sharded_window_rejects_global_budget_before_emitting_or_recording_late_rows() {
    let events = [
        data(0, vec![record([(Some(1), 0, Some(1.0))])]),
        watermark(10),
        data(
            1,
            vec![
                record([(Some(9), 0, Some(99.0)), (None, 0, Some(99.0))]),
                groups(18),
            ],
        ),
        watermark(20),
    ];
    let work = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let (reference, _, expected) = run_window(events.clone(), 16, None).await;
    let (candidate, status, actual) = run_window(events, 16, Some(work)).await;
    assert_eq!(candidate.state, JobState::Failed);
    assert_eq!(candidate.cause, TerminalCause::Failure);
    assert_eq!(candidate.errors.len(), 1, "{:?}", candidate.errors);
    let error = &candidate.errors[0];
    assert_eq!(error.component_kind(), Some(ComponentKind::Operator));
    assert_eq!(error.component_id(), Some("window"));
    assert_eq!(error.category(), reference.errors[0].category());
    assert_eq!(error.message(), reference.errors[0].message());
    assert_eq!(actual, expected);
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0].metadata.sequence(), 0);
    let metrics = &status.operators["window"];
    assert_eq!(metrics.fanned_out_batches, 1);
    assert_eq!(metrics.late_rows, 0);
    assert_eq!(metrics.null_event_time_rows, 0);
}

fn record_with_keys<'a>(keys: impl IntoIterator<Item = Option<&'a str>>) -> RecordBatch {
    let keys = keys.into_iter().collect::<StringArray>();
    let rows = keys.len();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(TimestampMicrosecondArray::from_value(1, rows)),
            Arc::new(keys),
            Arc::new(Float64Array::from_iter_values(
                (0..rows).map(|row| f64::from(u32::try_from(row % 31).unwrap()) / 4.0),
            )),
        ],
    )
    .unwrap()
}

fn string_keys(record: &RecordBatch) -> &StringArray {
    record
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap()
}

fn reference_ordinals(keys: &StringArray) -> [Vec<usize>; 4] {
    let hash = ahash::RandomState::with_seeds(1, 2, 3, 4);
    let mut lanes = std::array::from_fn(|_| Vec::new());
    for (ordinal, key) in keys.iter().enumerate() {
        let lane = usize::from(hash.hash_one(key).to_le_bytes()[0] & 3);
        lanes[lane].push(ordinal);
    }
    lanes
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_key_sharded_window_reuses_exact_repeated_utf8_tiles() {
    const TILE: usize = 512;
    const TAIL: usize = 37;
    let names = (0..KEYS)
        .map(|key| format!("{}-{key}", if key % 2 == 0 { "é" } else { "wide" }))
        .collect::<Vec<_>>();
    let repeated_rows = 5 * TILE + TAIL;
    let repeated = record_with_keys(std::iter::once(Some("leading slice bytes")).chain(
        (0..repeated_rows).map(|row| match row {
            row if row == 3 * TILE + 7 => Some("divergent"),
            row if (row % TILE).is_multiple_of(7) => Some(""),
            row => Some(names[row % KEYS].as_str()),
        }),
    ))
    .slice(1, repeated_rows);
    assert!(string_keys(&repeated).value_offsets()[0] > 0);

    let different_offsets = record_with_keys(
        [Some("AB"), Some("C")]
            .into_iter()
            .cycle()
            .take(TILE)
            .chain([Some("A"), Some("BC")].into_iter().cycle().take(TILE)),
    );
    let keys = string_keys(&different_offsets);
    let split = usize::try_from(keys.value_offsets()[TILE]).unwrap();
    assert_eq!(&keys.value_data()[..split], &keys.value_data()[split..]);
    assert_ne!(
        keys.value_offsets()[1],
        keys.value_offsets()[TILE + 1] - keys.value_offsets()[TILE]
    );

    let nullable =
        record_with_keys((0..3 * TILE).map(|row| [Some("value"), None, Some("")][row % TILE % 3]));
    assert!(string_keys(&nullable).null_count() > 0);
    let records = vec![repeated, different_offsets, nullable];
    let events = [data(0, records.clone()), watermark(10)];
    let (reference, reference_status, expected) =
        run_window(events.clone(), (2 * KEYS) as u64, None).await;
    let work = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let proof = Arc::new(WindowRouteProbe::default());
    let (candidate, status, actual) = WINDOW_ROUTE_PROBE
        .scope(
            proof.clone(),
            run_window(events, (2 * KEYS) as u64, Some(work.clone())),
        )
        .await;
    assert_eq!(
        reference.state,
        JobState::Completed,
        "{:?}",
        reference.errors
    );
    assert_eq!(candidate, reference);
    assert_eq!(actual, expected);
    assert_eq!(status.watermark, reference_status.watermark);
    let metrics = &status.operators["window"];
    let reference_metrics = &reference_status.operators["window"];
    assert_eq!(metrics.input_rows, reference_metrics.input_rows);
    assert_eq!(
        metrics.fanned_out_batches,
        reference_metrics.fanned_out_batches
    );

    let observed = proof.records.lock();
    assert_eq!(observed.len(), records.len());
    for (record, snapshot) in records.iter().zip(observed.iter()) {
        assert_eq!(snapshot.ordinals, reference_ordinals(string_keys(record)));
    }
    for (lane, count) in work.iter().enumerate() {
        let routed = observed
            .iter()
            .map(|record| record.ordinals[lane].len())
            .sum::<usize>();
        assert_eq!(count.load(Ordering::SeqCst), routed);
    }
    assert_eq!(
        observed[1].hashes,
        2 * TILE,
        "equal bytes cannot prove equal row boundaries"
    );
    assert_eq!(
        observed[2].hashes,
        3 * TILE,
        "nullable keys use the scalar router"
    );
    assert_eq!(
        observed[0].hashes,
        3 * TILE + TAIL,
        "reuse only the two proven repeated tiles"
    );
}
