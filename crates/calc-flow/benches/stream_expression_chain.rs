//! Managed Expression-chain delivery and late-fallback startup with generated watermarks.

use std::{
    collections::BTreeMap,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use calc_flow::{
    Batch, BatchKind, BatchMetadata, CalcFlowError, Cursor, Edge, EdgeBudget, Epoch, EventTime,
    ExpressionOperator, JobState, JobStatus, JsonMap, ManagedCheckpointRuntime,
    ManifestIngressState, NativeWatermarkCapability, OperatorIngressManifestEntry, PipelineBuilder,
    Port, PortEndpoint, ReplayPositioning, Result, SinkBinding, SinkDeliveryManifest,
    SourceBinding, SourceBoundedness, SourceCapabilities, SourceDeliveryCapability, SourceEvent,
    SourceSchema, SourceWatermarkManifestState, StreamExecutionPlan, StreamRequirements,
    StreamRuntimeConfig, StreamSink, StreamSource, StreamingJob, StreamingRunner, UdfRegistry,
    WatermarkPolicy, verify_checkpoint,
};
use datafusion::arrow::{
    array::{Int64Array, TimestampMicrosecondArray},
    datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit},
    ipc::writer::StreamWriter,
    record_batch::RecordBatch,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::{Notify, oneshot, watch};

const STAGES: [&str; 6] = [
    "quote_1", "quote_2", "quote_3", "quote_4", "quote_5", "quote_6",
];
const FILTER_STAGE: usize = 2;
const QUOTE_ADJUSTMENT: i64 = 21;
const FILTER_PERIOD: usize = 8;
const TOTAL_ROWS: usize = 262_144;
const SHAPES: [usize; 2] = [64, 4_096];
const TIMEOUT: Duration = Duration::from_secs(120);
const COLD_BATCH_ROWS: usize = 64;
const COLD_CASE: &str = "cold-late-fallback";

#[derive(Clone, Copy)]
enum QuoteTail {
    Computed,
    Ranked,
}

struct Fixture {
    schema: SchemaRef,
    batch_rows: usize,
    batch_bytes: usize,
    events: Arc<[SourceEvent]>,
    expected: Vec<RecordBatch>,
}

impl Fixture {
    fn new(batch_rows: usize, batches: usize) -> Self {
        Self::with_tail(batch_rows, batches, QuoteTail::Computed)
    }

    fn with_tail(batch_rows: usize, batches: usize, tail: QuoteTail) -> Self {
        let schema = Arc::new(Schema::new(vec![
            Field::new("sequence_id", DataType::Int64, false),
            Field::new(
                "quote_time",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("bid_ticks", DataType::Int64, false),
            Field::new("ask_ticks", DataType::Int64, false),
        ]));
        let (events, expected): (Vec<_>, Vec<_>) = (0..batches)
            .map(|index| quote_envelopes(&schema, batch_rows, index, tail))
            .unzip();
        let SourceEvent::Data { batch, .. } = &events[0] else {
            unreachable!("quote fixtures consist of data events");
        };
        let batch_bytes = batch.estimated_bytes().unwrap();
        Self {
            schema,
            batch_rows,
            batch_bytes,
            events: events.into(),
            expected,
        }
    }

    fn batches(&self) -> usize {
        self.events.len()
    }

    fn cut(&self) -> usize {
        self.batches() / 2
    }

    fn assert_arrow(&self, batches: &[Batch], from: usize, through: usize) {
        assert_eq!(batches.len(), through - from);
        for (index, batch) in (from..through).zip(batches) {
            let table = batch.table_payload().unwrap();
            assert_eq!(table.schema(), &self.schema, "schema for envelope {index}");
            assert_eq!(
                table.batches(),
                &self.expected[index..=index],
                "ordered values for envelope {index}"
            );
            assert_eq!(
                batch.metadata(),
                &BatchMetadata::new("input", index as u64, attributes(index)).unwrap(),
                "metadata for envelope {index}"
            );
        }
    }

    fn oracle_sha256(&self) -> String {
        let mut bytes = Vec::new();
        {
            let mut writer = StreamWriter::try_new(&mut bytes, &self.schema).unwrap();
            for record in &self.expected {
                writer.write(record).unwrap();
            }
            writer.finish().unwrap();
        }
        format!("{:x}", Sha256::digest(bytes))
    }
}

fn number(value: usize) -> i64 {
    i64::try_from(value).expect("bounded quote coordinate")
}

fn attributes(index: usize) -> JsonMap {
    BTreeMap::from([("quote_batch".into(), json!(index))])
}

fn quote_envelopes(
    schema: &SchemaRef,
    rows: usize,
    index: usize,
    tail: QuoteTail,
) -> (SourceEvent, RecordBatch) {
    let range = index * rows..(index + 1) * rows;
    let source = quote_record(schema, range.clone(), 0, QuoteTail::Computed);
    let expected = quote_record(
        schema,
        range.filter(|sequence| sequence % FILTER_PERIOD != 0),
        QUOTE_ADJUSTMENT,
        tail,
    );
    let next_offset = u64::try_from(index + 1).unwrap();
    let event = SourceEvent::Data {
        batch: Batch::table(
            vec![source],
            BatchMetadata::new("quote_fixture", 0, attributes(index)).unwrap(),
        )
        .unwrap(),
        cursor: Cursor::unbound(next_offset.to_be_bytes().to_vec(), JsonMap::new()).unwrap(),
    };
    (event, expected)
}

fn quote_record(
    schema: &SchemaRef,
    sequences: impl Iterator<Item = usize>,
    adjustment: i64,
    tail: QuoteTail,
) -> RecordBatch {
    let sequences = sequences.map(number).collect::<Vec<_>>();
    let quote_ticks = || sequences.iter().map(|sequence| 20_000 + sequence % 4_096);
    let bid_ticks = match tail {
        QuoteTail::Computed => {
            Int64Array::from_iter_values(quote_ticks().map(|ticks| ticks + adjustment))
        }
        QuoteTail::Ranked => Int64Array::from_iter_values(
            quote_ticks()
                .enumerate()
                .map(|(index, ticks)| ticks + adjustment - number(index + 1)),
        ),
    };
    RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(Int64Array::from_iter_values(sequences.iter().copied())),
            Arc::new(
                TimestampMicrosecondArray::from_iter_values(sequences.iter().map(|id| id + 2))
                    .with_timezone("UTC"),
            ),
            Arc::new(bid_ticks),
            Arc::new(Int64Array::from_iter_values(
                quote_ticks().map(|ticks| ticks + 100 - adjustment),
            )),
        ],
    )
    .unwrap()
}

fn quote_expression(
    name: &str,
    index: usize,
    fields: &[Field],
    tail: QuoteTail,
) -> Result<ExpressionOperator> {
    let adjustment = index + 1;
    let bid_ticks = if matches!(tail, QuoteTail::Ranked) && adjustment == STAGES.len() {
        format!(
            "bid_ticks + {adjustment} - COALESCE(CAST(ROW_NUMBER() OVER (ORDER BY quote_time) AS BIGINT), CAST(0 AS BIGINT)) AS bid_ticks"
        )
    } else {
        format!("bid_ticks + {adjustment} AS bid_ticks")
    };
    ExpressionOperator::new(
        name,
        "",
        vec![
            "sequence_id".into(),
            "quote_time".into(),
            bid_ticks,
            format!("ask_ticks - {adjustment} AS ask_ticks"),
        ],
        (index == FILTER_STAGE).then(|| format!("sequence_id % {FILTER_PERIOD} <> 0")),
        vec![],
    )?
    .with_ports(
        Port::new("input", BatchKind::Table, true, Some(fields.to_vec()))?,
        Port::new("output", BatchKind::Table, true, Some(fields.to_vec()))?,
    )
}

fn expression_edge(from: &str, to: &str) -> Result<Edge> {
    Ok(Edge::new(
        PortEndpoint::new(from, "output")?,
        PortEndpoint::new(to, "input")?,
    ))
}

fn plan(schema: &Schema, tail: QuoteTail) -> Result<StreamExecutionPlan> {
    let mut graph = PipelineBuilder::new("stream-expression-chain")?;
    let fields = schema
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect::<Vec<_>>();
    for (index, name) in STAGES.iter().copied().enumerate() {
        graph = graph.add_node(
            name,
            Box::new(quote_expression(name, index, &fields, tail)?),
        )?;
        if index > 0 {
            graph = graph.connect(expression_edge(STAGES[index - 1], name)?)?;
        }
    }
    graph.compile_stream(
        &UdfRegistry::new().snapshot(),
        &StreamRequirements::default(),
    )
}

struct ReplaySource {
    events: Arc<[SourceEvent]>,
    capabilities: SourceCapabilities,
    offset: usize,
    through: usize,
    limit: watch::Receiver<usize>,
    ready: Option<oneshot::Sender<usize>>,
}

impl ReplaySource {
    fn new(
        fixture: &Fixture,
        limit: watch::Receiver<usize>,
        ready: oneshot::Sender<usize>,
    ) -> Self {
        Self {
            events: Arc::clone(&fixture.events),
            capabilities: SourceCapabilities {
                replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
                delivery: SourceDeliveryCapability::Lossless,
                max_batch_rows: fixture.batch_rows,
                max_batch_bytes: fixture.batch_bytes,
                schema: SourceSchema::Exact(Arc::clone(&fixture.schema)),
                native_watermarks: NativeWatermarkCapability::NeverEmits,
            },
            offset: 0,
            through: 0,
            limit,
            ready: Some(ready),
        }
    }
}

#[async_trait]
impl StreamSource for ReplaySource {
    fn boundedness(&self) -> SourceBoundedness {
        SourceBoundedness::Bounded
    }

    fn capabilities(&self) -> SourceCapabilities {
        self.capabilities.clone()
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        if let Some(cursor) = cursor {
            let offset = cursor.order().try_into().map(u64::from_be_bytes).ok();
            self.offset = offset
                .and_then(|offset| usize::try_from(offset).ok())
                .filter(|offset| *offset <= self.events.len())
                .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                    message: "quote fixture cursor is outside its replay trace".into(),
                })?;
        }
        self.through = self.offset;
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if let Some(ready) = self.ready.take() {
            let _ = ready.send(self.offset);
        }
        let Some(event) = self.events.get(self.offset) else {
            return Ok(None);
        };
        if self.offset == self.through {
            let offset = self.offset;
            self.through = *self
                .limit
                .wait_for(|limit| *limit > offset)
                .await
                .map_err(|_| CalcFlowError::Internal {
                    message: "quote fixture admission control closed".into(),
                })?;
        }
        self.offset += 1;
        Ok(Some(event.clone()))
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

struct ArrowSink {
    collected: Vec<Batch>,
    cut: usize,
    expected: usize,
    cut_reached: Arc<Notify>,
    last_arrow: Option<oneshot::Sender<Instant>>,
    drained: Option<oneshot::Sender<Vec<Batch>>>,
}

#[async_trait]
impl StreamSink for ArrowSink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.collected.push(batch.clone());
        let delivered = self.collected.len();
        if delivered == self.cut {
            self.cut_reached.notify_one();
        }
        if delivered == self.expected
            && let Some(last_arrow) = self.last_arrow.take()
        {
            let _ = last_arrow.send(Instant::now());
        }
        Ok(())
    }

    async fn close(&mut self) -> Result<()> {
        if let Some(drained) = self.drained.take() {
            let _ = drained.send(std::mem::take(&mut self.collected));
        }
        Ok(())
    }
}

struct ValidatingArrowSink {
    inner: ArrowSink,
    expected: RecordBatch,
    metadata: BatchMetadata,
}

#[async_trait]
impl StreamSink for ValidatingArrowSink {
    async fn open(&mut self) -> Result<()> {
        self.inner.open().await
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        let table = batch.table_payload()?;
        assert_eq!(table.schema(), &self.expected.schema());
        assert_eq!(table.batches(), std::slice::from_ref(&self.expected));
        assert_eq!(batch.metadata(), &self.metadata);
        self.inner.write(batch).await
    }

    async fn close(&mut self) -> Result<()> {
        self.inner.close().await
    }
}

struct Run {
    job: StreamingJob,
    limit: watch::Sender<usize>,
    cut_reached: Arc<Notify>,
    last_arrow: oneshot::Receiver<Instant>,
    drained: oneshot::Receiver<Vec<Batch>>,
}

fn quote_source(
    fixture: &Fixture,
    released: watch::Receiver<usize>,
    ready: oneshot::Sender<usize>,
) -> SourceBinding {
    SourceBinding::new(ReplaySource::new(fixture, released, ready)).with_watermark_policy(
        WatermarkPolicy::BoundedOutOfOrderness {
            event_time_column: "quote_time".into(),
            max_out_of_orderness: Duration::from_micros(1),
            emit_interval: Duration::ZERO,
            idle_timeout: None,
        },
    )
}

fn prepare_runner(
    root: &Path,
    fixture: &Fixture,
    plan: StreamExecutionPlan,
    source: SourceBinding,
    sink: impl StreamSink + 'static,
) -> StreamingRunner {
    let config = StreamRuntimeConfig {
        checkpoint_interval: Duration::from_secs(86_400),
        checkpoint_timeout: Duration::from_secs(25),
        edge_budget: EdgeBudget::new(fixture.batch_rows * 4, fixture.batch_bytes * 4).unwrap(),
        ..StreamRuntimeConfig::default()
    };
    StreamingRunner::new(
        plan,
        BTreeMap::from([("input".into(), source)]),
        BTreeMap::from([(
            "output".into(),
            vec![SinkBinding::ordinary("sink", sink).unwrap()],
        )]),
        ManagedCheckpointRuntime::new(root).unwrap(),
    )
    .unwrap()
    .with_runtime_config(config)
    .unwrap()
}

async fn start(root: &Path, fixture: &Fixture, from: usize) -> Run {
    let (limit, released) = watch::channel(from);
    let (ready, started) = oneshot::channel();
    let source = quote_source(fixture, released, ready);
    let (last_arrow, last) = oneshot::channel();
    let (drained, output) = oneshot::channel();
    let cut_reached = Arc::new(Notify::new());
    let expected = fixture.batches() - from;
    let sink = ArrowSink {
        collected: Vec::with_capacity(expected),
        cut: fixture.cut(),
        expected,
        cut_reached: Arc::clone(&cut_reached),
        last_arrow: Some(last_arrow),
        drained: Some(drained),
    };
    let plan = plan(&fixture.schema, QuoteTail::Computed).unwrap();
    let job = prepare_runner(root, fixture, plan, source, sink)
        .start()
        .await
        .unwrap();

    assert_eq!(
        started.await.expect("quote source reached first poll"),
        from
    );
    Run {
        job,
        limit,
        cut_reached,
        last_arrow: last,
        drained: output,
    }
}

async fn checkpoint(run: &Run, cut: usize) -> (Epoch, Duration) {
    run.limit.send_replace(cut);
    run.cut_reached.notified().await;
    let started = Instant::now();
    let epoch = run.job.trigger_checkpoint().await.unwrap();
    (epoch, started.elapsed())
}

async fn terminal(job: &StreamingJob, fixture: &Fixture, from: usize) -> (Epoch, Value) {
    let outcome = job.wait().await;
    assert_eq!(outcome.state, JobState::Completed, "{outcome:?}");
    assert!(outcome.errors.is_empty());
    let epoch = outcome.completed_epoch.expect("terminal v4 checkpoint");
    (epoch, status_evidence(&job.status(), fixture, from, epoch))
}

fn status_evidence(status: &JobStatus, fixture: &Fixture, from: usize, epoch: Epoch) -> Value {
    let batches = (fixture.batches() - from) as u64;
    let source_rows = batches * fixture.batch_rows as u64;
    let output_rows = source_rows - source_rows / FILTER_PERIOD as u64;
    assert_eq!(status.checkpoint.last_completed_epoch, Some(epoch));
    assert_eq!(status.task_errors, 0);
    assert!(!status.metrics_overflowed);
    assert_eq!(status.sources.len(), 1);
    let source = &status.sources["input"];
    assert_eq!(source.data_batches, batches);
    assert_eq!(source.data_rows, source_rows);
    assert_eq!(source.errors, 0);
    assert!(source.ended);
    assert_eq!(status.sinks.len(), 1);
    let sink = &status.sinks["sink"];
    assert_eq!(sink.delivered_batches, batches);
    assert_eq!(sink.delivered_rows, output_rows);
    assert_eq!(sink.errors, 0);
    assert!(sink.ended);
    assert_eq!(status.operators.len(), STAGES.len());
    for (index, name) in STAGES.iter().enumerate() {
        let operator = &status.operators[*name];
        assert_eq!(operator.input_batches, batches);
        assert_eq!(
            operator.input_rows,
            if index > FILTER_STAGE {
                output_rows
            } else {
                source_rows
            }
        );
        assert_eq!(operator.fanned_out_batches, batches);
        assert_eq!(
            operator.fanned_out_rows,
            if index >= FILTER_STAGE {
                output_rows
            } else {
                source_rows
            }
        );
        assert_eq!(operator.errors, 0);
        assert!(operator.ended);
    }
    let operators = status
        .operators
        .iter()
        .map(|(name, operator)| {
            (
                name.clone(),
                json!({
                    "input_batches": operator.input_batches,
                    "input_rows": operator.input_rows,
                    "output_batches": operator.fanned_out_batches,
                    "output_rows": operator.fanned_out_rows,
                    "ended": operator.ended,
                }),
            )
        })
        .collect::<BTreeMap<_, _>>();
    json!({
        "state": status.state,
        "source_batches": source.data_batches,
        "source_rows": source.data_rows,
        "sink_batches": sink.delivered_batches,
        "sink_rows": sink.delivered_rows,
        "operators": operators,
    })
}

async fn assert_manifest(root: &Path, epoch: Epoch, fixture: &Fixture, offset: usize, ended: bool) {
    let path = root
        .join("manifests/lineage/manifests")
        .join(format!("epoch-{}.json", epoch.as_u64()));
    let manifest: Value = serde_json::from_slice(&tokio::fs::read(path).await.unwrap()).unwrap();
    assert_eq!(manifest["format_version"], 4);
    assert_eq!(manifest["job_kind"], "runner");
    assert_eq!(manifest["epoch"], epoch.as_u64());
    assert_eq!(manifest["sources"].as_object().unwrap().len(), 1);
    let source = &manifest["sources"]["input"];
    assert_eq!(source["next_sequence"], offset);
    assert_eq!(source["ended"], ended);
    assert_eq!(source["cursor"]["order"], format!("{offset:016x}"));
    let watermark = Some(EventTime::from_micros(number(offset * fixture.batch_rows)));
    assert_eq!(
        source["watermark_policy"],
        json!(SourceWatermarkManifestState::BoundedOutOfOrderness {
            observed_max_micros: Some(EventTime::from_micros(
                number(offset * fixture.batch_rows) + 1
            )),
            last_emitted_micros: watermark,
            idle: false,
        })
    );
    let progress = json!({
        "input": OperatorIngressManifestEntry {
            state: if ended { ManifestIngressState::Ended } else { ManifestIngressState::Active },
            watermark,
        }
    });
    assert_eq!(
        manifest["operators"].as_object().unwrap().len(),
        STAGES.len()
    );
    for name in STAGES {
        assert_eq!(manifest["operators"][name]["progress"], progress, "{name}");
    }
    assert_eq!(manifest["sinks"].as_object().unwrap().len(), 1);
    let sink = manifest["sinks"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap();
    assert_eq!(sink["delivery"], json!(SinkDeliveryManifest::Ordinary));
}

async fn assert_latest(root: &Path, epoch: Epoch, terminal: bool) {
    let root = root.to_path_buf();
    let report = tokio::task::spawn_blocking(move || verify_checkpoint(root))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(report["manifest_version"], 4);
    assert_eq!(report["epoch"], epoch.as_u64());
    assert_eq!(report["terminal"], terminal);
}

async fn recover(fixture: &Fixture) -> Value {
    let root = tempfile::tempdir().unwrap();
    let cut = fixture.cut();
    let first = start(root.path(), fixture, 0).await;
    let (saved, _) = checkpoint(&first, cut).await;
    let stop = first.job.cancel().await;
    assert_eq!(stop.state, JobState::Cancelled);
    assert_eq!(stop.completed_epoch, Some(saved));
    fixture.assert_arrow(&first.drained.await.unwrap(), 0, cut);
    assert_manifest(root.path(), saved, fixture, cut, false).await;
    assert_latest(root.path(), saved, false).await;

    let resumed = start(root.path(), fixture, cut).await;
    resumed.limit.send_replace(fixture.batches());
    let (completed, status) = terminal(&resumed.job, fixture, cut).await;
    assert!(completed.as_u64() > saved.as_u64());
    fixture.assert_arrow(&resumed.drained.await.unwrap(), cut, fixture.batches());
    assert_manifest(root.path(), completed, fixture, fixture.batches(), true).await;
    assert_latest(root.path(), completed, true).await;
    json!({
        "restored_batch_offset": cut,
        "manual_epoch": saved.as_u64(),
        "terminal_epoch": completed.as_u64(),
        "terminal_status": status,
    })
}

async fn sample(fixture: &Fixture) -> Value {
    let root = tempfile::tempdir().unwrap();
    let run = start(root.path(), fixture, 0).await;
    let started = Instant::now();
    let (saved, cut_time) = checkpoint(&run, fixture.cut()).await;
    run.limit.send_replace(fixture.batches());
    let last_arrow = run.last_arrow.await.unwrap();
    let (completed, status) = terminal(&run.job, fixture, 0).await;
    assert!(completed.as_u64() > saved.as_u64());
    fixture.assert_arrow(&run.drained.await.unwrap(), 0, fixture.batches());
    assert_manifest(root.path(), saved, fixture, fixture.cut(), false).await;
    assert_manifest(root.path(), completed, fixture, fixture.batches(), true).await;
    assert_latest(root.path(), completed, true).await;
    json!({
        "seconds": last_arrow.duration_since(started).as_secs_f64(),
        "manual_checkpoint_seconds": cut_time.as_secs_f64(),
        "evidence": {
            "manual_epoch": saved.as_u64(),
            "terminal_epoch": completed.as_u64(),
            "terminal_status": status,
        },
    })
}

async fn run_case(batch_rows: usize, samples: usize, check: bool) -> Value {
    let batches = if check { 4 } else { TOTAL_ROWS / batch_rows };
    let fixture = Fixture::new(batch_rows, batches);
    let recovery = tokio::time::timeout(TIMEOUT, recover(&fixture))
        .await
        .expect("quote fixture should recover at the exact cut");
    let mut measured = Vec::with_capacity(samples);
    let mut smoke = Value::Null;
    for _ in 0..samples.max(1) {
        let result = tokio::time::timeout(TIMEOUT, sample(&fixture))
            .await
            .expect("quote fixture should deliver all output");
        if check {
            smoke = result["evidence"].clone();
        } else {
            measured.push(result);
        }
    }
    let rows = batches * batch_rows;
    json!({
        "batch_rows": batch_rows,
        "input_batches": batches,
        "input_rows": rows,
        "output_batches": batches,
        "output_rows": rows - rows / FILTER_PERIOD,
        "oracle_sha256": fixture.oracle_sha256(),
        "verified_ordered_arrow": true,
        "recovery": recovery,
        "smoke": smoke,
        "samples": measured,
    })
}

async fn cold_sample(fixture: &Fixture) -> Value {
    let root = tempfile::tempdir().unwrap();
    let (limit, released) = watch::channel(fixture.batches());
    let (ready, opened) = oneshot::channel();
    let source = quote_source(fixture, released, ready);
    let (last_arrow, first) = oneshot::channel();
    let (drained, output) = oneshot::channel();
    let sink = ValidatingArrowSink {
        inner: ArrowSink {
            collected: Vec::with_capacity(1),
            cut: 0,
            expected: 1,
            cut_reached: Arc::new(Notify::new()),
            last_arrow: Some(last_arrow),
            drained: Some(drained),
        },
        expected: fixture.expected[0].clone(),
        metadata: BatchMetadata::new("input", 0, attributes(0)).unwrap(),
    };
    let plan = plan(&fixture.schema, QuoteTail::Ranked).unwrap();
    let runner = prepare_runner(root.path(), fixture, plan, source, sink);
    let started = Instant::now();
    let job = runner.start().await.unwrap();
    assert_eq!(opened.await.expect("cold source reached first poll"), 0);
    let first_arrow = first
        .await
        .expect("cold sink received its validated Arrow envelope");

    let (epoch, status) = terminal(&job, fixture, 0).await;
    assert_eq!(epoch, Epoch::INITIAL);
    fixture.assert_arrow(&output.await.unwrap(), 0, fixture.batches());
    assert_manifest(root.path(), epoch, fixture, fixture.batches(), true).await;
    assert_latest(root.path(), epoch, true).await;
    drop(limit);

    json!({
        "seconds": first_arrow.duration_since(started).as_secs_f64(),
        "evidence": {
            "terminal_epoch": epoch.as_u64(),
            "terminal_status": status,
        },
    })
}

fn runtime(workers: usize) -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .unwrap()
}

fn cold_case(workers: usize, samples: usize, check: bool) -> Value {
    let fixture = Fixture::with_tail(COLD_BATCH_ROWS, 1, QuoteTail::Ranked);
    let mut measured = Vec::with_capacity(samples);
    let mut smoke = Value::Null;
    for _ in 0..samples.max(1) {
        let result = runtime(workers).block_on(async {
            tokio::time::timeout(TIMEOUT, cold_sample(&fixture))
                .await
                .expect("cold fallback should deliver Arrow and publish terminal v4")
        });
        if check {
            smoke = result["evidence"].clone();
        } else {
            measured.push(result);
        }
    }
    json!({
        "case": COLD_CASE,
        "batch_rows": COLD_BATCH_ROWS,
        "input_batches": fixture.batches(),
        "input_rows": COLD_BATCH_ROWS,
        "output_batches": fixture.expected.len(),
        "output_rows": fixture.expected[0].num_rows(),
        "oracle_sha256": fixture.oracle_sha256(),
        "verified_ordered_arrow": true,
        "fresh_runtime_per_sample": true,
        "fresh_compiled_plan_per_sample": true,
        "smoke": smoke,
        "samples": measured,
    })
}

fn argument<'a>(args: &'a [std::ffi::OsString], flag: &str) -> Option<&'a std::ffi::OsStr> {
    args.iter().position(|arg| arg == flag).map(|index| {
        args.get(index + 1)
            .unwrap_or_else(|| panic!("{flag} needs a value"))
            .as_os_str()
    })
}

fn main() {
    let args = std::env::args_os().collect::<Vec<_>>(); // nosemgrep: args-os
    let check = args.iter().any(|arg| arg == "--check" || arg == "--test");
    let samples = argument(&args, "--samples")
        .map_or(1, |count| count.to_str().unwrap().parse::<usize>().unwrap());
    assert!((1..=20).contains(&samples));
    let cold = argument(&args, "--case").is_some_and(|case| {
        assert_eq!(case, COLD_CASE, "the only optional case is {COLD_CASE}");
        true
    });
    let selected = argument(&args, "--batch-rows").map(|value| {
        let rows = value.to_str().unwrap().parse::<usize>().unwrap();
        assert!(
            SHAPES.contains(&rows),
            "the fixture uses 64 or 4096 rows per batch"
        );
        rows
    });
    let workers = std::env::var("TOKIO_WORKER_THREADS").map_or(1, |value| value.parse().unwrap());
    let samples = if check { 0 } else { samples };
    let (scope, cases) = if cold {
        assert!(
            matches!(workers, 1 | 4),
            "use the preregistered worker counts"
        );
        assert!(selected.is_none(), "{COLD_CASE} fixes the batch size");
        (
            "managed-runner-start-to-first-validated-arrow",
            vec![cold_case(workers, samples, check)],
        )
    } else {
        assert!(
            matches!(workers, 1 | 4),
            "use the preregistered worker counts"
        );
        let runtime = runtime(workers);
        let cases = SHAPES
            .into_iter()
            .filter(|&rows| selected.is_none_or(|selected| rows == selected))
            .map(|rows| runtime.block_on(run_case(rows, samples, check)))
            .collect::<Vec<_>>();
        ("managed-ready-to-last-arrow", cases)
    };
    let report = json!({
        "schema": "calc-flow.expression-chain.v1",
        "scope": scope,
        "tokio_workers": workers,
        "operators": STAGES,
        "check_only": check,
        "cases": cases,
    });
    let bytes = serde_json::to_vec_pretty(&report).unwrap();
    if let Some(output) = argument(&args, "--output") {
        std::fs::write(PathBuf::from(output), bytes).unwrap();
    } else {
        io::stdout().write_all(&bytes).unwrap();
    }
}
