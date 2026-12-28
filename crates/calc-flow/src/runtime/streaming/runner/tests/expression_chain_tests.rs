use std::{collections::BTreeMap, path::Path, sync::Arc, time::Duration};

use async_trait::async_trait;
use datafusion::arrow::{
    array::{Int64Array, TimestampMicrosecondArray},
    datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit},
    record_batch::RecordBatch,
};
use tokio::sync::mpsc;

use crate::{
    Batch, BatchKind, BatchMetadata, CalcFlowError, CancellationToken, Cursor, Edge, EdgeBudget,
    Epoch, EventTime, ExpressionOperator, JobState, JsonMap, ManagedCheckpointRuntime,
    ManifestIngressState, NativeWatermarkCapability, PipelineBuilder, Port, PortEndpoint,
    ReplayPositioning, Result, SinkBinding, SinkDeliveryManifest, SourceBinding,
    SourceCapabilities, SourceDeliveryCapability, SourceEvent, SourceSchema,
    SourceWatermarkManifestState, StreamExecutionPlan, StreamJobContext, StreamRequirements,
    StreamRuntimeConfig, StreamSink, StreamSource, StreamingJob, StreamingRunner, TerminalCause,
    UdfRegistry, WatermarkPolicy,
    datafusion::expression_prepare_observer,
    operator::{PreparedExpression, sync_operator::PrepareContext},
    runtime::streaming::channel::fusion_observer::{Counts, Observer},
    state::v4::{JobKind, V4Manifest},
};

const STAGES: [(&str, &str); 3] = [
    ("add", "score + CAST(1 AS BIGINT) AS score"),
    ("scale", "score * CAST(2 AS BIGINT) AS score"),
    ("subtract", "score - CAST(3 AS BIGINT) AS score"),
];
const TIMEOUT: Duration = Duration::from_secs(10);
const BUDGET: EdgeBudget = EdgeBudget {
    max_rows: 2,
    max_bytes: 16 << 10,
};

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("score", DataType::Int64, false),
    ]))
}

fn stage(name: &str, select: &str) -> ExpressionOperator {
    ExpressionOperator::new(name, "", vec!["ts".into(), select.into()], None, vec![])
        .unwrap()
        .with_ports(
            Port::with_schema_ref("input", BatchKind::Table, true, Some(schema())).unwrap(),
            Port::with_schema_ref("output", BatchKind::Table, true, Some(schema())).unwrap(),
        )
        .unwrap()
}

fn plan(stages: &[(&str, &str)]) -> StreamExecutionPlan {
    let builder = stages.iter().fold(
        PipelineBuilder::new("managed-expression-chain").unwrap(),
        |builder, &(name, select)| {
            builder
                .add_node(name, Box::new(stage(name, select)))
                .unwrap()
        },
    );
    stages
        .windows(2)
        .fold(builder, |builder, nodes| {
            builder
                .connect(Edge::new(
                    PortEndpoint::new(nodes[0].0, "output").unwrap(),
                    PortEndpoint::new(nodes[1].0, "input").unwrap(),
                ))
                .unwrap()
        })
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
        )
        .unwrap()
}

fn record(offset: u64, scores: [i64; 2]) -> RecordBatch {
    let time = i64::try_from(10 * offset).unwrap();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(TimestampMicrosecondArray::from(vec![time, time + 1]).with_timezone("UTC")),
            Arc::new(Int64Array::from(scores.to_vec())),
        ],
    )
    .unwrap()
}

fn attributes(offset: u64) -> JsonMap {
    BTreeMap::from([("offset".into(), offset.into())])
}

struct Source {
    offset: u64,
    hold_after_cut: bool,
    max_batch_rows: usize,
}

#[async_trait]
impl StreamSource for Source {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
            delivery: SourceDeliveryCapability::Lossless,
            max_batch_rows: self.max_batch_rows,
            max_batch_bytes: BUDGET.max_bytes,
            schema: SourceSchema::Exact(schema()),
            native_watermarks: NativeWatermarkCapability::NeverEmits,
        }
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        if let Some(cursor) = cursor {
            self.offset = u64::from_be_bytes(cursor.order().try_into().unwrap());
        }
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if self.hold_after_cut && self.offset == 2 {
            return std::future::pending().await;
        }
        if self.offset == 4 {
            return Ok(None);
        }
        self.offset += 1;
        let offset = self.offset;
        let score = i64::try_from(offset).unwrap();
        Ok(Some(SourceEvent::Data {
            batch: Batch::table(
                vec![record(offset, [score, -score])],
                BatchMetadata::new("fixture", 0, attributes(offset))?,
            )?,
            cursor: Cursor::unbound(offset.to_be_bytes().to_vec(), JsonMap::new())?,
        }))
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

struct Sink(mpsc::UnboundedSender<Batch>);

#[async_trait]
impl StreamSink for Sink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.0
            .send(batch.clone())
            .map_err(|_| CalcFlowError::Internal {
                message: "expression test sink receiver is closed".into(),
            })
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

async fn start(
    root: &Path,
    hold_after_cut: bool,
    stages: &[(&str, &str)],
    max_batch_rows: usize,
) -> (StreamingJob, mpsc::UnboundedReceiver<Batch>) {
    let (send, receive) = mpsc::unbounded_channel();
    let source = SourceBinding::new(Source {
        offset: 0,
        hold_after_cut,
        max_batch_rows,
    })
    .with_watermark_policy(WatermarkPolicy::BoundedOutOfOrderness {
        event_time_column: "ts".into(),
        max_out_of_orderness: Duration::from_micros(1),
        emit_interval: Duration::ZERO,
        idle_timeout: None,
    });
    let job = tokio::time::timeout(
        TIMEOUT,
        StreamingRunner::new(
            plan(stages),
            BTreeMap::from([("input".into(), source)]),
            BTreeMap::from([(
                "output".into(),
                vec![SinkBinding::ordinary("sink", Sink(send)).unwrap()],
            )]),
            ManagedCheckpointRuntime::new(root).unwrap(),
        )
        .unwrap()
        .with_runtime_config(StreamRuntimeConfig {
            edge_budget: EdgeBudget {
                max_rows: max_batch_rows,
                ..BUDGET
            },
            checkpoint_interval: Duration::from_hours(1),
            ..StreamRuntimeConfig::default()
        })
        .unwrap()
        .start(),
    )
    .await
    .expect("managed expression chain should start")
    .unwrap();
    (job, receive)
}

async fn assert_output(
    receive: &mut mpsc::UnboundedReceiver<Batch>,
    offset: u64,
    scores: [i64; 2],
) {
    let actual = tokio::time::timeout(TIMEOUT, receive.recv())
        .await
        .expect("expression output should arrive")
        .unwrap();
    let table = actual.table_payload().unwrap();
    assert_eq!(table.schema(), &schema());
    assert_eq!(table.batches(), &[record(offset, scores)]);
    assert_eq!(
        actual.metadata(),
        &BatchMetadata::new("input", offset - 1, attributes(offset)).unwrap(),
    );
}

async fn assert_checkpoint(root: &Path, epoch: Epoch, offset: u64, ended: bool) {
    let path = root
        .join("manifests/lineage/manifests")
        .join(format!("epoch-{}.json", epoch.as_u64()));
    let manifest = V4Manifest::from_bytes(&tokio::fs::read(path).await.unwrap()).unwrap();
    assert_eq!(manifest.epoch(), epoch);
    assert_eq!(manifest.job_kind, JobKind::Runner);
    assert_eq!(
        manifest
            .operators()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        STAGES.map(|(name, _)| name),
    );
    assert_eq!(
        manifest
            .sources()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["input"],
    );
    assert_eq!(manifest.sinks().len(), 1);
    let sink = manifest.sinks().values().next().unwrap();
    assert_eq!(sink.delivery, SinkDeliveryManifest::Ordinary);
    assert!(sink.pre_commit.is_none() && sink.blocks.is_empty());

    let source = &manifest.sources()["input"];
    let time = i64::try_from(10 * offset).unwrap();
    let watermark = Some(EventTime::from_micros(time));
    assert_eq!(source.ended, ended);
    assert_eq!(source.next_sequence, offset);
    assert_eq!(
        source.cursor.as_ref().unwrap().order,
        format!("{offset:016x}")
    );
    assert_eq!(
        source.watermark_policy,
        SourceWatermarkManifestState::BoundedOutOfOrderness {
            observed_max_micros: Some(EventTime::from_micros(time + 1)),
            last_emitted_micros: watermark,
            idle: false,
        },
    );

    let state = if ended {
        ManifestIngressState::Ended
    } else {
        ManifestIngressState::Active
    };
    for operator in manifest.operators().values() {
        assert_eq!(operator.progress().len(), 1);
        let ingress = &operator.progress()["input"];
        assert_eq!(ingress.state, state);
        assert_eq!(ingress.watermark, watermark);
        assert_eq!(operator.output_frontier(), None);
        assert!(operator.opaque_metadata().unwrap().1);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn test_managed_generated_expression_chain_uses_no_physical_interior_queues() {
    let context = StreamJobContext::new(
        1,
        "managed-expression-chain",
        JsonMap::new(),
        None,
        CancellationToken::new(),
    );
    for (name, select) in STAGES {
        assert!(
            matches!(
                stage(name, select)
                    .prepare_sync(&PrepareContext::new(&context))
                    .await
                    .unwrap(),
                PreparedExpression::Sync(_)
            ),
            "{name} must prepare a synchronous computed expression"
        );
    }
    let directory = tempfile::tempdir().unwrap();
    let observer = Observer::start();
    let (first, mut receive) = start(directory.path(), true, &STAGES, BUDGET.max_rows).await;
    assert_output(&mut receive, 1, [1, -3]).await;
    assert_output(&mut receive, 2, [3, -5]).await;

    let epoch = tokio::time::timeout(TIMEOUT, first.trigger_checkpoint())
        .await
        .expect("manual checkpoint should finish before source EOF")
        .unwrap();
    assert_eq!(epoch, Epoch::INITIAL);
    assert_checkpoint(directory.path(), epoch, 2, false).await;
    let cancelled = tokio::time::timeout(TIMEOUT, first.cancel()).await.unwrap();
    assert_eq!(cancelled.state, JobState::Cancelled);
    assert_eq!(cancelled.completed_epoch, Some(epoch));
    drop(first);

    let (restored, mut receive) = start(directory.path(), false, &STAGES, BUDGET.max_rows).await;
    assert_output(&mut receive, 3, [5, -7]).await;
    assert_output(&mut receive, 4, [7, -9]).await;
    let outcome = tokio::time::timeout(TIMEOUT, restored.wait())
        .await
        .unwrap();
    let terminal = epoch.next().unwrap();
    assert_eq!(outcome.state, JobState::Completed, "{outcome:?}");
    assert_eq!(outcome.cause, TerminalCause::NaturalEnd);
    assert_eq!(outcome.completed_epoch, Some(terminal));
    assert!(outcome.errors.is_empty());
    assert!(receive.try_recv().is_err());
    assert_checkpoint(directory.path(), terminal, 4, true).await;
    drop(restored);

    let parts = plan(&STAGES).into_runtime_parts(BUDGET).unwrap();
    let traffic = observer.snapshot();
    for boundary in [
        &parts.source_routes["input"].edge_id,
        &parts.sink_routes["output"].edge_id,
    ] {
        let actual = &traffic[boundary];
        assert_eq!(actual.constructions, 2, "{boundary}");
        assert!(
            actual.enqueues > 0 && actual.dequeues > 0,
            "{boundary}: {actual:?}"
        );
    }
    let interiors = ["add.output->scale.input", "scale.output->subtract.input"]
        .map(|edge| traffic.get(edge).cloned().unwrap_or_default());
    assert_eq!(
        interiors,
        [Counts::default(), Counts::default()],
        "both computed expression interiors must transfer without physical queues"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn test_late_expression_chain_rejection_reuses_preparation_on_physical_edges() {
    let rejected = (
        "subtract",
        "score - COALESCE(CAST(ROW_NUMBER() OVER (ORDER BY ts) AS BIGINT), CAST(0 AS BIGINT)) AS score",
    );
    let stages = [STAGES[0], STAGES[1], rejected];
    let context = StreamJobContext::new(
        1,
        "managed-expression-chain",
        JsonMap::new(),
        None,
        CancellationToken::new(),
    );
    assert!(
        matches!(
            stage(rejected.0, rejected.1)
                .prepare_sync(&PrepareContext::new(&context))
                .await
                .unwrap(),
            PreparedExpression::Async(_)
        ),
        "the last expression must reject synchronous preparation because it ranks the batch",
    );

    let directory = tempfile::tempdir().unwrap();
    let preparations = expression_prepare_observer::Observer::start();
    let edges = Observer::start();
    let (job, mut receive) = start(directory.path(), true, &stages, BUDGET.max_rows).await;
    assert_output(&mut receive, 1, [3, -2]).await;
    assert_output(&mut receive, 2, [5, -4]).await;
    let epoch = tokio::time::timeout(TIMEOUT, job.trigger_checkpoint())
        .await
        .expect("the fallback should still align a live barrier")
        .unwrap();
    assert_eq!(epoch, Epoch::INITIAL);
    assert_checkpoint(directory.path(), epoch, 2, false).await;
    assert_eq!(
        tokio::time::timeout(TIMEOUT, job.cancel())
            .await
            .unwrap()
            .state,
        JobState::Cancelled,
    );

    let traffic = edges.snapshot();
    for edge in ["add.output->scale.input", "scale.output->subtract.input"] {
        let counts = &traffic[edge];
        assert_eq!(counts.constructions, 1, "{edge}");
        assert_eq!(counts.enqueues, 5, "{edge}");
        assert_eq!(counts.dequeues, 5, "{edge}");
    }
    assert_eq!(
        preparations.snapshot(),
        stages
            .into_iter()
            .map(|(node, _)| (node.into(), 1))
            .collect(),
    );
}

#[test]
fn test_managed_generated_expression_chain_keeps_physical_edges_for_large_batches_with_four_workers()
 {
    let observer = Observer::start();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .on_thread_start(observer.on_thread_start())
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(assert_generated_chain_ends(4, 256));
    assert_physical_chain(&observer);
    drop(runtime);
    drop(observer);
    let large_observer = Observer::start();
    let large_runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .on_thread_start(large_observer.on_thread_start())
        .enable_all()
        .build()
        .unwrap();
    large_runtime.block_on(assert_generated_chain_ends(4, 4096));
    assert_physical_chain(&large_observer);
}

#[test]
fn test_managed_generated_expression_chain_uses_direct_chain_for_small_batches_with_four_workers() {
    let observer = Observer::start();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .on_thread_start(observer.on_thread_start())
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(assert_generated_chain_ends(4, 64));
    assert_direct_chain(&observer, 1);
}

#[tokio::test(flavor = "current_thread")]
async fn test_managed_generated_expression_chain_uses_direct_chain_for_large_batches_on_one_worker()
{
    let observer = Observer::start();
    assert_generated_chain_ends(1, 4096).await;
    assert_direct_chain(&observer, 1);
}

#[tokio::test(flavor = "current_thread")]
async fn test_managed_disabled_watermark_expression_chain_recovers_without_interior_queues() {
    let directory = tempfile::tempdir().unwrap();
    let observer = Observer::start();
    let (first, mut receive) = start_with_policy(
        directory.path(),
        true,
        &STAGES,
        4096,
        WatermarkPolicy::Disabled { idle_timeout: None },
    )
    .await;
    assert_output(&mut receive, 1, [1, -3]).await;
    assert_output(&mut receive, 2, [3, -5]).await;
    let epoch = tokio::time::timeout(TIMEOUT, first.trigger_checkpoint())
        .await
        .expect("manual checkpoint should finish before source EOF")
        .unwrap();
    assert_eq!(epoch, Epoch::INITIAL);
    let cancelled = tokio::time::timeout(TIMEOUT, first.cancel()).await.unwrap();
    assert_eq!(cancelled.state, JobState::Cancelled);
    assert_eq!(cancelled.completed_epoch, Some(epoch));
    drop(first);

    let (restored, mut receive) = start_with_policy(
        directory.path(),
        false,
        &STAGES,
        4096,
        WatermarkPolicy::Disabled { idle_timeout: None },
    )
    .await;
    assert_output(&mut receive, 3, [5, -7]).await;
    assert_output(&mut receive, 4, [7, -9]).await;
    let outcome = tokio::time::timeout(TIMEOUT, restored.wait())
        .await
        .unwrap();
    let terminal = epoch.next().unwrap();
    assert_eq!(outcome.state, JobState::Completed, "{outcome:?}");
    assert_eq!(outcome.cause, TerminalCause::NaturalEnd);
    assert_eq!(outcome.completed_epoch, Some(terminal));
    assert!(outcome.errors.is_empty());
    assert!(receive.try_recv().is_err());

    let path = directory
        .path()
        .join("manifests/lineage/manifests")
        .join(format!("epoch-{}.json", terminal.as_u64()));
    let manifest = V4Manifest::from_bytes(&tokio::fs::read(path).await.unwrap()).unwrap();
    assert_eq!(
        manifest
            .operators()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        STAGES.map(|(name, _)| name),
    );
    drop(restored);
    assert_direct_chain(&observer, 2);
}

async fn start_with_policy(
    root: &Path,
    hold_after_cut: bool,
    stages: &[(&str, &str)],
    max_batch_rows: usize,
    policy: WatermarkPolicy,
) -> (StreamingJob, mpsc::UnboundedReceiver<Batch>) {
    let (send, receive) = mpsc::unbounded_channel();
    let source = SourceBinding::new(Source {
        offset: 0,
        hold_after_cut,
        max_batch_rows,
    })
    .with_watermark_policy(policy);
    let job = tokio::time::timeout(
        TIMEOUT,
        StreamingRunner::new(
            plan(stages),
            BTreeMap::from([("input".into(), source)]),
            BTreeMap::from([(
                "output".into(),
                vec![SinkBinding::ordinary("sink", Sink(send)).unwrap()],
            )]),
            ManagedCheckpointRuntime::new(root).unwrap(),
        )
        .unwrap()
        .with_runtime_config(StreamRuntimeConfig {
            edge_budget: EdgeBudget {
                max_rows: max_batch_rows,
                ..BUDGET
            },
            checkpoint_interval: Duration::from_hours(1),
            ..StreamRuntimeConfig::default()
        })
        .unwrap()
        .start(),
    )
    .await
    .expect("managed expression chain should start")
    .unwrap();
    (job, receive)
}

async fn assert_generated_chain_ends(workers: usize, max_batch_rows: usize) {
    assert_eq!(
        tokio::runtime::Handle::current().metrics().num_workers(),
        workers
    );
    let directory = tempfile::tempdir().unwrap();
    let (job, mut receive) = start(directory.path(), false, &STAGES, max_batch_rows).await;
    for (offset, scores) in [(1, [1, -3]), (2, [3, -5]), (3, [5, -7]), (4, [7, -9])] {
        assert_output(&mut receive, offset, scores).await;
    }
    let outcome = tokio::time::timeout(TIMEOUT, job.wait()).await.unwrap();
    assert_eq!(outcome.state, JobState::Completed, "{outcome:?}");
    assert_eq!(outcome.cause, TerminalCause::NaturalEnd);
    assert_eq!(outcome.completed_epoch, Some(Epoch::INITIAL));
    assert!(outcome.errors.is_empty());
    assert!(receive.try_recv().is_err());
    assert_checkpoint(directory.path(), Epoch::INITIAL, 4, true).await;
}

fn assert_direct_chain(observer: &Observer, expected_constructions: usize) {
    let parts = plan(&STAGES).into_runtime_parts(BUDGET).unwrap();
    let traffic = observer.snapshot();
    for boundary in [
        &parts.source_routes["input"].edge_id,
        &parts.sink_routes["output"].edge_id,
    ] {
        let actual = &traffic[boundary];
        assert_eq!(actual.constructions, expected_constructions, "{boundary}");
        assert!(
            actual.enqueues > 0 && actual.dequeues > 0,
            "{boundary}: {actual:?}"
        );
    }
    let interiors = ["add.output->scale.input", "scale.output->subtract.input"]
        .map(|edge| traffic.get(edge).cloned().unwrap_or_default());
    assert_eq!(
        interiors,
        [Counts::default(), Counts::default()],
        "computed expression interiors must transfer without physical queues"
    );
}

fn assert_physical_chain(observer: &Observer) {
    let parts = plan(&STAGES).into_runtime_parts(BUDGET).unwrap();
    let traffic = observer.snapshot();
    for edge in [
        parts.source_routes["input"].edge_id.as_str(),
        parts.sink_routes["output"].edge_id.as_str(),
        "add.output->scale.input",
        "scale.output->subtract.input",
    ] {
        let counts = traffic.get(edge).cloned().unwrap_or_default();
        assert_eq!(counts.constructions, 1, "{edge}: {counts:?}");
        assert!(
            counts.enqueues > 0 && counts.dequeues > 0,
            "{edge}: {counts:?}"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn test_stream_perf_two_computed_stages_resume_without_an_interior_queue() {
    let directory = tempfile::tempdir().unwrap();
    let observer = Observer::start();
    let stages = &STAGES[..2];
    let (job, mut receive) = start(directory.path(), true, stages, BUDGET.max_rows).await;
    assert_output(&mut receive, 1, [4, 0]).await;
    assert_output(&mut receive, 2, [6, -2]).await;
    let epoch = tokio::time::timeout(TIMEOUT, job.trigger_checkpoint())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(epoch, Epoch::INITIAL);
    assert_eq!(
        tokio::time::timeout(TIMEOUT, job.cancel())
            .await
            .unwrap()
            .state,
        JobState::Cancelled
    );
    drop(job);
    let (restored, mut receive) = start(directory.path(), false, stages, BUDGET.max_rows).await;
    assert_output(&mut receive, 3, [8, -4]).await;
    assert_output(&mut receive, 4, [10, -6]).await;
    let outcome = tokio::time::timeout(TIMEOUT, restored.wait())
        .await
        .unwrap();
    assert_eq!(outcome.state, JobState::Completed, "{outcome:?}");
    assert_eq!(outcome.completed_epoch, Some(epoch.next().unwrap()));
    assert!(receive.try_recv().is_err());
    assert_eq!(
        observer
            .snapshot()
            .get("add.output->scale.input")
            .cloned()
            .unwrap_or_default(),
        Counts::default()
    );
}
