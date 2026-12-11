#![cfg(feature = "file")]

use std::{collections::BTreeMap, path::Path, sync::Arc, time::Duration};

use arrow::datatypes::Schema;
use async_trait::async_trait;
use calc_flow::{
    ArrowFieldSpec, AsofJoinSide, AsofStateLimits, Cursor, JobState, ManagedCheckpointRuntime,
    PipelineBuilder, Result, SinkBinding, SourceBinding, SourceCapabilities, SourceEvent,
    SourceSchema, StreamAsofJoinOperator, StreamAsofJoinSpec, StreamExecutionPlan,
    StreamRequirements, StreamSource, StreamingRunner, UdfRegistry, WatermarkPolicy,
};
use calc_flow_connectors::{
    FileSinkConfig, FileSourceConfig, FrozenFileSource, TransactionalParquetSink,
};
use datafusion::arrow::array::{Int64Array, TimestampMicrosecondArray};
use serde_json::json;
use tokio::sync::{Notify, Semaphore};

#[path = "frozen_file_replay/window.rs"]
mod frozen_file_replay_window;

struct PausedFile {
    inner: FrozenFileSource,
    paused: Arc<Notify>,
    mode: ReadMode,
    native_watermarks: bool,
    pending_watermark: Option<calc_flow::EventTime>,
    gate: Option<Arc<Semaphore>>,
    replay_count: Option<Arc<std::sync::atomic::AtomicUsize>>,
    idle_after_first: bool,
}

enum ReadMode {
    FirstBatch,
    Gated,
    Recovered,
}

#[async_trait]
impl StreamSource for PausedFile {
    fn capabilities(&self) -> SourceCapabilities {
        let mut capabilities = self.inner.capabilities();
        if self.native_watermarks {
            capabilities.native_watermarks = calc_flow::NativeWatermarkCapability::EmitsNative;
        }
        capabilities
    }

    fn history_spec(&self) -> Option<calc_flow::SourceHistorySpec> {
        self.inner.history_spec()
    }
    fn history_replay_factory(&self) -> Option<Arc<dyn calc_flow::SourceHistoryReplayFactory>> {
        let factory = self.inner.history_replay_factory()?;
        Some(self.replay_count.as_ref().map_or_else(
            || factory.clone(),
            |count| frozen_file_replay_window::counted_factory(factory.clone(), count.clone()),
        ))
    }

    fn validate_history(&self, history: &calc_flow::SourceHistoryManifestEntry) -> Result<()> {
        self.inner.validate_history(history)
    }

    async fn prepare_history(&mut self, history: calc_flow::SourceHistoryContext) -> Result<()> {
        self.inner.prepare_history(history).await
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        self.mode = if cursor.is_some() {
            ReadMode::Recovered
        } else {
            ReadMode::FirstBatch
        };
        self.inner.open(cursor).await
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if let Some(watermark) = self.pending_watermark.take() {
            return Ok(Some(SourceEvent::Watermark(watermark)));
        }
        if matches!(self.mode, ReadMode::Gated) {
            self.paused.notify_one();
            if let Some(gate) = &self.gate {
                gate.acquire().await.unwrap().forget();
            } else {
                std::future::pending::<()>().await;
            }
            if self.idle_after_first {
                return Ok(Some(SourceEvent::Idle));
            }
        }
        let event = self.inner.next().await?;
        self.save_watermark(event.as_ref())?;
        if matches!(self.mode, ReadMode::FirstBatch) {
            self.mode = ReadMode::Gated;
        }
        Ok(event)
    }

    async fn close(&mut self) -> Result<()> {
        self.inner.close().await
    }
}

impl PausedFile {
    fn save_watermark(&mut self, event: Option<&SourceEvent>) -> Result<()> {
        if self.native_watermarks
            && let Some(SourceEvent::Data { batch, .. }) = event
        {
            let time = batch
                .table_payload()?
                .batches()
                .iter()
                .flat_map(|record| {
                    record
                        .column_by_name("time")
                        .unwrap()
                        .as_any()
                        .downcast_ref::<TimestampMicrosecondArray>()
                        .unwrap()
                        .iter()
                        .flatten()
                })
                .max()
                .unwrap();
            self.pending_watermark = Some(calc_flow::EventTime::from_micros(time - 1));
        }
        Ok(())
    }
}

fn file_schema() -> Vec<ArrowFieldSpec> {
    [
        ("key", "string"),
        ("time", "timestamp[us, UTC]"),
        ("sequence", "int64"),
        ("value", "int64"),
    ]
    .into_iter()
    .map(|(name, data_type)| ArrowFieldSpec {
        name: name.into(),
        data_type: data_type.into(),
        nullable: false,
    })
    .collect()
}

fn file_source(path: &Path, max_batch_rows: usize, parquet_groups: bool) -> FrozenFileSource {
    let format = if parquet_groups { "parquet" } else { "json" };
    let options = BTreeMap::from([
        ("path".into(), json!(path)),
        ("format".into(), json!(format)),
        ("schema".into(), json!(file_schema())),
        ("max_batch_rows".into(), json!(max_batch_rows)),
        ("max_batch_bytes".into(), json!(1024 * 1024)),
    ]);
    let config = FileSourceConfig::from_options(&options).unwrap();
    if parquet_groups {
        return FrozenFileSource::with_parquet_row_group_replay(
            config,
            calc_flow::SourceHistoryLimits::default(),
        )
        .unwrap();
    }
    FrozenFileSource::new(config).unwrap()
}

fn plan_with_projection(
    left: &FrozenFileSource,
    right: &FrozenFileSource,
    projection: ProjectionMode,
) -> StreamExecutionPlan {
    let exact = |source: &FrozenFileSource| match source.capabilities().schema {
        SourceSchema::Exact(schema) => schema,
        SourceSchema::DynamicOrUnknown => panic!("file replay requires exact schemas"),
    };
    let projected_left = projection != ProjectionMode::None;
    let root_input = exact(left);
    let left_input = if projection == ProjectionMode::ReorderedAlias {
        Arc::new(root_input.project(&[3, 2, 1, 0]).unwrap())
    } else {
        root_input.clone()
    };
    let left_schema = if projected_left {
        aliased_left_schema(&root_input)
    } else {
        left_input.clone()
    };
    let side = |prefix| asof_side(prefix, projected_left);
    let spec = StreamAsofJoinSpec::new(
        side("left"),
        side("right"),
        Duration::from_micros(10),
        AsofStateLimits::new(10_000, 8 * 1024 * 1024).unwrap(),
    )
    .unwrap();
    let mut builder = PipelineBuilder::new("frozen_asof_recovery")
        .unwrap()
        .add_node(
            "asof",
            Box::new(
                StreamAsofJoinOperator::new("asof", left_schema.clone(), exact(right), spec)
                    .unwrap(),
            ),
        )
        .unwrap();
    if projected_left {
        let project = project_left(&left_input, &left_schema, projection);
        builder = builder
            .add_node("project_left", Box::new(project))
            .unwrap()
            .connect(calc_flow::Edge::new(
                calc_flow::PortEndpoint::new("project_left", "output").unwrap(),
                calc_flow::PortEndpoint::new("asof", "left").unwrap(),
            ))
            .unwrap();
        if projection == ProjectionMode::ReorderedAlias {
            let first = calc_flow::ExpressionOperator::new(
                "project_left_input",
                "",
                vec![
                    "value".into(),
                    "sequence".into(),
                    "time".into(),
                    "key".into(),
                ],
                None,
                Vec::new(),
            )
            .unwrap()
            .with_ports(
                projection_port("input", &root_input),
                projection_port("output", &left_input),
            )
            .unwrap();
            builder = builder
                .add_node("project_left_input", Box::new(first))
                .unwrap()
                .connect(calc_flow::Edge::new(
                    calc_flow::PortEndpoint::new("project_left_input", "output").unwrap(),
                    calc_flow::PortEndpoint::new("project_left", "input").unwrap(),
                ))
                .unwrap();
        }
    }
    builder
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
        )
        .unwrap()
}

fn asof_side(prefix: &str, projected_left: bool) -> AsofJoinSide {
    let renamed = projected_left && prefix == "left";
    AsofJoinSide::new(
        vec!["key".into()],
        if renamed { "ts" } else { "time" }.into(),
        vec![if renamed { "seq" } else { "sequence" }.into()],
        prefix.into(),
    )
    .unwrap()
}

fn aliased_left_schema(input: &Arc<Schema>) -> Arc<Schema> {
    Arc::new(Schema::new_with_metadata(
        input
            .fields()
            .iter()
            .map(|field| {
                field
                    .as_ref()
                    .clone()
                    .with_name(match field.name().as_str() {
                        "time" => "ts",
                        "sequence" => "seq",
                        "value" => "v",
                        name => name,
                    })
            })
            .collect::<Vec<_>>(),
        input.metadata().clone(),
    ))
}

fn project_left(
    input: &Arc<Schema>,
    output: &Arc<Schema>,
    projection: ProjectionMode,
) -> calc_flow::ExpressionOperator {
    calc_flow::ExpressionOperator::new(
        "project_left",
        "",
        vec![
            "key".into(),
            "time AS ts".into(),
            "sequence AS seq".into(),
            if projection == ProjectionMode::Computed {
                "value + 0 AS v"
            } else {
                "value AS v"
            }
            .into(),
        ],
        (projection == ProjectionMode::Filtered).then(|| "value >= 0".into()),
        Vec::new(),
    )
    .unwrap()
    .with_ports(
        projection_port("input", input),
        projection_port("output", output),
    )
    .unwrap()
}

fn projection_port(name: &str, schema: &Arc<Schema>) -> calc_flow::Port {
    calc_flow::Port::new(
        name,
        calc_flow::BatchKind::Table,
        name == "input",
        Some(
            schema
                .fields()
                .iter()
                .map(|field| field.as_ref().clone())
                .collect(),
        ),
    )
    .unwrap()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ProjectionMode {
    None,
    Aliased,
    ReorderedAlias,
    Computed,
    Filtered,
}

fn runner(root: &Path, paused: [Arc<Notify>; 2]) -> StreamingRunner {
    runner_with_options(root, paused, 1, Duration::from_micros(1))
}

fn runner_with_options(
    root: &Path,
    paused: [Arc<Notify>; 2],
    max_batch_rows: usize,
    max_out_of_orderness: Duration,
) -> StreamingRunner {
    runner_configured(
        root,
        paused,
        max_batch_rows,
        max_out_of_orderness,
        false,
        None,
    )
}

fn runner_configured(
    root: &Path,
    paused: [Arc<Notify>; 2],
    max_batch_rows: usize,
    max_out_of_orderness: Duration,
    native_watermarks: bool,
    gates: Option<&[Arc<Semaphore>; 2]>,
) -> StreamingRunner {
    runner_with_replay_count(
        root,
        paused,
        max_batch_rows,
        max_out_of_orderness,
        native_watermarks,
        gates,
        None,
    )
}

fn runner_with_replay_count(
    root: &Path,
    paused: [Arc<Notify>; 2],
    max_batch_rows: usize,
    max_out_of_orderness: Duration,
    native_watermarks: bool,
    gates: Option<&[Arc<Semaphore>; 2]>,
    replay_count: Option<Arc<std::sync::atomic::AtomicUsize>>,
) -> StreamingRunner {
    runner_observed(
        root,
        paused,
        max_batch_rows,
        max_out_of_orderness,
        native_watermarks,
        gates,
        &ReplayObservation {
            rows: replay_count,
            parquet_groups: false,
            idle_right: false,
            projection: ProjectionMode::None,
        },
    )
}

struct ReplayObservation {
    rows: Option<Arc<std::sync::atomic::AtomicUsize>>,
    parquet_groups: bool,
    idle_right: bool,
    projection: ProjectionMode,
}

fn runner_observed(
    root: &Path,
    paused: [Arc<Notify>; 2],
    max_batch_rows: usize,
    max_out_of_orderness: Duration,
    native_watermarks: bool,
    gates: Option<&[Arc<Semaphore>; 2]>,
    observation: &ReplayObservation,
) -> StreamingRunner {
    let [left_paused, right_paused] = paused;
    let left = file_source(
        &root.join("left"),
        max_batch_rows,
        observation.parquet_groups,
    );
    let right = file_source(
        &root.join("right"),
        max_batch_rows,
        observation.parquet_groups,
    );
    let plan = plan_with_projection(&left, &right, observation.projection);
    let ids = plan.source_binding_ids();
    let left_id = plan
        .external_inputs()
        .iter()
        .find(|(_, endpoint)| {
            let (node, port) = match observation.projection {
                ProjectionMode::None => ("asof", "left"),
                ProjectionMode::Aliased | ProjectionMode::Computed | ProjectionMode::Filtered => {
                    ("project_left", "input")
                }
                ProjectionMode::ReorderedAlias => ("project_left_input", "input"),
            };
            endpoint.node_id == node && endpoint.port == port
        })
        .map(|(id, _)| id.clone())
        .unwrap();
    let right_id = ids
        .iter()
        .copied()
        .find(|id| id.ends_with("right"))
        .unwrap()
        .to_string();
    let output = plan.sink_binding_ids()[0].to_string();
    let bind = |inner, paused, gate, idle_after_first| {
        let source = SourceBinding::new(PausedFile {
            inner,
            paused,
            mode: ReadMode::FirstBatch,
            native_watermarks,
            pending_watermark: None,
            gate,
            replay_count: observation.rows.clone(),
            idle_after_first,
        });
        if native_watermarks {
            return source.with_watermark_policy(WatermarkPolicy::SourceProvided);
        }
        source.with_watermark_policy(WatermarkPolicy::BoundedOutOfOrderness {
            event_time_column: "time".into(),
            max_out_of_orderness,
            emit_interval: Duration::from_millis(1),
            idle_timeout: None,
        })
    };
    StreamingRunner::new(
        plan,
        BTreeMap::from([
            (
                left_id,
                bind(
                    left,
                    left_paused,
                    gates.map(|gates| gates[0].clone()),
                    false,
                ),
            ),
            (
                right_id,
                bind(
                    right,
                    right_paused,
                    gates.map(|gates| gates[1].clone()),
                    observation.idle_right,
                ),
            ),
        ]),
        BTreeMap::from([(
            output,
            vec![
                SinkBinding::transactional(
                    "results",
                    TransactionalParquetSink::new(FileSinkConfig {
                        root: root.join("out"),
                        output: "results".into(),
                    })
                    .unwrap(),
                )
                .unwrap(),
            ],
        )]),
        ManagedCheckpointRuntime::new(root.join("checkpoints")).unwrap(),
    )
    .unwrap()
}

fn row(time: u64, sequence: u64, value: i64) -> Vec<u8> {
    format!("{{\"key\":\"A\",\"time\":\"1970-01-01T00:00:00.{time:06}Z\",\"sequence\":{sequence},\"value\":{value}}}\n").into_bytes()
}

fn right_values(root: &Path) -> Vec<i64> {
    let mut found = output_batches(root)
        .iter()
        .flat_map(|batch| {
            batch
                .table_payload()
                .unwrap()
                .batches()
                .iter()
                .flat_map(|record| {
                    record
                        .column_by_name("right__value")
                        .unwrap()
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .iter()
                        .map(Option::unwrap)
                })
        })
        .collect::<Vec<_>>();
    found.sort_unstable();
    found
}

fn output_batches(root: &Path) -> Vec<calc_flow::Batch> {
    use calc_flow::{DecodeBounds, FormatDecoder};
    let codec = calc_flow_connectors::parquet::ParquetCodec::new("1").unwrap();
    let mut found = Vec::new();
    for epoch in std::fs::read_dir(root.join("out/results")).unwrap() {
        let path = epoch.unwrap().path();
        if !path.is_dir()
            || !path
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with("epoch=")
        {
            continue;
        }
        for part in std::fs::read_dir(path).unwrap() {
            let path = part.unwrap().path();
            if path.extension().and_then(|extension| extension.to_str()) != Some("parquet") {
                continue;
            }
            let batch = codec
                .decode(
                    &std::fs::read(path).unwrap(),
                    &DecodeBounds::new(10_000, 1024 * 1024).unwrap(),
                    &[],
                )
                .unwrap();
            found.push(batch);
        }
    }
    found
}

#[tokio::test]
async fn test_frozen_asof_checkpoint_restart_uses_original_unconsumed_history() {
    let root = tempfile::tempdir().unwrap();
    for side in ["left", "right"] {
        std::fs::create_dir(root.path().join(side)).unwrap();
    }
    std::fs::write(root.path().join("left/01.json"), row(105, 1, 1)).unwrap();
    std::fs::write(root.path().join("left/02.json"), row(205, 2, 2)).unwrap();
    std::fs::write(root.path().join("right/01.json"), row(100, 1, 5)).unwrap();
    std::fs::write(root.path().join("right/02.json"), row(200, 2, 9)).unwrap();
    let paused = [Arc::new(Notify::new()), Arc::new(Notify::new())];
    let first = runner(root.path(), paused.clone()).start().await.unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        paused[0].notified().await;
        paused[1].notified().await;
    })
    .await
    .unwrap();
    let completed = tokio::time::timeout(Duration::from_secs(10), first.trigger_checkpoint())
        .await
        .unwrap()
        .unwrap();
    let first_outcome = first.cancel().await;
    assert_eq!(first_outcome.state, JobState::Cancelled);
    assert_eq!(first_outcome.completed_epoch, Some(completed));
    std::fs::remove_file(root.path().join("left/02.json")).unwrap();
    std::fs::write(root.path().join("left/03.json"), row(305, 3, 3)).unwrap();
    std::fs::write(root.path().join("right/02.json"), row(200, 2, 999)).unwrap();
    let second = runner(
        root.path(),
        [Arc::new(Notify::new()), Arc::new(Notify::new())],
    )
    .start()
    .await
    .unwrap();
    let outcome = tokio::time::timeout(Duration::from_secs(10), second.wait())
        .await
        .unwrap();
    assert_eq!(outcome.state, JobState::Completed);
    assert_eq!(right_values(root.path()), [5, 9]);
    std::fs::remove_dir_all(root.path().join("left")).unwrap();
    std::fs::remove_dir_all(root.path().join("right")).unwrap();
    let terminal = runner(
        root.path(),
        [Arc::new(Notify::new()), Arc::new(Notify::new())],
    )
    .start()
    .await
    .unwrap();
    assert_eq!(terminal.wait().await.state, JobState::Completed);
    assert_eq!(right_values(root.path()), [5, 9]);
}

fn checkpoint_manifest(root: &Path, epoch: calc_flow::Epoch) -> serde_json::Value {
    let path = root
        .join("manifests/lineage/manifests")
        .join(format!("epoch-{}.json", epoch.as_u64()));
    let bytes = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn test_frozen_asof_checkpoint_stores_batch_coordinates_instead_of_rows() {
    let root = tempfile::tempdir().unwrap();
    for (side, time, value) in [("left", 105, 1), ("right", 100, 9)] {
        let directory = root.path().join(side);
        std::fs::create_dir(&directory).unwrap();
        let bytes = (1..=1000)
            .flat_map(|sequence| row(time, sequence, value))
            .collect::<Vec<_>>();
        std::fs::write(directory.join("01.json"), bytes).unwrap();
    }
    let paused = [Arc::new(Notify::new()), Arc::new(Notify::new())];
    let first = runner_with_options(root.path(), paused.clone(), 1000, Duration::from_secs(10))
        .start()
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        paused[0].notified().await;
        paused[1].notified().await;
    })
    .await
    .unwrap();
    let epoch = tokio::time::timeout(Duration::from_secs(10), first.trigger_checkpoint())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(first.cancel().await.state, JobState::Cancelled);
    let manifest = checkpoint_manifest(&root.path().join("checkpoints"), epoch);
    let operator_bytes = manifest["operators"]
        .as_object()
        .unwrap()
        .values()
        .flat_map(|operator| operator["blocks"].as_array().unwrap())
        .map(|block| block["byte_len"].as_u64().unwrap())
        .sum::<u64>();
    println!("retained rows: 2000; checkpoint operator bytes: {operator_bytes}");
    assert!(
        operator_bytes < 4096,
        "two data callbacks should store coordinates, not 2000 retained rows: {operator_bytes} bytes"
    );
    for side in ["left", "right"] {
        std::fs::remove_dir_all(root.path().join(side)).unwrap();
    }
    let recovered = runner_with_options(
        root.path(),
        [Arc::new(Notify::new()), Arc::new(Notify::new())],
        1000,
        Duration::from_secs(10),
    )
    .start()
    .await
    .unwrap();
    let outcome = tokio::time::timeout(Duration::from_secs(10), recovered.wait())
        .await
        .unwrap();
    assert_eq!(outcome.state, JobState::Completed);
    assert_eq!(right_values(root.path()), vec![9; 1000]);
}

async fn paused_at_cut(paused: &[Arc<Notify>; 2]) {
    tokio::time::timeout(Duration::from_secs(10), async {
        paused[0].notified().await;
        paused[1].notified().await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn test_frozen_asof_replay_suppresses_already_committed_output() {
    let root = tempfile::tempdir().unwrap();
    for (side, times, values) in [("left", [105, 205], [1, 2]), ("right", [100, 200], [5, 9])] {
        let directory = root.path().join(side);
        std::fs::create_dir(&directory).unwrap();
        let bytes = row(times[0], 1, values[0])
            .into_iter()
            .chain(row(times[1], 2, values[1]))
            .collect::<Vec<_>>();
        std::fs::write(directory.join("01.json"), bytes).unwrap();
    }
    let paused = [Arc::new(Notify::new()), Arc::new(Notify::new())];
    let first = runner_configured(
        root.path(),
        paused.clone(),
        2,
        Duration::from_secs(10),
        true,
        None,
    )
    .start()
    .await
    .unwrap();
    paused_at_cut(&paused).await;
    first.trigger_checkpoint().await.unwrap();
    assert_eq!(first.cancel().await.state, JobState::Cancelled);
    assert_eq!(right_values(root.path()), [5]);
    for side in ["left", "right"] {
        std::fs::remove_dir_all(root.path().join(side)).unwrap();
    }
    let second = runner_configured(
        root.path(),
        [Arc::new(Notify::new()), Arc::new(Notify::new())],
        2,
        Duration::from_secs(10),
        true,
        None,
    )
    .start()
    .await
    .unwrap();
    assert_eq!(second.wait().await.state, JobState::Completed);
    assert_eq!(right_values(root.path()), [5, 9]);
}

#[tokio::test]
async fn test_frozen_asof_replay_compacts_and_resumes_after_33_cuts() {
    let root = tempfile::tempdir().unwrap();
    for (side, time, value) in [("left", 105, 1), ("right", 100, 9)] {
        let directory = root.path().join(side);
        std::fs::create_dir(&directory).unwrap();
        let bytes = (1..=35)
            .flat_map(|sequence| row(time, sequence, value))
            .collect::<Vec<_>>();
        std::fs::write(directory.join("01.json"), bytes).unwrap();
    }
    let paused = [Arc::new(Notify::new()), Arc::new(Notify::new())];
    let gates = [Arc::new(Semaphore::new(0)), Arc::new(Semaphore::new(0))];
    let first = runner_configured(
        root.path(),
        paused.clone(),
        1,
        Duration::from_secs(10),
        false,
        Some(&gates),
    )
    .start()
    .await
    .unwrap();
    for cut in 1..=33 {
        paused_at_cut(&paused).await;
        let epoch = first.trigger_checkpoint().await.unwrap();
        let manifest = checkpoint_manifest(&root.path().join("checkpoints"), epoch);
        let segments = manifest["operators"]
            .as_object()
            .unwrap()
            .values()
            .next()
            .unwrap()["blocks"]
            .as_array()
            .unwrap();
        assert_replay_cut_segments(cut, segments);
        if cut < 33 {
            for gate in &gates {
                gate.add_permits(1);
            }
        }
    }
    assert_eq!(first.cancel().await.state, JobState::Cancelled);
    for side in ["left", "right"] {
        std::fs::remove_dir_all(root.path().join(side)).unwrap();
    }
    let second = runner_with_options(
        root.path(),
        [Arc::new(Notify::new()), Arc::new(Notify::new())],
        1,
        Duration::from_secs(10),
    )
    .start()
    .await
    .unwrap();
    assert_eq!(second.wait().await.state, JobState::Completed);
    assert_eq!(right_values(root.path()), vec![9; 35]);
}

fn assert_replay_cut_segments(cut: usize, segments: &[serde_json::Value]) {
    if cut == 33 {
        assert!(segments.iter().any(|handle| {
            handle["object_id"]
                .as_str()
                .unwrap()
                .starts_with("asof-replay-start-")
        }));
        assert!(segments.iter().any(|handle| {
            handle["object_id"]
                .as_str()
                .unwrap()
                .starts_with("asof-columnar-v1-")
        }));
        assert!(!segments.iter().any(|handle| {
            handle["object_id"]
                .as_str()
                .unwrap()
                .starts_with("asof-replay-")
                && handle["object_id"].as_str().unwrap() != "asof-replay-control"
                && !handle["object_id"]
                    .as_str()
                    .unwrap()
                    .starts_with("asof-replay-start-")
        }));
    } else {
        assert_eq!(segments.len(), cut + 1);
    }
}

fn write_grouped_input(directory: &Path, rows: &[u8]) {
    use calc_flow::{DecodeBounds, FormatDecoder, FormatEncoder};
    use calc_flow_connectors::{json_lines::JsonLinesCodec, parquet::ParquetCodec};

    std::fs::create_dir(directory).unwrap();
    let batch = JsonLinesCodec::new("1")
        .unwrap()
        .decode(
            rows,
            &DecodeBounds::new(8, 1024 * 1024).unwrap(),
            &file_schema(),
        )
        .unwrap();
    let encoded = ParquetCodec::new("1").unwrap().encode(&batch).unwrap();
    std::fs::write(directory.join("00.parquet"), encoded).unwrap();
}

#[tokio::test]
async fn test_frozen_parquet_restarts_managed_asof_inside_a_row_group() {
    let root = tempfile::tempdir().unwrap();
    write_grouped_input(
        &root.path().join("left"),
        &[row(105, 1, 1), row(205, 2, 2), row(305, 3, 3)].concat(),
    );
    write_grouped_input(
        &root.path().join("right"),
        &[row(100, 1, 5), row(200, 2, 9), row(300, 3, 11)].concat(),
    );
    let make_runner = |paused| {
        runner_observed(
            root.path(),
            paused,
            1,
            Duration::from_micros(1),
            false,
            None,
            &ReplayObservation {
                rows: None,
                parquet_groups: true,
                idle_right: false,
                projection: ProjectionMode::None,
            },
        )
    };
    let paused = [Arc::new(Notify::new()), Arc::new(Notify::new())];
    let first = make_runner(paused.clone()).start().await.unwrap();
    tokio::time::timeout(Duration::from_secs(10), async {
        paused[0].notified().await;
        paused[1].notified().await;
    })
    .await
    .unwrap();
    let epoch = first.trigger_checkpoint().await.unwrap();
    assert_eq!(first.cancel().await.state, JobState::Cancelled);

    let manifest = checkpoint_manifest(&root.path().join("checkpoints"), epoch);
    for source in manifest["sources"].as_object().unwrap().values() {
        let payload = &source["cursor"]["payload"];
        assert_eq!(payload["row_group"], 0);
        assert_eq!(payload["row_in_group"], 1);
    }
    for side in ["left", "right"] {
        std::fs::remove_dir_all(root.path().join(side)).unwrap();
    }
    let restored = make_runner([Arc::new(Notify::new()), Arc::new(Notify::new())])
        .start()
        .await
        .unwrap();
    assert_eq!(restored.wait().await.state, JobState::Completed);
    assert_eq!(right_values(root.path()), [5, 9, 11]);
}
