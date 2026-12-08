use std::{any::Any, collections::BTreeMap, hint::black_box, sync::Arc};

use async_trait::async_trait;
use calc_flow::{
    Batch, BatchKind, BatchMetadata, BatchOperator, BatchOperatorContext, CalcFlowError,
    CancellationToken, Cursor, DataFusionConfig, DataFusionRuntime, EdgeBudget, EdgeCollector,
    ExecutionOptions, ExpressionOperator, ExternalPayload, JsonMap, NativeWatermarkCapability,
    OperatorMetadata, PipelineBuilder, Port, ReplayPositioning, Result, SinkBinding, SourceBinding,
    SourceCapabilities, SourceDeliveryCapability, SourceEvent, SourceSchema, StreamCollector,
    StreamJobContext, StreamMessage, StreamOperator, StreamOperatorContext, StreamRequirements,
    StreamSink, StreamingRunner, UdfReference, UdfRegistry, canonical_json, edge_channel,
};
use criterion::{Criterion, criterion_group};
use datafusion::arrow::{array::Int64Array, record_batch::RecordBatch};
use serde_json::json;

#[path = "support/cross_section_frontier.rs"]
mod cross_section_frontier;

fn expression_operator() -> ExpressionOperator {
    ExpressionOperator::new("calculate", "total = a + b", Vec::new(), None, Vec::new()).unwrap()
}

fn expression_plan() -> calc_flow::BatchExecutionPlan {
    PipelineBuilder::new("benchmark")
        .unwrap()
        .add_node("calculate", Box::new(expression_operator()))
        .unwrap()
        .compile_batch(&UdfRegistry::new().snapshot())
        .unwrap()
}

fn expression_input() -> Batch {
    let record = RecordBatch::try_from_iter(vec![
        (
            "a",
            Arc::new(Int64Array::from_iter_values(0..1_024))
                as Arc<dyn datafusion::arrow::array::Array>,
        ),
        ("b", Arc::new(Int64Array::from_iter_values(1..=1_024)) as _),
    ])
    .unwrap();
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

fn compile_expression(c: &mut Criterion) {
    c.bench_function("compile/expression", |b| {
        b.iter(|| {
            black_box(
                PipelineBuilder::new("benchmark")
                    .unwrap()
                    .add_node("calculate", Box::new(expression_operator()))
                    .unwrap()
                    .compile_batch(&UdfRegistry::new().snapshot())
                    .unwrap(),
            )
        });
    });
}

fn execute_expression(c: &mut Criterion) {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let plan = expression_plan();
    let input = expression_input();
    c.bench_function("execute/expression_1024_rows", |b| {
        b.to_async(&runtime).iter(|| {
            let inputs = BTreeMap::from([("input".into(), input.clone())]);
            async {
                black_box(
                    plan.execute(inputs, ExecutionOptions::default())
                        .await
                        .unwrap(),
                )
            }
        });
    });
}

fn create_datafusion_runtime(c: &mut Criterion) {
    let config = DataFusionConfig::default();
    c.bench_function("execute/datafusion_runtime_new", |b| {
        b.iter(|| black_box(DataFusionRuntime::new(black_box(config)).unwrap()));
    });

    let snapshot = UdfRegistry::new().snapshot();
    let references: [UdfReference; 0] = [];
    c.bench_function("execute/datafusion_runtime_new_register_udfs", |b| {
        b.iter(|| {
            let mut runtime = DataFusionRuntime::new(black_box(config)).unwrap();
            runtime
                .register_udfs(black_box(&snapshot), black_box(&references))
                .unwrap();
            black_box(runtime)
        });
    });
}

#[derive(Debug)]
struct BenchmarkExternalPayload {
    rows: usize,
}

impl ExternalPayload for BenchmarkExternalPayload {
    fn backend(&self) -> &'static str {
        "benchmark"
    }

    fn len(&self) -> usize {
        self.rows
    }

    fn estimated_bytes(&self) -> usize {
        self.rows.saturating_mul(8)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct PassthroughOperator {
    inputs: [Port; 1],
    outputs: [Port; 1],
}

impl PassthroughOperator {
    fn new() -> Self {
        Self {
            inputs: [Port::new("input", BatchKind::Array, true, None).unwrap()],
            outputs: [Port::new("output", BatchKind::Array, true, None).unwrap()],
        }
    }
}

impl OperatorMetadata for PassthroughOperator {
    fn name(&self) -> &'static str {
        "passthrough"
    }

    fn input_ports(&self) -> &[Port] {
        &self.inputs
    }

    fn output_ports(&self) -> &[Port] {
        &self.outputs
    }

    fn configuration(&self) -> JsonMap {
        BTreeMap::new()
    }
}

#[async_trait]
impl BatchOperator for PassthroughOperator {
    async fn process(
        &mut self,
        inputs: &BTreeMap<String, Batch>,
        _context: &BatchOperatorContext<'_>,
    ) -> Result<BTreeMap<String, Batch>> {
        let output = inputs
            .get("input")
            .cloned()
            .ok_or_else(|| CalcFlowError::Internal {
                message: "benchmark passthrough input is missing".into(),
            })?;
        Ok(BTreeMap::from([("output".into(), output)]))
    }
}

fn external_passthrough_plan() -> calc_flow::BatchExecutionPlan {
    PipelineBuilder::new("external passthrough benchmark")
        .unwrap()
        .add_node(
            "passthrough",
            Box::new(PassthroughOperator::new()) as Box<dyn BatchOperator>,
        )
        .unwrap()
        .compile_batch(&UdfRegistry::new().snapshot())
        .unwrap()
}

fn external_passthrough_input() -> Batch {
    Batch::external(
        Arc::new(BenchmarkExternalPayload { rows: 1_000 }),
        BatchMetadata::default(),
    )
    .unwrap()
}

fn execute_external_passthrough(c: &mut Criterion) {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let plan = external_passthrough_plan();
    assert!(!plan.requires_datafusion());
    let input = external_passthrough_input();
    c.bench_function("execute/external_passthrough_1000_rows", |b| {
        b.to_async(&runtime).iter(|| {
            let inputs = BTreeMap::from([("input".into(), input.clone())]);
            async {
                black_box(
                    plan.execute(inputs, ExecutionOptions::default())
                        .await
                        .unwrap(),
                )
            }
        });
    });
}

fn encode_canonical_json(c: &mut Criterion) {
    let rows = vec![json!({"b": 2, "a": 1}); 16];
    let value = json!({
        "z": rows,
        "a": {"nested": true, "sequence": 42},
    });
    c.bench_function("json/canonical_nested", |b| {
        b.iter(|| black_box(canonical_json(black_box(&value)).unwrap()));
    });
}

struct RunnerBenchSource {
    input: tokio::sync::mpsc::Receiver<Batch>,
    sequence: u64,
}

#[async_trait]
impl calc_flow::StreamSource for RunnerBenchSource {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::Unsupported,
            delivery: SourceDeliveryCapability::Lossy,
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
        let Some(batch) = self.input.recv().await else {
            return Ok(None);
        };
        let cursor = Cursor::unbound(self.sequence.to_be_bytes().to_vec(), JsonMap::new())?;
        self.sequence = self
            .sequence
            .checked_add(1)
            .expect("benchmark source sequence exhausted");
        Ok(Some(SourceEvent::Data { batch, cursor }))
    }

    async fn close(&mut self) -> Result<()> {
        self.input.close();
        Ok(())
    }
}

struct RunnerBenchSink {
    output: tokio::sync::mpsc::Sender<Batch>,
}

#[async_trait]
impl StreamSink for RunnerBenchSink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.output
            .send(batch.clone())
            .await
            .map_err(|_| CalcFlowError::Internal {
                message: "benchmark output receiver closed".into(),
            })
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

fn stream_runner_single_input(c: &mut Criterion) {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let plan = PipelineBuilder::new("single-input-runner")
        .unwrap()
        .add_node(
            "project",
            Box::new(
                ExpressionOperator::new("project", "", vec!["value".into()], None, vec![]).unwrap(),
            ),
        )
        .unwrap()
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
        )
        .unwrap();
    let (input_sender, input_receiver) = tokio::sync::mpsc::channel(1);
    let (output_sender, output_receiver) = tokio::sync::mpsc::channel(1);
    let output_receiver = tokio::sync::Mutex::new(output_receiver);
    let runner = StreamingRunner::without_checkpoints(
        plan,
        BTreeMap::from([(
            "input".into(),
            SourceBinding::new(RunnerBenchSource {
                input: input_receiver,
                sequence: 0,
            }),
        )]),
        BTreeMap::from([(
            "output".into(),
            vec![
                SinkBinding::ordinary(
                    "output",
                    RunnerBenchSink {
                        output: output_sender,
                    },
                )
                .unwrap(),
            ],
        )]),
    )
    .unwrap();
    let job = runtime.block_on(runner.start()).unwrap();
    let input = Batch::table(
        vec![
            RecordBatch::try_from_iter(vec![(
                "value",
                Arc::new(Int64Array::from_iter_values([1])) as _,
            )])
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    c.bench_function("stream/runner_single_input_1_row", |b| {
        b.to_async(&runtime).iter(|| async {
            input_sender.send(input.clone()).await.unwrap();
            let output = output_receiver.lock().await.recv().await.unwrap();
            assert_eq!(output.num_rows(), 1);
            black_box(output)
        });
    });
    drop(input_sender);
    drop(runtime.block_on(job.shutdown()));
}

fn stream_message(rows: usize) -> StreamMessage {
    StreamMessage::data(
        Batch::external(
            Arc::new(BenchmarkExternalPayload { rows }),
            BatchMetadata::default(),
        )
        .unwrap(),
    )
}

fn stream_channel_roundtrip(c: &mut Criterion) {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let budget = EdgeBudget {
        max_rows: 1_024,
        max_bytes: 1 << 20,
    };
    let data_channel = tokio::sync::Mutex::new(edge_channel("bench/data", budget).unwrap());
    let data = stream_message(128);
    c.bench_function("stream/channel_data_roundtrip", |b| {
        b.to_async(&runtime).iter(|| async {
            let mut channel = data_channel.lock().await;
            let (sender, receiver) = &mut *channel;
            sender.send(data.clone()).await.unwrap();
            black_box(receiver.recv().await.unwrap().unwrap())
        });
    });

    // Control constructors intentionally remain crate-private. A zero-row,
    // zero-byte public data envelope exercises the same message-only channel
    // charge, queue lock, wakeup, and reservation-release path without
    // widening the runtime's control-construction API for a benchmark.
    let control_channel =
        tokio::sync::Mutex::new(edge_channel("bench/control-cost", budget).unwrap());
    let control_cost = stream_message(0);
    c.bench_function("stream/channel_control_cost_roundtrip", |b| {
        b.to_async(&runtime).iter(|| async {
            let mut channel = control_channel.lock().await;
            let (sender, receiver) = &mut *channel;
            sender.send(control_cost.clone()).await.unwrap();
            black_box(receiver.recv().await.unwrap().unwrap())
        });
    });
}

struct StreamPassthroughOperator {
    inputs: [Port; 1],
    outputs: [Port; 1],
}

impl StreamPassthroughOperator {
    fn new() -> Self {
        Self {
            inputs: [Port::new("input", BatchKind::Array, true, None).unwrap()],
            outputs: [Port::new("output", BatchKind::Array, true, None).unwrap()],
        }
    }
}

impl OperatorMetadata for StreamPassthroughOperator {
    fn name(&self) -> &'static str {
        "stream-passthrough"
    }

    fn input_ports(&self) -> &[Port] {
        &self.inputs
    }

    fn output_ports(&self) -> &[Port] {
        &self.outputs
    }

    fn configuration(&self) -> JsonMap {
        BTreeMap::new()
    }
}

#[async_trait]
impl StreamOperator for StreamPassthroughOperator {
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
        _watermark: calc_flow::EventTime,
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

fn stream_unary_operator_overhead(c: &mut Criterion) {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let operator = StreamPassthroughOperator::new();
    let collector = EdgeCollector::new(operator.output_ports().to_vec());
    let state = tokio::sync::Mutex::new((operator, collector));
    let cancellation = CancellationToken::new();
    let job = StreamJobContext::new(1, "bench", JsonMap::new(), None, cancellation);
    let input = Batch::external(
        Arc::new(BenchmarkExternalPayload { rows: 128 }),
        BatchMetadata::default(),
    )
    .unwrap();
    c.bench_function("stream/unary_operator_overhead", |b| {
        b.to_async(&runtime).iter(|| async {
            let context = StreamOperatorContext::new(&job, "passthrough", None);
            let mut state = state.lock().await;
            let (operator, collector) = &mut *state;
            operator
                .process_data("input", input.clone(), &context, collector)
                .await
                .unwrap();
            black_box(collector.drain("output"))
        });
    });
}

fn stream_fanout(c: &mut Criterion) {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let budget = EdgeBudget {
        max_rows: 1_024,
        max_bytes: 1 << 20,
    };
    let channels = (0..4)
        .map(|index| edge_channel(format!("bench/fanout/{index}"), budget).unwrap())
        .collect::<Vec<_>>();
    let channels = tokio::sync::Mutex::new(channels);
    let message = stream_message(128);
    c.bench_function("stream/fanout_four", |b| {
        b.to_async(&runtime).iter(|| async {
            let mut channels = channels.lock().await;
            for (sender, _) in &mut *channels {
                sender.send(message.clone()).await.unwrap();
            }
            for (_, receiver) in &mut *channels {
                black_box(receiver.recv().await.unwrap().unwrap());
            }
        });
    });
}

fn stream_channel_fanin(c: &mut Criterion) {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let budget = EdgeBudget {
        max_rows: 1_024,
        max_bytes: 1 << 20,
    };
    for (name, width) in [
        ("stream/channel_fanin_2", 2),
        ("stream/channel_fanin_4", 4),
        ("stream/channel_fanin_8", 8),
    ] {
        let channels = (0..width)
            .map(|index| edge_channel(format!("bench/fanin/{width}/{index}"), budget).unwrap())
            .collect::<Vec<_>>();
        let channels = tokio::sync::Mutex::new(channels);
        let message = stream_message(128);
        c.bench_function(name, |b| {
            b.to_async(&runtime).iter(|| async {
                let mut channels = channels.lock().await;
                for (sender, _) in &mut *channels {
                    sender.send(message.clone()).await.unwrap();
                }
                for (_, receiver) in &mut *channels {
                    black_box(receiver.recv().await.unwrap().unwrap());
                }
            });
        });
    }
}

fn stream_saturated_backpressure(c: &mut Criterion) {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let budget = EdgeBudget {
        max_rows: 128,
        max_bytes: 1 << 20,
    };
    let channel = tokio::sync::Mutex::new(edge_channel("bench/backpressure", budget).unwrap());
    let message = stream_message(128);
    c.bench_function("stream/backpressure_saturated", |b| {
        b.to_async(&runtime).iter(|| async {
            let mut channel = channel.lock().await;
            let (sender, receiver) = &mut *channel;
            sender.send(message.clone()).await.unwrap();
            let blocked_send = sender.send(message.clone());
            let release_capacity = async {
                tokio::task::yield_now().await;
                black_box(receiver.recv().await.unwrap().unwrap());
            };
            let (result, ()) = tokio::join!(blocked_send, release_capacity);
            result.unwrap();
            black_box(receiver.recv().await.unwrap().unwrap());
        });
    });
}

fn execute_sql_sum_range(c: &mut Criterion) {
    use datafusion::arrow::{
        array::{Array, Float64Array, StringArray, TimestampMicrosecondArray},
        datatypes::{DataType, Field, Schema, TimeUnit},
    };

    fn value(row: i64) -> Option<f64> {
        (row % 17 != 0).then(|| {
            f64::from(u32::try_from(row).unwrap_or_else(|_| panic!("invalid benchmark row {row}")))
                + 0.5
        })
    }

    let rows = 1_024_i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("target_id", DataType::Utf8, false),
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
            false,
        ),
        Field::new("seq", DataType::Int64, false),
        Field::new("value", DataType::Float64, true),
    ]));
    let input = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from_iter_values((0..rows).map(|_| "a"))),
            Arc::new(TimestampMicrosecondArray::from_iter_values(0..rows).with_timezone("UTC")),
            Arc::new(Int64Array::from_iter_values(0..rows)),
            Arc::new((0..rows).map(value).collect::<Float64Array>()),
        ],
    )
    .unwrap();
    let inputs = BTreeMap::from([(
        "input".into(),
        Batch::table(vec![input], BatchMetadata::default()).unwrap(),
    )]);
    let query = "SELECT target_id, event_time, seq, value, \
        SUM(value) OVER (PARTITION BY target_id ORDER BY event_time \
        RANGE BETWEEN INTERVAL '1 microseconds' PRECEDING AND CURRENT ROW) AS sum_1us \
        FROM input ORDER BY seq";
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let datafusion = DataFusionRuntime::new(DataFusionConfig {
        target_partitions: 1,
        ..DataFusionConfig::default()
    })
    .unwrap();
    let warm = runtime
        .block_on(datafusion.sql(query, &inputs, None))
        .unwrap();
    assert_eq!(
        warm.table_payload()
            .unwrap()
            .batches()
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        usize::try_from(rows).unwrap()
    );
    let mut index = 0_i64;
    for batch in warm.table_payload().unwrap().batches() {
        let values = batch
            .column(4)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        for row in 0..batch.num_rows() {
            let expected = (index.saturating_sub(1).max(0)..=index)
                .filter_map(value)
                .fold(None, |total: Option<f64>, value| {
                    Some(total.unwrap_or(0.0) + value)
                });
            assert_eq!(values.is_null(row), expected.is_none(), "row {index}");
            if let Some(expected) = expected {
                assert_eq!(
                    values.value(row).to_bits(),
                    expected.to_bits(),
                    "row {index}"
                );
            }
            index += 1;
        }
    }
    assert!(
        datafusion
            .metrics()
            .iter()
            .any(|metric| metric.rolling_rewritten_windows == 1)
    );
    c.bench_function("execute/sql_sum_range_single_expiry_1024_rows", |b| {
        b.to_async(&runtime).iter(|| {
            let inputs = inputs.clone();
            let datafusion = &datafusion;
            async move { black_box(datafusion.sql(query, &inputs, None).await.unwrap()) }
        });
    });
}

criterion_group!(
    core_benchmarks,
    compile_expression,
    create_datafusion_runtime,
    execute_expression,
    execute_sql_sum_range,
    execute_external_passthrough,
    encode_canonical_json,
    stream_runner_single_input,
    stream_channel_roundtrip,
    stream_unary_operator_overhead,
    stream_fanout,
    stream_channel_fanin,
    stream_saturated_backpressure,
    rolling_state_history
);
fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect(); // nosemgrep: args
    if let [mode, options @ ..] = arguments.as_slice()
        && mode == "--cross-section-frontier"
    {
        cross_section_frontier::run(options);
        return;
    }
    core_benchmarks();
    Criterion::default().configure_from_args().final_summary();
}

mod rolling_history {
    use std::{
        cell::{Cell, OnceCell, RefCell},
        collections::VecDeque,
        time::{Duration, Instant},
    };

    use super::{
        Arc, BTreeMap, Batch, BatchMetadata, Criterion, PipelineBuilder, RecordBatch, Result,
        UdfRegistry, async_trait, json,
    };
    use calc_flow::{
        Cursor, DeliveryGuarantee, JobState, LateErrorScope, LatePolicySpec,
        NativeWatermarkCapability, ROLLING_CONFIGURATION_VERSION, ROLLING_STATE_LAYOUT_VERSION,
        ReplayPositioning, RollingFrameSpec, RollingMetrics, RollingOperator, RollingOutputSpec,
        RollingSpec, RollingValuePolicy, SinkBinding, SourceBinding, SourceCapabilities,
        SourceDeliveryCapability, SourceEvent, SourceSchema, StreamRequirements,
        StreamRuntimeConfig, StreamSink, StreamSource, StreamingRunner, WatermarkPolicy,
    };
    use criterion::SamplingMode;
    use datafusion::arrow::{
        array::{
            Array, ArrayRef, Float64Array, Int64Array, StringArray, TimestampMicrosecondArray,
        },
        datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit},
    };
    use sha2::{Digest, Sha256};
    use tokio::sync::Mutex;

    const T0: i64 = 1_767_225_600_000_000;
    const WINDOW: i64 = 60_000_000;
    const BATCH_ROWS: usize = 1_000;

    #[derive(Clone, Copy)]
    enum Case {
        DurationSum,
        SharedDurationSum,
        MixedExtrema,
        RowsSum,
        ColdRowsMean,
        WarmDurationSum,
        WarmRowsMean,
        ColdMultiGroup,
        SmallMultiGroup,
        DenseDurationSum,
    }

    impl Case {
        fn name(self) -> &'static str {
            match self {
                Self::DurationSum => "duration_sum_100k_keys1000_batch1000",
                Self::SharedDurationSum => "duration_sum_30s_60s_90s_100k_keys1000_batch1000",
                Self::MixedExtrema => "duration_min_rows_max_10k_keys64_batch1000",
                Self::RowsSum => "rows_sum20_10k_keys64_batch1000",
                Self::ColdRowsMean => "cold_rows37_mean_131074_keys1000",
                Self::WarmDurationSum => "warm_duration_sum60s_132075_keys1000",
                Self::WarmRowsMean => "warm_rows20_mean_132075_keys1000",
                Self::ColdMultiGroup => "cold_two_groups_four_outputs_131074_keys1000",
                Self::SmallMultiGroup => "small_two_groups_sum_100k_keys1000_batch1000",
                Self::DenseDurationSum => "dense_duration_sum60s_100k_keys1000_batch10000",
            }
        }

        fn rows(self) -> usize {
            match self {
                Self::SharedDurationSum
                | Self::DurationSum
                | Self::SmallMultiGroup
                | Self::DenseDurationSum => 100_000,
                Self::MixedExtrema | Self::RowsSum => 10_000,
                Self::ColdRowsMean | Self::ColdMultiGroup => 131_074,
                Self::WarmDurationSum | Self::WarmRowsMean => 132_075,
            }
        }

        fn groups(self) -> usize {
            match self {
                Self::MixedExtrema | Self::RowsSum => 64,
                _ => 1_000,
            }
        }

        fn step(self) -> i64 {
            match self {
                Self::MixedExtrema | Self::RowsSum => 10_000,
                _ => 1_000,
            }
        }

        fn observes_lanes(self) -> bool {
            matches!(
                self,
                Self::ColdRowsMean
                    | Self::WarmDurationSum
                    | Self::WarmRowsMean
                    | Self::ColdMultiGroup
            )
        }

        fn batch_sizes(self) -> Vec<usize> {
            match self {
                Self::ColdRowsMean | Self::ColdMultiGroup => vec![131_074],
                Self::WarmDurationSum | Self::WarmRowsMean => vec![1_001, 65_537, 65_537],
                Self::DenseDurationSum => vec![10_000; 10],
                _ => vec![BATCH_ROWS; self.rows() / BATCH_ROWS],
            }
        }

        fn rows_window(self) -> Option<usize> {
            match self {
                Self::SharedDurationSum
                | Self::DurationSum
                | Self::WarmDurationSum
                | Self::DenseDurationSum => None,
                Self::MixedExtrema | Self::ColdRowsMean | Self::ColdMultiGroup => Some(37),
                Self::SmallMultiGroup | Self::RowsSum | Self::WarmRowsMean => Some(20),
            }
        }

        fn window_micros(self) -> Option<i64> {
            matches!(
                self,
                Self::DurationSum
                    | Self::MixedExtrema
                    | Self::WarmDurationSum
                    | Self::SmallMultiGroup
                    | Self::DenseDurationSum
            )
            .then_some(WINDOW)
        }

        fn numerator(self, index: usize) -> i64 {
            if self.observes_lanes() {
                i64::try_from(2_048 * (index / self.groups()) + index % self.groups()).unwrap()
            } else {
                i64::try_from(index).unwrap() * 17 % 8_192 - 4_096
            }
        }

        fn outputs(self) -> Vec<RollingOutputSpec> {
            let duration = RollingFrameSpec::Duration { micros: 60_000_000 };
            let sum = |frame, output: &str| RollingOutputSpec::Sum {
                primitive_version: 1,
                input: "value".into(),
                output: output.into(),
                frame,
                min_periods: 1,
            };
            match self {
                Self::DurationSum | Self::WarmDurationSum | Self::DenseDurationSum => {
                    vec![sum(duration, "sum_60s")]
                }
                Self::SharedDurationSum => [30_000_000, 60_000_000, 90_000_000]
                    .into_iter()
                    .zip(self.names())
                    .map(|(micros, name)| sum(RollingFrameSpec::Duration { micros }, name))
                    .collect(),
                Self::SmallMultiGroup => vec![
                    sum(duration, "sum_60s"),
                    sum(RollingFrameSpec::Rows { size: 20 }, "sum_20_rows"),
                ],
                Self::RowsSum => vec![sum(RollingFrameSpec::Rows { size: 20 }, "sum_20")],
                Self::ColdRowsMean | Self::WarmRowsMean => vec![RollingOutputSpec::Mean {
                    primitive_version: 1,
                    input: "value".into(),
                    output: self.names()[0].into(),
                    frame: RollingFrameSpec::Rows {
                        size: u64::try_from(self.rows_window().unwrap()).unwrap(),
                    },
                    min_periods: 1,
                }],
                Self::MixedExtrema => vec![
                    RollingOutputSpec::Min {
                        primitive_version: 1,
                        input: "value".into(),
                        output: "min_60s".into(),
                        frame: duration,
                        min_periods: 1,
                    },
                    RollingOutputSpec::Max {
                        primitive_version: 1,
                        input: "value".into(),
                        output: "max_37".into(),
                        frame: RollingFrameSpec::Rows { size: 37 },
                        min_periods: 1,
                    },
                ],
                Self::ColdMultiGroup => multi_group_outputs(),
            }
        }

        fn names(self) -> &'static [&'static str] {
            match self {
                Self::DurationSum | Self::WarmDurationSum | Self::DenseDurationSum => &["sum_60s"],
                Self::SharedDurationSum => &["sum_30s", "sum_60s", "sum_90s"],
                Self::SmallMultiGroup => &["sum_60s", "sum_20_rows"],
                Self::RowsSum => &["sum_20"],
                Self::MixedExtrema => &["min_60s", "max_37"],
                Self::ColdRowsMean => &["mean_37"],
                Self::WarmRowsMean => &["mean_20"],
                Self::ColdMultiGroup => &["sum_a37", "mean_a37", "sum_b61", "mean_b61"],
            }
        }

        fn time(self, index: usize) -> i64 {
            let index = i64::try_from(index).unwrap();
            T0 + index * self.step() + index * 37 % 97
        }
    }

    fn scaled(value: i64) -> f64 {
        f64::from(i32::try_from(value).unwrap()) / 1024.0
    }

    fn multi_group_outputs() -> Vec<RollingOutputSpec> {
        [
            ("a", 37, "sum_a37", "mean_a37"),
            ("b", 61, "sum_b61", "mean_b61"),
        ]
        .into_iter()
        .flat_map(|(input, size, sum, mean)| {
            let frame = RollingFrameSpec::Rows { size };
            [
                RollingOutputSpec::Sum {
                    primitive_version: 1,
                    input: input.into(),
                    output: sum.into(),
                    frame,
                    min_periods: 1,
                },
                RollingOutputSpec::Mean {
                    primitive_version: 1,
                    input: input.into(),
                    output: mean.into(),
                    frame,
                    min_periods: 1,
                },
            ]
        })
        .collect()
    }

    fn second_value(case: Case, row: usize) -> f64 {
        let numerator = 12_288 * (row / case.groups()) + row % case.groups();
        f64::from(i32::try_from(numerator).unwrap()) / 2048.0
    }

    fn multi_group_reference(row: usize, groups: usize) -> [f64; 4] {
        let n = i64::try_from(row / groups).unwrap();
        let key = i64::try_from(row % groups).unwrap();
        let wa = (n + 1).min(37);
        let wb = (n + 1).min(61);
        let mean_a = (2 * n - wa + 1) * 1_024 + key;
        let mean_b = (6 * n - 3 * wb + 3) * 2_048 + key;
        [
            scaled(mean_a * wa),
            scaled(mean_a),
            f64::from(i32::try_from(mean_b * wb).unwrap()) / 2048.0,
            f64::from(i32::try_from(mean_b).unwrap()) / 2048.0,
        ]
    }

    struct Fixture {
        case: Case,
        input_schema: SchemaRef,
        output_schema: SchemaRef,
        batches: Arc<[Batch]>,
        keys: Vec<String>,
        expected: Vec<Vec<f64>>,
        max_rows: usize,
        max_bytes: usize,
        expected_sha256: String,
    }

    impl Fixture {
        fn new(case: Case) -> Self {
            let keys = (0..case.groups())
                .map(|n| format!("target_{n:04}"))
                .collect::<Vec<_>>();
            let mut input_fields = vec![
                Field::new("target_id", DataType::Utf8, false),
                Field::new(
                    "event_time",
                    DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                    false,
                ),
                Field::new("seq", DataType::Int64, false),
                Field::new("value", DataType::Float64, false),
            ];
            if matches!(case, Case::ColdMultiGroup) {
                input_fields[3] = Field::new("a", DataType::Float64, false);
                input_fields.push(Field::new("b", DataType::Float64, false));
            }
            let input_schema = Arc::new(Schema::new(input_fields));
            let mut fields = input_schema.fields().to_vec();
            fields.extend(
                case.names()
                    .iter()
                    .map(|name| Arc::new(Field::new(*name, DataType::Float64, true))),
            );
            let output_schema = Arc::new(Schema::new(fields));
            let mut batches = Vec::new();
            let mut max_bytes = 0;
            let mut start = 0;
            for rows in case.batch_sizes() {
                let end = start + rows;
                let mut arrays: Vec<ArrayRef> = vec![
                    Arc::new(StringArray::from_iter_values(
                        (start..end).map(|i| keys[i % case.groups()].as_str()),
                    )),
                    Arc::new(
                        TimestampMicrosecondArray::from_iter_values(
                            (start..end).map(|i| case.time(i)),
                        )
                        .with_timezone("UTC"),
                    ),
                    Arc::new(Int64Array::from_iter_values(
                        (start..end).map(|i| i64::try_from(i).unwrap()),
                    )),
                    Arc::new(Float64Array::from_iter_values(
                        (start..end).map(|i| scaled(case.numerator(i))),
                    )),
                ];
                if matches!(case, Case::ColdMultiGroup) {
                    arrays.push(Arc::new(Float64Array::from_iter_values(
                        (start..end).map(|i| second_value(case, i)),
                    )));
                }
                let record = RecordBatch::try_new(Arc::clone(&input_schema), arrays).unwrap();
                max_bytes = max_bytes.max(record.get_array_memory_size());
                batches.push(Batch::table(vec![record], BatchMetadata::default()).unwrap());
                start = end;
            }
            assert_eq!(start, case.rows());
            let expected = reference(case);
            let expected_sha256 = signature(&expected);
            Self {
                case,
                input_schema,
                output_schema,
                batches: Arc::from(batches),
                keys,
                expected,
                max_rows: case.batch_sizes().into_iter().max().unwrap(),
                max_bytes,
                expected_sha256,
            }
        }
    }

    fn reference(case: Case) -> Vec<Vec<f64>> {
        let mut timed = vec![VecDeque::<(i64, i64)>::new(); case.groups()];
        let mut counted = vec![VecDeque::<i64>::new(); case.groups()];
        let mut totals = vec![0_i64; case.groups()];
        let mut expected = vec![Vec::with_capacity(case.rows()); case.names().len()];
        for row in 0..case.rows() {
            let key = row % case.groups();
            let at = case.time(row);
            let value = case.numerator(row);
            let time_queue = &mut timed[key];
            while time_queue
                .front()
                .is_some_and(|(time, _)| *time <= at - WINDOW)
            {
                totals[key] -= time_queue.pop_front().unwrap().1;
            }
            time_queue.push_back((at, value));
            totals[key] += value;
            let row_queue = &mut counted[key];
            row_queue.push_back(value);
            let width = case.rows_window().unwrap_or(20);
            if row_queue.len() > width {
                row_queue.pop_front();
            }
            match case {
                Case::DurationSum | Case::WarmDurationSum | Case::DenseDurationSum => {
                    expected[0].push(scaled(totals[key]));
                }
                Case::SharedDurationSum => {
                    for (output, width) in expected
                        .iter_mut()
                        .zip([30_000_000, 60_000_000, 90_000_000])
                    {
                        let sum = (0..=row)
                            .rev()
                            .step_by(case.groups())
                            .take_while(|&prior| case.time(prior) > at - width)
                            .map(|prior| case.numerator(prior))
                            .sum();
                        output.push(scaled(sum));
                    }
                }
                Case::SmallMultiGroup => {
                    expected[0].push(scaled(totals[key]));
                    expected[1].push(scaled(row_queue.iter().sum::<i64>()));
                }
                Case::RowsSum => expected[0].push(scaled(row_queue.iter().sum::<i64>())),
                Case::ColdRowsMean | Case::WarmRowsMean => {
                    let ordinal = row / case.groups();
                    let count = width.min(ordinal + 1);
                    let mean = (2 * ordinal - (count - 1)) * 1_024 + key;
                    expected[0].push(scaled(i64::try_from(mean).unwrap()));
                }
                Case::MixedExtrema => {
                    expected[0].push(scaled(time_queue.iter().map(|(_, n)| *n).min().unwrap()));
                    expected[1].push(scaled(*row_queue.iter().max().unwrap()));
                }
                Case::ColdMultiGroup => {
                    for (column, value) in expected
                        .iter_mut()
                        .zip(multi_group_reference(row, case.groups()))
                    {
                        column.push(value);
                    }
                }
            }
        }
        expected
    }

    fn signature(columns: &[Vec<f64>]) -> String {
        let mut digest = Sha256::new();
        for column in columns {
            for value in column {
                digest.update(canonical_bits(*value).to_le_bytes());
            }
        }
        hex::encode(digest.finalize())
    }

    fn canonical_bits(value: f64) -> u64 {
        (if value == 0.0 { 0.0_f64 } else { value }).to_bits()
    }

    fn assert_value(actual: f64, expected: f64) {
        assert_eq!(canonical_bits(actual), canonical_bits(expected));
    }

    struct Source {
        batches: Arc<[Batch]>,
        schema: SchemaRef,
        max_rows: usize,
        max_bytes: usize,
        offset: usize,
    }

    #[async_trait]
    impl StreamSource for Source {
        fn capabilities(&self) -> SourceCapabilities {
            SourceCapabilities {
                replay_positioning: ReplayPositioning::Unsupported,
                delivery: SourceDeliveryCapability::Lossy,
                max_batch_rows: self.max_rows,
                max_batch_bytes: self.max_bytes,
                schema: SourceSchema::Exact(Arc::clone(&self.schema)),
                native_watermarks: NativeWatermarkCapability::NeverEmits,
            }
        }
        async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
            assert!(cursor.is_none());
            self.offset = 0;
            Ok(())
        }
        async fn next(&mut self) -> Result<Option<SourceEvent>> {
            let Some(batch) = self.batches.get(self.offset).cloned() else {
                return Ok(None);
            };
            self.offset += 1;
            Ok(Some(SourceEvent::Data {
                batch,
                cursor: Cursor::unbound(self.offset.to_be_bytes().to_vec(), BTreeMap::new())?,
            }))
        }
        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct Sink(Arc<Mutex<Vec<Batch>>>);

    #[async_trait]
    impl StreamSink for Sink {
        async fn open(&mut self) -> Result<()> {
            Ok(())
        }
        async fn write(&mut self, batch: &Batch) -> Result<()> {
            self.0.lock().await.push(batch.clone());
            Ok(())
        }
        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct CompletedRun {
        batches: Vec<Batch>,
        metrics: Option<BTreeMap<String, RollingMetrics>>,
    }

    async fn run(fixture: &Fixture, collect_metrics: bool) -> CompletedRun {
        let state = Arc::new(Mutex::new(Vec::new()));
        let spec = RollingSpec {
            configuration_version: ROLLING_CONFIGURATION_VERSION,
            state_layout_version: ROLLING_STATE_LAYOUT_VERSION,
            partition_by: vec!["target_id".into()],
            event_time: "event_time".into(),
            sequence_by: vec!["event_time".into(), "seq".into()],
            outputs: fixture.case.outputs(),
            allowed_lateness_micros: 0,
            late_policy: LatePolicySpec::Error {
                scope: LateErrorScope::Envelope,
            },
            value_policy: RollingValuePolicy::StatefulNumericV1,
        };
        let plan = PipelineBuilder::new("rolling-history-benchmark")
            .unwrap()
            .add_node(
                "rolling",
                Box::new(
                    RollingOperator::new("rolling", Arc::clone(&fixture.input_schema), spec)
                        .unwrap(),
                ),
            )
            .unwrap()
            .compile_stream(
                &UdfRegistry::new().snapshot(),
                &StreamRequirements {
                    delivery: BTreeMap::from([("output".into(), DeliveryGuarantee::BestEffort)]),
                },
            )
            .unwrap();
        let source = SourceBinding::new(Source {
            batches: Arc::clone(&fixture.batches),
            schema: Arc::clone(&fixture.input_schema),
            max_rows: fixture.max_rows,
            max_bytes: fixture.max_bytes,
            offset: 0,
        })
        .with_watermark_policy(WatermarkPolicy::BoundedOutOfOrderness {
            event_time_column: "event_time".into(),
            max_out_of_orderness: Duration::from_micros(1),
            emit_interval: Duration::from_micros(1),
            idle_timeout: None,
        });
        let job = StreamingRunner::without_checkpoints(
            plan,
            BTreeMap::from([("input".into(), source)]),
            BTreeMap::from([(
                "output".into(),
                vec![SinkBinding::ordinary("collector", Sink(Arc::clone(&state))).unwrap()],
            )]),
        )
        .unwrap()
        .with_runtime_config(StreamRuntimeConfig {
            checkpointing: false,
            ..StreamRuntimeConfig::default()
        })
        .unwrap()
        .start()
        .await
        .unwrap();
        let outcome = job.wait().await;
        assert_eq!(outcome.state, JobState::Completed, "{outcome:?}");
        let batches = state.lock().await.clone();
        let metrics = collect_metrics.then(|| job.rolling_metrics());
        drop(job);
        CompletedRun { batches, metrics }
    }

    #[derive(Clone, Copy)]
    struct LaneObservation {
        started: u64,
        parallel_rows: u64,
        numeric_rows: [u64; 3],
    }

    impl LaneObservation {
        fn from_run(case: Case, result: &CompletedRun) -> Option<(Self, serde_json::Value)> {
            let snapshot = result.metrics.as_ref()?;
            let metrics = serde_json::to_value(snapshot).unwrap();
            let rolling = metrics.get("rolling").expect("rolling node metrics");
            assert_eq!(
                rolling
                    .get("overflowed")
                    .and_then(serde_json::Value::as_bool),
                Some(false)
            );
            let observation = Self {
                started: total(counts(rolling, "numeric_lanes_started")),
                parallel_rows: total(counts(rolling, "numeric_parallel_rows")),
                numeric_rows: counts(rolling, "numeric_rows"),
            };
            assert_eq!(
                total(observation.numeric_rows),
                u64::try_from(case.rows()).unwrap()
            );
            if observation.started == 0 {
                assert_eq!(observation.parallel_rows, 0);
                if matches!(case, Case::WarmRowsMean) {
                    verify_warm_rows_serial(rolling);
                }
            } else {
                assert!(observation.started >= 2);
                assert!(observation.parallel_rows >= 64_000);
            }
            Some((observation, metrics))
        }
    }

    fn verify_warm_rows_serial(metrics: &serde_json::Value) {
        let rows = counts(metrics, "numeric_rows");
        let serial = counts(metrics, "numeric_serial_calls");
        assert!(
            rows.into_iter()
                .zip(serial)
                .all(|(rows, calls)| rows == 0 || calls > 0)
        );
        for name in [
            "numeric_general_calls",
            "numeric_parallel_calls",
            "parallel_fallback_no_work_client",
            "parallel_fallback_small_batch",
            "parallel_fallback_unsupported_plan",
            "parallel_fallback_cpu_limit",
            "parallel_fallback_prepared_ineligible",
            "parallel_fallback_lane_partition_rejected",
            "parallel_fallback_owner_busy",
            "parallel_fallback_owner_already_used",
            "parallel_fallback_generation_exhausted",
            "parallel_fallback_scratch_unrepresentable",
        ] {
            assert_eq!(counts(metrics, name), [0; 3], "{name}");
        }
    }

    fn counts(metrics: &serde_json::Value, field: &str) -> [u64; 3] {
        ["data", "watermark", "end"].map(|callback| {
            metrics
                .get(callback)
                .and_then(|value| value.get(field))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or_else(|| panic!("missing actual {callback}.{field}"))
        })
    }

    fn total(values: [u64; 3]) -> u64 {
        values
            .into_iter()
            .try_fold(0_u64, u64::checked_add)
            .unwrap()
    }

    #[derive(Clone, Copy)]
    struct LaneBounds {
        iterations: u64,
        minimum_started: u64,
        maximum_started: u64,
        minimum_parallel_rows: u64,
        maximum_parallel_rows: u64,
        minimum_numeric_rows: [u64; 3],
        maximum_numeric_rows: [u64; 3],
    }

    impl LaneBounds {
        fn observe(previous: Option<Self>, actual: LaneObservation) -> Self {
            let Some(previous) = previous else {
                return Self {
                    iterations: 1,
                    minimum_started: actual.started,
                    maximum_started: actual.started,
                    minimum_parallel_rows: actual.parallel_rows,
                    maximum_parallel_rows: actual.parallel_rows,
                    minimum_numeric_rows: actual.numeric_rows,
                    maximum_numeric_rows: actual.numeric_rows,
                };
            };
            Self {
                iterations: previous.iterations.checked_add(1).unwrap(),
                minimum_started: previous.minimum_started.min(actual.started),
                maximum_started: previous.maximum_started.max(actual.started),
                minimum_parallel_rows: previous.minimum_parallel_rows.min(actual.parallel_rows),
                maximum_parallel_rows: previous.maximum_parallel_rows.max(actual.parallel_rows),
                minimum_numeric_rows: std::array::from_fn(|i| {
                    previous.minimum_numeric_rows[i].min(actual.numeric_rows[i])
                }),
                maximum_numeric_rows: std::array::from_fn(|i| {
                    previous.maximum_numeric_rows[i].max(actual.numeric_rows[i])
                }),
            }
        }
    }

    fn validate(fixture: &Fixture, outputs: &[Batch]) {
        let mut seen = vec![false; fixture.case.rows()];
        let mut actual = vec![vec![0.0; fixture.case.rows()]; fixture.expected.len()];
        let mut count = 0;
        for batch in outputs {
            for record in batch.table_payload().unwrap().batches() {
                assert_eq!(record.schema(), fixture.output_schema);
                assert!(
                    record
                        .columns()
                        .iter()
                        .all(|column| column.null_count() == 0)
                );
                let keys = record
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                let times = record
                    .column(1)
                    .as_any()
                    .downcast_ref::<TimestampMicrosecondArray>()
                    .unwrap();
                let sequences = record
                    .column(2)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let values = record
                    .column(3)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap();
                let derived = record.columns()[fixture.input_schema.fields().len()..]
                    .iter()
                    .map(|column| column.as_any().downcast_ref::<Float64Array>().unwrap())
                    .collect::<Vec<_>>();
                for row in 0..record.num_rows() {
                    let index = usize::try_from(sequences.value(row)).unwrap();
                    assert!(index < seen.len() && !seen[index]);
                    assert_eq!(keys.value(row), fixture.keys[index % fixture.case.groups()]);
                    assert_eq!(times.value(row), fixture.case.time(index));
                    assert_value(values.value(row), scaled(fixture.case.numerator(index)));
                    for (ordinal, column) in derived.iter().enumerate() {
                        let value = column.value(row);
                        assert_value(value, fixture.expected[ordinal][index]);
                        actual[ordinal][index] = value;
                    }
                    seen[index] = true;
                    count += 1;
                }
            }
        }
        assert_eq!(count, fixture.case.rows());
        assert!(seen.into_iter().all(|value| value));
        assert_eq!(signature(&actual), fixture.expected_sha256);
        let mut position = 0;
        for batch in fixture.batches.iter() {
            for record in batch.table_payload().unwrap().batches() {
                assert_eq!(record.schema(), fixture.input_schema);
                let keys = record
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                let times = record
                    .column(1)
                    .as_any()
                    .downcast_ref::<TimestampMicrosecondArray>()
                    .unwrap();
                let sequences = record
                    .column(2)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let values = record
                    .column(3)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap();
                for row in 0..record.num_rows() {
                    assert_eq!(
                        keys.value(row),
                        fixture.keys[position % fixture.case.groups()]
                    );
                    assert_eq!(times.value(row), fixture.case.time(position));
                    assert_eq!(sequences.value(row), i64::try_from(position).unwrap());
                    assert_value(values.value(row), scaled(fixture.case.numerator(position)));
                    position += 1;
                }
            }
        }
        assert_eq!(position, fixture.case.rows());
        validate_second_column(fixture, outputs);
    }

    fn validate_second_column(fixture: &Fixture, outputs: &[Batch]) {
        if !matches!(fixture.case, Case::ColdMultiGroup) {
            return;
        }
        for batch in outputs.iter().chain(fixture.batches.iter()) {
            for record in batch.table_payload().unwrap().batches() {
                let sequences = record
                    .column(2)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                let values = record
                    .column(4)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap();
                for row in 0..record.num_rows() {
                    let index = usize::try_from(sequences.value(row)).unwrap();
                    assert_value(values.value(row), second_value(fixture.case, index));
                }
            }
        }
    }

    fn proof(
        fixture: &Fixture,
        iterations: u64,
        lanes: Option<LaneBounds>,
        snapshot: Option<&serde_json::Value>,
        last_primary_elapsed: Option<Duration>,
    ) {
        let Some(home) = std::env::var_os("CRITERION_HOME") else {
            return;
        };
        let destination = std::path::PathBuf::from(home);
        std::fs::create_dir_all(&destination).unwrap();
        let mut report = json!({"schema":"calc-flow.rolling-state-proof.v1", "case":fixture.case.name(),
            "scope":"whole-runner-plan-startup-to-completion", "input_rows":fixture.case.rows(),
            "output_rows":fixture.case.rows(), "groups":fixture.case.groups(), "batch_rows":fixture.max_rows,
            "event_step_micros":fixture.case.step(),
            "window_micros":fixture.case.window_micros(),
            "rows_window":fixture.case.rows_window(),
            "output_columns":fixture.case.names(), "tokio_workers":4,
            "checkpointing":false, "validated_all_columns":true, "validated_input_immutable":true,
            "result_sha256":fixture.expected_sha256, "validated_iterations":iterations});
        if matches!(fixture.case, Case::DurationSum) {
            report["native_metrics_validated_warmup_job"] = snapshot.unwrap().clone();
            report["last_primary_elapsed"] =
                serde_json::to_value(last_primary_elapsed.unwrap()).unwrap();
        }
        if matches!(fixture.case, Case::SharedDurationSum) {
            report["duration_windows_micros"] = json!([30_000_000, 60_000_000, 90_000_000]);
            report["last_primary_elapsed"] =
                serde_json::to_value(last_primary_elapsed.unwrap()).unwrap();
        }
        if matches!(fixture.case, Case::ColdMultiGroup) {
            report["input_columns"] = json!(["target_id", "event_time", "seq", "a", "b"]);
            report["declared_state_groups"] = json!([
                {"input":"a", "rows":37, "outputs":["sum_a37", "mean_a37"]},
                {"input":"b", "rows":61, "outputs":["sum_b61", "mean_b61"]}
            ]);
        }
        if let Some(lanes) = lanes {
            assert_eq!(lanes.iterations, iterations);
            report["native_metrics_last_validated_job"] = snapshot.unwrap().clone();
            report["native_metrics_validated_iteration"] = json!(iterations);
            report["last_primary_elapsed"] =
                serde_json::to_value(last_primary_elapsed.unwrap()).unwrap();
            let layout = fixture
                .batches
                .iter()
                .map(|batch| {
                    let records = batch.table_payload().unwrap().batches();
                    assert_eq!(records.len(), 1);
                    records[0].num_rows()
                })
                .collect::<Vec<_>>();
            assert_eq!(layout, fixture.case.batch_sizes());
            report["input_record_batch_rows"] = json!(layout);
            report["timed_seed_rows"] = json!(if matches!(
                fixture.case,
                Case::ColdRowsMean | Case::ColdMultiGroup
            ) {
                0
            } else {
                1_001
            });
            report["actual_lanes"] = json!({
                "validated_iterations":lanes.iterations,
                "minimum_lanes_started":lanes.minimum_started,
                "maximum_lanes_started":lanes.maximum_started,
                "minimum_parallel_rows":lanes.minimum_parallel_rows,
                "maximum_parallel_rows":lanes.maximum_parallel_rows,
                "callback_order":["data", "watermark", "end"],
                "minimum_numeric_rows_by_callback":lanes.minimum_numeric_rows,
                "maximum_numeric_rows_by_callback":lanes.maximum_numeric_rows,
                "scope":"one fully drained job per iteration; bounds across iterations, never worker totals"
            });
        }
        std::fs::write(
            destination.join("rolling-state-proof.json"),
            serde_json::to_vec_pretty(&report).unwrap(),
        )
        .unwrap();
    }

    fn register_group(
        c: &mut Criterion,
        runtime: &tokio::runtime::Runtime,
        name: &str,
        cases: &[Case],
    ) {
        let mut group = c.benchmark_group(name);
        group
            .sample_size(10)
            .warm_up_time(Duration::from_millis(10))
            .measurement_time(Duration::from_millis(20))
            .sampling_mode(SamplingMode::Flat);
        for &case in cases {
            let fixture = OnceCell::new();
            let validated = Cell::new(0_u64);
            let lanes = Cell::new(None);
            let last_metrics = RefCell::new(None);
            let last_primary_elapsed = Cell::new(None);
            let verify = |fixture: &Fixture, result: &CompletedRun| {
                validate(fixture, &result.batches);
                if let Some((observation, snapshot)) = LaneObservation::from_run(case, result) {
                    lanes.set(Some(LaneBounds::observe(lanes.get(), observation)));
                    drop(last_metrics.replace(Some(snapshot)));
                }
            };
            group.bench_function(case.name(), |b| {
                let fixture = fixture.get_or_init(|| {
                    let fixture = Fixture::new(case);
                    let trace_duration = matches!(case, Case::DurationSum);
                    let mut warm =
                        runtime.block_on(run(&fixture, case.observes_lanes() || trace_duration));
                    if trace_duration {
                        let metrics = warm.metrics.take().unwrap();
                        let rolling = metrics.get("rolling").unwrap();
                        assert!(!rolling.overflowed);
                        assert_eq!(rolling.data.input_rows, case.rows() as u64);
                        drop(last_metrics.replace(Some(serde_json::to_value(rolling).unwrap())));
                    }
                    verify(&fixture, &warm);
                    validated.set(1);
                    fixture
                });
                b.iter_custom(|iterations| {
                    let mut elapsed = Duration::ZERO;
                    for _ in 0..iterations {
                        let start = Instant::now();
                        let result = runtime.block_on(run(fixture, case.observes_lanes()));
                        let duration = start.elapsed();
                        elapsed += duration;
                        last_primary_elapsed.set(Some(duration));
                        verify(fixture, &result);
                        validated.set(validated.get() + 1);
                    }
                    elapsed
                });
            });
            if let Some(fixture) = fixture.get() {
                proof(
                    fixture,
                    validated.get(),
                    lanes.get(),
                    last_metrics.borrow().as_ref(),
                    last_primary_elapsed.get(),
                );
            }
        }
        group.finish();
    }

    pub(super) fn register(c: &mut Criterion) {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .unwrap();
        register_group(
            c,
            &runtime,
            "rolling_state_history",
            &[
                Case::DurationSum,
                Case::MixedExtrema,
                Case::RowsSum,
                Case::SmallMultiGroup,
                Case::DenseDurationSum,
                Case::SharedDurationSum,
            ],
        );
        register_group(
            c,
            &runtime,
            "rolling_grouped_lanes",
            &[
                Case::ColdRowsMean,
                Case::WarmDurationSum,
                Case::WarmRowsMean,
                Case::ColdMultiGroup,
            ],
        );
    }
}

fn rolling_state_history(c: &mut Criterion) {
    rolling_history::register(c);
}
