use calc_flow::{
    arrow::datatypes::{DataType, Field, Schema, TimeUnit},
    *,
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

struct Source(Arc<AtomicUsize>, SourceBoundedness, Option<EventTime>);
struct Sink;
#[async_trait::async_trait]
impl StreamSink for Sink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }
    async fn write(&mut self, _: &Batch) -> Result<()> {
        Ok(())
    }
    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}
fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        Field::new(
            "other_ts",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        ),
        Field::new("q", DataType::Int64, true),
    ]))
}
#[async_trait::async_trait]
impl StreamSource for Source {
    fn boundedness(&self) -> SourceBoundedness {
        self.1
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::Unsupported,
            delivery: SourceDeliveryCapability::Lossless,
            max_batch_rows: 2,
            max_batch_bytes: 1024,
            schema: SourceSchema::Exact(schema()),
            native_watermarks: if self.2.is_some() {
                NativeWatermarkCapability::EmitsNative
            } else {
                NativeWatermarkCapability::NeverEmits
            },
        }
    }
    async fn open(&mut self, _: Option<Cursor>) -> Result<()> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        Ok(self.2.take().map(SourceEvent::Watermark))
    }
    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}
#[tokio::test]
async fn test_window_rejects_unknown_source_without_closure_before_open() {
    let opened = Arc::new(AtomicUsize::new(0));
    let input = table_input("events", schema(), InputOptions::default()).unwrap();
    let output = input
        .distinct(
            vec!["q".into()],
            DistinctSpec::closed_window(
                "ts",
                EventTime::from_micros(0),
                EventTime::from_micros(10),
                StateBudget::new(2, 8 << 20).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    let program = Program::new(
        "closure",
        CompileMode::Stream,
        BTreeMap::from([("out".into(), output)]),
    )
    .unwrap();
    let plan = program
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
            &CompileOptions::default(),
        )
        .await
        .unwrap();
    let runner = StreamingRunner::without_checkpoints(
        plan,
        BTreeMap::from([(
            "events".into(),
            SourceBinding::new(Source(opened.clone(), SourceBoundedness::Unknown, None))
                .with_watermark_policy(WatermarkPolicy::Disabled { idle_timeout: None }),
        )]),
        BTreeMap::from([(
            "out".into(),
            vec![SinkBinding::ordinary("sink", Sink).unwrap()],
        )]),
    )
    .unwrap();
    let Err(error) = runner.start().await else {
        panic!("missing closure accepted")
    };
    assert!(error.to_string().contains("finality_unproven"), "{error}");
    assert_eq!(opened.load(Ordering::SeqCst), 0);
}

fn distinct_window(input: &TableExpr, time: &str) -> TableExpr {
    let start = EventTime::from_micros(0);
    let end = EventTime::from_micros(10);
    let budget = StateBudget::new(2, 8 << 20).unwrap();
    input
        .distinct(
            vec!["q".into()],
            DistinctSpec::closed_window(time, start, end, budget).unwrap(),
        )
        .unwrap()
}

fn order_window(input: &TableExpr, time: &str) -> TableExpr {
    let start = EventTime::from_micros(0);
    let end = EventTime::from_micros(10);
    let budget = StateBudget::new(2, 8 << 20).unwrap();
    input
        .top_k(
            1,
            vec![SortKey::new("q", SortDirection::Ascending, NullPlacement::Last).unwrap()],
            SortSpec::closed_window(SortWindow::new(time, start, end).unwrap(), budget).unwrap(),
        )
        .unwrap()
}

fn generated(column: &str) -> WatermarkPolicy {
    WatermarkPolicy::BoundedOutOfOrderness {
        event_time_column: column.into(),
        max_out_of_orderness: Duration::from_micros(1),
        emit_interval: Duration::ZERO,
        idle_timeout: None,
    }
}

#[tokio::test]
async fn test_window_finality_matches_original_source_column_or_bounded_eof() {
    let input = table_input("events", schema(), InputOptions::default())
        .unwrap()
        .sql("SELECT ts AS window_ts, q FROM input")
        .unwrap();
    let distinct = distinct_window(&input, "window_ts");
    let order = order_window(&input, "window_ts");
    for (name, output) in [("distinct", distinct), ("order", order)] {
        let program = Program::new(
            name,
            CompileMode::Stream,
            BTreeMap::from([("out".into(), output)]),
        )
        .unwrap();
        for (boundedness, policy, accepted) in [
            (SourceBoundedness::Unknown, generated("ts"), true),
            (SourceBoundedness::Unknown, generated("other_ts"), false),
            (
                SourceBoundedness::Bounded,
                WatermarkPolicy::Disabled { idle_timeout: None },
                true,
            ),
        ] {
            let plan = program
                .compile_stream(
                    &UdfRegistry::new().snapshot(),
                    &StreamRequirements::default(),
                    &CompileOptions::default(),
                )
                .await
                .unwrap();
            let opened = Arc::new(AtomicUsize::new(0));
            let runner = StreamingRunner::without_checkpoints(
                plan,
                BTreeMap::from([(
                    "events".into(),
                    SourceBinding::new(Source(Arc::clone(&opened), boundedness, None))
                        .with_watermark_policy(policy),
                )]),
                BTreeMap::from([(
                    "out".into(),
                    vec![SinkBinding::ordinary("sink", Sink).unwrap()],
                )]),
            )
            .unwrap();
            let result = runner.start().await;
            if accepted {
                let job = result.unwrap();
                assert_eq!(job.wait().await.state, JobState::Completed, "{name}");
                assert_eq!(opened.load(Ordering::SeqCst), 1, "{name}");
                assert_eq!(job.status().sinks["sink"].delivered_batches, 1, "{name}");
            } else {
                let error = result.unwrap_err().to_string();
                assert!(
                    error.contains("stream.inputs.events.watermark_policy"),
                    "{error}"
                );
                assert!(error.contains("finality_unproven"), "{error}");
                assert_eq!(opened.load(Ordering::SeqCst), 0, "{name}");
            }
        }
    }
}

async fn start_windows(
    program: &Program,
    sources: BTreeMap<String, SourceBinding>,
) -> Result<StreamingJob> {
    let plan = program
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
            &CompileOptions::default(),
        )
        .await?;
    let sinks = program
        .outputs()
        .keys()
        .map(|output| {
            let sink = SinkBinding::ordinary(&format!("sink_{output}"), Sink).unwrap();
            (output.clone(), vec![sink])
        })
        .collect();
    StreamingRunner::without_checkpoints(plan, sources, sinks)?
        .start()
        .await
}

fn assert_finality_failure(result: Result<StreamingJob>, source: &str) {
    let error = result.unwrap_err().to_string();
    assert!(
        error.contains(&format!("stream.inputs.{source}.watermark_policy")),
        "{error}"
    );
    assert!(error.contains("finality_unproven"), "{error}");
}

#[tokio::test]
async fn test_shared_projection_checks_each_window_time_independently() {
    let projection = table_input("events", schema(), InputOptions::default())
        .unwrap()
        .sql("SELECT ts AS distinct_ts, other_ts AS order_ts, q FROM input")
        .unwrap();
    let program = Program::new(
        "shared-finality",
        CompileMode::Stream,
        BTreeMap::from([
            (
                "distinct".into(),
                distinct_window(&projection, "distinct_ts"),
            ),
            ("order".into(), order_window(&projection, "order_ts")),
        ]),
    )
    .unwrap();

    for column in ["ts", "other_ts"] {
        let opened = Arc::new(AtomicUsize::new(0));
        let sources = BTreeMap::from([(
            "events".into(),
            SourceBinding::new(Source(
                Arc::clone(&opened),
                SourceBoundedness::Unknown,
                None,
            ))
            .with_watermark_policy(generated(column)),
        )]);
        assert_finality_failure(start_windows(&program, sources).await, "events");
        assert_eq!(opened.load(Ordering::SeqCst), 0, "{column}");
    }

    for (boundedness, policy, watermark) in [
        (
            SourceBoundedness::Unknown,
            WatermarkPolicy::SourceProvided,
            Some(EventTime::from_micros(10)),
        ),
        (
            SourceBoundedness::Bounded,
            WatermarkPolicy::Disabled { idle_timeout: None },
            None,
        ),
    ] {
        let opened = Arc::new(AtomicUsize::new(0));
        let sources = BTreeMap::from([(
            "events".into(),
            SourceBinding::new(Source(Arc::clone(&opened), boundedness, watermark))
                .with_watermark_policy(policy),
        )]);
        let job = start_windows(&program, sources).await.unwrap();
        assert_eq!(job.wait().await.state, JobState::Completed);
        assert_eq!(opened.load(Ordering::SeqCst), 1);
        for sink in ["sink_distinct", "sink_order"] {
            assert_eq!(job.status().sinks[sink].delivered_batches, 1);
        }
    }
}

#[tokio::test]
async fn test_distinct_finality_failure_precedes_order_before_sources_open() {
    let orders = table_input("a_order", schema(), InputOptions::default()).unwrap();
    let distinct = table_input("z_distinct", schema(), InputOptions::default()).unwrap();
    let program = Program::new(
        "finality-first-error",
        CompileMode::Stream,
        BTreeMap::from([
            ("a_order".into(), order_window(&orders, "ts")),
            ("z_distinct".into(), distinct_window(&distinct, "ts")),
        ]),
    )
    .unwrap();
    let disabled = WatermarkPolicy::Disabled { idle_timeout: None };
    for (distinct_policy, expected) in [
        (disabled.clone(), "z_distinct"),
        (generated("ts"), "a_order"),
    ] {
        let opened = Arc::new(AtomicUsize::new(0));
        let sources = [
            ("a_order", disabled.clone()),
            ("z_distinct", distinct_policy),
        ]
        .into_iter()
        .map(|(name, policy)| {
            let binding = SourceBinding::new(Source(
                Arc::clone(&opened),
                SourceBoundedness::Unknown,
                None,
            ))
            .with_watermark_policy(policy);
            (name.into(), binding)
        })
        .collect();
        assert_finality_failure(start_windows(&program, sources).await, expected);
        assert_eq!(opened.load(Ordering::SeqCst), 0);
    }
}
