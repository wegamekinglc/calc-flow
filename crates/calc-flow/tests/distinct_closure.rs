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

struct NoProgress(Arc<AtomicUsize>, SourceBoundedness);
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
impl StreamSource for NoProgress {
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
            native_watermarks: NativeWatermarkCapability::NeverEmits,
        }
    }
    async fn open(&mut self, _: Option<Cursor>) -> Result<()> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        Ok(None)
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
            SourceBinding::new(NoProgress(opened.clone(), SourceBoundedness::Unknown))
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

#[tokio::test]
async fn test_window_finality_matches_original_source_column_or_bounded_eof() {
    let input = table_input("events", schema(), InputOptions::default())
        .unwrap()
        .sql("SELECT ts AS window_ts, q FROM input")
        .unwrap();
    let start = EventTime::from_micros(0);
    let end = EventTime::from_micros(10);
    let budget = StateBudget::new(2, 8 << 20).unwrap();
    let distinct = input
        .distinct(
            vec!["q".into()],
            DistinctSpec::closed_window("window_ts", start, end, budget).unwrap(),
        )
        .unwrap();
    let order = input
        .top_k(
            1,
            vec![SortKey::new("q", SortDirection::Ascending, NullPlacement::Last).unwrap()],
            SortSpec::closed_window(SortWindow::new("window_ts", start, end).unwrap(), budget)
                .unwrap(),
        )
        .unwrap();
    let generated = |column: &str| WatermarkPolicy::BoundedOutOfOrderness {
        event_time_column: column.into(),
        max_out_of_orderness: Duration::from_micros(1),
        emit_interval: Duration::ZERO,
        idle_timeout: None,
    };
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
                    SourceBinding::new(NoProgress(Arc::clone(&opened), boundedness))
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
