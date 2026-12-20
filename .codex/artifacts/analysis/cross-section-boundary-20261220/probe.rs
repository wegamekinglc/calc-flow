/// Drive a fixed paired comparison in the archived library.
pub fn checkpoint_block(counted: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    use std::io::{BufRead, Write};
    let case = std::env::var("JOIN_CASE").unwrap();
    use datafusion::arrow::array::{Float64Array, TimestampMicrosecondArray, UInt64Array};
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
            false,
        ),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("value", DataType::Float64, true),
    ]));
    let op = CrossSectionOperator::new(
        "features",
        Arc::clone(&schema),
        CrossSectionSpec {
            configuration_version: CROSS_SECTION_CONFIGURATION_VERSION,
            state_layout_version: CROSS_SECTION_STATE_LAYOUT_VERSION,
            event_time: "ts".into(),
            entity_by: vec!["symbol".into()],
            partition_by: vec![],
            sequence_by: vec!["sequence".into()],
            grouping: CrossSectionGroupingSpec::ExactTime,
            outputs: vec![CrossSectionOutputSpec::Mean {
                primitive_version: 1,
                input: "value".into(),
                output: "mean".into(),
                min_samples: 1,
            }],
            allowed_lateness_micros: 0,
            late_policy: LatePolicySpec::Drop { metrics_version: 1 },
            value_policy: CrossSectionValuePolicy::NanExcludePreserveV1,
        },
    )
    .unwrap();
    let group = |time: i64, key: &str, value: f64| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(vec![time; 4096]).with_timezone("UTC")),
                Arc::new(StringArray::from(vec![key; 4096])),
                Arc::new(UInt64Array::from_iter_values(0..4096)),
                Arc::new(Float64Array::from(vec![value; 4096])),
            ],
        )
        .unwrap()
    };
    let left = group(1, "B", 2.0);
    let first = group(1, "A", 1.0);
    let last = group(2, "C", 3.0);
    let incoming = datafusion::arrow::compute::concat_batches(&schema, [&first, &last]).unwrap();
    let expected =
        datafusion::arrow::compute::concat_batches(&schema, [&first, &left, &last]).unwrap();
    for line in std::io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let (mut elapsed, mut peak, mut total) = (0, 0, 0);
        for _ in 0..calls.max(1) {
            let mut result = None;
            let mut run = || {
                result =
                    Some({ columnar::join_advancing(&left, &incoming, &op.compiled).unwrap() });
            };
            if calls == 0 {
                (peak, total) = counted(&mut run);
            } else {
                let started = std::time::Instant::now();
                run();
                elapsed += started.elapsed().as_nanos();
            }
            let output = result.unwrap();
            assert_eq!(output, expected);
        }
        println!("{elapsed} {peak} {total} {case} checked");
        std::io::stdout().flush().unwrap();
    }
}
