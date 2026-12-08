//! ASOF admission, settlement, and eviction measurements with Arrow output.

#[cfg(feature = "benchmark-internals")]
#[global_allocator]
static SYSTEM_ALLOCATOR: std::alloc::System = std::alloc::System;

#[cfg(not(feature = "benchmark-internals"))]
mod legacy {
    use async_trait::async_trait;
    use calc_flow::{
        AsofJoinSide, AsofStateLimits, Batch, BatchMetadata, CancellationToken, EventTime,
        IngressProgress, IngressProgressSnapshot, IngressState, JsonMap, OperatorMetadata,
        StreamAsofJoinOperator, StreamAsofJoinSpec, StreamCollector, StreamJobContext,
        StreamOperator, StreamOperatorContext,
    };
    use datafusion::arrow::{
        array::{Array, Int64Array, TimestampMicrosecondArray},
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };
    use serde_json::{Value, json};
    use std::{
        collections::BTreeMap,
        io::{self, Write},
        ops::Range,
        sync::Arc,
        time::{Duration, Instant},
    };

    const ROWS: usize = 100_000;
    const KEYS: usize = 64;
    const LARGE_BATCH: usize = 64_000;
    const TICK_BATCH: usize = 1_024;
    const RANGE_RUN_ROWS: usize = 4_096;
    const RANGE_ROWS: usize = 2 * RANGE_RUN_ROWS;
    const RANGE_CUTS: [usize; 3] = [17, RANGE_ROWS - 23, RANGE_ROWS];
    const LATE_SWAP: usize = 8_158;
    const SPARSE_STRIDE: usize = 32;

    #[derive(Clone, Copy)]
    enum RangeCase {
        Ordered,
        Fragmented,
        LateFragmented,
        OneHitPerRun,
    }

    impl RangeCase {
        const ALL: [Self; 4] = [
            Self::Ordered,
            Self::Fragmented,
            Self::LateFragmented,
            Self::OneHitPerRun,
        ];

        const fn name(self) -> &'static str {
            match self {
                Self::Ordered => "ordered",
                Self::Fragmented => "fragmented",
                Self::LateFragmented => "late-fragmented",
                Self::OneHitPerRun => "one-hit-per-run",
            }
        }

        fn output_rows(self, times: Range<usize>) -> impl Iterator<Item = usize> + Clone {
            times.filter(move |&time| {
                !matches!(self, Self::OneHitPerRun)
                    || time == RANGE_ROWS - 1
                    || (time < RANGE_ROWS - SPARSE_STRIDE && time % SPARSE_STRIDE == 1)
            })
        }

        const fn source_index(self, index: usize) -> usize {
            if matches!(self, Self::Fragmented)
                || matches!(self, Self::LateFragmented) && (index & !1) == LATE_SWAP
            {
                index ^ 1
            } else {
                index
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Case {
        AdmitSettle,
        EvictionTicks,
        OutOfOrder,
        CompositeKey,
    }

    impl Case {
        const ALL: [Self; 4] = [
            Self::AdmitSettle,
            Self::EvictionTicks,
            Self::OutOfOrder,
            Self::CompositeKey,
        ];

        const fn name(self) -> &'static str {
            match self {
                Self::AdmitSettle => "admit_settle_100k",
                Self::EvictionTicks => "eviction_ticks",
                Self::OutOfOrder => "out_of_order_within_watermark",
                Self::CompositeKey => "composite_key",
            }
        }

        const fn batch_rows(self) -> usize {
            if matches!(self, Self::EvictionTicks) {
                TICK_BATCH
            } else {
                LARGE_BATCH
            }
        }

        const fn reversed(self) -> bool {
            matches!(self, Self::OutOfOrder)
        }

        const fn composite(self) -> bool {
            matches!(self, Self::CompositeKey)
        }
    }

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, false),
            Field::new("subkey", DataType::Int64, false),
            Field::new(
                "time",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("sequence", DataType::Int64, false),
            Field::new("value", DataType::Int64, false),
        ]))
    }

    fn operator(case: Case) -> StreamAsofJoinOperator {
        let keys = if case.composite() {
            vec!["key".into(), "subkey".into()]
        } else {
            vec!["key".into()]
        };
        let side = |name: &str| {
            AsofJoinSide::new(
                keys.clone(),
                "time".into(),
                vec!["sequence".into()],
                name.into(),
            )
            .unwrap()
        };
        let spec = StreamAsofJoinSpec::new(
            side("left"),
            side("right"),
            Duration::ZERO,
            AsofStateLimits::new(250_000, 512 << 20).unwrap(),
        )
        .unwrap();
        StreamAsofJoinOperator::new("asof", schema(), schema(), spec).unwrap()
    }

    fn row_number(index: usize) -> i64 {
        i64::try_from(index).expect("bounded benchmark row fits i64")
    }

    fn input_batch(start: usize, len: usize, reversed: bool) -> Batch {
        let index = |offset: usize| start + if reversed { len - 1 - offset } else { offset };
        Batch::table(
            vec![input_record((0..len).map(index), KEYS)],
            BatchMetadata::default(),
        )
        .unwrap()
    }

    fn input_record(
        indices: impl Iterator<Item = usize> + Clone,
        time_stride: usize,
    ) -> RecordBatch {
        RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(Int64Array::from_iter_values(
                    indices.clone().map(|index| row_number(index % KEYS)),
                )),
                Arc::new(Int64Array::from_iter_values(
                    indices.clone().map(|index| row_number(index % 7)),
                )),
                Arc::new(
                    TimestampMicrosecondArray::from_iter_values(
                        indices.clone().map(|index| row_number(index / time_stride)),
                    )
                    .with_timezone("UTC"),
                ),
                Arc::new(Int64Array::from_iter_values(
                    indices.clone().map(row_number),
                )),
                Arc::new(Int64Array::from_iter_values(
                    indices.map(|index| row_number(index * 3)),
                )),
            ],
        )
        .unwrap()
    }

    fn prepared_batches(case: Case) -> Vec<(Batch, i64)> {
        (0..ROWS)
            .step_by(case.batch_rows())
            .map(|start| {
                let len = case.batch_rows().min(ROWS - start);
                let frontier = row_number((start + len - 1) / KEYS + 1);
                (input_batch(start, len, case.reversed()), frontier)
            })
            .collect()
    }

    fn progress(job: &StreamJobContext, frontier: i64) -> StreamOperatorContext<'_> {
        let snapshot = IngressProgressSnapshot::new(BTreeMap::from([
            (
                "left".into(),
                IngressProgress::new(IngressState::Active, Some(EventTime::from_micros(frontier))),
            ),
            (
                "right".into(),
                IngressProgress::new(IngressState::Active, Some(EventTime::from_micros(frontier))),
            ),
        ]));
        StreamOperatorContext::with_ingress_progress(
            job,
            "asof",
            Some(EventTime::from_micros(frontier)),
            snapshot,
        )
    }

    #[derive(Default)]
    struct Collector {
        output: Vec<Batch>,
    }

    #[async_trait]
    impl StreamCollector for Collector {
        async fn emit(&mut self, _port: &str, batch: Batch) -> calc_flow::Result<()> {
            self.output.push(batch);
            Ok(())
        }
    }

    fn validate_output(collector: &Collector, case: Case) -> usize {
        let mut rows = 0;
        let mut previous = None;
        for batch in &collector.output {
            for record in batch.table_payload().unwrap().batches() {
                let integer = |column: usize| {
                    record
                        .column(column)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                };
                let time = record
                    .column(2)
                    .as_any()
                    .downcast_ref::<TimestampMicrosecondArray>()
                    .unwrap();
                for row in 0..record.num_rows() {
                    let sequence = integer(3).value(row);
                    let key = integer(0).value(row);
                    let subkey = if case.composite() {
                        integer(1).value(row)
                    } else {
                        0
                    };
                    let order = (time.value(row), key, subkey, sequence);
                    assert!(previous.is_none_or(|last| last <= order));
                    previous = Some(order);
                    assert!(!integer(8).is_null(row));
                    assert_eq!(integer(8).value(row), sequence);
                    assert_eq!(integer(9).value(row), sequence * 3);
                    rows += 1;
                }
            }
        }
        assert_eq!(rows, ROWS);
        rows
    }

    fn sample(
        runtime: &tokio::runtime::Runtime,
        case: Case,
        batches: &[(Batch, i64)],
        check_sweep: bool,
    ) -> Value {
        let job = StreamJobContext::new(
            1,
            "asof-e2e",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let mut operator = operator(case);
        let input = StreamOperatorContext::new(&job, "asof", None);
        let mut collector = Collector::default();
        let started = Instant::now();
        let allocation = allocation_counter::measure(|| {
            runtime.block_on(async {
                if matches!(case, Case::EvictionTicks) {
                    let mut admitted = 0;
                    for (batch, frontier) in batches {
                        operator
                            .process_data("right", batch.clone(), &input, &mut collector)
                            .await
                            .unwrap();
                        operator
                            .process_data("left", batch.clone(), &input, &mut collector)
                            .await
                            .unwrap();
                        let context = progress(&job, *frontier);
                        operator
                            .on_watermark(
                                EventTime::from_micros(*frontier),
                                &context,
                                &mut collector,
                            )
                            .await
                            .unwrap();
                        if check_sweep {
                            admitted += batch.num_rows();
                            assert_eq!(operator.status().evicted_right_rows, admitted as u64);
                        }
                    }
                } else {
                    for (batch, _) in batches {
                        operator
                            .process_data("right", batch.clone(), &input, &mut collector)
                            .await
                            .unwrap();
                    }
                    for (batch, _) in batches {
                        operator
                            .process_data("left", batch.clone(), &input, &mut collector)
                            .await
                            .unwrap();
                    }
                    let frontier = batches.last().unwrap().1;
                    let context = progress(&job, frontier);
                    operator
                        .on_watermark(EventTime::from_micros(frontier), &context, &mut collector)
                        .await
                        .unwrap();
                }
            });
        });
        let seconds = started.elapsed().as_secs_f64();
        let output_rows = validate_output(&collector, case);
        let status = operator.status();
        assert_eq!(status.emitted_left_rows, ROWS as u64);
        assert_eq!(status.matched_rows, ROWS as u64);
        assert_eq!(
            status.evicted_right_rows + status.retained_right_rows,
            ROWS as u64
        );
        if matches!(case, Case::EvictionTicks) {
            assert!(status.evicted_right_rows > 0);
        }
        json!({
            "seconds": seconds,
            "output_rows": output_rows,
            "allocation_total_bytes": allocation.bytes_total,
            "allocation_peak_bytes": allocation.bytes_max,
            "allocation_count": allocation.count_total,
            "evicted_right_rows": status.evicted_right_rows,
            "retained_right_rows": status.retained_right_rows,
            "validated_all_rows": true,
        })
    }

    fn range_batch(indices: impl Iterator<Item = usize> + Clone) -> Batch {
        Batch::table(vec![input_record(indices, 1)], BatchMetadata::default()).unwrap()
    }

    fn range_inputs(case: RangeCase) -> [Vec<Batch>; 2] {
        if matches!(case, RangeCase::OneHitPerRun) {
            let hits = case.output_rows(0..RANGE_ROWS);
            return [
                vec![range_batch(hits.clone())],
                hits.map(|time| range_batch(time - 1..=time)).collect(),
            ];
        }
        let runs = (0..RANGE_ROWS)
            .step_by(RANGE_RUN_ROWS)
            .map(|start| {
                range_batch((start..start + RANGE_RUN_ROWS).map(|index| case.source_index(index)))
            })
            .collect::<Vec<_>>();
        [runs.clone(), runs]
    }

    fn range_geometry(case: RangeCase, inputs: &[Vec<Batch>; 2]) -> Value {
        let timed = RANGE_CUTS[0]..RANGE_CUTS[1];
        let count = case.output_rows(timed.clone()).count();
        let geometry = inputs.each_ref().map(|batches| {
            let mut locators = BTreeMap::new();
            for (run, batch) in batches.iter().enumerate() {
                let [record] = batch.table_payload().unwrap().batches() else {
                    panic!("expected one physical record per ASOF data message");
                };
                let times = record
                    .column(2)
                    .as_any()
                    .downcast_ref::<TimestampMicrosecondArray>()
                    .unwrap();
                for (row, time) in times.values().iter().copied().enumerate() {
                    assert!(locators.insert(time, (run, row)).is_none());
                }
            }
            let selected = case
                .output_rows(timed.clone())
                .map(|time| locators[&row_number(time)])
                .collect::<Vec<_>>();
            let (runs, shortest) = selected
                .chunk_by(|first, next| first.0 == next.0)
                .fold((0, count), |(runs, shortest), span| {
                    (runs + 1, shortest.min(span.len()))
                });
            let prefix = 1 + selected
                .windows(2)
                .take_while(|pair| {
                    pair[0].0 < pair[1].0 || pair[0].0 == pair[1].0 && pair[0].1 + 1 == pair[1].1
                })
                .count();
            (runs, shortest, prefix)
        });
        assert_eq!(geometry, expected_range_geometry(case, count));
        json!({"left": geometry[0], "right": geometry[1]})
    }

    fn expected_range_geometry(case: RangeCase, count: usize) -> [(usize, usize, usize); 2] {
        let min_partial = RANGE_CUTS[1] - RANGE_RUN_ROWS;
        match case {
            RangeCase::Ordered => [(2, min_partial, count); 2],
            RangeCase::Fragmented => [(2, min_partial, 1); 2],
            RangeCase::LateFragmented => [(2, min_partial, LATE_SWAP - RANGE_CUTS[0]); 2],
            RangeCase::OneHitPerRun => [(1, count, count), (count, 1, count)],
        }
    }

    fn range_sample(
        runtime: &tokio::runtime::Runtime,
        case: RangeCase,
        inputs: &[Vec<Batch>; 2],
    ) -> Value {
        let job = StreamJobContext::new(
            1,
            "asof-run-ranges",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let input = StreamOperatorContext::new(&job, "asof", None);
        let mut operator = operator(Case::AdmitSettle);
        let mut collector = Collector::default();
        runtime.block_on(async {
            for (side, batches) in [("right", &inputs[1]), ("left", &inputs[0])] {
                for batch in batches {
                    operator
                        .process_data(side, batch.clone(), &input, &mut collector)
                        .await
                        .unwrap();
                }
            }
        });
        assert!(collector.output.is_empty());
        let schema = operator.output_ports()[0].schema().unwrap().clone();
        let mut start = 0;
        let mut settlement = None;
        for (index, end) in RANGE_CUTS.into_iter().enumerate() {
            let frontier = row_number(end);
            let context = progress(&job, frontier);
            let mut advance = || {
                runtime
                    .block_on(operator.on_watermark(
                        EventTime::from_micros(frontier),
                        &context,
                        &mut collector,
                    ))
                    .unwrap();
            };
            if index == 1 {
                let started = Instant::now();
                let allocation = allocation_counter::measure(advance);
                settlement = Some((started.elapsed().as_secs_f64(), allocation));
            } else {
                advance();
            }

            assert_eq!(collector.output.len(), index + 1);
            let input = input_record(case.output_rows(start..end), 1);
            let columns = input
                .columns()
                .iter()
                .chain(input.columns())
                .cloned()
                .collect();
            let expected = RecordBatch::try_new(schema.clone(), columns).unwrap();
            assert_eq!(
                collector.output[index].table_payload().unwrap().batches(),
                &[expected]
            );
            start = end;
        }
        let status = operator.status();
        let rows = case.output_rows(0..RANGE_ROWS).count();
        let right_rows = inputs[1].iter().map(Batch::num_rows).sum::<usize>();
        assert_eq!(status.emitted_left_rows, u64::try_from(rows).unwrap());
        assert_eq!(status.matched_rows, u64::try_from(rows).unwrap());
        assert_eq!(
            status.evicted_right_rows + status.retained_right_rows,
            u64::try_from(right_rows).unwrap()
        );
        let (seconds, allocation) = settlement.unwrap();
        json!({
            "seconds": seconds,
            "output_rows": rows,
            "right_input_rows": right_rows,
            "settlement_rows": case.output_rows(RANGE_CUTS[0]..RANGE_CUTS[1]).count(),
            "allocation_total_bytes": allocation.bytes_total,
            "allocation_peak_bytes": allocation.bytes_max,
            "allocation_count": allocation.count_total,
            "evicted_right_rows": status.evicted_right_rows,
            "retained_right_rows": status.retained_right_rows,
            "validated_all_rows": true,
        })
    }

    fn range_report(runtime: &tokio::runtime::Runtime, samples: usize) -> Value {
        let cases = RangeCase::ALL.map(|case| {
            let batches = range_inputs(case);
            let geometry = range_geometry(case, &batches);
            let oracle = range_sample(runtime, case, &batches);
            let samples = (0..samples)
                .map(|_| range_sample(runtime, case, &batches))
                .collect::<Vec<_>>();
            json!({"name": case.name(), "rows": case.output_rows(0..RANGE_ROWS).count(),
                "timed_locators": geometry, "oracle": oracle, "samples": samples})
        });
        json!({"schema": "calc-flow.asof-run-ranges.v2", "scope": "second-watermark-settlement",
            "run_rows": RANGE_RUN_ROWS, "watermark_cuts": RANGE_CUTS,
            "timed_locator_metrics": ["run_count", "minimum_rows_per_run", "contiguous_prefix_rows"],
            "late_swap": [LATE_SWAP, LATE_SWAP + 1], "cases": cases})
    }

    pub(super) fn main() {
        let args = std::env::args().collect::<Vec<_>>(); // nosemgrep: args
        if args
            .get(1)
            .is_some_and(|flag| matches!(flag.as_str(), "--matched-fixture" | "--prove-ordering"))
        {
            panic!("matched fixture mode requires the benchmark-internals feature");
        }
        let check = args.iter().any(|arg| arg == "--check" || arg == "--test");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        if args.iter().any(|arg| arg == "--partial-run-ranges") {
            let samples = args
                .iter()
                .position(|arg| arg == "--samples")
                .map_or(20, |index| {
                    args.get(index + 1)
                        .expect("--samples needs a count")
                        .parse()
                        .unwrap()
                });
            let report = range_report(&runtime, if check { 0 } else { samples });
            write_report(&args, &report);
            return;
        }
        let cases = Case::ALL
            .into_iter()
            .map(|case| {
                let batches = prepared_batches(case);
                let oracle = sample(&runtime, case, &batches, true);
                let samples = if check {
                    Vec::new()
                } else {
                    (0..20)
                        .map(|_| sample(&runtime, case, &batches, false))
                        .collect::<Vec<_>>()
                };
                json!({"name":case.name(),"rows":ROWS,"oracle":oracle,"samples":samples})
            })
            .collect::<Vec<_>>();
        let report = json!({"schema":"calc-flow.asof-e2e.v1","scope":"operator-admission-settlement","cases":cases});
        write_report(&args, &report);
    }

    fn write_report(args: &[String], report: &Value) {
        let bytes = serde_json::to_vec_pretty(report).unwrap();
        if let Some(index) = args.iter().position(|arg| arg == "--output") {
            let path = std::path::Path::new(args.get(index + 1).expect("--output needs a path"));
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(path, bytes).unwrap();
        } else {
            io::stdout().write_all(&bytes).unwrap();
        }
    }
}

#[cfg(not(feature = "benchmark-internals"))]
fn main() {
    legacy::main();
}

#[cfg(feature = "benchmark-internals")]
fn main() {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>(); // nosemgrep: args
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let report = runtime
        .block_on(calc_flow::benchmark_internals::run_fixture_cli(&arguments))
        .unwrap();
    println!("{report}");
}
