use super::*;

thread_local! {
    pub(super) static SLOT_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static CACHE_KEY_COMPARISONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn prepare_group_update(record: RecordBatch, spec: WindowSpec) -> InputBatchUpdate {
    let operator = WindowAggregateOperator::new("window", record.schema(), spec).unwrap();
    let job = crate::StreamJobContext::new(
        1,
        "window-slot-cache",
        JsonMap::new(),
        None,
        crate::CancellationToken::new(),
    );
    let context = StreamOperatorContext::new(&job, "window", None);
    let batch = Batch::table(vec![record], crate::BatchMetadata::default()).unwrap();
    operator.prepare_input_batch(&batch, &context).unwrap()
}

#[test]
fn repeated_tumbling_groups_reuse_accumulator_slots() {
    let keys = [None, Some(""), Some("same"), Some("a\0b")];
    for large in [false, true] {
        for composite in [false, true] {
            let record = string_record(
                large,
                vec![0; 8192],
                (0..8192).map(|row| keys[row % keys.len()]).collect(),
            );
            SLOT_LOOKUPS.with(|calls| calls.set(0));
            let update = prepare_group_update(record, spec(composite));
            assert_eq!(update.accumulators.len(), keys.len());
            assert_eq!(update.usage.rows, 4);
            for entry in update.accumulators.values() {
                assert!(matches!(
                    entry.aggregates.as_slice(),
                    [AccumulatorValue::SignedSum(Some(2048))]
                ));
            }
            assert_eq!(SLOT_LOOKUPS.with(std::cell::Cell::get), 4);
        }
    }
}

#[test]
fn repeated_two_window_groups_reuse_all_accumulator_slots() {
    assert_hopping_slot_reuse(2);
}

#[test]
fn repeated_three_window_groups_reuse_all_accumulator_slots() {
    assert_hopping_slot_reuse(3);
}

fn assert_hopping_slot_reuse(overlap: usize) {
    let keys = [None, Some(""), Some("same"), Some("a\0b")];
    for large in [false, true] {
        for composite in [false, true] {
            let record = string_record(
                large,
                vec![0; 8192],
                (0..8192).map(|row| keys[row % keys.len()]).collect(),
            );
            SLOT_LOOKUPS.with(|calls| calls.set(0));
            let update = prepare_group_update(record, hopping_spec(overlap, composite));
            assert_eq!(update.accumulators.len(), overlap * keys.len());
            assert_eq!(update.usage.rows, (overlap * keys.len()) as u64);
            for entry in update.accumulators.values() {
                assert!(matches!(
                    entry.aggregates.as_slice(),
                    [AccumulatorValue::SignedSum(Some(2048))]
                ));
            }
            assert_eq!(
                SLOT_LOOKUPS.with(std::cell::Cell::get),
                overlap * keys.len()
            );
        }
    }
}

#[test]
fn high_overlap_preserves_all_windows_and_map_lookups() {
    let record = string_record(false, vec![0; 128], vec![Some("same"); 128]);
    CACHE_KEY_COMPARISONS.with(|calls| calls.set(0));
    prepare_group_update(record.clone(), hopping_spec(2, false));
    assert!(CACHE_KEY_COMPARISONS.with(std::cell::Cell::get) > 0);
    SLOT_LOOKUPS.with(|calls| calls.set(0));
    CACHE_KEY_COMPARISONS.with(|calls| calls.set(0));
    let update = prepare_group_update(record, hopping_spec(8, false));
    assert_eq!(update.accumulators.len(), 8);
    assert_eq!(update.usage.rows, 8);
    let starts = update
        .accumulators
        .keys()
        .map(|key| key.start.as_micros())
        .collect::<Vec<_>>();
    assert_eq!(starts, [-70, -60, -50, -40, -30, -20, -10, 0]);
    for entry in update.accumulators.values() {
        assert!(matches!(
            entry.aggregates.as_slice(),
            [AccumulatorValue::SignedSum(Some(128))]
        ));
    }
    assert_eq!(SLOT_LOOKUPS.with(std::cell::Cell::get), 1024);
    assert_eq!(CACHE_KEY_COMPARISONS.with(std::cell::Cell::get), 0);
}

#[test]
fn hopping_slot_cache_keeps_colliding_groups_separate() {
    let groups = (0..65)
        .map(|index| format!("group{index}"))
        .collect::<Vec<_>>();
    for overlap in [2, 3, 4] {
        let record = string_record(
            false,
            vec![0; 130],
            groups
                .iter()
                .cycle()
                .take(130)
                .map(|key| Some(key.as_str()))
                .collect(),
        );
        let update = prepare_group_update(record, hopping_spec(overlap, false));
        assert_eq!(update.accumulators.len(), overlap * groups.len());
        assert_eq!(update.usage.rows, (overlap * groups.len()) as u64);
        for entry in update.accumulators.values() {
            assert!(matches!(
                entry.aggregates.as_slice(),
                [AccumulatorValue::SignedSum(Some(2))]
            ));
        }
    }
}

fn hopping_spec(overlap: usize, composite: bool) -> WindowSpec {
    let mut spec = spec(composite);
    spec.geometry = WindowGeometry::Hopping {
        size_micros: (overlap * 10) as u64,
        slide_micros: 10,
    };
    spec
}

#[test]
fn slot_cache_keeps_colliding_groups_separate() {
    let groups = (0..65)
        .map(|index| format!("group{index}"))
        .collect::<Vec<_>>();
    let record = string_record(
        false,
        vec![0; 130],
        groups
            .iter()
            .cycle()
            .take(130)
            .map(|key| Some(key.as_str()))
            .collect(),
    );
    let update = prepare_group_update(record, spec(false));
    assert_eq!(update.accumulators.len(), 65);
    assert_eq!(update.usage.rows, 65);
    for entry in update.accumulators.values() {
        assert!(matches!(
            entry.aggregates.as_slice(),
            [AccumulatorValue::SignedSum(Some(2))]
        ));
    }
}

#[test]
fn slot_cache_keeps_out_of_order_and_hopping_windows_separate() {
    let hopping = WindowSpec::hopping("time", Duration::from_micros(20), Duration::from_micros(10))
        .unwrap()
        .group_by(["group"])
        .unwrap()
        .aggregate(AggregateFunction::Sum, "value", "total")
        .unwrap();
    for (spec, expected) in [
        (spec(false), BTreeMap::from([(0, 3), (10, 2)])),
        (hopping, BTreeMap::from([(-10, 3), (0, 5), (10, 2)])),
        (
            hopping_spec(3, false),
            BTreeMap::from([(-20, 3), (-10, 5), (0, 5), (10, 2)]),
        ),
        (
            hopping_spec(4, false),
            BTreeMap::from([(-30, 3), (-20, 5), (-10, 5), (0, 5), (10, 2)]),
        ),
    ] {
        let record = string_record(false, vec![0, 10, 0, 10, 0], vec![Some("same"); 5]);
        let update = prepare_group_update(record, spec);
        let totals = update
            .accumulators
            .iter()
            .map(|(key, entry)| {
                let [AccumulatorValue::SignedSum(Some(total))] = entry.aggregates.as_slice() else {
                    panic!("expected a signed sum");
                };
                (key.start.as_micros(), *total)
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(totals, expected);
    }
}

fn string_record(large: bool, times: Vec<i64>, groups: Vec<Option<&str>>) -> RecordBatch {
    let len = times.len();
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "time",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new(
            "group",
            if large {
                DataType::LargeUtf8
            } else {
                DataType::Utf8
            },
            true,
        ),
        Field::new("partition", DataType::Int64, false),
        Field::new("value", DataType::Int64, false),
    ]));
    let group: ArrayRef = if large {
        Arc::new(LargeStringArray::from(groups))
    } else {
        Arc::new(StringArray::from(groups))
    };
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(TimestampMicrosecondArray::from(times)),
            group,
            Arc::new(Int64Array::from(vec![7; len])),
            Arc::new(Int64Array::from(vec![1; len])),
        ],
    )
    .unwrap()
}

fn spec(composite: bool) -> WindowSpec {
    WindowSpec::tumbling("time", Duration::from_micros(10))
        .unwrap()
        .group_by(if composite {
            vec!["group", "partition"]
        } else {
            vec!["group"]
        })
        .unwrap()
        .aggregate(AggregateFunction::Sum, "value", "total")
        .unwrap()
}

#[test]
fn repeated_string_groups_do_not_allocate_owned_scalars() {
    for large in [false, true] {
        for composite in [false, true] {
            let record = string_record(large, vec![0; 64], vec![Some("key\0with escape"); 64]);
            let spec = spec(composite);
            let operator =
                WindowAggregateOperator::new("window", record.schema(), spec.clone()).unwrap();
            let columns = RecordColumns::new(&record, &spec, &operator.compiled, "window").unwrap();
            let mut scratch = BatchScratch::new(WindowStateUsage { rows: 0, bytes: 0 }, 1);
            scratch
                .intern_group(&columns, 0, "window", &spec.group_by)
                .unwrap();
            let allocation = allocation_counter::measure(|| {
                for row in 1..64 {
                    assert_eq!(
                        scratch
                            .intern_group(&columns, row, "window", &spec.group_by)
                            .unwrap(),
                        0
                    );
                }
            });
            assert_eq!(
                allocation.count_total, 0,
                "large={large}, composite={composite}: {allocation:?}"
            );
        }
    }
}

#[tokio::test]
async fn existing_string_groups_share_values_across_batches_and_close() {
    let long = "group\0".repeat(1024);
    for large in [false, true] {
        let record = string_record(large, vec![0; 2], vec![Some(&long), None]);
        let mut operator =
            WindowAggregateOperator::new("window", record.schema(), spec(true)).unwrap();
        let job = crate::StreamJobContext::new(
            1,
            "shared-window-groups",
            JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        let batch = Batch::table(vec![record], crate::BatchMetadata::default()).unwrap();
        operator
            .process_data("input", batch.clone(), &context, &mut output)
            .await
            .unwrap();
        // Keep the first batch alive so address equality proves shared ownership.
        let original = operator.state.accumulators.clone();
        operator.checkpoint(crate::Epoch::INITIAL).unwrap();
        for _ in 0..3 {
            operator
                .process_data("input", batch.clone(), &context, &mut output)
                .await
                .unwrap();
            for (key, entry) in &operator.state.accumulators {
                assert_eq!(
                    entry.group_values.as_ptr(),
                    original[key].group_values.as_ptr()
                );
                assert!(matches!(
                    entry.aggregates.as_slice(),
                    [AccumulatorValue::SignedSum(Some(_))]
                ));
            }
        }
        operator
            .on_watermark(EventTime::from_micros(10), &context, &mut output)
            .await
            .unwrap();
        assert!(operator.state.accumulators.is_empty());
        assert_eq!(operator.state.checkpoint_marks.len(), 2);
        for (key, mark) in &operator.state.checkpoint_marks {
            assert_eq!(
                mark.closed_group_values.as_ref().unwrap().as_ptr(),
                original[key].group_values.as_ptr()
            );
        }
        assert_eq!(output.drain("output")[0].as_data().unwrap().num_rows(), 2);
    }
}

#[tokio::test]
async fn closed_sum_chunks_keep_only_their_own_timestamp_buffers() {
    let names = (0..130).map(|i| format!("s{i:03}")).collect::<Vec<_>>();
    let groups = names.iter().rev().map(|key| Some(key.as_str())).collect();
    let record = string_record(false, vec![0; names.len()], groups);
    let mut operator =
        WindowAggregateOperator::new("window", record.schema(), spec(false)).unwrap();
    let job = crate::StreamJobContext::new(
        1,
        "bounded-window-output",
        JsonMap::new(),
        None,
        crate::CancellationToken::new(),
    );
    let context = StreamOperatorContext::new(&job, "window", None)
        .with_output_budget(crate::EdgeBudget::new(64, 2052).unwrap());
    let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
    let batch = Batch::table(vec![record], crate::BatchMetadata::default()).unwrap();
    operator
        .process_data("input", batch, &context, &mut output)
        .await
        .unwrap();
    operator.on_end(&context, &mut output).await.unwrap();
    let messages = output.drain("output");
    assert_eq!(messages.len(), 3);
    for (i, message) in messages.iter().enumerate() {
        let batch = message.as_data().unwrap();
        assert_eq!(batch.num_rows(), [64, 64, 2][i]);
        assert_eq!(batch.metadata().sequence(), u64::try_from(i).unwrap());
        assert_eq!(batch.estimated_bytes().unwrap(), batch.num_rows() * 32 + 4);
        let record = &batch.table_payload().unwrap().batches()[0];
        let groups = record
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert!(
            groups.iter().eq(names
                .iter()
                .skip(i * 64)
                .take(64)
                .map(|key| Some(key.as_str())))
        );
        let retained = record.column(0).to_data().buffers()[0].capacity();
        assert!(
            retained <= 64 * size_of::<i64>(),
            "retained {retained} timestamp bytes"
        );
    }
}

#[derive(Default)]
pub(super) struct RejectSecond(Option<Batch>);

#[async_trait]
impl StreamCollector for RejectSecond {
    async fn emit(&mut self, _port: &str, batch: Batch) -> Result<()> {
        if self.0.is_some() {
            return Err(operator_error("window", "second chunk rejected"));
        }
        self.0 = Some(batch);
        Ok(())
    }
}

#[tokio::test]
async fn grouped_sum_preflights_every_chunk_before_delivery_and_retries_in_order() {
    let record = string_record(
        false,
        vec![0, 0, 0, 10],
        vec![Some("z\0last"), Some("b"), Some("a"), Some("a")],
    );
    let mut operator =
        WindowAggregateOperator::new("window", record.schema(), spec(false)).unwrap();
    let job = crate::StreamJobContext::new(
        1,
        "retry-window-output",
        JsonMap::new(),
        None,
        crate::CancellationToken::new(),
    );
    let context = |bytes| {
        StreamOperatorContext::new(&job, "window", None)
            .with_output_budget(crate::EdgeBudget::new(4, bytes).unwrap())
    };
    let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
    let batch = Batch::table(vec![record], crate::BatchMetadata::default()).unwrap();
    let watermark = EventTime::from_micros(10);
    operator
        .process_data("input", batch, &context(62), &mut output)
        .await
        .unwrap();
    let original = operator.state.accumulator_bytes;
    let error = operator
        .on_watermark(watermark, &context(33), &mut output)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("one window output row requires 38 bytes")
    );
    operator.state.next_output_sequence = u64::MAX - 1;
    let error = operator
        .on_watermark(watermark, &context(62), &mut output)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("sequence overflowed before emission")
    );
    assert!(output.drain("output").is_empty());
    operator.state.next_output_sequence = 0;
    let mut reject = RejectSecond::default();
    let error = operator
        .on_watermark(watermark, &context(62), &mut reject)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("second chunk rejected"));
    let first = reject.0.unwrap();
    assert_eq!(first.metadata().sequence(), 0);
    assert_eq!(first.num_rows(), 2);
    assert_eq!(first.estimated_bytes().unwrap(), 62);
    assert_eq!(operator.state.accumulator_bytes, original);
    assert_eq!(operator.state.accumulators.len(), 4);
    assert_eq!(operator.state.checkpoint_marks.len(), 4);
    assert!(operator.state.last_input_watermark.is_none());

    operator
        .on_watermark(watermark, &context(62), &mut output)
        .await
        .unwrap();
    let chunks = output.drain("output");
    assert_eq!(chunks.len(), 2);
    let retry = chunks[0].as_data().unwrap();
    assert_eq!(retry.metadata().sequence(), 1);
    assert_eq!(
        retry.table_payload().unwrap().batches(),
        first.table_payload().unwrap().batches()
    );
    let last = chunks[1].as_data().unwrap();
    assert_eq!(last.metadata().sequence(), 2);
    assert_eq!(last.estimated_bytes().unwrap(), 38);
    assert_eq!(operator.state.accumulators.len(), 1);
    assert_eq!(
        operator.state.accumulator_bytes,
        window_state_usage(&operator.state.accumulators).bytes
    );
    assert_eq!(operator.state.checkpoint_marks.len(), 1);
}

#[tokio::test]
async fn grouped_sum_chunks_match_the_reference_for_floats_unsigned_and_nulls() {
    let values: [ArrayRef; 3] = [
        Arc::new(Float64Array::from(vec![
            1e20,
            1.0,
            -1e20,
            2.25,
            f64::INFINITY,
        ])),
        Arc::new(UInt64Array::from(vec![1, 2, 3, 4, u64::MAX])),
        Arc::new(Int64Array::from(vec![
            Some(1),
            Some(2),
            Some(-2),
            None,
            Some(4),
        ])),
    ];
    for values in values {
        let input = RecordBatch::try_from_iter([
            (
                "time",
                Arc::new(TimestampMicrosecondArray::from(vec![0; 5])) as ArrayRef,
            ),
            (
                "group",
                Arc::new(StringArray::from(vec!["a", "a", "a", "b", "c"])),
            ),
            ("value", values),
        ])
        .unwrap();
        let mut operator =
            WindowAggregateOperator::new("window", input.schema(), spec(false)).unwrap();
        let job = crate::StreamJobContext::new(
            1,
            "sum-reference",
            JsonMap::new(),
            None,
            crate::CancellationToken::new(),
        );
        let context = StreamOperatorContext::new(&job, "window", None)
            .with_output_budget(crate::EdgeBudget::new(2, 1024).unwrap());
        let batch = Batch::table(vec![input], crate::BatchMetadata::default()).unwrap();
        let mut output = crate::EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("input", batch, &context, &mut output)
            .await
            .unwrap();
        let reference = build_output_record(
            &operator.state.accumulators,
            &operator.spec,
            &operator.compiled,
            operator.output_ports[0].schema().unwrap(),
            "window",
        )
        .unwrap();
        operator.on_end(&context, &mut output).await.unwrap();
        let messages = output.drain("output");
        assert_eq!(messages.len(), 2);
        for (i, message) in messages.iter().enumerate() {
            let batch = message.as_data().unwrap();
            assert_eq!(
                batch.table_payload().unwrap().batches()[0],
                reference.slice(2 * i, [2, 1][i])
            );
        }
    }
}
