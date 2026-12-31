use super::*;
use crate::EdgeBudget;
use crate::operator::join::{join_work, reset_join_work};

fn job() -> StreamJobContext {
    StreamJobContext::new(
        1,
        "fingerprint",
        JsonMap::new(),
        None,
        CancellationToken::new(),
    )
}

fn input(record: RecordBatch) -> Batch {
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

#[tokio::test]
async fn test_static_product_owns_delivered_sequences_without_operand_gathers() {
    use crate::operator::join::{output_gather::COORDINATE_READS, runs::BUCKET_READS};

    let (left, right) = large_static_inputs(70, 4);
    let left = left.slice(2, 64);
    let sequence = left.column(1).to_data().buffers()[0].clone();
    let factors = [3.0, 5.0, 5.0, 7.0];
    let mut dimensions = right.columns().to_vec();
    dimensions[1] = Arc::new(Float64Array::from(factors.to_vec()));
    let right = RecordBatch::try_new(right.schema(), dimensions).unwrap();
    let mut operator = static_operator(true);
    let job = job();
    let context = hot_progress_context(&job, -1, EdgeBudget::new(64, 128).unwrap());
    let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
    operator
        .process_data("right", input(right), &context, &mut collector)
        .await
        .unwrap();
    COORDINATE_READS.set(0);
    BUCKET_READS.set(0);
    reset_join_work();
    operator
        .process_data("left", input(left), &context, &mut collector)
        .await
        .unwrap();
    let reads = COORDINATE_READS.get();
    let takes = join_work().output_column_takes;
    let output = collector.drain("output");
    assert_eq!(
        static_pairs(&output, true),
        (2_u16..66)
            .map(|n| (u64::from(n), 2.0 * factors[usize::from(n % 4)]))
            .collect::<Vec<_>>()
    );
    assert_eq!(output.len(), 8);
    for (index, message) in output.iter().enumerate() {
        let batch = message.as_data().unwrap();
        assert_eq!(batch.metadata().sequence(), u64::try_from(index).unwrap());
        assert_eq!(batch.estimated_bytes().unwrap(), 128);
        let record = &batch.table_payload().unwrap().batches()[0];
        assert_ne!(
            record.column(0).to_data().buffers()[0].data_ptr(),
            sequence.data_ptr()
        );
    }
    assert_eq!((reads, takes), (0, 0));
    assert_eq!(
        BUCKET_READS.get(),
        0,
        "dense dimension needs no per-row lookups"
    );
}

#[tokio::test]
async fn test_static_products_require_covered_times_and_matching_keys() {
    use crate::operator::join::runs::BUCKET_READS;

    let (left, right) = large_static_inputs(2, 2);
    let mut columns = right.columns().to_vec();
    columns[1] = Arc::new(Float64Array::from(vec![3.0, 5.0]));
    columns[3] = Arc::new(TimestampMicrosecondArray::from(vec![1, 0]).with_timezone("UTC"));
    let right = RecordBatch::try_new(right.schema(), columns).unwrap();
    let job = job();
    let context = hot_context(&job);
    // Right rows, in group ID order, cover [1, 300000001] and [0, 300000000].
    for (keys, times, expected, dense) in [
        (
            ["S001", "S000"],
            [300_000_000, 1],
            vec![(0, 10.0), (1, 6.0)],
            true,
        ),
        (["S000", "S001"], [0, 300_000_001], vec![], false),
        (
            ["S001", "S000"],
            [0, 300_000_001],
            vec![(0, 10.0), (1, 6.0)],
            false,
        ),
        (["S002", "S000"], [1, 2], vec![(1, 6.0)], false),
    ] {
        let mut operator = static_operator(true);
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("right", input(right.clone()), &context, &mut output)
            .await
            .unwrap();
        let mut columns = left.columns().to_vec();
        columns[0] = Arc::new(TimestampMicrosecondArray::from(times.to_vec()).with_timezone("UTC"));
        columns[2] = Arc::new(StringArray::from(keys.to_vec()));
        let batch = input(RecordBatch::try_new(left.schema(), columns).unwrap());
        BUCKET_READS.set(0);
        operator
            .process_data("left", batch, &context, &mut output)
            .await
            .unwrap();
        assert_eq!(static_pairs(&output.drain("output"), true), expected);
        assert_eq!(BUCKET_READS.get() == 0, dense, "{keys:?} {times:?}");
    }
}

#[test]
fn test_contiguous_product_borrows_operands_and_detaches_sliced_nullable_sequences() {
    let product = band_projection();
    let price: ArrayRef = Arc::new(Float64Array::from(vec![None, Some(-0.0), Some(3.0)]));
    let operand = price.slice(1, 2);
    for logical in [product.left_price, product.right_price] {
        assert!(Arc::ptr_eq(
            &product.contiguous_column(logical, Arc::clone(&operand)),
            &operand
        ));
    }
    let source = UInt64Array::from(vec![Some(42), None, Some(7), Some(8)]);
    for logical in [product.sequence, product.right_sequence.unwrap()] {
        let owned = product.contiguous_column(logical, Arc::new(source.slice(1, 2)));
        let owned = owned.as_primitive::<UInt64Type>();
        assert_eq!(owned.iter().collect::<Vec<_>>(), [None, Some(7)]);
        assert_ne!(
            owned.values().inner().data_ptr(),
            source.values().inner().data_ptr()
        );
        assert_ne!(
            owned.nulls().unwrap().buffer().data_ptr(),
            source.nulls().unwrap().buffer().data_ptr()
        );
        let all_valid = product.contiguous_column(logical, Arc::new(source.slice(2, 2)));
        assert!(all_valid.nulls().is_none());
    }
}

#[tokio::test]
async fn test_band_gathers_ordered_fanout_from_multiple_runs_into_owned_columns() {
    let record = |start: u64, prices: [f64; 2]| {
        let record = band_history(prices);
        let mut columns = record.columns().to_vec();
        columns[0] = Arc::new(TimestampMicrosecondArray::from(vec![0, 0]).with_timezone("UTC"));
        columns[1] = Arc::new(UInt64Array::from(vec![start, start + 1]));
        RecordBatch::try_new(record.schema(), columns).unwrap()
    };
    for (retained, incoming) in [("left", "right"), ("right", "left")] {
        let mut operator = band_operator(true);
        let job = job();
        let context = hot_progress_context(&job, -1, EdgeBudget::new(3, 72).unwrap());
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        for batch in [record(10, [2.0, 3.0]), record(20, [5.0, 7.0])].map(input) {
            operator
                .process_data(retained, batch, &context, &mut collector)
                .await
                .unwrap();
        }
        reset_join_work();
        operator
            .process_data(
                incoming,
                input(record(1, [11.0, 13.0])),
                &context,
                &mut collector,
            )
            .await
            .unwrap();
        let work = join_work();
        assert_eq!(work.output_column_takes + work.output_column_interleaves, 0);
        let messages = collector.drain("output");
        let mut actual = Vec::new();
        for (sequence, message) in messages.iter().enumerate() {
            let batch = message.as_data().unwrap();
            assert_eq!(batch.metadata().sequence(), sequence as u64);
            assert_eq!(batch.estimated_bytes().unwrap(), batch.num_rows() * 24);
            assert!(batch.num_rows() <= 3);
            for record in batch.table_payload().unwrap().batches() {
                let left = record.column(0).as_primitive::<UInt64Type>();
                let right = record.column(1).as_primitive::<UInt64Type>();
                let products = record.column(2).as_primitive::<Float64Type>();
                actual.extend(
                    left.values()
                        .iter()
                        .zip(right.values())
                        .zip(products.values())
                        .map(|((&left, &right), &value)| (left, right, value)),
                );
            }
        }
        let mut expected = Vec::new();
        for (sequence, price) in [(1, 11.0), (2, 13.0)] {
            for (other, factor) in [(10, 2.0), (11, 3.0), (20, 5.0), (21, 7.0)] {
                let (left, right) = if incoming == "left" {
                    (sequence, other)
                } else {
                    (other, sequence)
                };
                expected.push((left, right, price * factor));
            }
        }
        assert_eq!(actual, expected);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn test_band_gather_uses_job_workers_only_within_output_byte_budget() {
    use crate::runtime::streaming::morsel_pool::JobMorselOwner;

    let quotes = |rows: usize| {
        input(
            RecordBatch::try_new(
                quote_schema(),
                vec![
                    Arc::new(TimestampMicrosecondArray::from(vec![0; rows]).with_timezone("UTC")),
                    Arc::new(UInt64Array::from_iter_values(0..rows as u64)),
                    Arc::new(StringArray::from(vec!["S000"; rows])),
                    Arc::new(Float64Array::from(vec![2.0; rows])),
                ],
            )
            .unwrap(),
        )
    };
    let rows = 4 * 8_193;
    let bytes = rows * 24;
    for (workers, budget, parallel) in [(1, bytes, false), (4, bytes - 1, false), (4, bytes, true)]
    {
        let owner = JobMorselOwner::new(1, 4, Arc::default());
        owner.set_worker_limit_for_test(workers);
        let job = job().with_morsel_owner(owner.clone());
        let context = hot_progress_context(&job, -1, EdgeBudget::new(rows, budget).unwrap());
        let mut spec = band_spec();
        spec.limits = JoinStateLimits::new(10_000, 64 << 20, rows as u64).unwrap();
        let mut operator = band_operator_with_spec(true, spec);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        for (side, count) in [("left", 4), ("right", 8_193)] {
            operator
                .process_data(side, quotes(count), &context, &mut collector)
                .await
                .unwrap();
        }
        let mut row = 0;
        for (sequence, message) in collector.drain("output").iter().enumerate() {
            let batch = message.as_data().unwrap();
            assert_eq!(batch.metadata().sequence(), sequence as u64);
            assert!(batch.estimated_bytes().unwrap() <= budget);
            for record in batch.table_payload().unwrap().batches() {
                let left = record.column(0).as_primitive::<UInt64Type>();
                let right = record.column(1).as_primitive::<UInt64Type>();
                let product = record.column(2).as_primitive::<Float64Type>();
                for i in 0..record.num_rows() {
                    assert_eq!(
                        (left.value(i), right.value(i), product.value(i)),
                        (row % 4, row / 4, 4.0)
                    );
                    row += 1;
                }
            }
        }
        assert_eq!(row, rows as u64);
        assert_eq!(
            owner.started_workers() > 0,
            parallel,
            "{workers} workers, {budget} bytes"
        );
        owner.close_and_drain().await.unwrap();
    }
}

#[tokio::test]
async fn test_band_double_nan_late_in_a_window_replays_the_whole_gather() {
    let left_nan = f64::from_bits(std::hint::black_box(0x7ff8_0000_0000_0042));
    let right_nan = f64::from_bits(std::hint::black_box(0x7ff8_0000_0000_0a11));
    let left = [2.0, left_nan];
    let right = [3.0, right_nan];
    let expected = HotProjection::products(
        &Float64Array::from(vec![left[0], left[1], left[0], left[1]]),
        &Float64Array::from(vec![right[0], right[0], right[1], right[1]]),
    );
    let mut operator = band_operator(true);
    let job = job();
    let context = hot_progress_context(&job, -1, EdgeBudget::new(4, 96).unwrap());
    let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
    for (port, prices) in [("left", left), ("right", right)] {
        let mut columns = band_history(prices).columns().to_vec();
        columns[0] = Arc::new(TimestampMicrosecondArray::from(vec![0, 0]).with_timezone("UTC"));
        let record = RecordBatch::try_new(quote_schema(), columns).unwrap();
        operator
            .process_data(port, input(record), &context, &mut collector)
            .await
            .unwrap();
    }
    let messages = collector.drain("output");
    assert_eq!(messages.len(), 1);
    let batch = messages[0].as_data().unwrap();
    let record = &batch.table_payload().unwrap().batches()[0];
    let actual = record.column(2).as_primitive::<Float64Type>();
    assert!(
        actual
            .iter()
            .map(|v| v.map(f64::to_bits))
            .eq(expected.iter().map(|v| v.map(f64::to_bits)))
    );
}

#[tokio::test]
async fn test_queue_admission_reuses_measured_join_envelopes() {
    let job = job();
    let context = hot_progress_context(&job, -1, EdgeBudget::new(1, 1024).unwrap());
    let input = input(band_history([2.0, 3.0]));
    let mut allocations = Vec::new();
    for fused in [false, true] {
        let mut operator = band_operator(fused);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        for ingress in ["left", "right"] {
            operator
                .process_data(ingress, input.clone(), &context, &mut collector)
                .await
                .unwrap();
        }
        let messages = collector.drain("output");
        assert_eq!(messages.len(), 2);
        let mut costs = [crate::EnvelopeCost::ZERO; 2];
        let measured = allocation_counter::measure(|| {
            for (cost, message) in costs.iter_mut().zip(&messages) {
                *cost = crate::EnvelopeCost::of_message(message).unwrap();
            }
        });
        allocations.push(measured.count_total);
        for (sequence, (message, cost)) in messages.iter().zip(costs).enumerate() {
            let batch = message.as_data().unwrap();
            let record = &batch.table_payload().unwrap().batches()[0];
            let bytes = record
                .columns()
                .iter()
                .map(|column| column.to_data().get_slice_memory_size().unwrap())
                .sum();
            assert_eq!(cost, crate::EnvelopeCost::new(1, 1, bytes));
            assert_eq!(
                batch.metadata().sequence(),
                u64::try_from(sequence).unwrap()
            );
        }
    }
    assert_eq!(allocations, [0, 0]);
}

#[tokio::test]
async fn test_band_budget_charges_emitted_fields_and_retries_the_whole_input() {
    let mut operator = band_operator(true);
    let job = job();
    let context = hot_context(&job);
    let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
    let record = band_history([2.0, 3.0]);
    let wide_symbol = "x".repeat(2048);
    let mut columns = record.columns().to_vec();
    columns[2] = Arc::new(StringArray::from(vec![wide_symbol.as_str(); 2]));
    let input = input(RecordBatch::try_new(record.schema(), columns).unwrap());
    operator
        .process_data("left", input.clone(), &context, &mut collector)
        .await
        .unwrap();
    let rejected = hot_progress_context(&job, -1, EdgeBudget::new(1, 23).unwrap());
    let error = operator
        .process_data("right", input.clone(), &rejected, &mut collector)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("byte"), "{error}");
    assert!(collector.drain("output").is_empty());
    assert_eq!(operator.state.next_output_sequence, 0);
    assert_eq!(operator.state.next_right_row_id, 0);
    let exact = hot_progress_context(&job, -1, EdgeBudget::new(1, 24).unwrap());
    operator
        .process_data("right", input, &exact, &mut collector)
        .await
        .unwrap();
    let messages = collector.drain("output");
    assert_eq!(band_pairs(&messages, true), [(0, 4.0), (1, 9.0)]);
    for (sequence, message) in messages.iter().enumerate() {
        let batch = message.as_data().unwrap();
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.estimated_bytes().unwrap(), 24);
        assert_eq!(
            batch.metadata().sequence(),
            u64::try_from(sequence).unwrap()
        );
    }
    assert_eq!(operator.state.next_right_row_id, 2);
    assert_eq!(operator.state.next_output_sequence, 2);
    assert_eq!(operator.state.metrics.emitted_match_rows, 2);
}

#[tokio::test]
async fn test_cancelled_projected_delivery_replays_from_the_committed_sequence() {
    struct StopAfterOne<'a> {
        cancellation: &'a CancellationToken,
        output: &'a mut EdgeCollector,
    }

    #[async_trait::async_trait]
    impl crate::StreamCollector for StopAfterOne<'_> {
        async fn emit(&mut self, port: &str, batch: Batch) -> Result<()> {
            self.output.emit(port, batch).await?;
            self.cancellation.cancel();
            Ok(())
        }
    }

    let mut operator = band_operator(true);
    let active = job();
    let cancelled = job();
    let budget = EdgeBudget::new(1, 24).unwrap();
    let active_context = hot_progress_context(&active, -1, budget);
    let cancelled_context = hot_progress_context(&cancelled, -1, budget);
    let mut output = EdgeCollector::new(operator.output_ports().to_vec());
    let data = input(band_history([2.0, 3.0]));
    operator
        .process_data("left", data.clone(), &active_context, &mut output)
        .await
        .unwrap();
    let state = operator.run_core.as_ref().unwrap().fingerprint();
    let mut stopping = StopAfterOne {
        cancellation: cancelled.cancellation(),
        output: &mut output,
    };
    let error = operator
        .process_data("right", data.clone(), &cancelled_context, &mut stopping)
        .await
        .unwrap_err();
    assert!(
        error.to_string().to_lowercase().contains("cancel"),
        "{error}"
    );
    let prefix = output.drain("output");
    assert_eq!(band_pairs(&prefix, true), [(0, 4.0)]);
    assert_eq!(prefix[0].as_data().unwrap().metadata().sequence(), 0);
    assert_eq!(operator.run_core.as_ref().unwrap().fingerprint(), state);
    assert_eq!(operator.state.metrics.emitted_match_rows, 0);
    let capture = native_snapshot(&mut operator).await;
    let mut restored = band_operator(true);
    restored.restore_native(&capture).unwrap();
    for join in [&mut operator, &mut restored] {
        join.process_data("right", data.clone(), &active_context, &mut output)
            .await
            .unwrap();
        let messages = output.drain("output");
        assert_eq!(band_pairs(&messages, true), [(0, 4.0), (1, 9.0)]);
        assert_eq!(
            messages
                .iter()
                .map(|message| message.as_data().unwrap().metadata().sequence())
                .collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(join.state.metrics.emitted_match_rows, 2);
    }
}

fn nullable_quote(prices: Vec<Option<f64>>) -> RecordBatch {
    let schema = Arc::new(Schema::new(
        quote_schema()
            .fields()
            .iter()
            .map(|field| {
                field
                    .as_ref()
                    .clone()
                    .with_nullable(field.name() == "price")
            })
            .collect::<Vec<_>>(),
    ));
    let rows = prices.len();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(TimestampMicrosecondArray::from(vec![1; rows]).with_timezone("UTC")),
            Arc::new(UInt64Array::from_iter_values(
                (0..rows).map(|row| u64::try_from(row).unwrap()),
            )),
            Arc::new(StringArray::from(vec!["S000"; rows])),
            Arc::new(Float64Array::from(prices)),
        ],
    )
    .unwrap()
}

fn nullable_band_operator(left: &RecordBatch, right: &RecordBatch) -> StreamJoinOperator {
    let mut operator =
        StreamJoinOperator::new("hot-band", left.schema(), right.schema(), band_spec()).unwrap();
    operator
        .set_hot_projection(
            HotProjection {
                sequence: 1,
                right_sequence: Some(7),
                left_price: 3,
                right_price: 4,
            },
            Arc::new(Schema::new(vec![
                Field::new("sequence", DataType::UInt64, false),
                Field::new("right_sequence", DataType::UInt64, false),
                Field::new("value", DataType::Float64, true),
            ])),
        )
        .unwrap();
    operator.enable_native_checkpoint().unwrap();
    operator
}

#[tokio::test]
async fn test_nullable_products_preserve_bits_and_pair_order_under_the_final_byte_budget() {
    for (rows, bytes) in [(4, 97), (8, 192)] {
        assert_nullable_products(EdgeBudget::new(rows, bytes).unwrap()).await;
    }
}

async fn assert_nullable_products(budget: EdgeBudget) {
    let left_values = [
        Some(-0.0),
        Some(f64::from_bits(0x7ff8_0000_0000_0042)),
        None,
        Some(f64::INFINITY),
    ];
    let right_values = [Some(-2.0), None];
    let left = nullable_quote(left_values.to_vec());
    let right = nullable_quote(right_values.to_vec())
        .project(&[3, 2, 0, 1])
        .unwrap();
    let mut operator = nullable_band_operator(&left, &right);
    let job = job();
    let context = hot_progress_context(&job, -1, budget);
    let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
    for offset in [0, 2] {
        operator
            .process_data(
                "left",
                input(left.slice(offset, 2)),
                &context,
                &mut collector,
            )
            .await
            .unwrap();
    }
    let right = input(right);
    let too_small_for_null = hot_progress_context(&job, -1, EdgeBudget::new(1, 24).unwrap());
    let error = operator
        .process_data("right", right.clone(), &too_small_for_null, &mut collector)
        .await
        .unwrap_err();
    assert!(error.to_string().contains("byte"), "{error}");
    assert!(collector.drain("output").is_empty());
    assert_eq!(operator.state.next_right_row_id, 0);
    assert_eq!(operator.state.next_output_sequence, 0);
    reset_join_work();
    operator
        .process_data("right", right, &context, &mut collector)
        .await
        .unwrap();
    assert!(join_work().output_column_interleaves > 0);
    let messages = collector.drain("output");
    assert_eq!(messages.len(), 2);
    for (right_row, message) in messages.iter().enumerate() {
        let batch = message.as_data().unwrap();
        assert_eq!(batch.estimated_bytes().unwrap(), 97);
        assert_eq!(
            batch.metadata().sequence(),
            u64::try_from(right_row).unwrap()
        );
        let record = &batch.table_payload().unwrap().batches()[0];
        let sequence = |column: usize| {
            record
                .column(column)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .values()
        };
        assert_eq!(sequence(0).as_ref(), &[0, 1, 2, 3]);
        assert_eq!(
            sequence(1).as_ref(),
            &[u64::try_from(right_row).unwrap(); 4]
        );
        let values = record
            .column(2)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let expected = left_values
            .iter()
            .map(|left| {
                left.zip(right_values[right_row])
                    .map(|(a, b)| (a * b).to_bits())
            })
            .collect::<Vec<_>>();
        assert_eq!(
            values
                .iter()
                .map(|value| value.map(f64::to_bits))
                .collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn test_dense_product_on_sliced_nullable_operands_preserves_ieee_values() {
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    let left = Float64Array::from(vec![None, Some(-0.0), Some(nan), Some(f64::INFINITY), None]);
    let right = Float64Array::from(vec![Some(2.0), Some(2.0), Some(-2.0), None]);
    let sequence: ArrayRef = Arc::new(UInt64Array::from(vec![7, 8, 9]));
    let columns: [ArrayRef; 3] = [
        sequence.clone(),
        Arc::new(left.slice(1, 3)),
        Arc::new(right.slice(0, 3)),
    ];
    let projection = HotProjection {
        sequence: 0,
        right_sequence: None,
        left_price: 1,
        right_price: 2,
    };
    let output = projection
        .gather(|index, _| Ok(columns[index].clone()))
        .unwrap();
    assert!(Arc::ptr_eq(&output[0], &sequence));
    let products = output[1].as_primitive::<Float64Type>();
    assert!(products.nulls().is_none());
    assert_eq!(products.to_data().get_slice_memory_size().unwrap(), 24);
    for (actual, expected) in products
        .values()
        .iter()
        .zip([-0.0, nan * 2.0, f64::NEG_INFINITY])
    {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

#[test]
fn test_dense_product_keeps_the_nullable_path_nan_bits_across_chunk_sizes() {
    let left_nan = f64::from_bits(std::hint::black_box(0x7ff8_0000_0000_0042));
    let right_nan = f64::from_bits(std::hint::black_box(0x7ff8_0000_0000_0a11));
    let projection = HotProjection {
        sequence: 0,
        right_sequence: None,
        left_price: 1,
        right_price: 2,
    };
    for rows in [1, 17, 4096] {
        let columns: [ArrayRef; 3] = [
            Arc::new(UInt64Array::from(vec![0; rows + 1])),
            Arc::new(Float64Array::from(vec![left_nan; rows + 1])),
            Arc::new(
                std::iter::repeat_n(Some(right_nan), rows)
                    .chain([None])
                    .collect::<Float64Array>(),
            ),
        ];
        let products = |length| {
            let output = projection
                .gather(|index, _| Ok(columns[index].slice(0, length)))
                .unwrap();
            output[1]
                .as_primitive::<Float64Type>()
                .iter()
                .map(|value| value.map(f64::to_bits))
                .collect::<Vec<_>>()
        };
        let nullable = products(rows + 1);
        assert_eq!(nullable[rows], None);
        let dense = products(rows);
        let difference = dense.iter().zip(&nullable).position(|(a, b)| a != b);
        assert_eq!(difference, None, "{rows} valid rows");
    }
}

#[tokio::test]
async fn p11_s40_terminal_band_hot_projection_packs_output_envelopes() {
    let make = |rows: usize, seq_start: u64, price: f64| {
        input(
            RecordBatch::try_new(
                quote_schema(),
                vec![
                    Arc::new(TimestampMicrosecondArray::from(vec![0; rows]).with_timezone("UTC")),
                    Arc::new(UInt64Array::from_iter_values(
                        seq_start..seq_start + rows as u64,
                    )),
                    Arc::new(StringArray::from(
                        (0..rows)
                            .map(|i| format!("S{:03}", i % 64))
                            .collect::<Vec<_>>(),
                    )),
                    Arc::new(Float64Array::from(vec![price; rows])),
                ],
            )
            .unwrap(),
        )
    };
    let rows = 2 * crate::operator::keyed::MORSEL_ROWS;
    let left = make(64, 0, 2.0);
    let right = make(rows, 10_000, 3.0);
    let mut spec = band_spec();
    spec.limits = JoinStateLimits::new(20_000, 64 << 20, rows as u64 * 2).unwrap();

    let mut packed = band_operator_with_spec(true, spec.clone());
    packed.set_terminal_hot_output_packing(true);
    assert!(
        packed.terminal_hot_output_packing(),
        "terminal band hot projection should enable output envelope packing"
    );
    let mut unpacked = band_operator_with_spec(true, spec);
    let job = job();
    let context = hot_progress_context(&job, -1, EdgeBudget::new(1_000_000, 64 << 20).unwrap());

    let mut packed_out = EdgeCollector::new(packed.output_ports().to_vec());
    let mut unpacked_out = EdgeCollector::new(unpacked.output_ports().to_vec());
    for (op, out) in [
        (&mut packed, &mut packed_out),
        (&mut unpacked, &mut unpacked_out),
    ] {
        op.process_data("left", left.clone(), &context, out)
            .await
            .unwrap();
        op.process_data("right", right.clone(), &context, out)
            .await
            .unwrap();
    }
    let packed_msgs = packed_out.drain("output");
    let unpacked_msgs = unpacked_out.drain("output");
    assert_eq!(
        unpacked_msgs.len(),
        2,
        "two morsels emit two unpacked envelopes"
    );
    assert_eq!(
        packed_msgs.len(),
        1,
        "terminal band hot projection should pack two morsels into one envelope within budget"
    );
    let packed_batch = packed_msgs[0].as_data().unwrap();
    assert_eq!(packed_batch.num_rows(), rows);
    assert_eq!(packed_batch.table_payload().unwrap().batches().len(), 2);
    let schema = packed.output_ports()[0].schema().unwrap();
    let concat = |msgs: &[crate::StreamMessage]| {
        let recs: Vec<_> = msgs
            .iter()
            .flat_map(|m| {
                m.as_data()
                    .unwrap()
                    .table_payload()
                    .unwrap()
                    .batches()
                    .to_vec()
            })
            .collect();
        datafusion::arrow::compute::concat_batches(schema, &recs).unwrap()
    };
    assert_eq!(concat(&packed_msgs), concat(&unpacked_msgs));
}
