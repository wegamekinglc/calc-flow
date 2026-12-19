use super::*;
use crate::{DataFusionConfig, DataFusionRuntime, expression::parse_select_query};
use datafusion::arrow::{
    array::{ArrayRef, BooleanArray, Float64Array, UInt64Array},
    compute::filter_record_batch,
};

async fn compiled_filter(input: &RecordBatch, condition: &str) -> Arc<CompiledExpression> {
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let query = parse_select_query(&format!(
        "SELECT sequence, price FROM input WHERE {condition}"
    ))
    .unwrap();
    runtime
        .compile_stream_expression(&query, input.schema(), "quotes")
        .await
        .unwrap()
        .unwrap()
}

fn filter_step(program: &CompiledExpression) -> &Filter {
    program
        .steps
        .iter()
        .find_map(|step| match step {
            Step::Filter(filter) => Some(filter),
            _ => None,
        })
        .expect("compiled filter")
}

async fn check_narrow_filter(condition: &str) {
    let rows = 65_536_u32;
    let sequence = UInt64Array::from_iter_values((0..rows).map(u64::from));
    let price = Float64Array::from_iter_values((0..rows).map(|i| f64::from(i % 4)));
    let input = RecordBatch::try_from_iter([
        ("sequence", Arc::new(sequence) as ArrayRef),
        ("price", Arc::new(price) as ArrayRef),
    ])
    .unwrap();
    let program = compiled_filter(&input, condition).await;
    let filter = filter_step(&program);
    let mut output = None;
    let allocated = allocation_counter::measure(|| {
        output = Some(filter_record(filter, input.clone(), "quotes").unwrap());
    });
    eprintln!("{condition} allocated {} bytes", allocated.bytes_total);
    let output = output.unwrap();
    assert_eq!(output.num_rows(), input.num_rows() / 4);
    // Two 8-byte output columns at 25% selectivity cost four bytes per input row.
    // Allow a bitmap and bookkeeping, but no full intermediate or row index array.
    assert!(allocated.bytes_total < 5 * u64::from(rows), "{allocated:?}");
}

#[tokio::test]
async fn masked_filter_avoids_intermediate_integers_and_indices() {
    check_narrow_filter("sequence % 4 = 0").await;
}

#[tokio::test]
async fn comparison_filter_avoids_materialized_indices() {
    check_narrow_filter("price < 1.0").await;
}

#[test]
fn repeated_mask_words_need_no_temporary_bitmap() {
    let rows = 65_539_u32;
    let batch = RecordBatch::try_from_iter([
        (
            "sequence",
            Arc::new(UInt64Array::from_iter_values((0..rows).map(u64::from))) as ArrayRef,
        ),
        (
            "price",
            Arc::new(Float64Array::from_iter_values((0..rows).map(f64::from))) as ArrayRef,
        ),
    ])
    .unwrap()
    .slice(1, 65_537);
    let filter = Filter {
        predicate: Predicate::MaskedEq {
            index: 0,
            mask: 3,
            expected: 1,
        },
        projection: None,
        schema: batch.schema(),
        batch_size: 8192,
    };
    let selected = (0..batch.num_rows())
        .map(|i| Some(i % 4 == 0))
        .collect::<BooleanArray>();
    // Allow exactly the allocations that selecting with a ready mask needs.
    let mut reference = None;
    let ready_mask = allocation_counter::measure(|| {
        reference = Some(selection::filter_columns(&batch, &selected).unwrap());
    });
    assert_eq!(
        reference.as_ref().unwrap(),
        &filter_record_batch(&batch, &selected).unwrap()
    );
    let mut output = None;
    let allocations = allocation_counter::measure(|| {
        output = Some(filter_record(&filter, batch, "quotes").unwrap());
    });
    assert_eq!(output, reference);
    eprintln!(
        "repeated mask allocated {} bytes in {} calls",
        allocations.bytes_total, allocations.count_total
    );
    assert_eq!(
        (allocations.count_total, allocations.bytes_total),
        (ready_mask.count_total, ready_mask.bytes_total)
    );
}

#[test]
fn masked_pairs_check_every_word_and_the_partial_tail() {
    let filter = Predicate::MaskedEq {
        index: 1,
        mask: 7,
        expected: 5,
    };
    let prices = Arc::new(Float64Array::from_iter_values((0..1200).map(f64::from))) as ArrayRef;
    let patterns: [fn(u32) -> bool; 9] = [
        |_| true,
        |_| false,
        |i| i % 64 == 63,
        |i| i % 4 == 3,
        |i| matches!(i % 64, 1 | 31),
        |i| i % 64 < 19,
        |i| (i % 4 == 1) ^ (i == 1024),
        |i| (i % 4 == 1) ^ (i == 1025),
        |i| (i % 4 == 1) ^ (i == 64 || i == 999),
    ];
    for matches in patterns {
        let values = UInt64Array::from_iter_values((0..1200).map(|i| {
            let bits = if matches(i) { 5 } else { 0 };
            (u64::MAX - u64::from(i) * 8) & !7 | bits
        }));
        let source = RecordBatch::try_from_iter([
            ("price", Arc::clone(&prices)),
            ("sequence", Arc::new(values) as ArrayRef),
        ])
        .unwrap();
        for (start, len) in [(0, 1024), (0, 1025), (0, 1026), (1, 1087), (11, 1089)] {
            let batch = source.slice(start, len);
            let bitmap = filter.evaluate(&batch).unwrap();
            let expected = filter_record_batch(&batch, as_boolean_array(&bitmap).unwrap()).unwrap();
            for (share_full, output) in [
                (false, selection::PairOutput::Block(None)),
                (true, selection::PairOutput::ShareFull),
            ] {
                let actual = filter.try_masked_pair(&batch, output).unwrap().unwrap();
                assert_eq!(actual, expected);
                if actual.num_rows() == len {
                    assert_eq!(Arc::ptr_eq(actual.column(0), batch.column(0)), share_full);
                }
            }
        }
    }
}

#[test]
fn masked_pairs_leave_nulls_and_small_batches_on_the_bitmap_path() {
    let filter = Predicate::MaskedEq {
        index: 0,
        mask: 3,
        expected: 0,
    };
    let values = Arc::new(UInt64Array::from_iter_values(0..1024)) as ArrayRef;
    let nullable = Arc::new(
        (0..1024_u64)
            .map(|v| (v != 900).then_some(v))
            .collect::<UInt64Array>(),
    ) as ArrayRef;
    for (left, right, rows) in [
        (&values, &values, 1023),
        (&nullable, &values, 1024),
        (&values, &nullable, 1024),
    ] {
        let batch =
            RecordBatch::try_from_iter([("left", Arc::clone(left)), ("right", Arc::clone(right))])
                .unwrap()
                .slice(0, rows);
        assert!(
            filter
                .try_masked_pair(&batch, selection::PairOutput::ShareFull)
                .unwrap()
                .is_none()
        );
    }
}

fn boundary_sequences() -> UInt64Array {
    (0..140_u64)
        .map(|i| match i {
            3 => Some(u64::MAX),
            4 => Some(1 << 63),
            _ if i % 13 == 0 => None,
            _ => Some(i),
        })
        .collect()
}

fn boundary_prices() -> Float64Array {
    (0..140)
        .map(|i| match i {
            3 => Some(f64::NEG_INFINITY),
            4 => Some(f64::NAN),
            7 => Some(-0.0),
            _ if i % 11 == 0 => None,
            _ => Some(f64::from(i)),
        })
        .collect()
}

#[tokio::test]
async fn filtering_slices_preserves_nulls_order_and_unsigned_boundaries() {
    let sequence = boundary_sequences();
    let price = boundary_prices();
    let input = RecordBatch::try_from_iter([
        ("sequence", Arc::new(sequence.clone()) as ArrayRef),
        ("price", Arc::new(price.clone()) as ArrayRef),
    ])
    .unwrap();
    let cases = [
        // The zero-filled values under nulls would pass this comparison if
        // the fused bitmap lost the sliced validity buffer.
        (
            "0 = sequence % 8",
            sequence
                .iter()
                .map(|v| v.map(|n| n.is_multiple_of(8)))
                .collect::<BooleanArray>(),
        ),
        (
            "sequence % 8 = 7",
            sequence
                .iter()
                .map(|v| v.map(|n| n % 8 == 7))
                .collect::<BooleanArray>(),
        ),
        (
            "sequence % 3 = 2",
            sequence
                .iter()
                .map(|v| v.map(|n| n % 3 == 2))
                .collect::<BooleanArray>(),
        ),
        (
            "price < 90.0",
            price
                .iter()
                .map(|v| v.map(|n| n < 90.0))
                .collect::<BooleanArray>(),
        ),
    ];
    for (condition, mask) in cases {
        let program = compiled_filter(&input, condition).await;
        let filter = filter_step(&program);
        for len in [0, 1, 63, 64, 65, 133] {
            let record = input.slice(3, len);
            let expected = filter_record_batch(&record, &mask.slice(3, len)).unwrap();
            let actual = filter_record(filter, record, "quotes").unwrap();
            assert_eq!(actual, expected, "{condition} on {len} rows");
        }
    }
}

#[tokio::test]
async fn nullable_filter_column_is_evaluated_before_projecting_the_pair() {
    use crate::{BatchMetadata, CancellationToken, JsonMap, StreamJobContext};

    let rows = 4096_u32;
    let keep = (0..rows)
        .map(|i| (i % 3 != 0).then_some(i % 7 < 5))
        .collect::<BooleanArray>();
    let batch = RecordBatch::try_from_iter([
        (
            "sequence",
            Arc::new(UInt64Array::from_iter_values((0..rows).map(u64::from))) as ArrayRef,
        ),
        ("keep_row", Arc::new(keep.clone()) as ArrayRef),
        (
            "price",
            Arc::new(Float64Array::from_iter_values((0..rows).map(f64::from))) as ArrayRef,
        ),
    ])
    .unwrap()
    .slice(3, 4001);
    let expected =
        filter_record_batch(&batch.project(&[0, 2]).unwrap(), &keep.slice(3, 4001)).unwrap();
    let program = compiled_filter(&batch, "keep_row").await;
    let input = Batch::table(vec![batch], BatchMetadata::default()).unwrap();
    let job = StreamJobContext::new(
        1,
        "projected-pair",
        JsonMap::new(),
        None,
        CancellationToken::new(),
    );
    let context = StreamOperatorContext::new(&job, "quotes", None);
    let output = program.evaluate(&input, "quotes", &context).await.unwrap();
    assert_eq!(output.table_payload().unwrap().batches(), &[expected]);
}
