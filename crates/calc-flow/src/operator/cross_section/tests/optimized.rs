use super::*;

#[test]
fn repeated_disorder_sorts_only_one_distinct_entity_cycle() {
    let cycle = ["z", "a", "ä", "bb"];
    let rows = 2048;
    let input = RecordBatch::try_new(
        Arc::new(input_schema()),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from_iter_values((0..2048).map(|row| row / 4))
                    .with_timezone("UTC"),
            ),
            Arc::new(StringArray::from_iter_values(
                cycle.into_iter().cycle().take(rows),
            )),
            Arc::new(StringArray::from(vec![None::<&str>; rows])),
            Arc::new(UInt64Array::from_iter_values(0..2048)),
            Arc::new(Float64Array::from_iter_values((0..2048).map(f64::from))),
        ],
    )
    .unwrap();
    let op = mean_operator();
    columnar::ENTITY_READS.set(0);
    let actual = columnar::stream_record(std::slice::from_ref(&input), &op.compiled, None).unwrap();
    let expected = UInt64Array::from_iter_values(
        (0..512).flat_map(|group| [1, 3, 0, 2].map(|offset| group * 4 + offset)),
    );
    assert_eq!(actual.column(3).as_ref(), &expected);
    let reads = columnar::ENTITY_READS.get();
    assert!(reads < rows, "scalar entity reads = {reads}");
}

#[test]
fn shared_float_outputs_avoid_scalar_preparation() {
    let input = mean_input_record();
    let mut spec = valid_mean_spec();
    spec.outputs.push(rank_output("value", "rank"));
    spec.outputs.push(CrossSectionOutputSpec::MeanFill {
        primitive_version: 1,
        input: "value".into(),
        output: "filled".into(),
        min_samples: 1,
    });
    let op = CrossSectionOperator::new("features", input.schema(), spec).unwrap();
    SCALAR_PREPARATIONS.set(0);
    let record =
        columnar::build_record(&input, &op.compiled, op.output_schema(), "features").unwrap();
    assert_eq!(
        record.column(5).as_ref(),
        &Float64Array::from(vec![2., 2., 5., 5.])
    );
    assert_eq!(
        record.column(6).as_ref(),
        &Float64Array::from(vec![1., 2., 1., 2.])
    );
    assert_eq!(SCALAR_PREPARATIONS.get(), 0);
    assert!(Arc::ptr_eq(record.column(7), input.column(4)));
}

#[tokio::test]
async fn regression_on_sequence_keeps_shared_outputs_columnar() {
    let input = mean_input_record();
    let mut spec = valid_mean_spec();
    spec.outputs.push(CrossSectionOutputSpec::Residual {
        primitive_version: 1,
        input: "value".into(),
        independent: "sequence".into(),
        output: "residual".into(),
        min_samples: 2,
    });
    let mut op = CrossSectionOperator::new("features", input.schema(), spec).unwrap();
    let job = mean_job();
    let context = StreamOperatorContext::new(&job, "features", None);
    let mut output = crate::EdgeCollector::new(op.output_ports().to_vec());
    op.process_data("input", mean_batch(input.clone()), &context, &mut output)
        .await
        .unwrap();
    assert!(op.state.pending_columnar.is_some());
    op.on_end(&context, &mut output).await.unwrap();
    let emitted = output.drain("output");
    let record = &emitted[0]
        .as_data()
        .unwrap()
        .table_payload()
        .unwrap()
        .batches()[0];
    assert!(Arc::ptr_eq(record.column(3), input.column(3)));
    assert_eq!(
        record.column(5).as_ref(),
        &Float64Array::from(vec![2., 2., 5., 5.])
    );
    assert_eq!(record.column(6).as_ref(), &Float64Array::from(vec![0.; 4]));
}

#[test]
fn changed_entity_cycles_fall_back_to_checked_tie_order() {
    let op = mean_operator();
    let rows = 1024;
    let record = |symbols: Vec<&str>, times: Vec<i64>, sequences: Vec<u64>| {
        RecordBatch::try_new(
            Arc::new(input_schema()),
            vec![
                Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")),
                Arc::new(StringArray::from(symbols)),
                Arc::new(StringArray::from(vec![None::<&str>; rows])),
                Arc::new(UInt64Array::from(sequences)),
                Arc::new(Float64Array::from(vec![1.0; rows])),
            ],
        )
        .unwrap()
    };
    let cycle = ["z", "a", "b", "c"]
        .into_iter()
        .cycle()
        .take(rows)
        .collect::<Vec<_>>();
    let times = (0..1024).map(|row| row / 4).collect::<Vec<_>>();
    let mut split = times.clone();
    split[3] = 1;
    // An equal entity in adjacent cycles must be ordered by sequence too.
    let boundary = record(cycle.clone(), split, (0..1024).rev().collect());
    let result = columnar::stream_record(&[boundary], &op.compiled, None).unwrap();
    let sequence = result
        .column(3)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert_eq!(
        &sequence.values()[..8],
        &[1022, 1021, 1023, 1018, 1017, 1016, 1020, 1019]
    );

    let mut changed = cycle;
    changed[513] = "z";
    let duplicate = record(changed, times.clone(), vec![0; rows]);
    assert!(columnar::stream_record(&[duplicate], &op.compiled, None).is_none());
    let repeated_entity = ["b", "a", "b", "z"]
        .into_iter()
        .cycle()
        .take(rows)
        .collect::<Vec<_>>();
    let input = record(repeated_entity, times, (0..1024).rev().collect());
    let output = columnar::stream_record(&[input], &op.compiled, None).unwrap();
    let sequence = output
        .column(3)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    assert_eq!(&sequence.values()[..4], &[1022, 1021, 1023, 1020]);
}

#[test]
fn ordered_float_outputs_keep_signed_zero_and_null_placement() {
    let original = mean_input_record();
    let mut columns = original.columns().to_vec();
    columns[0] = Arc::new(TimestampMicrosecondArray::from(vec![1; 4]).with_timezone("UTC"));
    columns[1] = Arc::new(StringArray::from(vec!["a", "b", "c", "d"]));
    columns[4] = Arc::new(Float64Array::from(vec![
        Some(0.),
        None,
        Some(-0.),
        Some(f64::NAN),
    ]));
    let input = RecordBatch::try_new(original.schema(), columns).unwrap();
    let mut spec = valid_mean_spec();
    spec.outputs = vec![
        rank_output("value", "ascending"),
        CrossSectionOutputSpec::Percentile {
            primitive_version: 1,
            input: "value".into(),
            output: "descending".into(),
            direction: SortDirection::Descending,
            tie_method: RankTieMethod::Min,
            null_placement: NullPlacement::First,
            min_samples: 2,
        },
        CrossSectionOutputSpec::Top {
            primitive_version: 1,
            input: "value".into(),
            output: "top".into(),
            count: 1,
            include_ties: true,
            min_samples: 2,
        },
    ];
    let op = CrossSectionOperator::new("features", input.schema(), spec).unwrap();
    let record =
        columnar::build_record(&input, &op.compiled, op.output_schema(), "features").unwrap();
    assert_eq!(
        record.column(5).as_ref(),
        &Float64Array::from(vec![Some(2.), None, Some(1.), Some(f64::NAN)])
    );
    assert_eq!(
        record.column(6).as_ref(),
        &Float64Array::from(vec![Some(0.5), Some(0.), Some(1.), Some(f64::NAN)])
    );
    assert_eq!(
        record.column(7).as_ref(),
        &datafusion::arrow::array::BooleanArray::from(vec![Some(true), None, Some(false), None])
    );
}
