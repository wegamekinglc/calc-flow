use super::*;

thread_local! {
    pub(super) static INTEGER_GROUP_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static GROUP_TILE_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static TIMESTAMP_CONVERSIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static STRING_GROUP_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static WINDOW_START_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn record(values: ArrayRef) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new(
                "time",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            ),
            Field::new("value", values.data_type().clone(), true),
        ])),
        vec![
            Arc::new(TimestampMicrosecondArray::from(vec![0; values.len()])),
            values,
        ],
    )
    .unwrap()
}

fn spec(functions: &[AggregateFunction]) -> WindowSpec {
    functions.iter().enumerate().fold(
        WindowSpec::tumbling("time", Duration::from_micros(10)).unwrap(),
        |spec, (ordinal, &function)| {
            spec.aggregate(function, "value", &format!("result_{ordinal}"))
                .unwrap()
        },
    )
}

fn string_record(large: bool, values: &[Option<&str>]) -> RecordBatch {
    let array: ArrayRef = if large {
        Arc::new(LargeStringArray::from(values.to_vec()))
    } else {
        Arc::new(StringArray::from(values.to_vec()))
    };
    record(array)
}

fn extremes(minimum: &str, maximum: &str) -> AccumulatorRow {
    AccumulatorRow {
        group_values: Arc::from([]),
        aggregates: vec![
            AccumulatorValue::Min(Some(ScalarValue::String(minimum.into()))),
            AccumulatorValue::Max(Some(ScalarValue::String(maximum.into()))),
        ],
    }
}

#[test]
fn unchanged_string_extremes_do_not_copy_input_values() {
    for large in [false, true] {
        let values = [None, Some("aa\0aa"), Some("mid\0dle"), Some("é"), Some("𐀀")];
        let input = std::iter::once(Some("outside-slice"))
            .chain(values.into_iter().cycle().take(8192))
            .collect::<Vec<_>>();
        let record = string_record(large, &input).slice(1, 8192);
        let spec = spec(&[AggregateFunction::Min, AggregateFunction::Max]);
        let operator =
            WindowAggregateOperator::new("window", record.schema(), spec.clone()).unwrap();
        let columns = RecordColumns::new(&record, &spec, &operator.compiled, "window").unwrap();
        let mut row = extremes("aa\0aa", "𐀀");
        let allocation = allocation_counter::measure(|| {
            for index in 0..record.num_rows() {
                update_accumulators(&mut row, &columns, index, &spec, "window").unwrap();
            }
        });
        assert_eq!(state(&row), state(&extremes("aa\0aa", "𐀀")));
        assert_eq!(allocation.count_total, 0, "large={large}: {allocation:?}");
    }
}

#[test]
fn string_extremes_copy_only_new_witnesses() {
    for large in [false, true] {
        let record = string_record(
            large,
            &[
                Some("m"),
                None,
                Some("a"),
                Some("z"),
                Some("a"),
                Some("z"),
                Some("á"),
                Some("zz"),
            ],
        );
        let spec = spec(&[AggregateFunction::Min, AggregateFunction::Max]);
        let operator =
            WindowAggregateOperator::new("window", record.schema(), spec.clone()).unwrap();
        let columns = RecordColumns::new(&record, &spec, &operator.compiled, "window").unwrap();
        let mut row = extremes("m", "m");
        let allocation = allocation_counter::measure(|| {
            for index in 0..record.num_rows() {
                update_accumulators(&mut row, &columns, index, &spec, "window").unwrap();
            }
        });
        assert_eq!(state(&row), state(&extremes("a", "á")));
        assert_eq!(allocation.count_total, 3, "large={large}: {allocation:?}");
    }
}

fn reference_update(
    row: &mut AccumulatorRow,
    columns: &RecordColumns<'_>,
    index: usize,
    spec: &WindowSpec,
) -> Result<()> {
    for (ordinal, ((aggregate, (column, _)), accumulator)) in spec
        .aggregates
        .iter()
        .zip(&columns.aggregates)
        .zip(&mut row.aggregates)
        .enumerate()
    {
        if let Some(value) = aggregate_input(aggregate.function, column, index) {
            update_accumulator(accumulator, aggregate.function, value).map_err(|message| {
                operator_error(
                    "window",
                    &format!("window.aggregates[{ordinal}] update failed: {message}"),
                )
            })?;
        }
    }
    Ok(())
}

fn state(row: &AccumulatorRow) -> Vec<String> {
    row.aggregates
        .iter()
        .map(|value| match value {
            AccumulatorValue::FloatSum(value) => format!(
                "{:?}",
                value.map(|sum| (sum.sum.to_bits(), sum.correction.to_bits()))
            ),
            AccumulatorValue::FloatAverage { sum, count } => {
                format!("{}:{}:{count}", sum.sum.to_bits(), sum.correction.to_bits())
            }
            AccumulatorValue::SignedAverage { sum, count } => format!("signed:{sum}:{count}"),
            AccumulatorValue::UnsignedAverage { sum, count } => format!("unsigned:{sum}:{count}"),
            _ => format!("{:?}", finalize_accumulator(value).unwrap()),
        })
        .collect()
}

fn assert_reference(values: ArrayRef, functions: &[AggregateFunction]) {
    let original = record(values);
    let record = original.slice(1, original.num_rows() - 1);
    let spec = spec(functions);
    let operator = WindowAggregateOperator::new("window", record.schema(), spec.clone()).unwrap();
    let columns = RecordColumns::new(&record, &spec, &operator.compiled, "window").unwrap();
    let mut actual = new_accumulator_row(&spec, &operator.compiled, Arc::from([]));
    let mut expected = actual.clone();
    for index in 0..record.num_rows() {
        reference_update(&mut expected, &columns, index, &spec).unwrap();
        update_accumulators(&mut actual, &columns, index, &spec, "window").unwrap();
        assert_eq!(
            state(&actual),
            state(&expected),
            "type={}, row={index}",
            record.column(1).data_type()
        );
    }
}

#[test]
fn numeric_updates_preserve_every_prefix_and_float_state_bits() {
    let functions = [
        AggregateFunction::Count,
        AggregateFunction::Sum,
        AggregateFunction::Min,
        AggregateFunction::Max,
        AggregateFunction::Avg,
    ];
    let signed = vec![Some(99), None, Some(-4), Some(1), Some(0), Some(7)];
    let unsigned = vec![Some(99), None, Some(4), Some(1), Some(0), Some(7)];
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(Int8Array::from(signed.clone())),
        Arc::new(Int16Array::from(
            signed
                .iter()
                .map(|value| value.map(i16::from))
                .collect::<Vec<_>>(),
        )),
        Arc::new(Int32Array::from(
            signed
                .iter()
                .map(|value| value.map(i32::from))
                .collect::<Vec<_>>(),
        )),
        Arc::new(Int64Array::from(
            signed
                .iter()
                .map(|value| value.map(i64::from))
                .collect::<Vec<_>>(),
        )),
        Arc::new(UInt8Array::from(unsigned.clone())),
        Arc::new(UInt16Array::from(
            unsigned
                .iter()
                .map(|value| value.map(u16::from))
                .collect::<Vec<_>>(),
        )),
        Arc::new(UInt32Array::from(
            unsigned
                .iter()
                .map(|value| value.map(u32::from))
                .collect::<Vec<_>>(),
        )),
        Arc::new(UInt64Array::from(
            unsigned
                .iter()
                .map(|value| value.map(u64::from))
                .collect::<Vec<_>>(),
        )),
        Arc::new(Float32Array::from(vec![
            Some(99.0),
            None,
            Some(1e10),
            Some(1.0),
            Some(-1e10),
            Some(-0.0),
            Some(0.0),
            Some(f32::from_bits(0x7fc0_abcd)),
            Some(f32::INFINITY),
            Some(f32::NEG_INFINITY),
        ])),
        Arc::new(Float64Array::from(vec![
            Some(99.0),
            None,
            Some(1e16),
            Some(1.0),
            Some(-1e16),
            Some(-0.0),
            Some(0.0),
            Some(f64::from_bits(0x7ff8_0000_0000_abcd)),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
        ])),
    ];
    for array in arrays {
        assert_reference(array, &functions);
    }
}

#[test]
fn opaque_count_and_temporal_extremes_preserve_generic_results() {
    use datafusion::arrow::array::BinaryArray;
    assert_reference(
        Arc::new(BinaryArray::from(vec![
            Some(b"outside".as_slice()),
            Some(b"".as_slice()),
            None,
            Some(b"data".as_slice()),
        ])),
        &[AggregateFunction::Count],
    );
    let functions = [
        AggregateFunction::Count,
        AggregateFunction::Min,
        AggregateFunction::Max,
    ];
    assert_reference(
        Arc::new(BooleanArray::from(vec![
            Some(true),
            None,
            Some(false),
            Some(true),
        ])),
        &functions,
    );
    assert_reference(
        Arc::new(Date32Array::from(vec![Some(99), None, Some(-4), Some(7)])),
        &functions,
    );
    assert_reference(
        Arc::new(Date64Array::from(vec![
            Some(99),
            None,
            Some(-86_400_000),
            Some(86_400_000),
        ])),
        &functions,
    );
    assert_reference(
        Arc::new(TimestampMicrosecondArray::from(vec![
            Some(99),
            None,
            Some(-4),
            Some(7),
        ])),
        &functions,
    );
}

#[test]
fn numeric_failures_preserve_first_aggregate_and_partial_scratch_state() {
    let record = record(Arc::new(Int64Array::from(vec![1])));
    let spec = spec(&[
        AggregateFunction::Count,
        AggregateFunction::Sum,
        AggregateFunction::Avg,
    ]);
    let operator = WindowAggregateOperator::new("window", record.schema(), spec.clone()).unwrap();
    let columns = RecordColumns::new(&record, &spec, &operator.compiled, "window").unwrap();
    for (count, sum, average_count) in [
        (u64::MAX, i64::MAX, 0),
        (0, i64::MAX, u64::MAX),
        (0, 0, u64::MAX),
    ] {
        let mut actual = AccumulatorRow {
            group_values: Arc::from([]),
            aggregates: vec![
                AccumulatorValue::Count(count),
                AccumulatorValue::SignedSum(Some(i128::from(sum))),
                AccumulatorValue::SignedAverage {
                    sum: 0,
                    count: average_count,
                },
            ],
        };
        let mut expected = actual.clone();
        let reference = reference_update(&mut expected, &columns, 0, &spec).unwrap_err();
        let error = update_accumulators(&mut actual, &columns, 0, &spec, "window").unwrap_err();
        assert_eq!(error.to_string(), reference.to_string());
        assert_eq!(state(&actual), state(&expected));
    }
}

/// Picks a column value, nulling every `null_nth`-th roll.
fn pick<T>(roll: u64, null_nth: u64, choose: impl Fn(u64) -> T) -> Option<T> {
    if roll.is_multiple_of(null_nth) {
        None
    } else {
        Some(choose(roll))
    }
}

fn columnar_equivalence_record() -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "time",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        ),
        Field::new("group", DataType::Utf8, true),
        Field::new("signed", DataType::Int64, true),
        Field::new("unsigned", DataType::UInt64, true),
        Field::new("float", DataType::Float64, true),
        Field::new("small", DataType::Float32, true),
    ]));
    // Deterministic pseudo-random rows: out-of-order times, repeats, nulls in
    // every column, late rows against the advanced watermark, extreme floats.
    let groups = ["alpha", "beta", "gamma"];
    let floats = [
        0.5,
        -1.25,
        1e16,
        -1e16,
        f64::from_bits(0x7ff8_0000_0000_abcd),
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0,
    ];
    let mut times = Vec::new();
    let mut group_column = Vec::new();
    let mut signed = Vec::new();
    let mut unsigned = Vec::new();
    let mut float_column = Vec::new();
    let mut small = Vec::new();
    let mut seed = 0x1234_5678_9abc_def0_u64;
    let mut next = || {
        seed = seed
            .wrapping_mul(0x6364_2364_6905)
            .wrapping_add(1_441_269_409);
        seed >> 11
    };
    for roll in (0..512).map(|_| next()) {
        times.push(pick(roll, 8, |r| i64::try_from(r % 45).unwrap() - 5));
        group_column.push(pick(roll, 11, |r| groups[usize::try_from(r % 3).unwrap()]));
        signed.push(pick(roll, 5, |r| i64::try_from(r % 2001).unwrap() - 1000));
        unsigned.push(pick(roll, 7, |r| r % 10_000));
        float_column.push(pick(roll, 6, |r| {
            floats[usize::try_from(r / 6).unwrap() % floats.len()]
        }));
        small.push(pick(roll, 4, |r| {
            f32::from(u16::try_from(r % 1000).unwrap()) * 0.25 - 100.0
        }));
    }
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(TimestampMicrosecondArray::from(times)),
            Arc::new(StringArray::from(group_column)),
            Arc::new(Int64Array::from(signed)),
            Arc::new(UInt64Array::from(unsigned)),
            Arc::new(Float64Array::from(float_column)),
            Arc::new(Float32Array::from(small)),
        ],
    )
    .unwrap()
}

fn columnar_equivalence_spec() -> WindowSpec {
    WindowSpec::hopping("time", Duration::from_micros(30), Duration::from_micros(10))
        .unwrap()
        .group_by(["group"])
        .unwrap()
        .aggregate(AggregateFunction::Count, "float", "count_float")
        .unwrap()
        .aggregate(AggregateFunction::Sum, "signed", "sum_signed")
        .unwrap()
        .aggregate(AggregateFunction::Sum, "unsigned", "sum_unsigned")
        .unwrap()
        .aggregate(AggregateFunction::Sum, "float", "sum_float")
        .unwrap()
        .aggregate(AggregateFunction::Min, "signed", "min_signed")
        .unwrap()
        .aggregate(AggregateFunction::Max, "float", "max_float")
        .unwrap()
        .aggregate(AggregateFunction::Avg, "float", "avg_float")
        .unwrap()
        .aggregate(AggregateFunction::Avg, "small", "avg_small")
        .unwrap()
}

fn assert_same_update(actual: &InputBatchUpdate, reference: &InputBatchUpdate) {
    assert_eq!(
        format!("{:?}", actual.metrics),
        format!("{:?}", reference.metrics),
        "late metrics diverged"
    );
    assert_eq!(
        actual.usage.rows, reference.usage.rows,
        "logical row charge diverged"
    );
    assert_eq!(
        actual.usage.bytes, reference.usage.bytes,
        "logical byte charge diverged"
    );
    let mut actual_keys = actual.accumulators.keys().collect::<Vec<_>>();
    let mut reference_keys = reference.accumulators.keys().collect::<Vec<_>>();
    actual_keys.sort();
    reference_keys.sort();
    assert_eq!(actual_keys, reference_keys, "key sets diverged");
    for key in actual_keys {
        let left = &actual.accumulators[key];
        let right = &reference.accumulators[key];
        assert_eq!(
            format!("{:?}", left.group_values),
            format!("{:?}", right.group_values),
            "group values diverged at {key:?}"
        );
        assert_eq!(
            state(left),
            state(right),
            "accumulator bits diverged at {key:?}"
        );
    }
}

fn equivalence_job() -> crate::StreamJobContext {
    crate::StreamJobContext::new(
        1,
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        JsonMap::new(),
        None,
        crate::CancellationToken::new(),
    )
}

/// The default columnar operator and its forced row-wise reference twin.
fn operator_pair(
    schema: SchemaRef,
    spec: WindowSpec,
) -> (WindowAggregateOperator, WindowAggregateOperator) {
    let fast = WindowAggregateOperator::new("window", Arc::clone(&schema), spec.clone()).unwrap();
    let mut rowwise = WindowAggregateOperator::new("window", schema, spec).unwrap();
    rowwise.force_rowwise = true;
    (fast, rowwise)
}

/// Feeds one two-record batch through both kernels twice: the second pass
/// crosses the live-state seeding path under a watermark that makes some
/// rows late.
fn assert_columnar_matches_reference(
    record: &RecordBatch,
    spec: WindowSpec,
    split: usize,
    watermark: i64,
) {
    let job = equivalence_job();
    let (mut fast, mut rowwise) = operator_pair(record.schema(), spec);
    let batch = Batch::table(
        vec![
            record.slice(0, split),
            record.slice(split, record.num_rows() - split),
        ],
        crate::BatchMetadata::default(),
    )
    .unwrap();
    let first = StreamOperatorContext::new(&job, "window", None);
    let later = StreamOperatorContext::new(&job, "window", Some(EventTime::from_micros(watermark)));
    for context in [&first, &later] {
        let fast_update = fast.prepare_input_batch(&batch, context).unwrap();
        let reference_update = rowwise.prepare_input_batch(&batch, context).unwrap();
        assert_same_update(&fast_update, &reference_update);
        let metrics = fast_update.metrics;
        fast.install_input_update(fast_update, metrics, false, context);
        rowwise.install_input_update(reference_update, metrics, false, context);
    }
}

/// The columnar two-pass fast path must reproduce the row-wise reference
/// kernel bit for bit: same keys, same accumulator states (including
/// compensated float bits), same logical usage.
#[test]
fn columnar_fast_path_matches_row_reference_bitwise() {
    assert_columnar_matches_reference(
        &columnar_equivalence_record(),
        columnar_equivalence_spec(),
        300,
        21,
    );
}

fn timestamp_reuse_record(
    times: ArrayRef,
    groups: Vec<&str>,
    values: Vec<Option<f64>>,
) -> RecordBatch {
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("time", times.data_type().clone(), true),
            Field::new("group", DataType::Utf8, false),
            Field::new("value", DataType::Float64, true),
        ])),
        vec![
            times,
            Arc::new(StringArray::from(groups)),
            Arc::new(Float64Array::from(values)),
        ],
    )
    .unwrap()
}

#[test]
fn repeated_timestamps_reuse_window_assignments_and_count_late_rows() {
    let record = timestamp_reuse_record(
        Arc::new(TimestampMicrosecondArray::new(
            vec![12, 12, 12, 12, 3, 3, 17, 17, 17, 12, 12, 4, 4, 25].into(),
            Some(NullBuffer::from(vec![
                true, true, false, true, true, true, true, true, true, true, true, true, true, true,
            ])),
        )),
        vec![
            "a", "a", "a", "a", "a", "b", "b", "b", "b", "b", "a", "b", "b", "c",
        ],
        vec![
            Some(1e16),
            Some(1.0),
            Some(1000.0),
            Some(-1e16),
            Some(50.0),
            Some(70.0),
            None,
            None,
            Some(2.0),
            Some(2.0),
            Some(4.0),
            Some(90.0),
            Some(100.0),
            None,
        ],
    );
    let spec = spec(&[AggregateFunction::Sum]).group_by(["group"]).unwrap();
    let operator = WindowAggregateOperator::new("window", record.schema(), spec).unwrap();
    let batch = Batch::table(
        vec![record.slice(0, 8), record.slice(8, 6)],
        crate::BatchMetadata::default(),
    )
    .unwrap();
    let job = equivalence_job();
    let context = StreamOperatorContext::new(&job, "window", Some(EventTime::from_micros(10)));

    TIMESTAMP_CONVERSIONS.with(|calls| calls.set(0));
    WINDOW_START_LOOKUPS.with(|calls| calls.set(0));
    let update = operator.prepare_input_batch(&batch, &context).unwrap();
    assert_eq!(update.metrics.late_rows, 4);
    assert_eq!(update.metrics.max_lateness_micros, Some(0));
    assert_eq!(update.metrics.null_event_time_rows, 1);
    let output = update
        .accumulators
        .iter()
        .map(|(key, entry)| {
            let value = finalize_accumulator(&entry.aggregates[0])
                .unwrap()
                .map(|value| float_value(&value).unwrap().to_bits());
            (key.start.as_micros(), value)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        output,
        vec![
            (10, Some(5.0_f64.to_bits())),
            (10, Some(4.0_f64.to_bits())),
            (20, None)
        ]
    );
    assert_eq!(TIMESTAMP_CONVERSIONS.with(std::cell::Cell::get), 8);
    assert_eq!(WINDOW_START_LOOKUPS.with(std::cell::Cell::get), 8);
}

#[test]
fn repeated_timestamps_preserve_the_first_conversion_error() {
    let record = timestamp_reuse_record(
        Arc::new(TimestampSecondArray::new(
            vec![1, 1, i64::MAX, i64::MAX].into(),
            Some(NullBuffer::from(vec![true, true, false, true])),
        )),
        vec!["a"; 4],
        vec![Some(1.0); 4],
    );
    let spec = spec(&[AggregateFunction::Sum]).group_by(["group"]).unwrap();
    let operator = WindowAggregateOperator::new("window", record.schema(), spec).unwrap();
    let batch = Batch::table(vec![record], crate::BatchMetadata::default()).unwrap();
    let job = equivalence_job();
    let context = StreamOperatorContext::new(&job, "window", None);
    let Err(error) = operator.prepare_input_batch(&batch, &context) else {
        panic!("the first unrepresentable timestamp must reject the batch");
    };
    assert!(error.to_string().contains("event-time conversion failed"));
    assert!(error.to_string().contains("timestamp value overflows"));
    assert!(operator.state.accumulators.is_empty());
}

fn xorshift_rolls(count: usize) -> Vec<u64> {
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    (0..count)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        })
        .collect()
}

/// One nullable column drawn from independent bits of each roll.
fn nullable<T>(
    rolls: &[u64],
    shift: u32,
    null_nth: u64,
    value: impl Fn(u64) -> T,
) -> Vec<Option<T>> {
    rolls
        .iter()
        .map(|&roll| pick(roll >> shift, null_nth, &value))
        .collect()
}

fn offset(modulus: u64, shift: i64) -> impl Fn(u64) -> i64 {
    move |roll| i64::try_from(roll % modulus).unwrap() - shift
}

/// Every non-string input type the columnar kernels dispatch on, plus
/// integer and string group columns, with nulls in every column except
/// `dense`, which takes the null-free loops.
fn wide_equivalence_record() -> RecordBatch {
    let rolls = xorshift_rolls(600);
    let small_floats = [1.5_f32, -2.25, 3.0e7, -3.0e7, f32::NAN, f32::INFINITY, -0.0];
    let fields = [
        ("time", DataType::Timestamp(TimeUnit::Microsecond, None)),
        ("g_int", DataType::Int32),
        ("g_str", DataType::Utf8),
        ("i8", DataType::Int8),
        ("i32", DataType::Int32),
        ("u16", DataType::UInt16),
        ("u32", DataType::UInt32),
        ("f32", DataType::Float32),
        ("d32", DataType::Date32),
        ("ts", DataType::Timestamp(TimeUnit::Microsecond, None)),
        ("flag", DataType::Boolean),
        ("s", DataType::Utf8),
        ("dense", DataType::Int64),
    ];
    let schema = Schema::new(
        fields
            .map(|(name, data_type)| Field::new(name, data_type, name != "dense"))
            .to_vec(),
    );
    let columns: Vec<ArrayRef> = vec![
        Arc::new(TimestampMicrosecondArray::from(nullable(
            &rolls,
            3,
            13,
            offset(70, 10),
        ))),
        Arc::new(Int32Array::from(nullable(&rolls, 5, 9, |r| {
            i32::try_from(r % 4).unwrap()
        }))),
        Arc::new(StringArray::from(nullable(&rolls, 7, 9, |r| {
            ["x", "y", "z"][usize::try_from(r % 3).unwrap()]
        }))),
        Arc::new(Int8Array::from(nullable(&rolls, 9, 5, |r| {
            i8::try_from(offset(256, 128)(r)).unwrap()
        }))),
        Arc::new(Int32Array::from(nullable(&rolls, 11, 6, |r| {
            i32::try_from(offset(100_000, 50_000)(r)).unwrap()
        }))),
        Arc::new(UInt16Array::from(nullable(&rolls, 13, 7, |r| {
            u16::try_from(r % 60_000).unwrap()
        }))),
        Arc::new(UInt32Array::from(nullable(&rolls, 15, 4, |r| {
            u32::try_from(r % 4_000_000_000).unwrap()
        }))),
        Arc::new(Float32Array::from(nullable(&rolls, 17, 5, |r| {
            small_floats[usize::try_from(r % 7).unwrap()]
        }))),
        Arc::new(Date32Array::from(nullable(&rolls, 19, 5, |r| {
            i32::try_from(offset(1000, 500)(r)).unwrap()
        }))),
        Arc::new(TimestampMicrosecondArray::from(nullable(
            &rolls,
            21,
            5,
            offset(1000, 500),
        ))),
        Arc::new(BooleanArray::from(nullable(&rolls, 23, 5, |r| r % 2 == 0))),
        Arc::new(StringArray::from(nullable(&rolls, 25, 5, |r| {
            ["p", "q"][usize::try_from(r % 2).unwrap()]
        }))),
        Arc::new(Int64Array::from(
            rolls
                .iter()
                .map(|&r| offset(2001, 1000)(r >> 27))
                .collect::<Vec<_>>(),
        )),
    ];
    RecordBatch::try_new(Arc::new(schema), columns).unwrap()
}

fn wide_equivalence_spec(groups: &[&str]) -> WindowSpec {
    let spec =
        WindowSpec::hopping("time", Duration::from_micros(20), Duration::from_micros(5)).unwrap();
    let spec = if groups.is_empty() {
        spec
    } else {
        spec.group_by(groups.iter().copied()).unwrap()
    };
    [
        (AggregateFunction::Sum, "i8"),
        (AggregateFunction::Sum, "u32"),
        (AggregateFunction::Sum, "f32"),
        (AggregateFunction::Avg, "i32"),
        (AggregateFunction::Avg, "u16"),
        (AggregateFunction::Avg, "i8"),
        (AggregateFunction::Min, "d32"),
        (AggregateFunction::Max, "ts"),
        (AggregateFunction::Min, "flag"),
        (AggregateFunction::Max, "u16"),
        (AggregateFunction::Count, "s"),
        (AggregateFunction::Min, "f32"),
        (AggregateFunction::Sum, "dense"),
        (AggregateFunction::Max, "dense"),
        (AggregateFunction::Avg, "dense"),
        (AggregateFunction::Count, "dense"),
    ]
    .into_iter()
    .enumerate()
    .fold(spec, |spec, (ordinal, (function, column))| {
        spec.aggregate(function, column, &format!("result_{ordinal}"))
            .unwrap()
    })
}

/// Small integer, unsigned average, temporal and boolean extreme kernels
/// under no-group, integer-group, and composite-group keys, across an
/// overlap-4 hopping geometry.
#[test]
fn columnar_fast_path_matches_row_reference_across_types_and_keys() {
    let record = wide_equivalence_record();
    for groups in [&[][..], &["g_int"][..], &["g_int", "g_str"][..]] {
        assert_columnar_matches_reference(&record, wide_equivalence_spec(groups), 250, 15);
    }
}

fn two_sum_batch(a: [i64; 3], b: [i64; 3], times: [i64; 3]) -> Batch {
    let schema = Schema::new(vec![
        Field::new(
            "time",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
    ]);
    let record = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(TimestampMicrosecondArray::from(times.to_vec())),
            Arc::new(Int64Array::from(a.to_vec())),
            Arc::new(Int64Array::from(b.to_vec())),
        ],
    )
    .unwrap();
    Batch::table(vec![record], crate::BatchMetadata::default()).unwrap()
}

/// The columnar passes visit rows aggregate by aggregate, yet a failing batch
/// must report the row-wise reference error: the first failing row, and
/// within it the first failing aggregate, ahead of later budget checks.
#[test]
fn columnar_failures_report_the_row_reference_error() {
    let job = equivalence_job();
    let context = StreamOperatorContext::new(&job, "window", None);
    let spec = WindowSpec::tumbling("time", Duration::from_micros(10))
        .unwrap()
        .aggregate(AggregateFunction::Sum, "a", "sum_a")
        .unwrap()
        .aggregate(AggregateFunction::Sum, "b", "sum_b")
        .unwrap();
    // Row 1 overflows aggregates[1] before row 2 overflows aggregates[0];
    // row 1 overflows aggregates[0] before row 2 opens a key past a one-row
    // budget.
    for (batch, max_rows) in [
        (
            two_sum_batch([0, i64::MAX, 1], [i64::MAX, 1, 0], [0, 0, 0]),
            8,
        ),
        (two_sum_batch([i64::MAX, 1, 0], [0, 0, 0], [0, 0, 20]), 1),
    ] {
        let schema = batch.table_payload().unwrap().batches()[0].schema();
        let (mut fast, mut rowwise) = operator_pair(schema, spec.clone());
        for operator in [&mut fast, &mut rowwise] {
            operator
                .set_state_budget(StateBudget::new(max_rows, 1 << 20).unwrap())
                .unwrap();
        }
        let expected = rowwise
            .prepare_input_batch(&batch, &context)
            .err()
            .expect("the reference rejects the batch");
        let actual = fast
            .prepare_input_batch(&batch, &context)
            .err()
            .expect("the columnar path rejects the batch");
        assert_eq!(actual.to_string(), expected.to_string());
    }
}

#[test]
fn test_stream_perf_periodic_string_groups_verify_keys_after_reordering() {
    let record = timestamp_reuse_record(
        Arc::new(TimestampMicrosecondArray::from(vec![0; 12])),
        vec!["x", "y", "z", "x", "y", "z", "x", "z", "y", "w", "x", "y"],
        vec![Some(1.0); 12],
    );
    let spec = spec(&[AggregateFunction::Sum]).group_by(["group"]).unwrap();
    let operator = WindowAggregateOperator::new("window", record.schema(), spec.clone()).unwrap();
    let columns = RecordColumns::new(&record, &spec, &operator.compiled, "window").unwrap();
    let mut scratch = operator.new_scratch();
    STRING_GROUP_LOOKUPS.set(0);
    let groups = (0..12)
        .map(|row| {
            scratch
                .intern_group(&columns, row, "window", &spec.group_by)
                .unwrap()
        })
        .collect::<Vec<_>>();
    assert_eq!(groups, [0, 1, 2, 0, 1, 2, 0, 2, 1, 3, 0, 1]);
    assert_eq!(STRING_GROUP_LOOKUPS.get(), 6);
}

#[test]
fn integer_group_prediction_checks_nulls_and_both_key_columns() {
    let values = [None, Some(0), Some(i64::MIN), Some(0)];
    let partitions = [1, 1, 1, 2];
    let expected = [0, 1, 2, 3, 0, 1, 2, 3, 1, 0, 3, 2];
    let keys = Int64Array::from_iter(expected.map(|group| values[group]));
    let other = Int64Array::from_iter_values(expected.map(|group| partitions[group]));
    let record = RecordBatch::try_from_iter([
        (
            "time",
            Arc::new(TimestampMicrosecondArray::from(vec![0; expected.len()])) as ArrayRef,
        ),
        ("value", Arc::new(keys) as ArrayRef),
        ("other", Arc::new(other) as ArrayRef),
    ])
    .unwrap();
    let spec = spec(&[AggregateFunction::Count])
        .group_by(["value", "other"])
        .unwrap();
    let operator = WindowAggregateOperator::new("window", record.schema(), spec.clone()).unwrap();
    let columns = RecordColumns::new(&record, &spec, &operator.compiled, "window").unwrap();
    let mut scratch = operator.new_scratch();
    INTEGER_GROUP_LOOKUPS.set(0);
    for (row, group) in expected.into_iter().enumerate() {
        assert_eq!(
            scratch
                .intern_group(&columns, row, "window", &spec.group_by)
                .unwrap(),
            group
        );
    }
    assert_eq!(INTEGER_GROUP_LOOKUPS.get(), 8);
}

#[test]
fn ordinary_group_slots_skip_tile_processing() {
    let rows = 4 * partitioned::UTF8_TILE_ROWS;
    let keys = [None, Some("a"), Some("bb"), Some("c")];
    let strings = string_record(false, &keys.repeat(rows / keys.len()));
    let integers = record(Arc::new(Int64Array::from(vec![1; rows])));
    for input in [integers, strings] {
        let spec = spec(&[AggregateFunction::Count])
            .group_by(["value"])
            .unwrap();
        GROUP_TILE_ATTEMPTS.set(0);
        assert_columnar_matches_reference(&input, spec, rows / 2, 10);
        assert_eq!(GROUP_TILE_ATTEMPTS.get(), 0);
    }
}

#[test]
fn single_window_reuses_verified_utf8_group_slots() {
    let rows = 2_057;
    let record = timestamp_reuse_record(
        Arc::new(TimestampMicrosecondArray::from(
            (0..rows)
                .map(|row| i64::try_from(row).unwrap())
                .collect::<Vec<_>>(),
        )),
        ["a", "bc", "a", "d"]
            .into_iter()
            .cycle()
            .take(rows)
            .collect(),
        [Some(1e16), Some(1.0), None, Some(-1e16)]
            .into_iter()
            .cycle()
            .take(rows)
            .collect(),
    );
    let spec = WindowSpec::tumbling("time", Duration::from_micros(4_096))
        .unwrap()
        .group_by(["group"])
        .unwrap()
        .aggregate(AggregateFunction::Sum, "value", "s")
        .unwrap();
    let (fast, reference) = operator_pair(record.schema(), spec.clone());
    let batch = Batch::table(vec![record.clone()], crate::BatchMetadata::default()).unwrap();
    let job = equivalence_job();
    let context = StreamOperatorContext::new(&job, "window", None);
    let expected = reference.prepare_input_batch(&batch, &context).unwrap();
    TIMESTAMP_CONVERSIONS.set(0);
    GROUP_TILE_ATTEMPTS.set(0);
    let actual = fast.prepare_input_batch(&batch, &context).unwrap();
    assert_eq!(GROUP_TILE_ATTEMPTS.get(), 1);
    assert_same_update(&actual, &expected);
    assert!(
        TIMESTAMP_CONVERSIONS.get() < rows / 2,
        "replanned {} row timestamps",
        TIMESTAMP_CONVERSIONS.get()
    );
    assert_columnar_matches_reference(&record, spec, 1_028, 4_096);
}

#[test]
fn group_slots_fall_back_at_changed_keys_times_and_late_rows() {
    let rows = 4_098;
    let mut groups = ["a", "bc"]
        .into_iter()
        .cycle()
        .take(rows)
        .collect::<Vec<_>>();
    let mut times = vec![Some(2); rows];
    // The record starts at row one. Move a boundary inside its third tile.
    groups[1_026] = "ab";
    groups[1_027] = "c";
    let tile = partitioned::UTF8_TILE_ROWS;
    let first = &groups[1..=tile];
    let changed = &groups[2 * tile + 1..=3 * tile];
    assert_eq!(first.concat(), changed.concat());
    assert_ne!(first, changed);
    times[3_200] = Some(11);
    times[3_210] = Some(-1);
    let spec = spec(&[AggregateFunction::Sum, AggregateFunction::Count])
        .group_by(["group"])
        .unwrap();
    for nullable in [false, true] {
        if nullable {
            times[2_800] = None;
        }
        let record = timestamp_reuse_record(
            Arc::new(TimestampMicrosecondArray::from(times.clone())),
            groups.clone(),
            [Some(1.0), None, Some(-4.0)]
                .into_iter()
                .cycle()
                .take(rows)
                .collect(),
        );
        assert_columnar_matches_reference(&record.slice(1, rows - 1), spec.clone(), 2_048, 0);
    }
}

fn periodic_input(groups: &[&str], times: Vec<i64>, values: Vec<Option<f64>>) -> Batch {
    let record = timestamp_reuse_record(
        Arc::new(TimestampMicrosecondArray::from(times)),
        groups.to_vec(),
        values,
    );
    Batch::table(vec![record], crate::BatchMetadata::default()).unwrap()
}

#[test]
fn periodic_sum_shares_cross_window_resolution_and_preserves_order() {
    let keys = ["zz", "a", "b", "ccc"];
    let rows = 4 * 1_030;
    let groups = keys.into_iter().cycle().take(rows).collect::<Vec<_>>();
    let values = (0..rows)
        .map(|row| Some([1e16, 1.0, -1e16, -0.0][row / 4 % 4]))
        .collect::<Vec<_>>();
    let input = |offset| {
        periodic_input(
            &groups,
            (0..rows)
                .map(|i| i64::try_from(i / 4).unwrap() + offset)
                .collect(),
            values.clone(),
        )
    };
    let first = input(-15);
    let spec = spec(&[AggregateFunction::Sum]).group_by(["group"]).unwrap();
    let schema = first.table_payload().unwrap().batches()[0].schema();
    let (mut fast, mut reference) = operator_pair(schema, spec);
    let job = equivalence_job();
    let context = StreamOperatorContext::new(&job, "window", None);
    for batch in [first, input(1_015)] {
        let expected = reference.prepare_input_batch(&batch, &context).unwrap();
        TIMESTAMP_CONVERSIONS.set(0);
        let update = fast.prepare_input_batch(&batch, &context).unwrap();
        assert_same_update(&update, &expected);
        assert_eq!(update.created, expected.created);
        assert!(
            TIMESTAMP_CONVERSIONS.get() <= 110,
            "{} timestamp conversions",
            TIMESTAMP_CONVERSIONS.get()
        );
        let metrics = update.metrics;
        fast.install_input_update(update, metrics, true, &context);
        reference.install_input_update(expected, metrics, true, &context);
    }
}

#[test]
fn periodic_sum_falls_back_at_changed_keys_late_null_and_unordered_rows() {
    let job = equivalence_job();
    let rows = 4_100;
    let groups = ["zz", "a", "ccc", "b"].repeat(rows / 4);
    let times = (0..rows)
        .map(|i| i64::try_from(i / 4).unwrap())
        .collect::<Vec<_>>();
    let values = vec![Some(1.25); rows];
    let check = |keys: &[&str], timestamps: &[i64], prices: &[Option<f64>], watermark| {
        let input = periodic_input(keys, timestamps.to_vec(), prices.to_vec());
        let spec = spec(&[AggregateFunction::Sum]).group_by(["group"]).unwrap();
        let (fast, reference) =
            operator_pair(input.table_payload().unwrap().batches()[0].schema(), spec);
        let context = StreamOperatorContext::new(&job, "window", watermark);
        let expected = reference.prepare_input_batch(&input, &context).unwrap();
        GROUP_TILE_ATTEMPTS.set(0);
        let update = fast.prepare_input_batch(&input, &context).unwrap();
        assert_same_update(&update, &expected);
        assert_eq!(update.created, expected.created);
        assert_eq!(GROUP_TILE_ATTEMPTS.get(), 1, "ordinary resolver must run");
    };
    for row in [rows - 2, 1_025] {
        let mut changed = groups.clone();
        changed[row] = "other";
        check(&changed, &times, &values, None);
    }
    // Same bytes, different UTF-8 offsets.
    let mut offsets = groups.clone();
    offsets[1_024..1_026].copy_from_slice(&["z", "za"]);
    check(&offsets, &times, &values, None);
    let duplicates = ["zz", "a", "ccc", "a"].repeat(rows / 4);
    check(&duplicates, &times, &values, None);
    // Out of order within and across blocks, then a partial cycle.
    for (row, time) in [(200, 9), (4_096, 1), (39, 10)] {
        let mut changed = times.clone();
        changed[row] = time;
        check(&groups, &changed, &values, None);
    }
    check(&groups, &times, &values, Some(EventTime::from_micros(80)));
    let mut nullable = values;
    nullable[300] = None;
    check(&groups, &times, &nullable, None);
}

#[test]
fn periodic_sum_one_window_skips_row_pairs_and_retains_compensation() {
    let rows = 16_416;
    let groups = ["z", "a"]
        .into_iter()
        .cycle()
        .take(rows)
        .collect::<Vec<_>>();
    let values = (0..rows)
        .map(|row| Some([1e16, 1.0, -1e16, -0.0][row / 2 % 4]))
        .collect();
    let input = periodic_input(&groups, vec![0; rows], values);
    let spec = spec(&[AggregateFunction::Sum]).group_by(["group"]).unwrap();
    let (fast, reference) =
        operator_pair(input.table_payload().unwrap().batches()[0].schema(), spec);
    let job = equivalence_job();
    let context = StreamOperatorContext::new(&job, "window", None);
    let expected = reference.prepare_input_batch(&input, &context).unwrap();
    GROUP_TILE_ATTEMPTS.set(0);
    let update = fast.prepare_input_batch(&input, &context).unwrap();
    assert_same_update(&update, &expected);
    assert_eq!(GROUP_TILE_ATTEMPTS.get(), 0, "built repeated row pairs");
}

#[test]
fn periodic_sum_replays_budget_errors_without_installing_partial_windows() {
    let rows = 2_048;
    let groups = ["a", "bb"].repeat(rows / 2);
    let input = periodic_input(
        &groups,
        (0..rows).map(|i| i64::try_from(i / 2).unwrap()).collect(),
        vec![Some(1.0); rows],
    );
    let spec = spec(&[AggregateFunction::Sum]).group_by(["group"]).unwrap();
    let job = equivalence_job();
    let context = StreamOperatorContext::new(&job, "window", None);
    for (max_rows, bytes) in [(100, 1 << 20), (1_000, 10_000)] {
        let (mut fast, mut reference) = operator_pair(
            input.table_payload().unwrap().batches()[0].schema(),
            spec.clone(),
        );
        let errors = [&mut fast, &mut reference].map(|operator| {
            operator
                .set_state_budget(StateBudget::new(max_rows, bytes).unwrap())
                .unwrap();
            operator
                .prepare_input_batch(&input, &context)
                .err()
                .expect("budget must reject candidate")
                .to_string()
        });
        assert_eq!(errors[0], errors[1]);
        assert!(errors[0].contains("window state budget exceeded"));
        assert!(fast.state.accumulators.is_empty());
    }
}

fn collect_output_batches(collector: &mut crate::EdgeCollector) -> Vec<RecordBatch> {
    collector
        .drain("output")
        .into_iter()
        .filter_map(crate::StreamMessage::into_data)
        .flat_map(|batch| batch.table_payload().unwrap().batches().to_vec())
        .collect()
}

#[tokio::test]
async fn periodic_slab_avoids_btree_and_checkpoint_marks_and_matches_reference() {
    let rows = 4_096;
    let keys = ["sym_z", "sym_a", "sym_m", "sym_b"];
    let groups: Vec<&str> = keys.into_iter().cycle().take(rows).collect();
    let values: Vec<Option<f64>> = (0..rows)
        .map(|row| Some([1e16, 1.0, -1e16, -0.0][row / 4 % 4]))
        .collect();
    let make_batch = |offset: i64| {
        periodic_input(
            &groups,
            (0..rows)
                .map(|i| i64::try_from(i / 4).unwrap() + offset)
                .collect(),
            values.clone(),
        )
    };
    let batch_one = make_batch(0);
    let batch_two = make_batch(1_015);
    let schema = batch_one.table_payload().unwrap().batches()[0].schema();
    let window_spec = spec(&[AggregateFunction::Sum]).group_by(["group"]).unwrap();
    let (mut fast, mut reference) = operator_pair(schema.clone(), window_spec.clone());
    let job = equivalence_job();
    let context = StreamOperatorContext::new(&job, "window", None);
    let mut fast_out = crate::EdgeCollector::new(fast.output_ports().to_vec());
    let mut ref_out = crate::EdgeCollector::new(reference.output_ports().to_vec());

    fast.process_data("input", batch_one.clone(), &context, &mut fast_out)
        .await
        .unwrap();
    reference
        .process_data("input", batch_one, &context, &mut ref_out)
        .await
        .unwrap();
    assert!(
        fast.state.accumulators.is_empty(),
        "periodic slab should avoid materializing BTreeMap accumulators"
    );
    assert!(
        fast.state.checkpoint_marks.is_empty(),
        "periodic slab should avoid per-key checkpoint mark churn"
    );
    assert_eq!(
        fast.state.accumulator_bytes,
        reference.state.accumulator_bytes
    );

    let wm1 = EventTime::from_micros(500);
    fast.on_watermark(wm1, &context, &mut fast_out)
        .await
        .unwrap();
    reference
        .on_watermark(wm1, &context, &mut ref_out)
        .await
        .unwrap();
    assert_eq!(
        collect_output_batches(&mut fast_out),
        collect_output_batches(&mut ref_out)
    );
    assert_eq!(
        fast.state.accumulator_bytes,
        reference.state.accumulator_bytes
    );

    let context2 = StreamOperatorContext::new(&job, "window", Some(wm1));
    fast.process_data("input", batch_two.clone(), &context2, &mut fast_out)
        .await
        .unwrap();
    reference
        .process_data("input", batch_two, &context2, &mut ref_out)
        .await
        .unwrap();
    assert_eq!(
        fast.state.accumulator_bytes,
        reference.state.accumulator_bytes
    );

    fast.prepare_checkpoint_async(&context2).await.unwrap();
    reference.prepare_checkpoint_async(&context2).await.unwrap();
    let snap_fast = fast.checkpoint(crate::Epoch::INITIAL).unwrap();
    let snap_ref = reference.checkpoint(crate::Epoch::INITIAL).unwrap();
    let mut restored_fast =
        WindowAggregateOperator::new("window", schema.clone(), window_spec.clone()).unwrap();
    let mut restored_ref = WindowAggregateOperator::new("window", schema, window_spec).unwrap();
    restored_fast.restore(&snap_fast).unwrap();
    restored_ref.restore(&snap_ref).unwrap();

    restored_fast
        .on_end(&context2, &mut fast_out)
        .await
        .unwrap();
    restored_ref.on_end(&context2, &mut ref_out).await.unwrap();
    assert_eq!(
        collect_output_batches(&mut fast_out),
        collect_output_batches(&mut ref_out)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn periodic_slab_parallel_modes_use_morsel_workers_and_match_reference() {
    use crate::runtime::streaming::morsel_pool::JobMorselOwner;

    let width = 32;
    let rows = 65_536;
    let names: Vec<String> = (0..width).map(|i| format!("SYM_{i:03}")).collect();
    let groups: Vec<&str> = (0..rows).map(|i| names[i % width].as_str()).collect();
    let values: Vec<Option<f64>> = (0..rows)
        .map(|i| {
            if i == 1_000 {
                Some(f64::INFINITY)
            } else if i == 2_000 {
                Some(f64::NAN)
            } else {
                Some(
                    [1e16, 1.0, -1e16, -0.0][i / width % 4]
                        + f64::from(u32::try_from(i % 7).unwrap()) * 0.25,
                )
            }
        })
        .collect();

    for (single_window, size_micros) in [(false, 100_u64), (true, 1_000_000_000_u64)] {
        let times: Vec<i64> = (0..rows)
            .map(|i| i64::try_from(i / width).unwrap() * 10)
            .collect();
        let batch = periodic_input(&groups, times, values.clone());
        let schema = batch.table_payload().unwrap().batches()[0].schema();
        let window_spec = WindowSpec::tumbling("time", Duration::from_micros(size_micros))
            .unwrap()
            .group_by(["group"])
            .unwrap()
            .aggregate(AggregateFunction::Sum, "value", "sum")
            .unwrap();
        let (mut fast, mut reference) = operator_pair(schema, window_spec);
        let morsels = JobMorselOwner::new(11, 4, Arc::default());
        let job = equivalence_job().with_morsel_owner(morsels.clone());
        let context = StreamOperatorContext::new(&job, "window", None);
        let mut fast_out = crate::EdgeCollector::new(fast.output_ports().to_vec());
        let mut ref_out = crate::EdgeCollector::new(reference.output_ports().to_vec());

        fast.process_data("input", batch.clone(), &context, &mut fast_out)
            .await
            .unwrap();
        reference
            .process_data("input", batch, &context, &mut ref_out)
            .await
            .unwrap();
        assert!(
            morsels.started_workers() >= 2,
            "single_window={single_window} should launch morsel workers, got {}",
            morsels.started_workers()
        );
        fast.on_end(&context, &mut fast_out).await.unwrap();
        reference.on_end(&context, &mut ref_out).await.unwrap();
        assert_eq!(
            collect_output_batches(&mut fast_out),
            collect_output_batches(&mut ref_out),
            "single_window={single_window} output mismatch"
        );
        let _ = morsels.close_and_drain().await;
    }
}

#[tokio::test]
async fn periodic_slab_handles_retry_rollback_subwindow_budget_fallback_and_cache_reuse() {
    use super::group_tests::RejectSecond;

    let rows = 2_048;
    let keys = ["sym_b", "sym_a", "sym_d", "sym_c"];
    let groups: Vec<&str> = keys.into_iter().cycle().take(rows).collect();
    let times: Vec<i64> = (0..rows).map(|i| i64::try_from(i / 4).unwrap()).collect();
    let values: Vec<Option<f64>> = (0..rows)
        .map(|i| Some(f64::from(u32::try_from(i % 17).unwrap()) + 0.5))
        .collect();
    let batch1 = periodic_input(&groups, times.clone(), values.clone());
    let batch2 = periodic_input(
        &groups,
        times.iter().map(|t| t + 600).collect(),
        values.clone(),
    );
    let schema = batch1.table_payload().unwrap().batches()[0].schema();
    let window_spec = spec(&[AggregateFunction::Sum]).group_by(["group"]).unwrap();
    let (mut fast, mut reference) = operator_pair(schema, window_spec);
    let job = equivalence_job();
    let tight_chunk_budget = crate::EdgeBudget::new(40, 64 << 10).unwrap();
    let ctx1 =
        StreamOperatorContext::new(&job, "window", None).with_output_budget(tight_chunk_budget);
    let mut fast_out = crate::EdgeCollector::new(fast.output_ports().to_vec());
    let mut ref_out = crate::EdgeCollector::new(reference.output_ports().to_vec());

    fast.process_data("input", batch1.clone(), &ctx1, &mut fast_out)
        .await
        .unwrap();
    reference
        .process_data("input", batch1, &ctx1, &mut ref_out)
        .await
        .unwrap();

    // Reject second chunk: state must roll back atomically while sequence advances by 1.
    let wm1 = EventTime::from_micros(250);
    let bytes_before = fast.state.accumulator_bytes;
    let err = fast
        .on_watermark(wm1, &ctx1, &mut RejectSecond::default())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("second chunk rejected"));
    assert_eq!(fast.state.accumulator_bytes, bytes_before);
    assert_eq!(fast.state.next_output_sequence, 1);

    // Retry succeeds and matches reference values; also caches repeated StringArray template.
    reference.state.next_output_sequence = 1;
    fast.on_watermark(wm1, &ctx1, &mut fast_out).await.unwrap();
    reference
        .on_watermark(wm1, &ctx1, &mut ref_out)
        .await
        .unwrap();
    assert_eq!(
        collect_output_batches(&mut fast_out),
        collect_output_batches(&mut ref_out)
    );

    // Second watermark reuses cached key template (same and smaller chunk sizes).
    let wm2 = EventTime::from_micros(450);
    fast.on_watermark(wm2, &ctx1, &mut fast_out).await.unwrap();
    reference
        .on_watermark(wm2, &ctx1, &mut ref_out)
        .await
        .unwrap();
    assert_eq!(
        collect_output_batches(&mut fast_out),
        collect_output_batches(&mut ref_out)
    );

    // Tiny sub-window budget forces clean materialization fallback.
    let subwindow_ctx = StreamOperatorContext::new(&job, "window", Some(wm2))
        .with_output_budget(crate::EdgeBudget::new(2, 64 << 10).unwrap());
    fast.process_data("input", batch2.clone(), &subwindow_ctx, &mut fast_out)
        .await
        .unwrap();
    reference
        .process_data("input", batch2, &subwindow_ctx, &mut ref_out)
        .await
        .unwrap();
    let wm3 = EventTime::from_micros(800);
    fast.on_watermark(wm3, &subwindow_ctx, &mut fast_out)
        .await
        .unwrap();
    reference
        .on_watermark(wm3, &subwindow_ctx, &mut ref_out)
        .await
        .unwrap();
    assert_eq!(
        collect_output_batches(&mut fast_out),
        collect_output_batches(&mut ref_out)
    );

    // Non-periodic tail batch after slab closes identically on on_end.
    let tail = periodic_input(&["x", "y"], vec![1_200, 1_200], vec![Some(3.0), Some(4.0)]);
    let ctx_tail = StreamOperatorContext::new(&job, "window", Some(wm3));
    fast.process_data("input", tail.clone(), &ctx_tail, &mut fast_out)
        .await
        .unwrap();
    reference
        .process_data("input", tail, &ctx_tail, &mut ref_out)
        .await
        .unwrap();
    fast.on_end(&ctx_tail, &mut fast_out).await.unwrap();
    reference.on_end(&ctx_tail, &mut ref_out).await.unwrap();
    assert_eq!(
        collect_output_batches(&mut fast_out),
        collect_output_batches(&mut ref_out)
    );
    assert_eq!(fast.state.accumulator_bytes, 0);
}
