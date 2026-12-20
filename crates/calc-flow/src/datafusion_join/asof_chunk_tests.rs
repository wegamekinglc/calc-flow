use super::*;
use crate::datafusion::datafusion_join::tests::batch;

#[test]
fn contiguous_asof_values_avoid_indices_and_release_the_parent() {
    use datafusion::arrow::array::TimestampMicrosecondArray;

    let input = (0..65536)
        .map(|i| (i % 11 != 0).then_some(i))
        .collect::<TimestampMicrosecondArray>()
        .with_timezone("UTC");
    let slice: ArrayRef = Arc::new(input.slice(7, 32768));
    let mut output = None;
    let cost = allocation_counter::measure(|| {
        output = Some(take_range(&slice, 3, 8192).unwrap());
    });
    let output = output.unwrap();
    assert_eq!(output.as_ref(), &input.slice(10, 8192) as &dyn Array);
    assert!(output.get_buffer_memory_size() < 70000);
    for start in [0, 1, 6, 17] {
        let indices = UInt64Array::from_iter_values(start..start + 37);
        let expected = take(&slice, &indices, None).unwrap();
        let result = take_range(&slice, usize::try_from(start).unwrap(), 37).unwrap();
        assert_eq!(result.as_ref(), expected.as_ref());
        assert_eq!(
            result.nulls().unwrap().validity(),
            expected.nulls().unwrap().validity()
        );
        assert_eq!(
            result.get_buffer_memory_size(),
            expected.get_buffer_memory_size()
        );
    }
    eprintln!("Contiguous ASOF: {cost:?}");
    assert!(cost.bytes_max < 72000, "{cost:?}");
}

#[test]
fn contiguous_asof_slice_handles_empty_and_all_valid_ranges() {
    let input: ArrayRef = Arc::new(UInt64Array::from(vec![None, Some(2), Some(3)]));
    let valid = take_range(&input, 1, 2).unwrap();
    assert!(valid.nulls().is_none());
    assert_eq!(valid.as_ref(), &UInt64Array::from(vec![2, 3]) as &dyn Array);
    assert!(take_range(&input, 3, 0).unwrap().is_empty());
}

fn spec(left: NativeInput, right: NativeInput) -> AsofSpec {
    AsofSpec {
        left,
        right,
        left_key: 2,
        right_key: 2,
        left_time: 0,
        right_time: 0,
        right_sequence: 1,
        left_output: 1,
        right_output: 3,
    }
}

fn output_schema(spec: &AsofSpec) -> SchemaRef {
    Arc::new(Schema::new(vec![
        spec.left.schema.field(spec.left_output).clone(),
        spec.right.schema.field(spec.right_output).clone(),
    ]))
}

#[test]
fn multi_batch_asof_initialization_does_not_copy_left_columns() {
    let left = batch(&vec![(1, 0, "S0", None); 16_384]);
    let right = batch(&[(1, 1, "S0", Some(1.0))]);
    let spec = spec(
        NativeInput::new(&left).unwrap(),
        NativeInput::new(&right).unwrap(),
    );
    let schema = output_schema(&spec);
    let allocated = allocation_counter::measure(|| {
        let state = AsofState::new(&spec, schema, 64).unwrap();
        std::hint::black_box(state);
    });
    // Even one full timestamp column would require 128 KiB.
    assert!(allocated.bytes_total < 64 * 1024, "{allocated:?}");
}

#[test]
fn multi_batch_asof_preserves_string_result_budget() {
    use crate::datafusion::bounded_sql_batch_size;
    use datafusion::arrow::buffer::{NullBuffer, OffsetBuffer};

    // Null slots may span bytes in otherwise valid Arrow string buffers.
    let mut values = vec![b'a'; 4096];
    values.push(b'x');
    let labels = StringArray::new(
        OffsetBuffer::new(vec![0, 4096, 4097].into()),
        values.into(),
        Some(NullBuffer::from(vec![false, true])),
    );
    let rows = batch(&[(1, 0, "S", None), (2, 1, "S", None)]);
    let source = crate::datafusion::datafusion_join::tests::combined(&rows);
    let input = RecordBatch::try_from_iter([
        ("time", source.column(0).clone()),
        ("label", Arc::new(labels) as ArrayRef),
        ("key", source.column(2).clone()),
    ])
    .unwrap();
    let left = NativeInput {
        schema: input.schema(),
        batches: vec![input.slice(0, 1), input.slice(1, 1)].into(),
    };
    let right = batch(&[(1, 1, "S", Some(1.0)), (2, 2, "S", Some(2.0))]);
    let spec = spec(left, NativeInput::new(&right).unwrap());
    let mut state = AsofState::new(&spec, output_schema(&spec), 2).unwrap();
    let output = state.next_batch().unwrap().unwrap();
    let labels = output.column(0).as_string::<i32>();
    assert_eq!(labels, &StringArray::from(vec![None, Some("x")]));
    bounded_sql_batch_size(0, 0, &output, 2, 32).unwrap();
    assert_eq!(labels.value_data(), b"x");

    let mut split = AsofState::new(&spec, output_schema(&spec), 1).unwrap();
    let first = split.next_batch().unwrap().unwrap();
    let second = split.next_batch().unwrap().unwrap();
    assert!(first.column(0).is_null(0));
    assert_eq!(second.column(0).as_string::<i32>().value(0), "x");
    assert!(split.next_batch().unwrap().is_none());
}

#[test]
fn multi_batch_asof_preserves_chunk_boundaries_and_left_order() {
    let left = batch(&[
        (2, 0, "S", None),
        (1, 1, "S", None),
        (1, 2, "T", None),
        (0, 3, "S", None),
        (2, 4, "S", None),
    ]);
    let mut left = NativeInput::new(&left).unwrap();
    let empty = RecordBatch::new_empty(left.schema.clone());
    left.batches = vec![
        empty.clone(),
        left.batches[0].clone(),
        empty.clone(),
        left.batches[1].clone(),
        empty,
    ]
    .into();
    let right = batch(&[
        (2, 1, "S", Some(2.0)),
        (2, 1, "S", Some(3.0)),
        (1, 1, "S", Some(1.0)),
    ]);
    let spec = spec(left, NativeInput::new(&right).unwrap());
    let mut state = AsofState::new(&spec, output_schema(&spec), 3).unwrap();
    for (ids, values) in [
        (vec![0, 1, 2], vec![Some(2.0), Some(1.0), None]),
        (vec![3, 4], vec![None, Some(2.0)]),
    ] {
        let output = state.next_batch().unwrap().unwrap();
        assert_eq!(output.schema(), output_schema(&spec));
        assert_eq!(output.column(0).as_ref(), &UInt64Array::from(ids));
        assert_eq!(output.column(1).as_ref(), &Float64Array::from(values));
    }
    assert!(state.next_batch().unwrap().is_none());
}

#[test]
fn multi_batch_asof_skips_null_probes_and_copies_sliced_output() {
    use datafusion::arrow::array::TimestampMicrosecondArray;

    let source = RecordBatch::try_from_iter([
        (
            "time",
            Arc::new(
                TimestampMicrosecondArray::from(vec![
                    Some(0),
                    Some(2),
                    None,
                    Some(2),
                    Some(1),
                    Some(1),
                ])
                .with_timezone("UTC"),
            ) as ArrayRef,
        ),
        (
            "id",
            Arc::new(UInt64Array::from(vec![
                Some(0),
                Some(1),
                None,
                Some(3),
                Some(4),
                Some(5),
            ])) as ArrayRef,
        ),
        (
            "symbol",
            Arc::new(StringArray::from(vec![
                Some("X"),
                Some("S"),
                Some("S"),
                None,
                Some("S"),
                Some("S"),
            ])) as ArrayRef,
        ),
    ])
    .unwrap();
    let left = NativeInput {
        schema: source.schema(),
        batches: vec![source.slice(1, 1), source.slice(2, 1), source.slice(3, 3)].into(),
    };
    let right = batch(&[(1, 1, "S", Some(10.0)), (2, 2, "S", Some(20.0))]);
    let spec = spec(left, NativeInput::new(&right).unwrap());
    let mut state = AsofState::new(&spec, output_schema(&spec), 3).unwrap();
    let first = state.next_batch().unwrap().unwrap();
    let last = state.next_batch().unwrap().unwrap();
    assert_eq!(
        first.column(0).as_ref(),
        &UInt64Array::from(vec![Some(1), None, Some(3)])
    );
    assert_eq!(
        first.column(1).as_ref(),
        &Float64Array::from(vec![Some(20.0), None, None])
    );
    assert_eq!(last.column(0).as_ref(), &UInt64Array::from(vec![4, 5]));
    assert_eq!(
        last.column(1).as_ref(),
        &Float64Array::from(vec![10.0, 10.0])
    );
    let original = source.column(1).to_data();
    for output in [first, last] {
        assert_ne!(
            output.column(0).to_data().buffers()[0].data_ptr(),
            original.buffers()[0].data_ptr()
        );
    }
    assert!(state.next_batch().unwrap().is_none());
}

#[test]
fn multi_batch_asof_index_does_not_copy_right_columns() {
    const ROWS: usize = 16_384;
    let left = batch(&[(2, 0, "S", None)]);
    let rows = (0..ROWS)
        .map(|i| {
            (
                i64::try_from(i).unwrap(),
                u64::try_from(i).unwrap(),
                "S",
                Some(1.0),
            )
        })
        .collect::<Vec<_>>();
    let right = batch(&rows);
    let spec = spec(
        NativeInput::new(&left).unwrap(),
        NativeInput::new(&right).unwrap(),
    );
    let schema = output_schema(&spec);
    let mut state = None;
    let allocation = allocation_counter::measure(|| {
        state = Some(AsofState::new(&spec, schema, 64).unwrap());
    });
    // The power-of-two group needs one 16-byte index entry per row on
    // 64-bit targets. Even a single copied Float64 column would exceed
    // the retained bound. Count transient projection buffers as well.
    assert!(
        allocation.bytes_current <= i64::try_from(20 * ROWS).unwrap()
            && allocation.bytes_total <= u64::try_from(40 * ROWS).unwrap(),
        "{allocation:?}"
    );
    let output = state.unwrap().next_batch().unwrap().unwrap();
    assert_eq!(output.column(1).as_ref(), &Float64Array::from(vec![1.0]));
}

fn sliced_right_source() -> RecordBatch {
    use datafusion::arrow::array::TimestampMicrosecondArray;

    // The first row is outside the slices. Ties at times 1 and 2 span
    // slices. A null sequence outranks any value and equal sequences
    // preserve the first row, including a null output.
    RecordBatch::try_from_iter([
        (
            "time",
            Arc::new(
                TimestampMicrosecondArray::from(vec![
                    Some(2),
                    Some(1),
                    Some(2),
                    Some(3),
                    None,
                    Some(3),
                    Some(1),
                    Some(2),
                    Some(4),
                ])
                .with_timezone("UTC"),
            ) as ArrayRef,
        ),
        (
            "sequence",
            Arc::new(UInt64Array::from(vec![
                None,
                Some(u64::MAX),
                Some(4),
                Some(3),
                Some(9),
                Some(8),
                None,
                Some(4),
                None,
            ])) as ArrayRef,
        ),
        (
            "key",
            Arc::new(StringArray::from(vec![
                Some("S"),
                Some("S"),
                Some("S"),
                Some("S"),
                Some("S"),
                Some("S"),
                Some("S"),
                Some("S"),
                None,
            ])) as ArrayRef,
        ),
        (
            "price",
            Arc::new(Float64Array::from(vec![
                Some(999.),
                Some(10.),
                None,
                Some(30.),
                Some(90.),
                Some(31.),
                Some(11.),
                Some(21.),
                Some(40.),
            ])) as ArrayRef,
        ),
    ])
    .unwrap()
}

#[test]
fn asof_right_slices_resolve_cross_batch_ties_and_unmatched_rows() {
    let source = sliced_right_source();
    let right = NativeInput {
        schema: source.schema(),
        batches: vec![
            source.slice(1, 0),
            source.slice(1, 4),
            source.slice(5, 0),
            source.slice(5, 4),
        ]
        .into(),
    };
    let left = batch(&[
        (3, 0, "S", None),
        (1, 1, "S", None),
        (2, 2, "S", None),
        (4, 3, "S", None),
        (1, 4, "S", None),
    ]);
    let mut spec = spec(NativeInput::new(&left).unwrap(), right);
    for column in [3, 1, 0, 2] {
        spec.right_output = column;
        let schema = output_schema(&spec);
        let mut state = AsofState::new(&spec, schema.clone(), 4).unwrap();
        let first = state.next_batch().unwrap().unwrap();
        let last = state.next_batch().unwrap().unwrap();
        assert_eq!((first.num_rows(), last.num_rows()), (4, 1));
        assert!(state.next_batch().unwrap().is_none());
        let output = concat_batches(&schema, &[first, last]).unwrap();
        let expected = take(
            source.column(column),
            &UInt64Array::from(vec![Some(5), Some(6), Some(2), None, Some(6)]),
            None,
        )
        .unwrap();
        assert_eq!(output.column(1).as_ref(), expected.as_ref());
    }
}

fn interval_spec(left: NativeInput, right: NativeInput) -> BandSpec {
    BandSpec {
        left,
        right,
        left_key: 2,
        right_key: 2,
        left_time: 0,
        right_time: 0,
        left_sequence: 1,
        right_sequence: 1,
        left_price: 3,
        right_price: 3,
        offsets: Arc::from([0]),
        shared: Arc::default(),
    }
}

#[test]
fn interval_memory_skips_full_right_projection() {
    let left = batch(&[(10, 0, "S", Some(1.0))]);
    let right = batch(&vec![(10, 1, "S", Some(3.0)); 8192]);
    let right = NativeInput::new(&right).unwrap();
    let spec = interval_spec(NativeInput::new(&left).unwrap(), right.clone());
    let flat = interval_spec(
        spec.left.clone(),
        NativeInput {
            schema: Arc::clone(&right.schema),
            batches: Arc::from([concat_batches(&right.schema, right.batches.iter()).unwrap()]),
        },
    );
    let cost = |spec: &BandSpec| {
        allocation_counter::measure(|| {
            let state = BandPrepared::new(spec).unwrap();
            assert_eq!(state.bands.entries[0].entries.len(), 8192);
        })
    };
    let one = cost(&flat);
    let split = cost(&spec);
    assert!(
        split.bytes_total <= one.bytes_total + 4096,
        "{one:?}, {split:?}"
    );
}

#[test]
fn interval_memory_writes_primitive_output_once() {
    let left = batch(&[(10, 0, "S", Some(2.0))]);
    let right = batch(&vec![(10, 1, "S", Some(3.0)); 8193]);
    let spec = interval_spec(
        NativeInput::new(&left).unwrap(),
        NativeInput::new(&right).unwrap(),
    );
    let schema = band_schema(&spec);
    let mut state = BandState::new(&spec, schema, 8192, 0, 1).unwrap();
    let cost = allocation_counter::measure(|| {
        let batch = state.next_batch().unwrap().unwrap();
        assert_eq!(batch.num_rows(), 8192);
        assert_eq!(
            batch
                .column(2)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .value(8191)
                .to_bits(),
            6.0_f64.to_bits()
        );
    });
    assert!(cost.bytes_max < 8192 * 3 * 8 + 16 * 1024, "{cost:?}");
    let last = state.next_batch().unwrap().unwrap();
    assert_eq!(last.num_rows(), 1);
    let retained = last.get_array_memory_size();
    assert!(
        retained < 4096,
        "short final batch retained {retained} bytes"
    );
}

fn band_schema(spec: &BandSpec) -> SchemaRef {
    Arc::new(Schema::new(vec![
        spec.left.schema.field(1).clone(),
        spec.right
            .schema
            .field(1)
            .clone()
            .with_name("right_sequence"),
        spec.right.schema.field(3).clone(),
    ]))
}

#[test]
fn interval_probe_memory_skips_left_projection() {
    let left = batch(&vec![(10, 0, "S", Some(1.0)); 8192]);
    let right = batch(&[(10, 1, "S", Some(3.0))]);
    let spec = interval_spec(
        NativeInput::new(&left).unwrap(),
        NativeInput::new(&right).unwrap(),
    );
    let schema = band_schema(&spec);
    let cost = allocation_counter::measure(|| {
        std::hint::black_box(BandState::new(&spec, schema, 64, 0, 4).unwrap());
    });
    // Copying even one numeric left column would need 64 KiB.
    assert!(cost.bytes_total < 16 * 1024, "{cost:?}");
}

#[test]
fn interval_probe_memory_skips_unused_dense_cursors() {
    let left = batch(&[(10, 0, "S", Some(1.0))]);
    let right = batch(&[(10, 1, "S", Some(3.0)), (11, 2, "S", None)]);
    let mut spec = interval_spec(
        NativeInput::new(&left).unwrap(),
        NativeInput::new(&right).unwrap(),
    );
    spec.offsets = (0..2048).collect();
    let schema = band_schema(&spec);
    let _first = BandState::new(&spec, schema.clone(), 64, 0, 4).unwrap();
    let cost = allocation_counter::measure(|| {
        std::hint::black_box(BandState::new(&spec, schema, 64, 1, 4).unwrap());
    });
    assert!(cost.bytes_total < 4096, "{cost:?}");
}

#[test]
fn interval_probe_preserves_strides_across_slices_and_partial_windows() {
    use crate::datafusion::datafusion_join::tests::combined;

    let left = combined(&batch(&[
        (1, 10, "A", Some(2.0)),
        (1, 11, "B", Some(5.0)),
        (2, 12, "B", Some(3.0)),
        (1, 13, "A", None),
        (1, 14, "A", Some(1.0)),
    ]));
    let right = batch(&[
        (0, 0, "A", Some(1.0)),
        (1, 1, "A", None),
        (2, 2, "A", Some(3.0)),
        (0, 3, "B", Some(4.0)),
        (1, 4, "B", Some(5.0)),
        (2, 5, "B", Some(6.0)),
    ]);
    let mut spec = interval_spec(
        NativeInput {
            schema: left.schema(),
            batches: vec![
                left.slice(0, 0),
                left.slice(0, 2),
                left.slice(2, 0),
                left.slice(2, 1),
                left.slice(3, 2),
                left.slice(5, 0),
            ]
            .into(),
        },
        NativeInput::new(&right).unwrap(),
    );
    spec.offsets = Arc::from([-1, 0, 1]);
    let schema = band_schema(&spec);
    let check = |partition,
                 expected_sizes: &[usize],
                 ids: Vec<u64>,
                 refs: Vec<u64>,
                 values: Vec<Option<f64>>| {
        let mut state = BandState::new(&spec, schema.clone(), 4, partition, 2).unwrap();
        let mut batches = Vec::new();
        for &size in expected_sizes {
            let result = state.next_batch().unwrap().unwrap();
            assert_eq!(result.num_rows(), size);
            batches.push(result);
        }
        assert!(state.next_batch().unwrap().is_none());
        let actual = concat_batches(&schema, &batches).unwrap();
        assert_eq!(actual.column(0).as_ref(), &UInt64Array::from(ids));
        assert_eq!(actual.column(1).as_ref(), &UInt64Array::from(refs));
        assert_eq!(actual.column(2).as_ref(), &Float64Array::from(values));
    };
    check(
        0,
        &[4, 4],
        vec![10, 10, 10, 12, 12, 14, 14, 14],
        vec![0, 1, 2, 4, 5, 0, 1, 2],
        vec![
            Some(2.),
            None,
            Some(6.),
            Some(15.),
            Some(18.),
            Some(1.),
            None,
            Some(3.),
        ],
    );
    check(
        1,
        &[4, 2],
        vec![11, 11, 11, 13, 13, 13],
        vec![3, 4, 5, 0, 1, 2],
        vec![Some(20.), Some(25.), Some(30.), None, None, None],
    );
}

#[test]
fn interval_dense_window_keeps_null_sequences() {
    let source = sliced_right_source();
    let input = |len| NativeInput {
        schema: source.schema(),
        batches: Arc::from([source.slice(6, len)]),
    };
    let mut spec = interval_spec(input(1), input(2));
    spec.offsets = Arc::from([0, 1]);
    let mut state = BandState::new(&spec, band_schema(&spec), 2, 0, 1).unwrap();
    let out = state.next_batch().unwrap().unwrap();
    assert_eq!(out.column(0).null_count(), 2);
    assert_eq!(
        out.column(1).as_ref(),
        &UInt64Array::from(vec![None, Some(4)])
    );
    assert_eq!(
        out.column(2).as_ref(),
        &Float64Array::from(vec![121., 231.])
    );
}

#[test]
fn interval_dense_window_validates_the_last_timestamp() {
    let max = crate::datafusion_interval::representable_bounds(TimeUnit::Microsecond).1;
    let left = batch(&[(max, 0, "S", None)]);
    let right = batch(&[(max, 1, "S", None), (max + 1, 2, "S", None)]);
    let mut spec = interval_spec(
        NativeInput::new(&left).unwrap(),
        NativeInput::new(&right).unwrap(),
    );
    spec.offsets = Arc::from([0, 1]);
    let mut state = BandState::new(&spec, band_schema(&spec), 2, 0, 1).unwrap();
    let error = state.next_batch().unwrap_err();
    assert!(error.to_string().contains("Timestamp out of range"));
}
