use std::{collections::BTreeMap, sync::Arc};

use datafusion::arrow::{
    array::{
        Array, ArrayRef, Float64Array, Int64Array, StringArray, TimestampMicrosecondArray,
        UInt64Array,
    },
    compute::concat_batches,
    datatypes::{DataType, Field, Schema, TimeUnit},
    record_batch::RecordBatch,
};

use crate::{
    Batch, BatchMetadata, BatchOperator, BatchOperatorContext, CancellationToken, LateErrorScope,
    LatePolicySpec, MacdComponent, ROLLING_CONFIGURATION_VERSION,
    ROLLING_EWMA_STATE_LAYOUT_VERSION, ROLLING_INDICATOR_STATE_LAYOUT_VERSION,
    ROLLING_STATE_LAYOUT_VERSION, RollingFloatPrimitiveSpec, RollingFrameSpec, RollingOperator,
    RollingOutputSpec, RollingSpec, RollingValuePolicy, RunContext,
};

fn test_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
            false,
        ),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
    ]))
}

fn periodic_table(rows: usize, entities: usize, chunk: usize) -> Batch {
    let symbols: Vec<String> = (0..entities).map(|i| format!("S{i:03}")).collect();
    let record = RecordBatch::try_new(
        test_schema(),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from_iter_values(
                    (0..rows).map(|i| i64::try_from(i / entities * 1_000_000).unwrap()),
                )
                .with_timezone("UTC"),
            ) as ArrayRef,
            Arc::new(UInt64Array::from_iter_values(
                (0..rows).map(|i| u64::try_from(i).unwrap()),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..rows).map(|i| symbols[i % entities].as_str()),
            )),
            Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                let a = f64::from(u32::try_from(i % 257).unwrap()) * 0.125;
                let b = f64::from(u32::try_from(i % entities).unwrap()) * 0.125;
                100.0 + a + b
            }))),
        ],
    )
    .unwrap();
    let chunks = (0..rows)
        .step_by(chunk)
        .map(|start| record.slice(start, chunk.min(rows - start)))
        .collect();
    Batch::table(chunks, BatchMetadata::default()).unwrap()
}

fn build_rolling_op(output: RollingOutputSpec, state_layout_version: u32) -> RollingOperator {
    let spec = RollingSpec {
        configuration_version: ROLLING_CONFIGURATION_VERSION,
        state_layout_version,
        partition_by: vec!["symbol".into()],
        event_time: "event_time".into(),
        sequence_by: vec!["sequence".into()],
        outputs: vec![output],
        allowed_lateness_micros: 0,
        late_policy: LatePolicySpec::Error {
            scope: LateErrorScope::Envelope,
        },
        value_policy: RollingValuePolicy::StatefulNumericV1,
    };
    RollingOperator::new("roll", test_schema(), spec).unwrap()
}

fn float_bits(batch: &RecordBatch, name: &str) -> Vec<Option<u64>> {
    let col = batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    (0..col.len())
        .map(|i| (!col.is_null(i)).then(|| col.value(i).to_bits()))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batch_rolling_periodic_avoids_concat_and_matches_scalar_oracle() {
    let input = periodic_table(17_001, 64, 6_400);
    let single = Batch::table(
        vec![
            concat_batches(
                input.table_payload().unwrap().schema(),
                input.table_payload().unwrap().batches(),
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    let specs = vec![
        (
            RollingOutputSpec::Mean {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: RollingFrameSpec::Rows { size: 20 },
                min_periods: 20,
            },
            ROLLING_STATE_LAYOUT_VERSION,
        ),
        (
            RollingOutputSpec::Difference {
                primitive_version: 1,
                left: Box::new(RollingFloatPrimitiveSpec::Mean {
                    primitive_version: 1,
                    input: "price".into(),
                    frame: RollingFrameSpec::Rows { size: 5 },
                    min_periods: 5,
                }),
                right: Box::new(RollingFloatPrimitiveSpec::Mean {
                    primitive_version: 1,
                    input: "price".into(),
                    frame: RollingFrameSpec::Rows { size: 20 },
                    min_periods: 20,
                }),
                output: "value".into(),
            },
            ROLLING_STATE_LAYOUT_VERSION,
        ),
        (
            RollingOutputSpec::CumulativeMean {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                min_periods: 1,
            },
            ROLLING_EWMA_STATE_LAYOUT_VERSION,
        ),
        (
            RollingOutputSpec::Ewma {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                span: 20,
                min_periods: 1,
            },
            ROLLING_EWMA_STATE_LAYOUT_VERSION,
        ),
    ];
    for (output_spec, layout_ver) in specs {
        let mut op = build_rolling_op(output_spec.clone(), layout_ver);
        let actual_batch = op
            .process(
                &BTreeMap::from([("input".into(), input.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let payload = actual_batch.table_payload().unwrap();
        assert!(
            payload.batches().len() > 1,
            "periodic batch rolling should preserve multi-batch output without concat_batches"
        );
        let combined = concat_batches(payload.schema(), payload.batches()).unwrap();

        // Compare bit-exact against a single-chunk tight-budget reference run
        // that exercises the general typed kernel.
        let mut ref_op = build_rolling_op(output_spec, layout_ver);
        ref_op
            .set_state_budget(crate::StateBudget::new(100_000, 500_000_000).unwrap())
            .unwrap();
        let expected_batch = ref_op
            .process(
                &BTreeMap::from([("input".into(), single.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let exp_payload = expected_batch.table_payload().unwrap();
        let expected = concat_batches(exp_payload.schema(), exp_payload.batches()).unwrap();
        assert_eq!(
            float_bits(&combined, "value"),
            float_bits(&expected, "value")
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batch_rolling_periodic_covers_ewma_diff_small_chunks_and_fallbacks() {
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    // Small chunks (< window) force multi-batch tail priming across >2 chunks,
    // while total rows > MIN_PARALLEL_ROWS exercises parallel lanes.
    let small_chunks = periodic_table(16_909, 64, 512);
    let small_single = Batch::table(
        vec![
            concat_batches(
                small_chunks.table_payload().unwrap().schema(),
                small_chunks.table_payload().unwrap().batches(),
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let specs = vec![
        (
            RollingOutputSpec::Difference {
                primitive_version: 1,
                left: Box::new(RollingFloatPrimitiveSpec::Mean {
                    primitive_version: 1,
                    input: "price".into(),
                    frame: RollingFrameSpec::Rows { size: 5 },
                    min_periods: 5,
                }),
                right: Box::new(RollingFloatPrimitiveSpec::Mean {
                    primitive_version: 1,
                    input: "price".into(),
                    frame: RollingFrameSpec::Rows { size: 20 },
                    min_periods: 20,
                }),
                output: "value".into(),
            },
            ROLLING_STATE_LAYOUT_VERSION,
        ),
        (
            RollingOutputSpec::Difference {
                primitive_version: 1,
                left: Box::new(RollingFloatPrimitiveSpec::Ewma {
                    primitive_version: 1,
                    input: "price".into(),
                    span: 5,
                    min_periods: 1,
                }),
                right: Box::new(RollingFloatPrimitiveSpec::Ewma {
                    primitive_version: 1,
                    input: "price".into(),
                    span: 20,
                    min_periods: 5,
                }),
                output: "value".into(),
            },
            ROLLING_EWMA_STATE_LAYOUT_VERSION,
        ),
    ];
    for (spec, layout_ver) in specs {
        let mut op = build_rolling_op(spec.clone(), layout_ver);
        let actual = op
            .process(
                &BTreeMap::from([("input".into(), small_chunks.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let payload = actual.table_payload().unwrap();
        assert!(payload.batches().len() > 4);
        let combined = concat_batches(payload.schema(), payload.batches()).unwrap();

        let mut ref_op = build_rolling_op(spec, layout_ver);
        ref_op
            .set_state_budget(crate::StateBudget::new(100_000, 500_000_000).unwrap())
            .unwrap();
        let expected = ref_op
            .process(
                &BTreeMap::from([("input".into(), small_single.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let exp_payload = expected.table_payload().unwrap();
        let exp_rec = concat_batches(exp_payload.schema(), exp_payload.batches()).unwrap();
        assert_eq!(
            float_bits(&combined, "value"),
            float_bits(&exp_rec, "value")
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_rolling_periodic_handles_non_exact_floats_and_falls_back_on_overflow() {
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    // Non-exact finite floats (1/3, 1/7, 1/9) now stay on the zero-concat periodic fast path.
    let non_exact = RecordBatch::try_new(
        test_schema(),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from_iter_values([1, 1, 2, 2, 3, 3])
                    .with_timezone("UTC"),
            ) as ArrayRef,
            Arc::new(UInt64Array::from_iter_values(0..6)),
            Arc::new(StringArray::from_iter_values([
                "A", "B", "A", "B", "A", "B",
            ])),
            Arc::new(Float64Array::from_iter_values([
                1.0 / 3.0,
                2.0 / 3.0,
                1.0 / 7.0,
                3.0 / 7.0,
                1.0 / 9.0,
                4.0 / 9.0,
            ])),
        ],
    )
    .unwrap();
    let non_exact_batch = Batch::table(
        vec![non_exact.slice(0, 2), non_exact.slice(2, 4)],
        BatchMetadata::default(),
    )
    .unwrap();
    let mean_spec = RollingOutputSpec::Mean {
        primitive_version: 1,
        input: "price".into(),
        output: "value".into(),
        frame: RollingFrameSpec::Rows { size: 2 },
        min_periods: 2,
    };
    let mut op = build_rolling_op(mean_spec.clone(), ROLLING_STATE_LAYOUT_VERSION);
    let out = op
        .process(
            &BTreeMap::from([("input".into(), non_exact_batch)]),
            &BatchOperatorContext { run: &run },
        )
        .await
        .unwrap()
        .remove("output")
        .unwrap();
    let out_payload = out.table_payload().unwrap();
    assert_eq!(out_payload.batches().len(), 2);
    let out_rec = concat_batches(out_payload.schema(), out_payload.batches()).unwrap();
    let col = out_rec
        .column_by_name("value")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert!(col.is_null(0) && col.is_null(1));
    assert_eq!(
        col.value(2).to_bits(),
        f64::midpoint(1.0_f64 / 3.0, 1.0 / 7.0).to_bits()
    );
    assert_eq!(
        col.value(3).to_bits(),
        f64::midpoint(2.0_f64 / 3.0, 3.0 / 7.0).to_bits()
    );

    // Extreme magnitudes (> 1e150) fall back cleanly to the general typed kernel.
    let overflow = RecordBatch::try_new(
        test_schema(),
        vec![
            Arc::new(TimestampMicrosecondArray::from_iter_values([1, 1, 2, 2]).with_timezone("UTC"))
                as ArrayRef,
            Arc::new(UInt64Array::from_iter_values(0..4)),
            Arc::new(StringArray::from_iter_values(["A", "B", "A", "B"])),
            Arc::new(Float64Array::from_iter_values([1e200, 1.0, 1e200, 2.0])),
        ],
    )
    .unwrap();
    let overflow_batch = Batch::table(
        vec![overflow.slice(0, 2), overflow.slice(2, 2)],
        BatchMetadata::default(),
    )
    .unwrap();
    let mut fallback_op = build_rolling_op(mean_spec, ROLLING_STATE_LAYOUT_VERSION);
    let fb = fallback_op
        .process(
            &BTreeMap::from([("input".into(), overflow_batch)]),
            &BatchOperatorContext { run: &run },
        )
        .await
        .unwrap()
        .remove("output")
        .unwrap();
    assert_eq!(fb.table_payload().unwrap().batches().len(), 1);
}

fn pair_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
            false,
        ),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("other", DataType::Float64, false),
    ]))
}

fn pair_periodic_table(rows: usize, entities: usize, chunk: usize, neg_zero: bool) -> Batch {
    let symbols: Vec<String> = (0..entities).map(|i| format!("S{i:03}")).collect();
    let record = RecordBatch::try_new(
        pair_schema(),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from_iter_values(
                    (0..rows).map(|i| i64::try_from(i / entities * 1_000_000).unwrap()),
                )
                .with_timezone("UTC"),
            ) as ArrayRef,
            Arc::new(UInt64Array::from_iter_values(
                (0..rows).map(|i| u64::try_from(i).unwrap()),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..rows).map(|i| symbols[i % entities].as_str()),
            )),
            Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                let tick = i / entities;
                let ent = i % entities;
                // Include ties, optional -0.0, and one constant entity (ent == 0) for zero-variance correlation nulls.
                if ent == 0 {
                    42.0
                } else if neg_zero && tick.is_multiple_of(11) {
                    -0.0
                } else if tick % 11 == 1 {
                    0.0
                } else {
                    let a = f64::from(u32::try_from((tick * 7 + ent) % 19).unwrap()) * 0.25;
                    a - 2.0
                }
            }))),
            Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                let tick = i / entities;
                let ent = i % entities;
                let a = f64::from(u32::try_from((tick * 5 + ent * 3) % 23).unwrap()) * 0.125;
                10.0 + a
            }))),
        ],
    )
    .unwrap();
    let chunks = (0..rows)
        .step_by(chunk)
        .map(|start| record.slice(start, chunk.min(rows - start)))
        .collect();
    Batch::table(chunks, BatchMetadata::default()).unwrap()
}

fn build_pair_rolling_op(output: RollingOutputSpec, state_layout_version: u32) -> RollingOperator {
    let spec = RollingSpec {
        configuration_version: ROLLING_CONFIGURATION_VERSION,
        state_layout_version,
        partition_by: vec!["symbol".into()],
        event_time: "event_time".into(),
        sequence_by: vec!["sequence".into()],
        outputs: vec![output],
        allowed_lateness_micros: 0,
        late_policy: LatePolicySpec::Error {
            scope: LateErrorScope::Envelope,
        },
        value_policy: RollingValuePolicy::StatefulNumericV1,
    };
    RollingOperator::new("roll", pair_schema(), spec).unwrap()
}

fn uint_bits(batch: &RecordBatch, name: &str) -> Vec<Option<u64>> {
    let col = batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    (0..col.len())
        .map(|i| (!col.is_null(i)).then(|| col.value(i)))
        .collect()
}

fn window_periodic_specs() -> Vec<(&'static str, RollingOutputSpec, u32, bool, bool)> {
    let f20 = RollingFrameSpec::Rows { size: 20 };
    vec![
        (
            "sum20",
            RollingOutputSpec::Sum {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            true,
            false,
        ),
        (
            "min20",
            RollingOutputSpec::Min {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            true,
            true,
        ),
        (
            "max20_mp5",
            RollingOutputSpec::Max {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 5,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            true,
            true,
        ),
        (
            "argmax20",
            RollingOutputSpec::Argmax {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            false,
            true,
        ),
        (
            "argmin20_mp3",
            RollingOutputSpec::Argmin {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 3,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            false,
            true,
        ),
        (
            "rank20",
            RollingOutputSpec::Rank {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            false,
            true,
        ),
        (
            "quantile20",
            RollingOutputSpec::Quantile {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            true,
            true,
        ),
    ]
}

fn stateful_periodic_specs() -> Vec<(&'static str, RollingOutputSpec, u32, bool, bool)> {
    let f20 = RollingFrameSpec::Rows { size: 20 };
    vec![
        (
            "variance20",
            RollingOutputSpec::Variance {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 1,
                ddof: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            true,
            true,
        ),
        (
            "stddev20",
            RollingOutputSpec::Stddev {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 5,
                ddof: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            true,
            true,
        ),
        (
            "correlation20",
            RollingOutputSpec::Correlation {
                primitive_version: 1,
                left: "price".into(),
                right: "other".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 1,
                ddof: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            true,
            true,
        ),
        (
            "covariance20",
            RollingOutputSpec::Covariance {
                primitive_version: 1,
                left: "price".into(),
                right: "other".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 4,
                ddof: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            true,
            true,
        ),
    ]
}

fn longtail_periodic_specs() -> Vec<(&'static str, RollingOutputSpec, u32, bool, bool)> {
    let mut specs = window_periodic_specs();
    specs.extend(stateful_periodic_specs());
    specs
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batch_rolling_periodic_covers_sum_extrema_rank_dispersion_and_pair_bit_exact() {
    let input = pair_periodic_table(17_001, 64, 3_200, true);
    let single = Batch::table(
        vec![
            concat_batches(
                input.table_payload().unwrap().schema(),
                input.table_payload().unwrap().batches(),
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let sum_input = pair_periodic_table(17_001, 64, 3_200, false);
    let sum_single = Batch::table(
        vec![
            concat_batches(
                sum_input.table_payload().unwrap().schema(),
                sum_input.table_payload().unwrap().batches(),
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();

    for (label, spec, layout_ver, is_float, use_neg_zero) in longtail_periodic_specs() {
        let cur_in = if use_neg_zero { &input } else { &sum_input };
        let cur_single = if use_neg_zero { &single } else { &sum_single };
        let mut op = build_pair_rolling_op(spec.clone(), layout_ver);
        let actual = op
            .process(
                &BTreeMap::from([("input".into(), cur_in.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let payload = actual.table_payload().unwrap();
        assert!(
            payload.batches().len() > 1,
            "{label}: expected periodic batch path without concat, got {} batch(es)",
            payload.batches().len()
        );
        let combined = concat_batches(payload.schema(), payload.batches()).unwrap();

        let mut ref_op = build_pair_rolling_op(spec, layout_ver);
        ref_op
            .set_state_budget(crate::StateBudget::new(100_000, 500_000_000).unwrap())
            .unwrap();
        let expected = ref_op
            .process(
                &BTreeMap::from([("input".into(), cur_single.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let exp_payload = expected.table_payload().unwrap();
        let exp_rec = concat_batches(exp_payload.schema(), exp_payload.batches()).unwrap();
        if is_float {
            assert_eq!(
                float_bits(&combined, "value"),
                float_bits(&exp_rec, "value"),
                "{label}: float bit mismatch"
            );
        } else {
            assert_eq!(
                uint_bits(&combined, "value"),
                uint_bits(&exp_rec, "value"),
                "{label}: uint64 mismatch"
            );
        }
    }
}

fn serial_periodic_specs() -> Vec<(RollingOutputSpec, u32)> {
    let f8 = RollingFrameSpec::Rows { size: 8 };
    vec![
        (
            RollingOutputSpec::Sum {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f8,
                min_periods: 3,
            },
            ROLLING_STATE_LAYOUT_VERSION,
        ),
        (
            RollingOutputSpec::Max {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f8,
                min_periods: 2,
            },
            ROLLING_STATE_LAYOUT_VERSION,
        ),
        (
            RollingOutputSpec::Quantile {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f8,
                min_periods: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
        ),
        (
            RollingOutputSpec::Stddev {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f8,
                min_periods: 2,
                ddof: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
        ),
        (
            RollingOutputSpec::Correlation {
                primitive_version: 1,
                left: "price".into(),
                right: "other".into(),
                output: "value".into(),
                frame: f8,
                min_periods: 2,
                ddof: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
        ),
        (
            RollingOutputSpec::CumulativeMean {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                min_periods: 1,
            },
            ROLLING_EWMA_STATE_LAYOUT_VERSION,
        ),
    ]
}

#[tokio::test(flavor = "current_thread")]
async fn batch_rolling_periodic_covers_serial_dispersion_pair_window_and_cum_paths() {
    let input = pair_periodic_table(325, 4, 80, false);
    let single = Batch::table(
        vec![
            concat_batches(
                input.table_payload().unwrap().schema(),
                input.table_payload().unwrap().batches(),
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    for (spec, layout_ver) in serial_periodic_specs() {
        let mut op = build_pair_rolling_op(spec.clone(), layout_ver);
        let actual = op
            .process(
                &BTreeMap::from([("input".into(), input.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let payload = actual.table_payload().unwrap();
        assert!(payload.batches().len() > 1);
        let combined = concat_batches(payload.schema(), payload.batches()).unwrap();

        let mut ref_op = build_pair_rolling_op(spec, layout_ver);
        ref_op
            .set_state_budget(crate::StateBudget::new(100_000, 500_000_000).unwrap())
            .unwrap();
        let expected = ref_op
            .process(
                &BTreeMap::from([("input".into(), single.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let exp_payload = expected.table_payload().unwrap();
        let exp_rec = concat_batches(exp_payload.schema(), exp_payload.batches()).unwrap();
        assert_eq!(
            float_bits(&combined, "value"),
            float_bits(&exp_rec, "value")
        );
    }
}

fn phase5_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
            false,
        ),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
        Field::new("high", DataType::Float64, false),
        Field::new("low", DataType::Float64, false),
        Field::new("flag_i64", DataType::Int64, false),
    ]))
}

fn phase5_periodic_table(rows: usize, entities: usize, chunk: usize, neg_zero: bool) -> Batch {
    let symbols: Vec<String> = (0..entities).map(|i| format!("S{i:03}")).collect();
    let prices: Vec<f64> = (0..rows)
        .map(|i| {
            let tick = i / entities;
            let ent = i % entities;
            if ent == 0 {
                50.0
            } else if neg_zero && tick.is_multiple_of(13) {
                -0.0
            } else if tick % 13 == 1 {
                0.0
            } else {
                20.0 + f64::from(u32::try_from((tick * 7 + ent) % 19).unwrap()) * 0.25
            }
        })
        .collect();
    let highs: Vec<f64> = prices.iter().map(|&p| p + 1.5).collect();
    let lows: Vec<f64> = prices.iter().map(|&p| p - 1.25).collect();
    let flags: Vec<i64> = (0..rows)
        .map(|i| i64::from(!(i / entities + i).is_multiple_of(3)))
        .collect();
    let record = RecordBatch::try_new(
        phase5_schema(),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from_iter_values(
                    (0..rows).map(|i| i64::try_from(i / entities * 1_000_000).unwrap()),
                )
                .with_timezone("UTC"),
            ) as ArrayRef,
            Arc::new(UInt64Array::from_iter_values(
                (0..rows).map(|i| u64::try_from(i).unwrap()),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..rows).map(|i| symbols[i % entities].as_str()),
            )),
            Arc::new(Float64Array::from(prices)),
            Arc::new(Float64Array::from(highs)),
            Arc::new(Float64Array::from(lows)),
            Arc::new(Int64Array::from(flags)),
        ],
    )
    .unwrap();
    let chunks = (0..rows)
        .step_by(chunk)
        .map(|start| record.slice(start, chunk.min(rows - start)))
        .collect();
    Batch::table(chunks, BatchMetadata::default()).unwrap()
}

fn build_phase5_op(output: RollingOutputSpec, state_layout_version: u32) -> RollingOperator {
    let spec = RollingSpec {
        configuration_version: ROLLING_CONFIGURATION_VERSION,
        state_layout_version,
        partition_by: vec!["symbol".into()],
        event_time: "event_time".into(),
        sequence_by: vec!["sequence".into()],
        outputs: vec![output],
        allowed_lateness_micros: 0,
        late_policy: LatePolicySpec::Error {
            scope: LateErrorScope::Envelope,
        },
        value_policy: RollingValuePolicy::StatefulNumericV1,
    };
    RollingOperator::new("roll", phase5_schema(), spec).unwrap()
}

fn int_bits(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    let col = batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    (0..col.len())
        .map(|i| (!col.is_null(i)).then(|| col.value(i)))
        .collect()
}

#[derive(Clone, Copy)]
enum ColKind {
    F64,
    U64,
    I64,
}

fn phase5_chunk_specs() -> Vec<(&'static str, RollingOutputSpec, u32, ColKind, bool)> {
    let f20 = RollingFrameSpec::Rows { size: 20 };
    vec![
        (
            "decay20",
            RollingOutputSpec::Decay {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            ColKind::F64,
            false,
        ),
        (
            "lag3",
            RollingOutputSpec::Lag {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                periods: 3,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            ColKind::F64,
            true,
        ),
        (
            "delta3",
            RollingOutputSpec::Delta {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                periods: 3,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            ColKind::F64,
            true,
        ),
        (
            "count20",
            RollingOutputSpec::Count {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 4,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            ColKind::U64,
            true,
        ),
        (
            "signed_sum20",
            RollingOutputSpec::Sum {
                primitive_version: 1,
                input: "flag_i64".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 3,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            ColKind::I64,
            true,
        ),
    ]
}

fn phase5_indicator_specs() -> Vec<(&'static str, RollingOutputSpec, u32, ColKind, bool)> {
    let f20 = RollingFrameSpec::Rows { size: 20 };
    vec![
        (
            "unique_count20",
            RollingOutputSpec::UniqueCount {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 1,
            },
            ROLLING_STATE_LAYOUT_VERSION,
            ColKind::U64,
            true,
        ),
        (
            "rsi14",
            RollingOutputSpec::Rsi {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                period: 14,
            },
            ROLLING_INDICATOR_STATE_LAYOUT_VERSION,
            ColKind::F64,
            true,
        ),
        (
            "atr14",
            RollingOutputSpec::Atr {
                primitive_version: 1,
                high: "high".into(),
                low: "low".into(),
                close: "price".into(),
                output: "value".into(),
                period: 14,
            },
            ROLLING_INDICATOR_STATE_LAYOUT_VERSION,
            ColKind::F64,
            true,
        ),
    ]
}

fn phase5_periodic_specs() -> Vec<(&'static str, RollingOutputSpec, u32, ColKind, bool)> {
    let mut specs = phase5_chunk_specs();
    specs.extend(phase5_indicator_specs());
    specs
}

fn assert_col_equal(label: &str, kind: ColKind, actual: &RecordBatch, expected: &RecordBatch) {
    match kind {
        ColKind::F64 => assert_eq!(
            float_bits(actual, "value"),
            float_bits(expected, "value"),
            "{label}: float bit mismatch"
        ),
        ColKind::U64 => assert_eq!(
            uint_bits(actual, "value"),
            uint_bits(expected, "value"),
            "{label}: uint64 mismatch"
        ),
        ColKind::I64 => assert_eq!(
            int_bits(actual, "value"),
            int_bits(expected, "value"),
            "{label}: int64 mismatch"
        ),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batch_rolling_periodic_covers_decay_lag_delta_count_signed_unique_rsi_and_atr() {
    let input = phase5_periodic_table(17_001, 64, 3_200, true);
    let single = Batch::table(
        vec![
            concat_batches(
                input.table_payload().unwrap().schema(),
                input.table_payload().unwrap().batches(),
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let exact_in = phase5_periodic_table(17_001, 64, 3_200, false);
    let exact_single = Batch::table(
        vec![
            concat_batches(
                exact_in.table_payload().unwrap().schema(),
                exact_in.table_payload().unwrap().batches(),
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();

    for (label, spec, layout_ver, kind, use_neg_zero) in phase5_periodic_specs() {
        let cur_in = if use_neg_zero { &input } else { &exact_in };
        let cur_single = if use_neg_zero { &single } else { &exact_single };
        let mut op = build_phase5_op(spec.clone(), layout_ver);
        let actual = op
            .process(
                &BTreeMap::from([("input".into(), cur_in.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let payload = actual.table_payload().unwrap();
        assert!(
            payload.batches().len() > 1,
            "{label}: expected periodic batch path without concat, got {} batch(es)",
            payload.batches().len()
        );
        let combined = concat_batches(payload.schema(), payload.batches()).unwrap();

        let mut ref_op = build_phase5_op(spec, layout_ver);
        ref_op
            .set_state_budget(crate::StateBudget::new(100_000, 500_000_000).unwrap())
            .unwrap();
        let expected = ref_op
            .process(
                &BTreeMap::from([("input".into(), cur_single.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let exp_payload = expected.table_payload().unwrap();
        let exp_rec = concat_batches(exp_payload.schema(), exp_payload.batches()).unwrap();
        assert_col_equal(label, kind, &combined, &exp_rec);
    }
}

fn build_multi_phase5_op(
    outputs: Vec<RollingOutputSpec>,
    state_layout_version: u32,
) -> RollingOperator {
    let spec = RollingSpec {
        configuration_version: ROLLING_CONFIGURATION_VERSION,
        state_layout_version,
        partition_by: vec!["symbol".into()],
        event_time: "event_time".into(),
        sequence_by: vec!["sequence".into()],
        outputs,
        allowed_lateness_micros: 0,
        late_policy: LatePolicySpec::Error {
            scope: LateErrorScope::Envelope,
        },
        value_policy: RollingValuePolicy::StatefulNumericV1,
    };
    RollingOperator::new("roll", phase5_schema(), spec).unwrap()
}

fn assert_multi_cols_equal(
    label: &str,
    cols: &[(&str, ColKind)],
    actual: &RecordBatch,
    expected: &RecordBatch,
) {
    for &(name, kind) in cols {
        match kind {
            ColKind::F64 => assert_eq!(
                float_bits(actual, name),
                float_bits(expected, name),
                "{label}.{name}: float mismatch"
            ),
            ColKind::U64 => assert_eq!(
                uint_bits(actual, name),
                uint_bits(expected, name),
                "{label}.{name}: u64 mismatch"
            ),
            ColKind::I64 => assert_eq!(
                int_bits(actual, name),
                int_bits(expected, name),
                "{label}.{name}: i64 mismatch"
            ),
        }
    }
}

type MultiPhase5Case = (
    &'static str,
    Vec<RollingOutputSpec>,
    u32,
    Vec<(&'static str, ColKind)>,
);

fn multi_factor_five_case() -> MultiPhase5Case {
    let f20 = RollingFrameSpec::Rows { size: 20 };
    (
        "multi_factor_5",
        vec![
            RollingOutputSpec::Mean {
                primitive_version: 1,
                input: "price".into(),
                output: "ma".into(),
                frame: f20,
                min_periods: 1,
            },
            RollingOutputSpec::Stddev {
                primitive_version: 1,
                input: "price".into(),
                output: "sd".into(),
                frame: f20,
                min_periods: 2,
                ddof: 1,
            },
            RollingOutputSpec::Max {
                primitive_version: 1,
                input: "price".into(),
                output: "mx".into(),
                frame: f20,
                min_periods: 1,
            },
            RollingOutputSpec::Rank {
                primitive_version: 1,
                input: "price".into(),
                output: "rk".into(),
                frame: f20,
                min_periods: 1,
            },
            RollingOutputSpec::Decay {
                primitive_version: 1,
                input: "price".into(),
                output: "dc".into(),
                frame: f20,
                min_periods: 1,
            },
        ],
        ROLLING_STATE_LAYOUT_VERSION,
        vec![
            ("ma", ColKind::F64),
            ("sd", ColKind::F64),
            ("mx", ColKind::F64),
            ("rk", ColKind::U64),
            ("dc", ColKind::F64),
        ],
    )
}

fn multi_indicator_three_case() -> MultiPhase5Case {
    (
        "multi_indicator_3",
        vec![
            RollingOutputSpec::Ewma {
                primitive_version: 1,
                input: "price".into(),
                output: "ema".into(),
                span: 20,
                min_periods: 1,
            },
            RollingOutputSpec::Rsi {
                primitive_version: 1,
                input: "price".into(),
                output: "rsi".into(),
                period: 20,
            },
            RollingOutputSpec::Atr {
                primitive_version: 1,
                high: "high".into(),
                low: "low".into(),
                close: "price".into(),
                output: "atr".into(),
                period: 14,
            },
        ],
        ROLLING_INDICATOR_STATE_LAYOUT_VERSION,
        vec![
            ("ema", ColKind::F64),
            ("rsi", ColKind::F64),
            ("atr", ColKind::F64),
        ],
    )
}

fn multi_output_phase54_cases() -> Vec<MultiPhase5Case> {
    let f20 = RollingFrameSpec::Rows { size: 20 };
    vec![
        (
            "all_true_shape",
            vec![
                RollingOutputSpec::Sum {
                    primitive_version: 1,
                    input: "flag_i64".into(),
                    output: "sum_flag".into(),
                    frame: f20,
                    min_periods: 1,
                },
                RollingOutputSpec::Count {
                    primitive_version: 1,
                    input: "flag_i64".into(),
                    output: "cnt_flag".into(),
                    frame: f20,
                    min_periods: 1,
                },
            ],
            ROLLING_STATE_LAYOUT_VERSION,
            vec![("sum_flag", ColKind::I64), ("cnt_flag", ColKind::U64)],
        ),
        (
            "mean_positive_shape",
            vec![
                RollingOutputSpec::Sum {
                    primitive_version: 1,
                    input: "flag_i64".into(),
                    output: "pos_cnt".into(),
                    frame: f20,
                    min_periods: 1,
                },
                RollingOutputSpec::Sum {
                    primitive_version: 1,
                    input: "price".into(),
                    output: "pos_sum".into(),
                    frame: f20,
                    min_periods: 1,
                },
            ],
            ROLLING_STATE_LAYOUT_VERSION,
            vec![("pos_cnt", ColKind::I64), ("pos_sum", ColKind::F64)],
        ),
        multi_factor_five_case(),
        multi_indicator_three_case(),
    ]
}

async fn verify_multi_output_batch_cases(input: &Batch, single: &Batch) {
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    for (label, outputs, layout_ver, cols) in multi_output_phase54_cases() {
        let mut op = build_multi_phase5_op(outputs.clone(), layout_ver);
        let actual = op
            .process(
                &BTreeMap::from([("input".into(), input.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let payload = actual.table_payload().unwrap();
        assert!(
            payload.batches().len() > 1,
            "{label}: expected multi-output periodic path without concat, got {} batch(es)",
            payload.batches().len()
        );
        let combined = concat_batches(payload.schema(), payload.batches()).unwrap();

        let mut ref_op = build_multi_phase5_op(outputs, layout_ver);
        ref_op
            .set_state_budget(crate::StateBudget::new(100_000, 500_000_000).unwrap())
            .unwrap();
        let expected = ref_op
            .process(
                &BTreeMap::from([("input".into(), single.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let exp_payload = expected.table_payload().unwrap();
        let exp_rec = concat_batches(exp_payload.schema(), exp_payload.batches()).unwrap();
        assert_multi_cols_equal(label, &cols, &combined, &exp_rec);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batch_rolling_periodic_covers_multi_output_plans_bit_exact() {
    let input = phase5_periodic_table(17_001, 64, 3_200, false);
    let single = Batch::table(
        vec![
            concat_batches(
                input.table_payload().unwrap().schema(),
                input.table_payload().unwrap().batches(),
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    verify_multi_output_batch_cases(&input, &single).await;
}

#[tokio::test(flavor = "current_thread")]
async fn batch_rolling_periodic_covers_serial_multi_output_plans_bit_exact() {
    let input = phase5_periodic_table(325, 4, 80, false);
    let single = Batch::table(
        vec![
            concat_batches(
                input.table_payload().unwrap().schema(),
                input.table_payload().unwrap().batches(),
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    verify_multi_output_batch_cases(&input, &single).await;
}

fn stream_parallel_specs() -> Vec<(&'static str, RollingOutputSpec, ColKind)> {
    let f20 = RollingFrameSpec::Rows { size: 20 };
    vec![
        (
            "stream_rank20",
            RollingOutputSpec::Rank {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 1,
            },
            ColKind::U64,
        ),
        (
            "stream_quantile20",
            RollingOutputSpec::Quantile {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 1,
            },
            ColKind::F64,
        ),
        (
            "stream_corr20",
            RollingOutputSpec::Correlation {
                primitive_version: 1,
                left: "price".into(),
                right: "high".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 1,
                ddof: 1,
            },
            ColKind::F64,
        ),
        (
            "stream_cov20",
            RollingOutputSpec::Covariance {
                primitive_version: 1,
                left: "price".into(),
                right: "low".into(),
                output: "value".into(),
                frame: f20,
                min_periods: 2,
                ddof: 1,
            },
            ColKind::F64,
        ),
    ]
}

async fn run_stream_rolling_two_chunks(
    spec: RollingOutputSpec,
    chunk_a: Batch,
    chunk_b: Batch,
) -> RecordBatch {
    use crate::{
        EdgeCollector, JsonMap, OperatorMetadata, StreamJobContext, StreamOperator,
        StreamOperatorContext,
    };

    let mut op = build_phase5_op(spec, ROLLING_STATE_LAYOUT_VERSION);
    let job = StreamJobContext::new(
        71,
        "stream-roll-par",
        JsonMap::new(),
        None,
        CancellationToken::new(),
    );
    let ctx = StreamOperatorContext::new(&job, "roll", None);
    let mut collector = EdgeCollector::new(op.output_ports().to_vec());
    op.process_data("input", chunk_a, &ctx, &mut collector)
        .await
        .unwrap();
    op.process_data("input", chunk_b, &ctx, &mut collector)
        .await
        .unwrap();
    op.on_end(&ctx, &mut collector).await.unwrap();
    let batches: Vec<RecordBatch> = collector
        .drain("output")
        .into_iter()
        .filter_map(crate::StreamMessage::into_data)
        .flat_map(|b| b.table_payload().unwrap().batches().to_vec())
        .collect();
    let schema = op.output_ports()[0].schema().unwrap();
    concat_batches(schema, &batches).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stream_rolling_entity_lanes_parallel_match_batch_oracle_bit_exact() {
    let table = phase5_periodic_table(73_728, 64, 36_864, false);
    let chunks = table.table_payload().unwrap().batches();
    let chunk_a = Batch::table(vec![chunks[0].clone()], BatchMetadata::default()).unwrap();
    let chunk_b = Batch::table(vec![chunks[1].clone()], BatchMetadata::default()).unwrap();
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();

    for (label, spec, kind) in stream_parallel_specs() {
        let actual =
            run_stream_rolling_two_chunks(spec.clone(), chunk_a.clone(), chunk_b.clone()).await;
        let mut ref_op = build_phase5_op(spec, ROLLING_STATE_LAYOUT_VERSION);
        let expected_batch = ref_op
            .process(
                &BTreeMap::from([("input".into(), table.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let exp_payload = expected_batch.table_payload().unwrap();
        let exp_rec = concat_batches(exp_payload.schema(), exp_payload.batches()).unwrap();
        assert_col_equal(label, kind, &actual, &exp_rec);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn batch_rolling_periodic_covers_serial_phase5_extra_and_indicator_paths() {
    let input = phase5_periodic_table(325, 4, 80, false);
    let single = Batch::table(
        vec![
            concat_batches(
                input.table_payload().unwrap().schema(),
                input.table_payload().unwrap().batches(),
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    for (label, spec, layout_ver, kind, _) in phase5_periodic_specs() {
        let mut op = build_phase5_op(spec.clone(), layout_ver);
        let actual = op
            .process(
                &BTreeMap::from([("input".into(), input.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let payload = actual.table_payload().unwrap();
        assert!(payload.batches().len() > 1, "{label} serial periodic");
        let combined = concat_batches(payload.schema(), payload.batches()).unwrap();

        let mut ref_op = build_phase5_op(spec, layout_ver);
        ref_op
            .set_state_budget(crate::StateBudget::new(100_000, 500_000_000).unwrap())
            .unwrap();
        let expected = ref_op
            .process(
                &BTreeMap::from([("input".into(), single.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let exp_payload = expected.table_payload().unwrap();
        let exp_rec = concat_batches(exp_payload.schema(), exp_payload.batches()).unwrap();
        assert_col_equal(label, kind, &combined, &exp_rec);
    }
}

fn real_float_table(rows: usize, entities: usize, chunk: usize, alternating: bool) -> Batch {
    let symbols: Vec<String> = (0..entities).map(|i| format!("S{i:03}")).collect();
    let prices: Vec<f64> = (0..rows)
        .map(|i| {
            let tick = i / entities;
            let ent = i % entities;
            if alternating && tick.is_multiple_of(19) {
                -0.0
            } else if alternating && tick.is_multiple_of(7) {
                -100.0 - f64::from(u32::try_from(tick % 13).unwrap()) / 3.0
            } else {
                let t = f64::from(u32::try_from(tick).unwrap());
                let e = f64::from(u32::try_from(ent).unwrap());
                100.0
                    + (t * 0.0137 + e * 0.17).sin() * 7.31
                    + f64::from(u32::try_from(tick % 97).unwrap()) * 0.03
            }
        })
        .collect();
    let record = RecordBatch::try_new(
        test_schema(),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from_iter_values(
                    (0..rows).map(|i| i64::try_from(i / entities * 1_000_000).unwrap()),
                )
                .with_timezone("UTC"),
            ) as ArrayRef,
            Arc::new(UInt64Array::from_iter_values(
                (0..rows).map(|i| u64::try_from(i).unwrap()),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..rows).map(|i| symbols[i % entities].as_str()),
            )),
            Arc::new(Float64Array::from(prices)),
        ],
    )
    .unwrap();
    let chunks = (0..rows)
        .step_by(chunk)
        .map(|start| record.slice(start, chunk.min(rows - start)))
        .collect();
    Batch::table(chunks, BatchMetadata::default()).unwrap()
}

fn single_batch_of(input: &Batch) -> Batch {
    let payload = input.table_payload().unwrap();
    Batch::table(
        vec![concat_batches(payload.schema(), payload.batches()).unwrap()],
        BatchMetadata::default(),
    )
    .unwrap()
}

fn real_float_specs() -> Vec<(&'static str, RollingOutputSpec)> {
    vec![
        (
            "mean_w1",
            RollingOutputSpec::Mean {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: RollingFrameSpec::Rows { size: 1 },
                min_periods: 1,
            },
        ),
        (
            "mean_w20",
            RollingOutputSpec::Mean {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: RollingFrameSpec::Rows { size: 20 },
                min_periods: 20,
            },
        ),
        (
            "sum_w80",
            RollingOutputSpec::Sum {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: RollingFrameSpec::Rows { size: 80 },
                min_periods: 10,
            },
        ),
        (
            "dual_sma_5_20",
            RollingOutputSpec::Difference {
                primitive_version: 1,
                left: Box::new(RollingFloatPrimitiveSpec::Mean {
                    primitive_version: 1,
                    input: "price".into(),
                    frame: RollingFrameSpec::Rows { size: 5 },
                    min_periods: 5,
                }),
                right: Box::new(RollingFloatPrimitiveSpec::Mean {
                    primitive_version: 1,
                    input: "price".into(),
                    frame: RollingFrameSpec::Rows { size: 20 },
                    min_periods: 20,
                }),
                output: "value".into(),
            },
        ),
        (
            "decay_w20",
            RollingOutputSpec::Decay {
                primitive_version: 1,
                input: "price".into(),
                output: "value".into(),
                frame: RollingFrameSpec::Rows { size: 20 },
                min_periods: 1,
            },
        ),
    ]
}

async fn assert_periodic_matches_oracle(
    label: &str,
    outputs: Vec<RollingOutputSpec>,
    layout_ver: u32,
    input: &Batch,
    single: &Batch,
    col_names: &[&str],
) {
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    let spec = RollingSpec {
        configuration_version: ROLLING_CONFIGURATION_VERSION,
        state_layout_version: layout_ver,
        partition_by: vec!["symbol".into()],
        event_time: "event_time".into(),
        sequence_by: vec!["sequence".into()],
        outputs: outputs.clone(),
        allowed_lateness_micros: 0,
        late_policy: LatePolicySpec::Error {
            scope: LateErrorScope::Envelope,
        },
        value_policy: RollingValuePolicy::StatefulNumericV1,
    };
    let mut op = RollingOperator::new("roll", test_schema(), spec.clone()).unwrap();
    let actual = op
        .process(
            &BTreeMap::from([("input".into(), input.clone())]),
            &BatchOperatorContext { run: &run },
        )
        .await
        .unwrap()
        .remove("output")
        .unwrap();
    let payload = actual.table_payload().unwrap();
    assert!(
        payload.batches().len() > 1,
        "{label}: expected multi-batch zero-concat periodic output"
    );
    let combined = concat_batches(payload.schema(), payload.batches()).unwrap();

    let mut ref_op = RollingOperator::new("roll", test_schema(), spec).unwrap();
    ref_op
        .set_state_budget(crate::StateBudget::new(100_000, 500_000_000).unwrap())
        .unwrap();
    let expected = ref_op
        .process(
            &BTreeMap::from([("input".into(), single.clone())]),
            &BatchOperatorContext { run: &run },
        )
        .await
        .unwrap()
        .remove("output")
        .unwrap();
    let exp_payload = expected.table_payload().unwrap();
    let exp_rec = concat_batches(exp_payload.schema(), exp_payload.batches()).unwrap();
    for &name in col_names {
        assert_eq!(
            float_bits(&combined, name),
            float_bits(&exp_rec, name),
            "{label}.{name}: bit-exact mismatch"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batch_rolling_periodic_real_floats_compensated_and_certified_decay_bit_exact() {
    // Unaligned chunks (3200 rows = 50 ticks, not a multiple of 64 or 20) + partial trailing tick.
    let input = real_float_table(17_001, 64, 3_200, true);
    let single = single_batch_of(&input);
    for (label, spec) in real_float_specs() {
        assert_periodic_matches_oracle(
            label,
            vec![spec],
            ROLLING_STATE_LAYOUT_VERSION,
            &input,
            &single,
            &["value"],
        )
        .await;
    }
}

#[tokio::test(flavor = "current_thread")]
async fn batch_rolling_periodic_real_floats_serial_and_zero_decay_bit_exact() {
    // Include an all-zero tick band and alternating signs to exercise Decay shortcuts and early reseeds.
    let input = real_float_table(325, 4, 80, true);
    let single = single_batch_of(&input);
    for (label, spec) in real_float_specs() {
        assert_periodic_matches_oracle(
            label,
            vec![spec],
            ROLLING_STATE_LAYOUT_VERSION,
            &input,
            &single,
            &["value"],
        )
        .await;
    }
}

fn macd_out(
    name: &str,
    spans: (u64, u64, u64),
    mins: (u64, u64),
    component: MacdComponent,
) -> RollingOutputSpec {
    RollingOutputSpec::MacdComponent {
        primitive_version: 1,
        input: "price".into(),
        output: name.into(),
        fast_span: spans.0,
        slow_span: spans.1,
        signal_span: spans.2,
        min_periods: mins.0,
        signal_min_periods: mins.1,
        component,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batch_rolling_periodic_macd_single_fused_parallel_and_span1_bit_exact() {
    // Exercise parallel MACD barrier path (> 131_072 rows) with partial trailing tick.
    let large = real_float_table(135_191, 64, 32_000, false);
    let large_single = single_batch_of(&large);
    assert_periodic_matches_oracle(
        "macd_3col_parallel",
        vec![
            macd_out("macd", (12, 26, 9), (1, 1), MacdComponent::Line),
            macd_out("signal", (12, 26, 9), (1, 1), MacdComponent::Signal),
            macd_out("hist", (12, 26, 9), (1, 1), MacdComponent::Histogram),
        ],
        6,
        &large,
        &large_single,
        &["macd", "signal", "hist"],
    )
    .await;
    assert_periodic_matches_oracle(
        "macd_line_parallel",
        vec![macd_out("macd", (12, 26, 9), (26, 9), MacdComponent::Line)],
        6,
        &large,
        &large_single,
        &["macd"],
    )
    .await;

    // Exercise span == 1 general path and custom min_periods / signal_min_periods on serial path.
    let small = real_float_table(325, 4, 80, false);
    let small_single = single_batch_of(&small);
    assert_periodic_matches_oracle(
        "macd_span1_custom_mins",
        vec![
            macd_out("macd", (1, 3, 3), (4, 3), MacdComponent::Line),
            macd_out("signal", (1, 3, 3), (4, 3), MacdComponent::Signal),
            macd_out("hist", (1, 3, 3), (4, 3), MacdComponent::Histogram),
        ],
        6,
        &small,
        &small_single,
        &["macd", "signal", "hist"],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_periodic_decay_keeps_one_chunk_only_for_exact_values_that_fit() {
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    let spec = RollingOutputSpec::Decay {
        primitive_version: 1,
        input: "price".into(),
        output: "value".into(),
        frame: RollingFrameSpec::Rows { size: 20 },
        min_periods: 1,
    };
    let op = build_rolling_op(spec.clone(), ROLLING_STATE_LAYOUT_VERSION);
    let schema = op.output_ports[0].schema().unwrap();
    for (label, input, split) in [
        ("exact", periodic_table(64_000, 64, 64_000), false),
        (
            "non-exact",
            real_float_table(64_000, 64, 64_000, false),
            true,
        ),
        ("oversized", periodic_table(64_001, 64, 64_001), true),
    ] {
        let batches = op
            .compiled
            .kernel_plan
            .build_periodic_batch_output(
                input.table_payload().unwrap(),
                schema,
                "roll",
                crate::StateBudget::default(),
            )
            .unwrap()
            .expect("decay should use the periodic kernel");
        assert_eq!(
            batches.len() > 1,
            split,
            "{label}: {} batches",
            batches.len()
        );
        let actual = concat_batches(schema, &batches).unwrap();

        let mut reference = build_rolling_op(spec.clone(), ROLLING_STATE_LAYOUT_VERSION);
        reference
            .set_state_budget(crate::StateBudget::new(100_000, 500_000_000).unwrap())
            .unwrap();
        let expected = reference
            .process(
                &BTreeMap::from([("input".into(), input)]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let expected = concat_batches(schema, expected.table_payload().unwrap().batches()).unwrap();
        assert_eq!(
            float_bits(&actual, "value"),
            float_bits(&expected, "value"),
            "{label}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batch_rolling_periodic_adaptive_64k_single_batch_rank_splits_and_matches() {
    let single_64k = real_float_table(64_000, 64, 64_000, false);
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    let spec = RollingOutputSpec::Rank {
        primitive_version: 1,
        input: "price".into(),
        output: "value".into(),
        frame: RollingFrameSpec::Rows { size: 20 },
        min_periods: 1,
    };
    let mut op = build_rolling_op(spec.clone(), ROLLING_STATE_LAYOUT_VERSION);
    let actual = op
        .process(
            &BTreeMap::from([("input".into(), single_64k.clone())]),
            &BatchOperatorContext { run: &run },
        )
        .await
        .unwrap()
        .remove("output")
        .unwrap();
    let payload = actual.table_payload().unwrap();
    assert!(
        payload.batches().len() > 1,
        "64K single-batch heavy rank op should adaptively split for multi-core execution"
    );
    let combined = concat_batches(payload.schema(), payload.batches()).unwrap();

    let mut ref_op = build_rolling_op(spec, ROLLING_STATE_LAYOUT_VERSION);
    ref_op
        .set_state_budget(crate::StateBudget::new(100_000, 500_000_000).unwrap())
        .unwrap();
    let expected = ref_op
        .process(
            &BTreeMap::from([("input".into(), single_64k)]),
            &BatchOperatorContext { run: &run },
        )
        .await
        .unwrap()
        .remove("output")
        .unwrap();
    let exp_payload = expected.table_payload().unwrap();
    let exp_rec = concat_batches(exp_payload.schema(), exp_payload.batches()).unwrap();
    assert_eq!(uint_bits(&combined, "value"), uint_bits(&exp_rec, "value"));
}
