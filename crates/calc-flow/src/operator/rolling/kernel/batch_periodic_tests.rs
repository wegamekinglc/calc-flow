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
    LatePolicySpec, ROLLING_CONFIGURATION_VERSION, ROLLING_EWMA_STATE_LAYOUT_VERSION,
    ROLLING_INDICATOR_STATE_LAYOUT_VERSION, ROLLING_STATE_LAYOUT_VERSION,
    RollingFloatPrimitiveSpec, RollingFrameSpec, RollingOperator, RollingOutputSpec, RollingSpec,
    RollingValuePolicy, RunContext,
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
            .set_state_budget(crate::StateBudget::new(100_000, 100_000_000).unwrap())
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
            .set_state_budget(crate::StateBudget::new(100_000, 100_000_000).unwrap())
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
async fn batch_rolling_periodic_falls_back_on_non_exact_floats() {
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    // Non-exact floats (1/3) must cleanly fall back to the general typed kernel.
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
    let mut op = build_rolling_op(mean_spec, ROLLING_STATE_LAYOUT_VERSION);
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
    // Fallback returns a single concatenated batch with exact general-kernel results.
    assert_eq!(out_payload.batches().len(), 1);
    let out_rec = &out_payload.batches()[0];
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
            .set_state_budget(crate::StateBudget::new(100_000, 100_000_000).unwrap())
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
            .set_state_budget(crate::StateBudget::new(100_000, 100_000_000).unwrap())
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
            .set_state_budget(crate::StateBudget::new(100_000, 100_000_000).unwrap())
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
            .set_state_budget(crate::StateBudget::new(100_000, 100_000_000).unwrap())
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
