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
    Batch, BatchMetadata, DataFusionConfig, DataFusionParallelismMode, DataFusionRuntime,
    ExecutionOptions, ExpressionOperator, PipelineBuilder, UdfRegistry,
    expression::parse_select_query,
};

fn sample_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
            false,
        ),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("price", DataType::Float64, true),
        Field::new("high", DataType::Float64, true),
        Field::new("low", DataType::Float64, true),
        Field::new("close", DataType::Float64, true),
        Field::new("vol", DataType::Float64, true),
        Field::new("qty", DataType::Int64, true),
        Field::new("unit_price", DataType::Int64, true),
        Field::new("fee", DataType::Int64, true),
    ]))
}

fn nullable_f64(rows: u32, with_nulls: bool, period: u32, f: impl Fn(u32) -> f64) -> Float64Array {
    (0..rows)
        .map(|i| (!(with_nulls && i.is_multiple_of(period))).then(|| f(i)))
        .collect()
}

fn nullable_i64(rows: u32, with_nulls: bool, period: u32, f: impl Fn(u32) -> i64) -> Int64Array {
    (0..rows)
        .map(|i| (!(with_nulls && i.is_multiple_of(period))).then(|| f(i)))
        .collect()
}

fn make_nullable_batch(rows: u32, with_nulls: bool) -> Batch {
    let ts = TimestampMicrosecondArray::from_iter_values((0..rows).map(|i| i64::from(i) * 1_000))
        .with_timezone("UTC");
    let seq = UInt64Array::from_iter_values((0..rows).map(u64::from));
    let sym = StringArray::from_iter_values((0..rows).map(|i| format!("S{}", i % 7)));
    let price = nullable_f64(rows, with_nulls, 11, |i| 95.0 + f64::from(i % 20) * 1.25);
    let high = nullable_f64(rows, with_nulls, 13, |i| 102.0 + f64::from(i % 15) * 0.5);
    let low = Float64Array::from_iter_values((0..rows).map(|i| 92.0 + f64::from(i % 9) * 0.25));
    let close = Float64Array::from_iter_values((0..rows).map(|i| {
        if i == 3 {
            0.0
        } else {
            100.0 + f64::from(i % 10)
        }
    }));
    let vol = nullable_f64(rows, with_nulls, 17, |i| 1.0 + f64::from(i % 50) * 0.5);
    let qty = nullable_i64(rows, with_nulls, 19, |i| i64::from(i % 12) + 1);
    let unit_price = Int64Array::from_iter_values((0..rows).map(|i| 50 + i64::from(i % 30)));
    let fee = Int64Array::from_iter_values((0..rows).map(|i| i64::from(i % 5)));
    let record = RecordBatch::try_new(
        sample_schema(),
        vec![
            Arc::new(ts) as ArrayRef,
            Arc::new(seq),
            Arc::new(sym),
            Arc::new(price),
            Arc::new(high),
            Arc::new(low),
            Arc::new(close),
            Arc::new(vol),
            Arc::new(qty),
            Arc::new(unit_price),
            Arc::new(fee),
        ],
    )
    .unwrap();
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

fn concat_table(batch: &Batch) -> RecordBatch {
    let payload = batch.table_payload().unwrap();
    concat_batches(payload.schema(), payload.batches()).unwrap()
}

fn assert_records_bit_equal(actual: &Batch, expected: &Batch) {
    let a = concat_table(actual);
    let b = concat_table(expected);
    assert_eq!(a.schema(), b.schema());
    assert_eq!(a.num_rows(), b.num_rows());
    for col_idx in 0..a.num_columns() {
        let ca = a.column(col_idx);
        let cb = b.column(col_idx);
        if let (Some(fa), Some(fb)) = (
            ca.as_any().downcast_ref::<Float64Array>(),
            cb.as_any().downcast_ref::<Float64Array>(),
        ) {
            for row in 0..a.num_rows() {
                assert_eq!(fa.is_null(row), fb.is_null(row), "col {col_idx} row {row}");
                if !fa.is_null(row) {
                    assert_eq!(
                        fa.value(row).to_bits(),
                        fb.value(row).to_bits(),
                        "col {col_idx} row {row}: {} vs {}",
                        fa.value(row),
                        fb.value(row)
                    );
                }
            }
        } else {
            assert_eq!(ca.as_ref(), cb.as_ref(), "col {col_idx}");
        }
    }
}

async fn run_expression(
    select: Vec<String>,
    filter: Option<String>,
    input: Batch,
    workers: usize,
) -> Batch {
    let udfs = UdfRegistry::new().snapshot();
    let cfg = DataFusionConfig {
        target_partitions: workers,
        parallelism_mode: DataFusionParallelismMode::Fixed,
        min_rows_per_partition: 1,
        ..DataFusionConfig::default()
    };
    let plan = PipelineBuilder::new("native-expr-test")
        .unwrap()
        .with_datafusion_config(cfg)
        .add_node(
            "expr",
            Box::new(ExpressionOperator::new("expr", "", select, filter, vec![]).unwrap()),
        )
        .unwrap()
        .compile_batch(&udfs)
        .unwrap();
    let in_key = plan.external_inputs().keys().next().unwrap().clone();
    let out_key = plan.external_outputs().keys().next().unwrap().clone();
    plan.execute(
        BTreeMap::from([(in_key, input)]),
        ExecutionOptions::default(),
    )
    .await
    .unwrap()
    .outputs
    .remove(&out_key)
    .unwrap()
}

async fn run_datafusion_reference(sql: &str, input: Batch) -> Batch {
    let query = parse_select_query(sql).unwrap();
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let tables = BTreeMap::from([("input".into(), input)]);
    runtime.sql_ordered(&query, &tables, None).await.unwrap()
}

#[tokio::test]
async fn native_float_int_math_and_nulls_match_datafusion_bits() {
    let input = make_nullable_batch(128, true);
    let select = vec![
        "sequence".to_string(),
        "symbol".into(),
        "(high - low) / close AS range_pct".into(),
        "price * CAST(qty AS DOUBLE) AS notional".into(),
        "ABS((price - 100.0) / 2.5) + SQRT(vol) AS score".into(),
        "LN(vol) + EXP(0.01 * price) AS log_exp".into(),
        "-price AS neg_price".into(),
        "qty * unit_price + fee AS gross".into(),
        "ABS(-qty) - fee AS net_qty".into(),
    ];
    let sql = format!("SELECT {} FROM input", select.join(", "));
    let expected = run_datafusion_reference(&sql, input.clone()).await;
    let actual = run_expression(select, None, input, 1).await;
    assert_records_bit_equal(&actual, &expected);
}

#[tokio::test]
async fn native_filter_three_valued_logic_and_passthrough_types_match_datafusion() {
    for with_nulls in [false, true] {
        let input = make_nullable_batch(256, with_nulls);
        let select = vec![
            "ts".to_string(),
            "sequence".into(),
            "symbol".into(),
            "price".into(),
            "qty".into(),
            "(high - low) / close AS spread".into(),
            "price * CAST(qty AS DOUBLE) AS notional".into(),
            "qty * unit_price + fee AS gross".into(),
        ];
        for filter in [
            "price > 100.0 AND qty >= 5",
            "price < 98.0 OR NOT (qty = 3)",
            "price > 1000000.0",
        ] {
            let sql = format!("SELECT {} FROM input WHERE ({filter})", select.join(", "));
            let expected = run_datafusion_reference(&sql, input.clone()).await;
            let actual =
                run_expression(select.clone(), Some(filter.into()), input.clone(), 1).await;
            assert_records_bit_equal(&actual, &expected);
        }
    }
}

#[tokio::test]
async fn native_domain_edge_cases_fall_back_to_datafusion_cleanly() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Float64, false),
        Field::new("n", DataType::Int64, false),
    ]));
    let batch = Batch::table(
        vec![
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Float64Array::from(vec![4.0, -1.0])) as ArrayRef,
                    Arc::new(Int64Array::from(vec![i64::MAX, i64::MIN])),
                ],
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();

    // Negative sqrt must fall back and produce DataFusion's domain error.
    let udfs = UdfRegistry::new().snapshot();
    let sqrt_plan = PipelineBuilder::new("sqrt-neg")
        .unwrap()
        .add_node(
            "expr",
            Box::new(
                ExpressionOperator::new("expr", "", vec!["SQRT(x) AS r".into()], None, vec![])
                    .unwrap(),
            ),
        )
        .unwrap()
        .compile_batch(&udfs)
        .unwrap();
    let sqrt_in = sqrt_plan.external_inputs().keys().next().unwrap().clone();
    let sqrt_err = sqrt_plan
        .execute(
            BTreeMap::from([(sqrt_in, batch.clone())]),
            ExecutionOptions::default(),
        )
        .await
        .unwrap_err();
    assert!(
        sqrt_err
            .to_string()
            .to_ascii_lowercase()
            .contains("negative"),
        "expected negative sqrt domain error, got: {sqrt_err}"
    );

    // Int64 overflow must fall back and match DataFusion's behavior cleanly.
    let overflow_select = vec!["n + 1 AS plus_one".to_string(), "ABS(n) AS abs_n".into()];
    let df_res = DataFusionRuntime::new(DataFusionConfig::default())
        .unwrap()
        .sql_ordered(
            &parse_select_query("SELECT n + 1 AS plus_one, ABS(n) AS abs_n FROM input").unwrap(),
            &BTreeMap::from([("input".into(), batch.clone())]),
            None,
        )
        .await;
    let plan = PipelineBuilder::new("int-overflow")
        .unwrap()
        .add_node(
            "expr",
            Box::new(ExpressionOperator::new("expr", "", overflow_select, None, vec![]).unwrap()),
        )
        .unwrap()
        .compile_batch(&udfs)
        .unwrap();
    let ov_in = plan.external_inputs().keys().next().unwrap().clone();
    let actual_res = plan
        .execute(
            BTreeMap::from([(ov_in, batch)]),
            ExecutionOptions::default(),
        )
        .await;
    assert_eq!(actual_res.is_ok(), df_res.is_ok());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_parallel_execution_preserves_exact_order_and_bits() {
    let input = make_nullable_batch(140_000, false);
    let select = vec![
        "sequence".to_string(),
        "symbol".into(),
        "(high - low) / close AS range_pct".into(),
        "price * CAST(qty AS DOUBLE) AS notional".into(),
        "qty * unit_price + fee AS gross".into(),
    ];
    let serial = run_expression(select.clone(), None, input.clone(), 1).await;
    let parallel = run_expression(select.clone(), None, input.clone(), 4).await;
    assert_records_bit_equal(&parallel, &serial);

    let filter = Some("price > 102.0 AND qty >= 4".to_string());
    let serial_f = run_expression(select.clone(), filter.clone(), input.clone(), 1).await;
    let parallel_f = run_expression(select, filter, input, 4).await;
    assert_records_bit_equal(&parallel_f, &serial_f);
}

#[tokio::test]
async fn native_expression_records_query_metrics_and_auto_plan_reason() {
    let input = make_nullable_batch(16, true);
    let udfs = UdfRegistry::new().snapshot();
    let cfg = DataFusionConfig {
        parallelism_mode: DataFusionParallelismMode::AutoPlan,
        collect_diagnostics: true,
        ..DataFusionConfig::default()
    };
    let plan = PipelineBuilder::new("native-metrics")
        .unwrap()
        .with_datafusion_config(cfg)
        .add_node(
            "expr",
            Box::new(
                ExpressionOperator::new(
                    "expr",
                    "",
                    vec!["qty + 1 AS next_qty".into()],
                    None,
                    vec![],
                )
                .unwrap(),
            ),
        )
        .unwrap()
        .compile_batch(&udfs)
        .unwrap();
    let in_key = plan.external_inputs().keys().next().unwrap().clone();
    let result = plan
        .execute(
            BTreeMap::from([(in_key, input)]),
            ExecutionOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(result.datafusion_metrics.len(), 1);
    let metric = &result.datafusion_metrics[0];
    assert_eq!(metric.output_rows, 16);
    assert_eq!(metric.partition_limit_reason, "row_local_projection");
    assert!(
        metric
            .physical_plan
            .contains("CalcFlowNativeExpressionExec")
    );
}
