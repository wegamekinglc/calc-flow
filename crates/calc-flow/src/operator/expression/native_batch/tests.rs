use std::{collections::BTreeMap, sync::Arc};

use datafusion::arrow::{
    array::{
        Array, ArrayRef, Float64Array, Int32Array, Int64Array, StringArray,
        TimestampMicrosecondArray, UInt64Array,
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

fn extended_batch(rows: u32, with_nulls: bool) -> Batch {
    use datafusion::arrow::array::{BooleanArray, Float32Array, Int32Array, UInt32Array};

    let schema = Arc::new(Schema::new(vec![
        Field::new("sequence", DataType::UInt64, false),
        Field::new("symbol", DataType::Utf8, true),
        Field::new("price", DataType::Float64, true),
        Field::new("high", DataType::Float64, false),
        Field::new("low", DataType::Float64, false),
        Field::new("close", DataType::Float64, false),
        Field::new("qty", DataType::Int64, true),
        Field::new("f32_col", DataType::Float32, true),
        Field::new("i32_col", DataType::Int32, true),
        Field::new("u32_col", DataType::UInt32, false),
        Field::new("flag", DataType::Boolean, true),
        Field::new("opt_val", DataType::Float64, true),
    ]));
    let seq = UInt64Array::from_iter_values((0..rows).map(u64::from));
    let sym: StringArray = (0..rows)
        .map(|i| (!(with_nulls && i.is_multiple_of(13))).then(|| format!("S{}", i % 6)))
        .collect();
    let price = nullable_f64(rows, with_nulls, 11, |i| match i {
        1 => -0.0,
        2 => f64::NAN,
        3 => -f64::NAN,
        _ => 94.0 + f64::from(i % 20) * 1.1,
    });
    let high = Float64Array::from_iter_values((0..rows).map(|i| 105.0 + f64::from(i % 15)));
    let low = Float64Array::from_iter_values((0..rows).map(|i| 92.0 + f64::from(i % 9)));
    let close = Float64Array::from_iter_values((0..rows).map(|i| 100.0 + f64::from(i % 11)));
    let qty = nullable_i64(rows, with_nulls, 7, |i| i64::from(i % 10) - 3);
    let f32_col: Float32Array = (0..rows)
        .map(|i| {
            (!(with_nulls && i.is_multiple_of(9)))
                .then(|| -5.0_f32 + f32::from(u16::try_from(i % 20).unwrap()))
        })
        .collect();
    let i32_col: Int32Array = (0..rows)
        .map(|i| (!(with_nulls && i.is_multiple_of(8))).then(|| i32::try_from(i % 9).unwrap() - 2))
        .collect();
    let u32_col = UInt32Array::from_iter_values(0..rows);
    let flag: BooleanArray = (0..rows)
        .map(|i| (!(with_nulls && i.is_multiple_of(6))).then(|| i.is_multiple_of(2)))
        .collect();
    let opt_val = nullable_f64(rows, true, 5, |i| 1.5 + f64::from(i % 17));
    let rec = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(seq) as ArrayRef,
            Arc::new(sym),
            Arc::new(price),
            Arc::new(high),
            Arc::new(low),
            Arc::new(close),
            Arc::new(qty),
            Arc::new(f32_col),
            Arc::new(i32_col),
            Arc::new(u32_col),
            Arc::new(flag),
            Arc::new(opt_val),
        ],
    )
    .unwrap();
    Batch::table(vec![rec], BatchMetadata::default()).unwrap()
}

fn assert_f64_col_equal(fa: &Float64Array, fb: &Float64Array, col_idx: usize) {
    for row in 0..fa.len() {
        assert_eq!(fa.is_null(row), fb.is_null(row), "col {col_idx} row {row}");
        if fa.is_valid(row) && !(fa.value(row).is_nan() && fb.value(row).is_nan()) {
            assert_eq!(fa.value(row).to_bits(), fb.value(row).to_bits());
        }
    }
}

fn assert_f32_col_equal(
    fa: &datafusion::arrow::array::Float32Array,
    fb: &datafusion::arrow::array::Float32Array,
    col_idx: usize,
) {
    for row in 0..fa.len() {
        assert_eq!(fa.is_null(row), fb.is_null(row), "col {col_idx} row {row}");
        if fa.is_valid(row) && !(fa.value(row).is_nan() && fb.value(row).is_nan()) {
            assert_eq!(fa.value(row).to_bits(), fb.value(row).to_bits());
        }
    }
}

fn assert_records_bit_equal_nan_canonical(actual: &Batch, expected: &Batch) {
    use datafusion::arrow::array::Float32Array;

    let a = concat_table(actual);
    let b = concat_table(expected);
    assert_eq!(a.num_rows(), b.num_rows());
    assert_eq!(a.num_columns(), b.num_columns());
    for col_idx in 0..a.num_columns() {
        assert_eq!(
            a.schema().field(col_idx).name(),
            b.schema().field(col_idx).name()
        );
        assert_eq!(
            a.schema().field(col_idx).data_type(),
            b.schema().field(col_idx).data_type()
        );
        let (ca, cb) = (a.column(col_idx), b.column(col_idx));
        if let (Some(fa), Some(fb)) = (
            ca.as_any().downcast_ref::<Float64Array>(),
            cb.as_any().downcast_ref::<Float64Array>(),
        ) {
            assert_f64_col_equal(fa, fb, col_idx);
        } else if let (Some(fa), Some(fb)) = (
            ca.as_any().downcast_ref::<Float32Array>(),
            cb.as_any().downcast_ref::<Float32Array>(),
        ) {
            assert_f32_col_equal(fa, fb, col_idx);
        } else {
            assert_eq!(ca.as_ref(), cb.as_ref(), "col {col_idx}");
        }
    }
}

#[tokio::test]
async fn native_case_coalesce_guarded_sqrt_and_nan_total_order_match_datafusion() {
    for with_nulls in [false, true] {
        let input = extended_batch(128, with_nulls);
        let select = vec![
            "sequence".to_string(),
            "(CASE WHEN price > 105.0 THEN (high - low) / close ELSE (price - 100.0) * 0.5 END) AS where_f64".into(),
            "(CASE WHEN close < 102.0 THEN 102.0 WHEN close > 108.0 THEN 108.0 ELSE close END) AS clipped".into(),
            "(CASE WHEN price > 100.0 THEN SQRT(price - 100.0) ELSE 0.0 END) AS short_circuit_sqrt".into(),
            "sqrt(CASE WHEN (price - 100.0) < 0.0 THEN CAST('NaN' AS DOUBLE) ELSE (price - 100.0) END) AS guarded_sqrt".into(),
            "COALESCE(opt_val, price * 0.1, 0.0) AS coal_f64".into(),
            "COALESCE(qty, CAST(i32_col AS BIGINT), 99) AS coal_i64".into(),
            "(CASE WHEN i32_col > CAST(0 AS INT) THEN i32_col * CAST(2 AS INT) ELSE -i32_col END) AS case_i32".into(),
            "(CASE WHEN flag THEN f32_col * CAST(1.5 AS FLOAT) + CAST(1.0 AS FLOAT) ELSE ABS(f32_col) END) AS case_f32".into(),
            "(CASE symbol WHEN 'S0' THEN 'zero' WHEN 'S1' THEN 'one' ELSE COALESCE(symbol, 'none') END) AS case_utf8".into(),
            "(CASE WHEN price > 102.0 THEN TRUE WHEN price < 98.0 THEN FALSE END) AS case_bool_no_else".into(),
            "COALESCE(flag, price > 100.0, FALSE) AS coal_bool".into(),
        ];
        let sql = format!("SELECT {} FROM input", select.join(", "));
        let expected = run_datafusion_reference(&sql, input.clone()).await;
        let actual = run_expression(select, None, input, 1).await;
        assert_records_bit_equal_nan_canonical(&actual, &expected);
    }
}

#[tokio::test]
async fn native_wildcard_mixed_types_in_list_and_is_null_match_datafusion() {
    for with_nulls in [false, true] {
        let input = extended_batch(192, with_nulls);
        let select = vec![
            "*".to_string(),
            "CAST(f32_col AS DOUBLE) * 2.0 + CAST(i32_col AS DOUBLE) + CAST(u32_col AS DOUBLE) AS upcast".into(),
            "CAST(high - low AS FLOAT) AS narrowed".into(),
            "CAST(i32_col AS BIGINT) + CAST(u32_col AS BIGINT) AS wide_int".into(),
            "(price > 101.0 AND opt_val IS NOT NULL) AS is_valid_high".into(),
            "(opt_val IS NULL OR (price + 1.0) IS NULL) AS any_null".into(),
            "(symbol IN ('S0', 'S2', 'S4')) AS in_sym".into(),
            "(qty NOT IN (1, 2, NULL)) AS not_in_qty".into(),
            "(i32_col IN (CAST(0 AS INT), CAST(1 AS INT))) AS in_i32".into(),
            "(f32_col IN (CAST(0.0 AS FLOAT), CAST(1.0 AS FLOAT))) AS in_f32".into(),
            "(close IN (100.0, 102.0, NULL)) AS in_f64".into(),
        ];
        for filter in [
            None,
            Some("symbol IN ('S0', 'S1', 'S2') AND i32_col >= CAST(0 AS INT) AND opt_val IS NOT NULL".to_string()),
            Some("flag = TRUE OR symbol = 'S5' OR f32_col < CAST(0.0 AS FLOAT)".to_string()),
        ] {
            let sql = match &filter {
                Some(f) => format!("SELECT {} FROM input WHERE ({f})", select.join(", ")),
                None => format!("SELECT {} FROM input", select.join(", ")),
            };
            let expected = run_datafusion_reference(&sql, input.clone()).await;
            let actual = run_expression(select.clone(), filter, input.clone(), 1).await;
            assert_records_bit_equal_nan_canonical(&actual, &expected);
        }
    }
}

#[tokio::test]
async fn native_int32_overflow_falls_back_cleanly() {
    use datafusion::arrow::array::Int32Array;

    let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int32, false)]));
    let batch = Batch::table(
        vec![
            RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![i32::MAX]))]).unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let udfs = UdfRegistry::new().snapshot();
    let plan = PipelineBuilder::new("i32-overflow")
        .unwrap()
        .add_node(
            "expr",
            Box::new(
                ExpressionOperator::new(
                    "expr",
                    "",
                    vec!["n + CAST(1 AS INT) AS x".into()],
                    None,
                    vec![],
                )
                .unwrap(),
            ),
        )
        .unwrap()
        .compile_batch(&udfs)
        .unwrap();
    let key = plan.external_inputs().keys().next().unwrap().clone();
    let res = plan
        .execute(
            BTreeMap::from([(key, batch.clone())]),
            ExecutionOptions::default(),
        )
        .await;
    let df_res = DataFusionRuntime::new(DataFusionConfig::default())
        .unwrap()
        .sql_ordered(
            &parse_select_query("SELECT n + CAST(1 AS INT) AS x FROM input").unwrap(),
            &BTreeMap::from([("input".into(), batch)]),
            None,
        )
        .await;
    assert_eq!(res.is_ok(), df_res.is_ok());
}

fn expr_box(id: &str, select: &[&str], filter: Option<&str>) -> Box<ExpressionOperator> {
    Box::new(
        ExpressionOperator::new(
            id,
            "",
            select.iter().map(|s| (*s).to_owned()).collect(),
            filter.map(str::to_owned),
            vec![],
        )
        .unwrap(),
    )
}

fn build_parallel_fused_cse_plan() -> crate::BatchExecutionPlan {
    use crate::{Edge, PortEndpoint};

    let udfs = UdfRegistry::new().snapshot();
    let cfg = DataFusionConfig {
        target_partitions: 4,
        parallelism_mode: DataFusionParallelismMode::Fixed,
        min_rows_per_partition: 1,
        collect_diagnostics: true,
        ..DataFusionConfig::default()
    };
    let wire = |a: &str, b: &str| Edge {
        source: PortEndpoint::new(a, "output").unwrap(),
        target: PortEndpoint::new(b, "input").unwrap(),
    };
    PipelineBuilder::new("fused-cse-test")
        .unwrap()
        .with_datafusion_config(cfg)
        .add_node(
            "proj_in",
            expr_box("proj_in", &["price", "high", "low", "close", "qty"], None),
        )
        .unwrap()
        .add_node(
            "cse_a1",
            expr_box(
                "cse_a1",
                &["price", "close", "(high - low) AS __cse0"],
                Some("price > 100.0 AND qty >= 3"),
            ),
        )
        .unwrap()
        .add_node(
            "cse_a2",
            expr_box(
                "cse_a2",
                &[
                    "(__cse0 / close) AS spread",
                    "(CASE WHEN price > 105.0 THEN __cse0 ELSE -__cse0 END) AS adj",
                ],
                None,
            ),
        )
        .unwrap()
        .add_node(
            "cse_b1",
            expr_box("cse_b1", &["price", "(high + low) AS __cse1"], None),
        )
        .unwrap()
        .add_node(
            "cse_b2",
            expr_box("cse_b2", &["(__cse1 * 0.5 - price) AS mid_diff"], None),
        )
        .unwrap()
        .connect(wire("proj_in", "cse_a1"))
        .unwrap()
        .connect(wire("cse_a1", "cse_a2"))
        .unwrap()
        .connect(wire("proj_in", "cse_b1"))
        .unwrap()
        .connect(wire("cse_b1", "cse_b2"))
        .unwrap()
        .compile_batch(&udfs)
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fused_cse_chain_matches_datafusion_preserves_metrics_and_handles_parallel_waves() {
    let input = make_nullable_batch(70_000, false);
    let plan = build_parallel_fused_cse_plan();

    let in_key = plan.external_inputs().keys().next().unwrap().clone();
    let result = plan
        .execute(
            BTreeMap::from([(in_key, input.clone())]),
            ExecutionOptions::default(),
        )
        .await
        .unwrap();

    // Every original node has NodeTiming and deterministic metric ordering.
    for node_id in ["proj_in", "cse_a1", "cse_a2", "cse_b1", "cse_b2"] {
        assert!(
            result.node_timings.contains_key(node_id),
            "missing timing {node_id}"
        );
    }
    let metric_nodes: Vec<Option<&str>> = result
        .datafusion_metrics
        .iter()
        .map(|m| m.node_id.as_deref())
        .collect();
    assert_eq!(
        metric_nodes,
        vec![
            Some("proj_in"),
            Some("cse_a1"),
            Some("cse_a2"),
            Some("cse_b1"),
            Some("cse_b2")
        ]
    );

    let ref_a = run_datafusion_reference(
        "SELECT (high - low) / close AS spread, \
         CASE WHEN price > 105.0 THEN (high - low) ELSE -(high - low) END AS adj \
         FROM input WHERE price > 100.0 AND qty >= 3",
        input.clone(),
    )
    .await;
    let ref_b = run_datafusion_reference(
        "SELECT ((high + low) * 0.5 - price) AS mid_diff FROM input",
        input,
    )
    .await;
    assert_records_bit_equal(&result.outputs["cse_a2.output"], &ref_a);
    assert_records_bit_equal(&result.outputs["cse_b2.output"], &ref_b);
}

#[tokio::test]
async fn fused_projection_and_native_chain_runs_without_projection_metric() {
    use crate::{BatchKind, Edge, Port, PortEndpoint};

    let input = make_nullable_batch(32, false);
    let in_schema = input.table_payload().unwrap().schema().clone();
    let proj_schema = Arc::new(Schema::new(vec![
        in_schema.field_with_name("high").unwrap().clone(),
        in_schema.field_with_name("low").unwrap().clone(),
    ]));
    let udfs = UdfRegistry::new().snapshot();
    let plan = PipelineBuilder::new("fused-proj-native")
        .unwrap()
        .add_node(
            "proj",
            Box::new(
                ExpressionOperator::new(
                    "proj",
                    "",
                    vec!["high".into(), "low".into()],
                    None,
                    vec![],
                )
                .unwrap()
                .with_ports(
                    Port::with_schema_ref("input", BatchKind::Table, true, Some(in_schema))
                        .unwrap(),
                    Port::with_schema_ref(
                        "output",
                        BatchKind::Table,
                        true,
                        Some(Arc::clone(&proj_schema)),
                    )
                    .unwrap(),
                )
                .unwrap(),
            ),
        )
        .unwrap()
        .add_node(
            "diff",
            Box::new(
                ExpressionOperator::new(
                    "diff",
                    "",
                    vec!["high - low AS spread".into()],
                    None,
                    vec![],
                )
                .unwrap()
                .with_ports(
                    Port::with_schema_ref("input", BatchKind::Table, true, Some(proj_schema))
                        .unwrap(),
                    Port::with_schema_ref("output", BatchKind::Table, true, None).unwrap(),
                )
                .unwrap(),
            ),
        )
        .unwrap()
        .connect(Edge {
            source: PortEndpoint::new("proj", "output").unwrap(),
            target: PortEndpoint::new("diff", "input").unwrap(),
        })
        .unwrap()
        .compile_batch(&udfs)
        .unwrap();

    let key = plan.external_inputs().keys().next().unwrap().clone();
    let res = plan
        .execute(
            BTreeMap::from([(key, input.clone())]),
            ExecutionOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(res.datafusion_metrics.len(), 1);
    assert_eq!(res.datafusion_metrics[0].node_id.as_deref(), Some("diff"));
    let expected = run_datafusion_reference("SELECT high - low AS spread FROM input", input).await;
    assert_records_bit_equal(&res.outputs["output"], &expected);
}

#[tokio::test]
async fn fused_cse_chain_fallback_preserves_domain_error() {
    use crate::{Edge, PortEndpoint};

    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, false)]));
    let batch = Batch::table(
        vec![
            RecordBatch::try_new(schema, vec![Arc::new(Float64Array::from(vec![4.0, -9.0]))])
                .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let udfs = UdfRegistry::new().snapshot();
    let plan = PipelineBuilder::new("fused-fallback")
        .unwrap()
        .add_node(
            "s1",
            Box::new(
                ExpressionOperator::new("s1", "", vec!["x * 1.0 AS y".into()], None, vec![])
                    .unwrap(),
            ),
        )
        .unwrap()
        .add_node(
            "s2",
            Box::new(
                ExpressionOperator::new("s2", "", vec!["SQRT(y) AS r".into()], None, vec![])
                    .unwrap(),
            ),
        )
        .unwrap()
        .connect(Edge {
            source: PortEndpoint::new("s1", "output").unwrap(),
            target: PortEndpoint::new("s2", "input").unwrap(),
        })
        .unwrap()
        .compile_batch(&udfs)
        .unwrap();
    let key = plan.external_inputs().keys().next().unwrap().clone();
    let err = plan
        .execute(BTreeMap::from([(key, batch)]), ExecutionOptions::default())
        .await
        .unwrap_err();
    assert!(err.to_string().to_ascii_lowercase().contains("negative"));
}

fn special_f64_values() -> Vec<Option<f64>> {
    let pos: [u64; 6] = [
        0,
        0x7fef_ffff_ffff_ffff,
        0x7ff0_0000_0000_0000,
        0x7ff0_0000_0000_0001,
        0x7ff8_0000_0000_0001,
        0x7ff8_0000_0000_0002,
    ];
    let sign = 1_u64 << 63;
    let mut vals: Vec<Option<f64>> = pos.iter().map(|&b| Some(f64::from_bits(b))).collect();
    vals.extend(pos.iter().map(|&b| Some(f64::from_bits(sign | b))));
    vals.push(None);
    vals
}

fn special_f32_values() -> Vec<Option<f32>> {
    let pos: [u32; 6] = [
        0,
        0x7f7f_ffff,
        0x7f80_0000,
        0x7f80_0001,
        0x7fc0_0001,
        0x7fc0_0002,
    ];
    let sign = 1_u32 << 31;
    let mut vals: Vec<Option<f32>> = pos.iter().map(|&b| Some(f32::from_bits(b))).collect();
    vals.extend(pos.iter().map(|&b| Some(f32::from_bits(sign | b))));
    vals.push(None);
    vals
}

fn make_special_float_grid() -> Batch {
    use datafusion::arrow::array::Float32Array;

    let f64s = special_f64_values();
    let f32s = special_f32_values();
    let n = f64s.len();
    let mut l64 = Vec::with_capacity(n * n);
    let mut r64 = Vec::with_capacity(n * n);
    let mut l32 = Vec::with_capacity(n * n);
    let mut r32 = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            l64.push(f64s[i]);
            r64.push(f64s[j]);
            l32.push(f32s[i]);
            r32.push(f32s[j]);
        }
    }
    let schema = Arc::new(Schema::new(vec![
        Field::new("l64", DataType::Float64, true),
        Field::new("r64", DataType::Float64, true),
        Field::new("l32", DataType::Float32, true),
        Field::new("r32", DataType::Float32, true),
    ]));
    let rb = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Float64Array::from(l64)),
            Arc::new(Float64Array::from(r64)),
            Arc::new(Float32Array::from(l32)),
            Arc::new(Float32Array::from(r32)),
        ],
    )
    .unwrap();
    Batch::table(vec![rb], BatchMetadata::default()).unwrap()
}

#[tokio::test]
async fn signed_zero_and_nan_comparisons_match_datafusion() {
    let batch = make_special_float_grid();
    let exprs = vec![
        "l64 = r64 AS eq64".into(),
        "l64 != r64 AS ne64".into(),
        "l64 < r64 AS lt64".into(),
        "l64 <= r64 AS le64".into(),
        "l64 > r64 AS gt64".into(),
        "l64 >= r64 AS ge64".into(),
        "l32 = r32 AS eq32".into(),
        "l32 != r32 AS ne32".into(),
        "l32 < r32 AS lt32".into(),
        "l32 <= r32 AS le32".into(),
        "l32 > r32 AS gt32".into(),
        "l32 >= r32 AS ge32".into(),
        "CAST(l32 AS DOUBLE) = r64 AS eq_mix".into(),
        "CAST(l32 AS DOUBLE) < r64 AS lt_mix".into(),
        "l64 IN (-0.0, 1.0) AS in64_nz".into(),
        "l64 IN (0.0, NULL) AS in64_pz_null".into(),
        "l32 IN (-0.0, 1.0) AS in32_nz".into(),
        "l32 NOT IN (0.0, NULL) AS nin32_null".into(),
    ];
    let sql = format!("SELECT {} FROM input", exprs.join(", "));
    let actual = run_expression(exprs, None, batch.clone(), 1).await;
    let expected = run_datafusion_reference(&sql, batch).await;
    assert_records_bit_equal_nan_canonical(&actual, &expected);
}

#[tokio::test]
async fn guarded_sqrt_and_clip_preserve_negative_zero() {
    let vals = vec![
        Some(f64::NEG_INFINITY),
        Some(-4.0),
        Some(-0.0),
        Some(0.0),
        Some(4.0),
        Some(f64::INFINITY),
        Some(f64::NAN),
        Some(-f64::NAN),
        None,
    ];
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, true)]));
    let rb = RecordBatch::try_new(schema, vec![Arc::new(Float64Array::from(vals))]).unwrap();
    let batch = Batch::table(vec![rb], BatchMetadata::default()).unwrap();
    let exprs = vec![
        "sqrt(CASE WHEN x < 0.0 THEN CAST('NaN' AS DOUBLE) ELSE x END) AS root".into(),
        "CASE WHEN x < 0.0 THEN 0.0 WHEN x > 10.0 THEN 10.0 ELSE x END AS clipped".into(),
    ];
    let sql = format!("SELECT {} FROM input", exprs.join(", "));
    let actual = run_expression(exprs, None, batch.clone(), 1).await;
    let expected = run_datafusion_reference(&sql, batch).await;
    assert_records_bit_equal_nan_canonical(&actual, &expected);

    let out = actual.table_payload().unwrap().batches()[0].clone();
    let root = out
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let clipped = out
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(root.value(2).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(root.value(3).to_bits(), 0.0_f64.to_bits());
    assert_eq!(clipped.value(2).to_bits(), (-0.0_f64).to_bits());
}

#[tokio::test]
async fn extended_bool_is_null_coalesce_and_filtered_sel_match_datafusion() {
    let batch = extended_batch(96, true);
    let exprs = vec![
        "COALESCE(f32_col + CAST(1.0 AS FLOAT), CAST(0.0 AS FLOAT)) AS f32_coal".into(),
        "COALESCE(i32_col + CAST(1 AS INT), CAST(0 AS INT)) AS i32_coal".into(),
        "COALESCE(flag, FALSE) AS bool_coal".into(),
        "COALESCE(symbol, 'UNK') AS str_coal".into(),
        "CASE symbol WHEN 'S0' THEN 'A' WHEN 'S1' THEN 'M' ELSE 'O' END AS str_case".into(),
        "CASE i32_col WHEN CAST(0 AS INT) THEN CAST(10 AS INT) ELSE i32_col * CAST(2 AS INT) END AS i32_case"
            .into(),
        "CASE WHEN flag THEN f32_col * CAST(2.0 AS FLOAT) ELSE CAST(-1.0 AS FLOAT) END AS f32_case"
            .into(),
        "CASE WHEN qty > 5 THEN TRUE WHEN qty < 2 THEN FALSE ELSE flag END AS bool_case".into(),
        "(price + 1.0) IS NULL AS f64_is_null".into(),
        "(f32_col + CAST(1.0 AS FLOAT)) IS NOT NULL AS f32_nn".into(),
        "(qty + 1) IS NULL AS i64_is_null".into(),
        "(i32_col + CAST(1 AS INT)) IS NOT NULL AS i32_nn".into(),
        "(NOT flag) IS NULL AS bool_is_null".into(),
        "COALESCE(symbol, NULL) IS NOT NULL AS str_nn".into(),
        "qty NOT IN (1, 2, NULL) AS i64_nin".into(),
        "i32_col IN (CAST(0 AS INT), CAST(2 AS INT), NULL) AS i32_in".into(),
        "symbol NOT IN ('S0', NULL) AS str_nin".into(),
    ];
    let pred = "(qty > 2 OR flag = TRUE) AND NOT (symbol IS NULL)";
    let sql = format!("SELECT {} FROM input WHERE {pred}", exprs.join(", "));
    let actual = run_expression(exprs, Some(pred.into()), batch.clone(), 1).await;
    let expected = run_datafusion_reference(&sql, batch).await;
    assert_records_bit_equal_nan_canonical(&actual, &expected);
}

#[tokio::test]
async fn native_cast_rhs_fused_chains_and_i64_dynamic_match_datafusion() {
    let batch = extended_batch(128, false);
    let exprs = vec![
        "price + CAST(qty AS DOUBLE) AS p_add_i64".into(),
        "price - CAST(qty AS DOUBLE) AS p_sub_i64".into(),
        "price * CAST(qty AS DOUBLE) AS p_mul_i64".into(),
        "price / CAST(qty AS DOUBLE) AS p_div_i64".into(),
        "price + CAST(f32_col AS DOUBLE) AS p_add_f32".into(),
        "price - CAST(f32_col AS DOUBLE) AS p_sub_f32".into(),
        "price * CAST(f32_col AS DOUBLE) AS p_mul_f32".into(),
        "price / (CAST(f32_col AS DOUBLE) + 10.0) AS p_div_f32".into(),
        "price + CAST(i32_col AS DOUBLE) AS p_add_i32".into(),
        "price - CAST(i32_col AS DOUBLE) AS p_sub_i32".into(),
        "price * CAST(i32_col AS DOUBLE) AS p_mul_i32".into(),
        "price / (CAST(i32_col AS DOUBLE) + 10.0) AS p_div_i32".into(),
        "CAST(u32_col AS DOUBLE) + CAST(qty + 1 AS DOUBLE) AS dyn_cast1".into(),
        "CAST(i32_col + CAST(1 AS INT) AS DOUBLE) + CAST(f32_col + CAST(1.0 AS FLOAT) AS DOUBLE) AS dyn_cast2".into(),
        "EXP(price * 0.01) + LN(price) + ABS(price - 105.0) + (-price) + SQRT(price) AS unaries".into(),
        "(price + 1.0) + close AS c_lit_c1".into(),
        "(price * 2.0) - close AS c_lit_c2".into(),
        "price + (close * 2.0) AS c_rhs_chain".into(),
        "price + ABS(close - 102.0) AS c_abs_rhs".into(),
        "price + SQRT(close) AS c_sqrt_rhs".into(),
        "qty + CAST(i32_col AS BIGINT) AS i64_add".into(),
        "(qty + 1) - (qty * 2) + ABS(-qty) AS i64_dyn".into(),
        "CASE WHEN qty > 2 THEN qty * 2 ELSE qty + 1 END AS i64_case".into(),
        "COALESCE(qty, 0) AS i64_coal".into(),
        "COALESCE(i32_col, CAST(0 AS INT)) AS i32_coal".into(),
        "CASE WHEN price > 102.0 THEN high * 2.0 ELSE low + 1.0 END AS where_mul_add".into(),
        "CASE WHEN price > 102.0 THEN high - 1.0 ELSE low / 2.0 END AS where_sub_div".into(),
    ];
    for filter in [
        None,
        Some("symbol IN ('S0', 'S1', 'S2') AND price > 100.0 AND f32_col >= CAST(0.0 AS FLOAT) AND qty >= 1 AND i32_col >= CAST(0 AS INT) AND opt_val IS NOT NULL".to_string()),
    ] {
        let sql = match &filter {
            Some(f) => format!("SELECT {} FROM input WHERE {f}", exprs.join(", ")),
            None => format!("SELECT {} FROM input", exprs.join(", ")),
        };
        let actual = run_expression(exprs.clone(), filter, batch.clone(), 1).await;
        let expected = run_datafusion_reference(&sql, batch.clone()).await;
        assert_records_bit_equal_nan_canonical(&actual, &expected);
    }
}

#[tokio::test]
async fn native_typed_f32_i32_is_null_and_parallel_heavy_match_datafusion() {
    let small = extended_batch(128, true);
    let exprs = vec![
        "f32_col + f32_col AS f32_add".into(),
        "f32_col - CAST(1.0 AS FLOAT) AS f32_sub".into(),
        "f32_col * CAST(2.0 AS FLOAT) AS f32_mul".into(),
        "f32_col / CAST(2.0 AS FLOAT) AS f32_div".into(),
        "-f32_col AS f32_neg".into(),
        "ABS(f32_col) AS f32_abs".into(),
        "CAST(price AS FLOAT) AS f32_cast".into(),
        "i32_col + i32_col AS i32_add".into(),
        "i32_col - CAST(1 AS INT) AS i32_sub".into(),
        "i32_col * CAST(2 AS INT) AS i32_mul".into(),
        "-i32_col AS i32_neg".into(),
        "ABS(i32_col) AS i32_abs".into(),
        "COALESCE(symbol, 'fallback') AS u_coal".into(),
        "'const_str' AS u_lit".into(),
        "SQRT(opt_val) AS nullable_sqrt".into(),
        "(qty + 1) IS NULL AS i64_null".into(),
        "(i32_col + CAST(1 AS INT)) IS NOT NULL AS i32_nn".into(),
        "(f32_col + CAST(1.0 AS FLOAT)) IS NULL AS f32_null".into(),
        "(NOT flag) IS NULL AS bool_null".into(),
        "COALESCE(symbol, NULL) IS NOT NULL AS u_nn".into(),
        "(CASE WHEN flag THEN TRUE ELSE FALSE END) AS b_case".into(),
        "COALESCE(flag, FALSE) AS b_coal".into(),
        "price < close AS cmp_f64".into(),
        "f32_col < CAST(10.0 AS FLOAT) AS cmp_f32".into(),
        "qty = 3 AS cmp_i64".into(),
        "i32_col < CAST(5 AS INT) AS cmp_i32".into(),
        "symbol = 'S0' AS cmp_u".into(),
    ];
    for filter in [None, Some("flag = TRUE".to_string())] {
        let sql = match &filter {
            Some(f) => format!("SELECT {} FROM input WHERE {f}", exprs.join(", ")),
            None => format!("SELECT {} FROM input", exprs.join(", ")),
        };
        let actual = run_expression(exprs.clone(), filter, small.clone(), 1).await;
        let expected = run_datafusion_reference(&sql, small.clone()).await;
        assert_records_bit_equal_nan_canonical(&actual, &expected);
    }

    // Exercise parallel heavy-op detection (`ir::float_has_heavy_op`) on 70k rows.
    let big = extended_batch(70_000, false);
    let heavy_exprs = vec![
        "EXP(price * 0.005) + SQRT(close) AS heavy1".into(),
        "CASE WHEN price > 102.0 THEN SQRT(price) ELSE ABS(low) END AS heavy2".into(),
        "COALESCE(opt_val, price * 0.5) AS heavy3".into(),
    ];
    let heavy_sql = format!("SELECT {} FROM input", heavy_exprs.join(", "));
    let actual_big = run_expression(heavy_exprs, None, big.clone(), 4).await;
    let expected_big = run_datafusion_reference(&heavy_sql, big).await;
    assert_records_bit_equal_nan_canonical(&actual_big, &expected_big);
}

#[tokio::test]
async fn multi_output_reuses_repeated_arithmetic_across_mixed_columns() {
    let input = make_nullable_batch(8_345, false);
    let select = [
        "sequence",
        "close * vol / 100.0 AS scaled",
        "abs(price - 105.0) AS distance",
        "vol * vol / 1000.0 AS squared",
        "close * vol / 100.0 AS again",
        "(close - low) / (high - low) * vol AS ratio",
    ];
    let output = run_expression(
        select.iter().map(|s| (*s).to_owned()).collect(),
        None,
        input.clone(),
        1,
    )
    .await;
    let records = output.table_payload().unwrap().batches();
    assert_eq!(records.len(), 2);
    for record in records {
        assert!(
            Arc::ptr_eq(record.column(1), record.column(4)),
            "identical bound outputs should share one immutable array"
        );
    }
    let reference =
        run_datafusion_reference(&format!("SELECT {} FROM input", select.join(", ")), input).await;
    assert_records_bit_equal(&output, &reference);
}

fn bind_projection(sql: &str, schema: &Arc<Schema>, lanes: usize) -> super::BoundNativeExpr {
    let template =
        super::NativeExprTemplate::from_query(&parse_select_query(sql).unwrap()).unwrap();
    super::bind_template(&template, schema, None)
        .unwrap()
        .for_lanes(lanes)
}

#[test]
fn serial_projection_skips_independent_arithmetic_but_keeps_reuse() {
    let independent = "SELECT (close + high) * vol / 100.0 AS a,
        (high - low) * price / 50.0 AS b, (close + low) * price / 25.0 AS c FROM input";
    let schema = sample_schema();
    assert!(
        bind_projection(independent, &schema, 1)
            .multi_output
            .is_none(),
        "independent non-template formulas should stay on the single-column loops in one lane"
    );
    assert!(
        bind_projection(independent, &schema, 4)
            .multi_output
            .is_some()
    );
    let static_ohlc = "SELECT ((high-low)-(close-high))/(close-low)*vol AS flow,
        (close+low+high)/3.0*vol AS typical, (high*2.0+close+low)/4.0 AS weighted FROM input";
    assert!(
        bind_projection(static_ohlc, &schema, 1)
            .multi_output
            .is_some(),
        "matched static vectorized OHLC kernel runs on one lane"
    );
    let shared = "SELECT (high-low)/(close-low)*vol AS a, (high-low)*vol+price AS b FROM input";
    assert!(bind_projection(shared, &schema, 1).multi_output.is_some());
}

#[test]
fn multi_output_keeps_short_and_filtered_projections_on_their_existing_paths() {
    for sql in [
        "SELECT price * 2.0 + 1.0 AS a, high * 3.0 + 2.0 AS b FROM input",
        "SELECT close * vol / 100.0 AS a, high + low AS b FROM input",
        "SELECT close * vol / 100.0 AS a, vol * vol / 10.0 AS b FROM input WHERE price > 0.0",
    ] {
        assert!(
            bind_projection(sql, &sample_schema(), 4)
                .multi_output
                .is_none(),
            "{sql}"
        );
    }
}

#[test]
fn multi_output_falls_back_on_nulls_and_small_ranges_without_disabling_later_batches() {
    let bound = bind_projection(
        "SELECT close * vol / 100.0 AS a, vol * vol / 10.0 AS b FROM input",
        &sample_schema(),
        4,
    );
    let plan = bound.multi_output.as_ref().unwrap();
    let nullable = concat_table(&make_nullable_batch(150, true));
    let clean = concat_table(&make_nullable_batch(150, false));
    assert!(plan.evaluate(&nullable, &(0..150)).is_none());
    assert!(plan.evaluate(&clean, &(2..9)).is_none());
    assert!(plan.evaluate(&clean, &(2..149)).is_some());
    let result = super::eval_unfiltered_chunk(&bound, &nullable, &(0..150)).unwrap();
    for column in result.columns() {
        assert_eq!(column.nulls(), nullable.column(7).nulls());
    }
}

#[test]
fn multi_output_matches_single_columns_on_sliced_ieee_values() {
    let values = [
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1.5,
        -3.5,
        f64::MIN_POSITIVE,
    ];
    let column = |shift: usize| -> ArrayRef {
        Arc::new(Float64Array::from_iter_values(
            values.into_iter().cycle().skip(shift).take(153),
        ))
    };
    let batch = RecordBatch::try_from_iter([("x", column(0)), ("y", column(3))])
        .unwrap()
        .slice(4, 148);
    let bound = bind_projection(
        "SELECT x * y / 7.0 AS p, x, (x - y) / (x + y) AS ratio, (x - y) * y + x AS v FROM input",
        &batch.schema(),
        1,
    );
    let range = 3..142;
    let grouped = bound
        .multi_output
        .as_ref()
        .unwrap()
        .evaluate(&batch, &range)
        .unwrap();
    assert_eq!(
        grouped.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        [0, 2, 3]
    );
    for (i, actual) in grouped {
        let reference = super::eval_unfiltered_col(&bound.cols[i], &batch, &range, false).unwrap();
        let result = actual.as_any().downcast_ref::<Float64Array>().unwrap();
        let expected = reference.as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(result.len(), expected.len());
        assert_f64_col_equal(result, expected, i);
    }
}

#[test]
fn multi_output_limits_do_not_drop_other_columns() {
    // A single expression can exceed the scratch limit. Later outputs still qualify.
    let wide = (1..18).fold("price".to_owned(), |acc, i| format!("{acc} + {i}.0"));
    let mut select = vec![format!("{wide} AS wide")];
    select.extend((0..9).map(|i| format!("vol * price / 9.0 AS repeated_{i}")));
    let sql = format!("SELECT {} FROM input", select.join(", "));
    let bound = bind_projection(&sql, &sample_schema(), 1);
    let batch = concat_table(&make_nullable_batch(100, false));
    let output = super::eval_unfiltered_chunk(&bound, &batch, &(0..100)).unwrap();
    assert_eq!(output.num_columns(), 10);
    assert!(Arc::ptr_eq(output.column(1), output.column(8)));
    for (i, col) in bound.cols.iter().enumerate() {
        let reference = super::eval_unfiltered_col(col, &batch, &(0..100), true).unwrap();
        assert_eq!(output.column(i).as_ref(), reference.as_ref());
    }
}

fn make_row_math_batch() -> (Arc<Schema>, Batch) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Float64, true),
        Field::new("y", DataType::Float64, true),
        Field::new("u", DataType::Float64, true),
        Field::new("g", DataType::Float64, true),
    ]));
    let x_vals = vec![
        Some(-2.5),
        Some(-0.0),
        Some(0.0),
        Some(0.5),
        Some(2.5),
        Some(f64::NAN),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
        None,
    ];
    let y_vals = vec![
        Some(1.5),
        Some(0.0),
        Some(-0.0),
        Some(2.0),
        Some(f64::NAN),
        Some(3.0),
        None,
        Some(f64::NAN),
        None,
    ];
    let u_vals = vec![
        Some(-1.0),
        Some(-0.5),
        Some(0.0),
        Some(0.5),
        Some(1.0),
        Some(1.5),
        Some(f64::NAN),
        None,
        Some(-2.0),
    ];
    let g_vals = vec![
        Some(1.0),
        Some(1.5),
        Some(10.0),
        Some(0.5),
        Some(-1.0),
        Some(f64::INFINITY),
        Some(f64::NAN),
        None,
        Some(2.0),
    ];
    let batch = Batch::table(
        vec![
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Float64Array::from(x_vals)) as ArrayRef,
                    Arc::new(Float64Array::from(y_vals)),
                    Arc::new(Float64Array::from(u_vals)),
                    Arc::new(Float64Array::from(g_vals)),
                ],
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    (schema, batch)
}

#[tokio::test]
async fn row_math_functions_and_isnan_match_datafusion_bit_for_bit() {
    let (schema, batch) = make_row_math_batch();
    let select = [
        "power(y, 1.5) AS pwr_lit",
        "pow(g, y) AS pwr_col",
        "ceil(x) AS c",
        "floor(x) AS f",
        "round(x) AS r",
        "acos(u) AS ac",
        "asin(u) AS as_",
        "acosh(g) AS ach",
        "asinh(x) AS ash",
        "isnan(x) AS is_nan_x",
        "(CASE WHEN (x = x AND NOT isnan(x)) THEN (CASE WHEN x > 0.0 THEN 1.0 ELSE (CASE WHEN x < 0.0 THEN -1.0 ELSE 0.0 END) END) ELSE CAST(NULL AS DOUBLE) END) AS sgn",
        "(CASE WHEN (CASE WHEN isnan(x) THEN CAST(NULL AS DOUBLE) ELSE x END) >= (CASE WHEN isnan(y) THEN CAST(NULL AS DOUBLE) ELSE y END) THEN (CASE WHEN isnan(x) THEN CAST(NULL AS DOUBLE) ELSE x END) ELSE COALESCE((CASE WHEN isnan(y) THEN CAST(NULL AS DOUBLE) ELSE y END), (CASE WHEN isnan(x) THEN CAST(NULL AS DOUBLE) ELSE x END)) END) AS mx",
        "(CASE WHEN (CASE WHEN isnan(x) THEN CAST(NULL AS DOUBLE) ELSE x END) <= (CASE WHEN isnan(y) THEN CAST(NULL AS DOUBLE) ELSE y END) THEN (CASE WHEN isnan(x) THEN CAST(NULL AS DOUBLE) ELSE x END) ELSE COALESCE((CASE WHEN isnan(y) THEN CAST(NULL AS DOUBLE) ELSE y END), (CASE WHEN isnan(x) THEN CAST(NULL AS DOUBLE) ELSE x END)) END) AS mn",
    ];
    let sql = format!("SELECT {} FROM input", select.join(", "));
    let tpl = super::NativeExprTemplate::from_query(&parse_select_query(&sql).unwrap()).unwrap();
    assert!(
        super::bind_template(&tpl, &schema, None).is_some(),
        "all row math functions and isnan must bind natively"
    );
    let actual = run_expression(
        select.iter().map(|s| (*s).to_owned()).collect(),
        None,
        batch.clone(),
        1,
    )
    .await;
    let expected = run_datafusion_reference(&sql, batch.clone()).await;
    assert_records_bit_equal_nan_canonical(&actual, &expected);

    let filtered_sql = format!("{sql} WHERE NOT isnan(x)");
    let actual_filt = run_expression(
        select.iter().map(|s| (*s).to_owned()).collect(),
        Some("NOT isnan(x)".into()),
        batch.clone(),
        1,
    )
    .await;
    let expected_filt = run_datafusion_reference(&filtered_sql, batch).await;
    assert_records_bit_equal_nan_canonical(&actual_filt, &expected_filt);
}

#[tokio::test]
async fn branchless_int64_and_int32_arithmetic_and_utf8_in_hash_match_datafusion() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("sym", DataType::Utf8, true),
        Field::new("a64", DataType::Int64, true),
        Field::new("b64", DataType::Int64, true),
        Field::new("a32", DataType::Int32, true),
        Field::new("b32", DataType::Int32, true),
    ]));
    let syms = vec![
        Some("S0"),
        Some("S2"),
        Some("S7"),
        Some("S9"),
        None,
        Some("S5"),
    ];
    let batch = Batch::table(
        vec![
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringArray::from(syms)) as ArrayRef,
                    Arc::new(Int64Array::from(vec![10, -20, 30, -40, 50, -60])),
                    Arc::new(Int64Array::from(vec![3, 7, -5, 11, -13, 17])),
                    Arc::new(Int32Array::from(vec![10, -20, 30, -40, 50, -60])),
                    Arc::new(Int32Array::from(vec![3, 7, -5, 11, -13, 17])),
                ],
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let select = [
        "(a64 + b64) * 3 - b64 AS i64_calc",
        "abs(a64 - b64) + (-a64) AS i64_unary",
        "(a32 + b32) * CAST(3 AS INT) - b32 AS i32_calc",
        "abs(a32 - b32) + (-a32) AS i32_unary",
    ];
    for filter in [
        "sym IN ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6')",
        "sym NOT IN ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6')",
        "sym IN ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', NULL)",
    ] {
        let sql = format!("SELECT {} FROM input WHERE {filter}", select.join(", "));
        let actual = run_expression(
            select.iter().map(|s| (*s).to_owned()).collect(),
            Some(filter.into()),
            batch.clone(),
            1,
        )
        .await;
        let expected = run_datafusion_reference(&sql, batch.clone()).await;
        assert_records_bit_equal(&actual, &expected);
    }
}

#[tokio::test]
async fn branchless_int64_and_int32_overflow_falls_back_to_datafusion() {
    let ov_schema = Arc::new(Schema::new(vec![
        Field::new("x64", DataType::Int64, true),
        Field::new("x32", DataType::Int32, true),
    ]));
    let ov_batch = Batch::table(
        vec![
            RecordBatch::try_new(
                ov_schema,
                vec![
                    Arc::new(Int64Array::from(vec![i64::MIN, i64::MAX])) as ArrayRef,
                    Arc::new(Int32Array::from(vec![i32::MIN, i32::MAX])),
                ],
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let ov_record = concat_table(&ov_batch);
    for expr in [
        "x64 + 1 AS o",
        "abs(x64) AS o",
        "x32 + CAST(1 AS INT) AS o",
        "abs(x32) AS o",
    ] {
        let sql = format!("SELECT {expr} FROM input");
        let tpl =
            super::NativeExprTemplate::from_query(&parse_select_query(&sql).unwrap()).unwrap();
        let bound = super::bind_template(&tpl, &ov_record.schema(), None).unwrap();
        assert!(
            super::eval_unfiltered_chunk(&bound, &ov_record, &(0..ov_record.num_rows())).is_err(),
            "{expr} native branchless path must detect overflow and fall back"
        );
        let op = ExpressionOperator::new("ov", "", vec![expr.into()], None, vec![]).unwrap();
        let rt = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
        let run =
            crate::RunContext::new(BTreeMap::new(), None, crate::CancellationToken::new()).unwrap();
        let res = op
            .process_validated_table(
                &BTreeMap::from([("input".into(), ov_batch.clone())]),
                &run,
                &rt,
            )
            .await;
        let df_res = rt
            .sql_ordered(
                &parse_select_query(&sql).unwrap(),
                &BTreeMap::from([("input".into(), ov_batch.clone())]),
                None,
            )
            .await;
        assert_eq!(res.is_ok(), df_res.is_ok(), "{expr} status mismatch");
        if let (Ok(actual), Ok(expected)) = (res, df_res) {
            assert_records_bit_equal(&actual["output"], &expected);
        }
    }
}

fn make_p9_s32_test_batch(rows: usize) -> (RecordBatch, Batch) {
    const PROB_PREFIX: &[Option<f64>] = &[
        None,
        Some(0.0),
        Some(1.0),
        Some(-0.1),
        Some(1.2),
        Some(f64::NAN),
        Some(0.0001),
        Some(0.02424),
        Some(0.02425),
        Some(0.5),
        Some(0.97575),
        Some(0.97576),
        Some(0.9999),
    ];
    let schema = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::UInt64, false),
        Field::new("i64_v", DataType::Int64, true),
        Field::new("unit", DataType::Float64, true),
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
        Field::new("low", DataType::Float64, false),
        Field::new("vol", DataType::Float64, false),
        Field::new("sym", DataType::Utf8, true),
    ]));
    let probs: Vec<Option<f64>> = (0..rows)
        .map(|i| {
            PROB_PREFIX.get(i).copied().unwrap_or_else(|| {
                Some(0.001 + (f64::from(u32::try_from(i % 997).unwrap()) / 998.0) * 0.998)
            })
        })
        .collect();
    let rec = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt64Array::from_iter_values(
                (0..rows).map(|i| u64::try_from(i).unwrap()),
            )) as ArrayRef,
            Arc::new(
                (0..rows)
                    .map(|i| (!i.is_multiple_of(19)).then(|| i64::try_from(i).unwrap() - 250))
                    .collect::<Int64Array>(),
            ),
            Arc::new(Float64Array::from(probs)),
            Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                105.0 + f64::from(u32::try_from(i % 17).unwrap()) * 0.5
            }))),
            Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                100.0 + f64::from(u32::try_from(i % 13).unwrap()) * 0.25
            }))),
            Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                95.0 + f64::from(u32::try_from(i % 11).unwrap()) * 0.25
            }))),
            Arc::new(Float64Array::from_iter_values(
                (0..rows).map(|i| 10.0 + f64::from(u32::try_from(i % 23).unwrap())),
            )),
            Arc::new(
                (0..rows)
                    .map(|i| (!i.is_multiple_of(7)).then(|| format!("S{}", i % 5)))
                    .collect::<StringArray>(),
            ),
        ],
    )
    .unwrap();
    let batch = Batch::table(vec![rec.clone()], BatchMetadata::default()).unwrap();
    (rec, batch)
}

#[tokio::test]
async fn p9_s32_modulo_norminv_utf8_and_single_lane_multi_output_simd() {
    let (rec, batch) = make_p9_s32_test_batch(512);

    // 1. Modulo filter & expression on UInt64 and Int64 (including negative values)
    for (select, filter) in [
        (
            vec!["seq".into(), "x AS value".into()],
            Some("seq % 4 = 0".to_owned()),
        ),
        (
            vec!["seq".into(), "i64_v % 5 AS rem".into()],
            Some("i64_v % 4 = -1".to_owned()),
        ),
    ] {
        let sql = format!(
            "SELECT {} FROM input WHERE {}",
            select.join(", "),
            filter.as_deref().unwrap()
        );
        let tpl =
            super::NativeExprTemplate::from_query(&parse_select_query(&sql).unwrap()).unwrap();
        assert!(
            super::bind_template(&tpl, &rec.schema(), None).is_some(),
            "native_batch must bind `{sql}`"
        );
        let actual = run_expression(select, filter, batch.clone(), 1).await;
        let expected = run_datafusion_reference(&sql, batch.clone()).await;
        assert_records_bit_equal(&actual, &expected);
    }

    // 2. Single-lane MultiOutput admission for P1 3-output formula (no shared computed subexpr)
    let p1_select = vec![
        "((y - low) - (x - y)) / (x - low) * vol AS flow".to_owned(),
        "(x + low + y) / 3.0 * vol AS typical".to_owned(),
        "(y * 2.0 + x + low) / 4.0 AS weighted".to_owned(),
    ];
    let p1_sql = format!("SELECT {} FROM input", p1_select.join(", "));
    let p1_tpl =
        super::NativeExprTemplate::from_query(&parse_select_query(&p1_sql).unwrap()).unwrap();
    let p1_bound = super::bind_template(&p1_tpl, &rec.schema(), None)
        .unwrap()
        .for_lanes(1);
    assert!(
        p1_bound.multi_output.is_some(),
        "1-lane multi-output must admit P1 3-output shared-input formula"
    );
    let actual_p1 = run_expression(p1_select, None, batch.clone(), 1).await;
    let expected_p1 = run_datafusion_reference(&p1_sql, batch.clone()).await;
    assert_records_bit_equal(&actual_p1, &expected_p1);

    // 3. Zero-alloc Utf8 CASE/COALESCE parity
    let utf8_select = vec![
        "CASE WHEN sym = 'S0' THEN 'ZERO' WHEN sym IS NULL THEN 'MISS' ELSE sym END AS tag"
            .to_owned(),
        "COALESCE(sym, 'FALLBACK') AS c_sym".to_owned(),
    ];
    let utf8_sql = format!("SELECT {} FROM input", utf8_select.join(", "));
    let actual_u = run_expression(utf8_select, None, batch.clone(), 1).await;
    let expected_u = run_datafusion_reference(&utf8_sql, batch.clone()).await;
    assert_records_bit_equal(&actual_u, &expected_u);

    // 4. Native Acklam norminv recognition & exact bit parity
    let norminv_sql = "SELECT CASE WHEN ((CAST(unit AS DOUBLE) > 0.0) AND (CAST(unit AS DOUBLE) < 1.0)) \
        THEN CASE WHEN (CAST(unit AS DOUBLE) < 0.02425) THEN \
            ((((((-0.007784894002430293 * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + -0.3223964580411365) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + -2.400758277161838) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + -2.549732539343734) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + 4.374664141464968) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + 2.938163982698783) / (((((0.007784695709041462 * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + 0.3224671290700398) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + 2.445134137142996) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + 3.754408661907416) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE)))) + 1.0)) \
        ELSE CASE WHEN (CAST(unit AS DOUBLE) > 0.97575) THEN \
            (-((((((-0.007784894002430293 * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + -0.3223964580411365) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + -2.400758277161838) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + -2.549732539343734) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + 4.374664141464968) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + 2.938163982698783) / (((((0.007784695709041462 * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + 0.3224671290700398) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + 2.445134137142996) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + 3.754408661907416) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE)))) + 1.0))) \
        ELSE (((((((-39.69683028665376 * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + 220.9460984245205) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + -275.9285104469687) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + 138.357751867269) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + -30.66479806614716) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + 2.506628277459239) * (CAST(unit AS DOUBLE) - 0.5)) / (((((((-54.47609879822406 * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + 161.5858368580409) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + -155.6989798598866) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + 66.80131188771972) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + -13.28068155288572) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)))) + 1.0)) END END \
        ELSE CAST(NULL AS DOUBLE) END AS z FROM input";
    let ni_tpl =
        super::NativeExprTemplate::from_query(&parse_select_query(norminv_sql).unwrap()).unwrap();
    let ni_bound = super::bind_template(&ni_tpl, &rec.schema(), None).unwrap();
    assert!(
        matches!(
            ni_bound.cols.first(),
            Some(super::ir::OutputCol::Float(super::ir::FloatExpr::NormInv(
                _
            )))
        ),
        "norminv Acklam CASE AST must bind to FloatExpr::NormInv, got {:?}",
        ni_bound.cols.first()
    );
    let actual_ni = run_expression(
        vec![
            norminv_sql
                .strip_prefix("SELECT ")
                .unwrap()
                .strip_suffix(" FROM input")
                .unwrap()
                .to_owned(),
        ],
        None,
        batch.clone(),
        1,
    )
    .await;
    let expected_ni = run_datafusion_reference(norminv_sql, batch).await;
    assert_records_bit_equal(&actual_ni, &expected_ni);
}

#[tokio::test]
async fn cast_typed_modulo_literals_bind_natively() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("sequence", DataType::UInt64, false),
        Field::new("signed", DataType::Int64, false),
        Field::new("price", DataType::Float64, false),
    ]));
    let n = 1024_usize;
    let rec = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(UInt64Array::from_iter_values((0..n).map(|i| i as u64))),
            Arc::new(Int64Array::from_iter_values(
                (0..n).map(|i| i64::try_from(i).unwrap() - 512),
            )),
            Arc::new(Float64Array::from_iter_values(
                (0..n).map(|i| 100.0 + f64::from(u32::try_from(i).unwrap()) * 0.25),
            )),
        ],
    )
    .unwrap();
    let batch = Batch::table(vec![rec.clone()], BatchMetadata::default()).unwrap();

    let u64_sql = "SELECT \"sequence\", \"price\" AS \"value\" FROM input WHERE ((\"sequence\" % CAST(4 AS BIGINT UNSIGNED)) = CAST(0 AS BIGINT UNSIGNED))";
    let u64_tpl =
        super::NativeExprTemplate::from_query(&parse_select_query(u64_sql).unwrap()).unwrap();
    assert!(
        super::bind_template(&u64_tpl, &schema, None).is_some(),
        "CAST(n AS BIGINT UNSIGNED) modulo filter must bind natively"
    );
    let actual_unsigned = run_expression(
        vec!["\"sequence\"".into(), "\"price\" AS \"value\"".into()],
        Some("((\"sequence\" % CAST(4 AS BIGINT UNSIGNED)) = CAST(0 AS BIGINT UNSIGNED))".into()),
        batch.clone(),
        1,
    )
    .await;
    let expected_unsigned = run_datafusion_reference(u64_sql, batch.clone()).await;
    assert_records_bit_equal(&actual_unsigned, &expected_unsigned);

    let i64_sql = "SELECT \"signed\", (\"signed\" % CAST(4 AS BIGINT)) AS \"rem\" FROM input WHERE ((\"signed\" % CAST(4 AS BIGINT)) = CAST(0 AS BIGINT))";
    let i64_tpl =
        super::NativeExprTemplate::from_query(&parse_select_query(i64_sql).unwrap()).unwrap();
    assert!(
        super::bind_template(&i64_tpl, &schema, None).is_some(),
        "CAST(n AS BIGINT) modulo filter/projection must bind natively"
    );
    let actual_signed = run_expression(
        vec![
            "\"signed\"".into(),
            "(\"signed\" % CAST(4 AS BIGINT)) AS \"rem\"".into(),
        ],
        Some("((\"signed\" % CAST(4 AS BIGINT)) = CAST(0 AS BIGINT))".into()),
        batch.clone(),
        1,
    )
    .await;
    let expected_signed = run_datafusion_reference(i64_sql, batch).await;
    assert_records_bit_equal(&actual_signed, &expected_signed);
}

#[tokio::test]
async fn native_fast_masked_filter_coalesces_sync_and_parallel_chunks() {
    let n = 40_960_usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("sequence", DataType::UInt64, false),
        Field::new("price", DataType::Float64, false),
    ]));
    let make_rec = |offset: usize, rows: usize| {
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(UInt64Array::from_iter_values(
                    (offset..offset + rows).map(|i| i as u64),
                )),
                Arc::new(Float64Array::from_iter_values(
                    (offset..offset + rows)
                        .map(|i| 100.0 + f64::from(u32::try_from(i).unwrap()) * 0.25),
                )),
            ],
        )
        .unwrap()
    };
    let batch = Batch::table(vec![make_rec(0, n)], BatchMetadata::default()).unwrap();
    let sql = "SELECT \"sequence\", \"price\" AS \"value\" FROM input WHERE ((\"sequence\" % CAST(4 AS BIGINT UNSIGNED)) = CAST(0 AS BIGINT UNSIGNED))";
    let tpl = super::NativeExprTemplate::from_query(&parse_select_query(sql).unwrap()).unwrap();
    let bound = Arc::new(tpl.try_bind_sync(&schema, None).unwrap());
    let sync_out = bound.try_execute_sync(&batch).unwrap().unwrap();
    assert_eq!(sync_out.table_payload().unwrap().batches().len(), 2);
    assert_eq!(sync_out.num_rows(), 10_240);
    let expected = run_datafusion_reference(sql, batch).await;
    assert_records_bit_equal(&sync_out, &expected);

    let multi = Batch::table(
        vec![make_rec(0, n), make_rec(n, n)],
        BatchMetadata::default(),
    )
    .unwrap();
    let par_out = bound
        .try_execute_parallel_async(&multi, 2)
        .await
        .unwrap()
        .unwrap();
    assert!(par_out.table_payload().unwrap().batches().len() <= 4);
    assert_eq!(par_out.num_rows(), 20_480);
    let expected_multi = run_datafusion_reference(sql, multi).await;
    assert_records_bit_equal(&par_out, &expected_multi);
}
