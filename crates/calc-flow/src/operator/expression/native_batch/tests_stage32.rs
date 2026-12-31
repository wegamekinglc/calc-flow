use std::{collections::BTreeMap, sync::Arc};

use datafusion::arrow::{
    array::{
        Array, ArrayRef, Date32Array, Date64Array, Float32Array, Float64Array, Int32Array,
        Int64Array, StringArray, TimestampMicrosecondArray, TimestampMillisecondArray,
        TimestampNanosecondArray, TimestampSecondArray, UInt32Array, UInt64Array,
    },
    compute::concat_batches,
    datatypes::{DataType, Field, Schema, TimeUnit},
    record_batch::RecordBatch,
};

use super::{
    eval::{FastMaskedFilter, try_eval_fast_masked_filter, try_eval_fast_masked_filter_group},
    ir::{BinArith, BoolExpr, CmpOp, FloatExpr, UIntArith, UIntExpr},
};
use crate::{
    Batch, BatchMetadata, DataFusionConfig, DataFusionParallelismMode, DataFusionRuntime,
    ExecutionOptions, ExpressionOperator, PipelineBuilder, UdfRegistry,
    expression::parse_select_query,
};

fn build_rich_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("seq", DataType::UInt64, false),
        Field::new("u64_n", DataType::UInt64, true),
        Field::new("u64_div", DataType::UInt64, false),
        Field::new("i64_v", DataType::Int64, true),
        Field::new("i32_v", DataType::Int32, true),
        Field::new("u32_v", DataType::UInt32, true),
        Field::new("f64_v", DataType::Float64, true),
        Field::new("f32_v", DataType::Float32, true),
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
        Field::new("low", DataType::Float64, false),
        Field::new("vol", DataType::Float64, false),
        Field::new("unit", DataType::Float64, false),
        Field::new("sym", DataType::Utf8, true),
        Field::new("ts_s", DataType::Timestamp(TimeUnit::Second, None), true),
        Field::new(
            "ts_ms",
            DataType::Timestamp(TimeUnit::Millisecond, None),
            true,
        ),
        Field::new(
            "ts_us",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        ),
        Field::new(
            "ts_ns",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            true,
        ),
        Field::new("d32", DataType::Date32, true),
        Field::new("d64", DataType::Date64, true),
    ]))
}

fn build_rich_numeric_cols(rows: usize) -> Vec<ArrayRef> {
    vec![
        Arc::new(UInt64Array::from_iter_values(
            (0..rows).map(|i| u64::try_from(i).unwrap()),
        )) as ArrayRef,
        Arc::new(
            (0..rows)
                .map(|i| (!i.is_multiple_of(13)).then(|| u64::try_from(i * 3 + 1).unwrap()))
                .collect::<UInt64Array>(),
        ),
        Arc::new(UInt64Array::from_iter_values(
            (0..rows).map(|i| u64::try_from((i % 5) + 2).unwrap()),
        )),
        Arc::new(
            (0..rows)
                .map(|i| (!i.is_multiple_of(17)).then(|| i64::try_from(i).unwrap() - 150))
                .collect::<Int64Array>(),
        ),
        Arc::new(
            (0..rows)
                .map(|i| (!i.is_multiple_of(19)).then(|| i32::try_from(i % 40).unwrap() - 20))
                .collect::<Int32Array>(),
        ),
        Arc::new(
            (0..rows)
                .map(|i| (!i.is_multiple_of(23)).then(|| u32::try_from(i % 30).unwrap()))
                .collect::<UInt32Array>(),
        ),
        Arc::new(
            (0..rows)
                .map(|i| {
                    (!i.is_multiple_of(11))
                        .then(|| f64::from(u32::try_from(i % 25).unwrap()) * 0.5 + 1.0)
                })
                .collect::<Float64Array>(),
        ),
        Arc::new(
            (0..rows)
                .map(|i| {
                    (!i.is_multiple_of(11))
                        .then(|| f32::from(u16::try_from(i % 25).unwrap()) * 0.5_f32 + 1.0_f32)
                })
                .collect::<Float32Array>(),
        ),
    ]
}

fn build_rich_extra_cols(rows: usize) -> Vec<ArrayRef> {
    vec![
        Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
            105.0 + f64::from(u32::try_from(i % 17).unwrap()) * 0.5
        }))) as ArrayRef,
        Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
            100.0 + f64::from(u32::try_from(i % 13).unwrap()) * 0.25
        }))),
        Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
            95.0 + f64::from(u32::try_from(i % 11).unwrap()) * 0.25
        }))),
        Arc::new(Float64Array::from_iter_values(
            (0..rows).map(|i| 10.0 + f64::from(u32::try_from(i % 23).unwrap())),
        )),
        Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
            if i == 0 {
                0.0
            } else if i == 1 {
                1.0
            } else {
                0.002 + (f64::from(u32::try_from(i % 251).unwrap()) / 252.0) * 0.996
            }
        }))),
        Arc::new(
            (0..rows)
                .map(|i| (!i.is_multiple_of(9)).then(|| format!("S{}", i % 8)))
                .collect::<StringArray>(),
        ),
        Arc::new(
            (0..rows)
                .map(|i| (!i.is_multiple_of(29)).then(|| i64::try_from(i).unwrap() * 10))
                .collect::<TimestampSecondArray>(),
        ),
        Arc::new(
            (0..rows)
                .map(|i| (!i.is_multiple_of(29)).then(|| i64::try_from(i).unwrap() * 10_000))
                .collect::<TimestampMillisecondArray>(),
        ),
        Arc::new(
            (0..rows)
                .map(|i| (!i.is_multiple_of(29)).then(|| i64::try_from(i).unwrap() * 10_000_000))
                .collect::<TimestampMicrosecondArray>(),
        ),
        Arc::new(
            (0..rows)
                .map(|i| {
                    (!i.is_multiple_of(29)).then(|| i64::try_from(i).unwrap() * 10_000_000_000)
                })
                .collect::<TimestampNanosecondArray>(),
        ),
        Arc::new(
            (0..rows)
                .map(|i| (!i.is_multiple_of(29)).then(|| i32::try_from(19_000 + i % 100).unwrap()))
                .collect::<Date32Array>(),
        ),
        Arc::new(
            (0..rows)
                .map(|i| {
                    (!i.is_multiple_of(29))
                        .then(|| i64::try_from(19_000 + i % 100).unwrap() * 86_400_000)
                })
                .collect::<Date64Array>(),
        ),
    ]
}

fn build_rich_batch(rows: usize) -> (RecordBatch, Batch) {
    let mut cols = build_rich_numeric_cols(rows);
    cols.extend(build_rich_extra_cols(rows));
    let rec = RecordBatch::try_new(build_rich_schema(), cols).unwrap();
    let batch = Batch::table(vec![rec.clone()], BatchMetadata::default()).unwrap();
    (rec, batch)
}

fn concat_batch(batch: &Batch) -> RecordBatch {
    let payload = batch.table_payload().unwrap();
    concat_batches(payload.schema(), payload.batches()).unwrap()
}

fn assert_records_equal(actual: &RecordBatch, expected: &RecordBatch) {
    assert_eq!(actual.num_rows(), expected.num_rows());
    assert_eq!(actual.num_columns(), expected.num_columns());
    for c in 0..actual.num_columns() {
        assert_eq!(
            actual.column(c).as_ref(),
            expected.column(c).as_ref(),
            "mismatch on column {c} ({})",
            expected.schema().field(c).name()
        );
    }
}

async fn run_df_sql(sql: &str, batch: &Batch, allow_native: bool) -> RecordBatch {
    let cfg = DataFusionConfig {
        target_partitions: 1,
        parallelism_mode: DataFusionParallelismMode::Fixed,
        min_rows_per_partition: 1,
        enable_rolling_rewrite: allow_native,
        ..DataFusionConfig::default()
    };
    let runtime = DataFusionRuntime::with_batch_templates(cfg, Arc::default(), allow_native)
        .expect("runtime");
    let tables = BTreeMap::from([("input".to_owned(), batch.clone())]);
    let out = runtime.sql(sql, &tables, None).await.unwrap();
    concat_batch(&out)
}

async fn run_expr_op(select: Vec<String>, filter: Option<String>, batch: &Batch) -> RecordBatch {
    let udfs = UdfRegistry::new().snapshot();
    let cfg = DataFusionConfig {
        target_partitions: 1,
        parallelism_mode: DataFusionParallelismMode::Fixed,
        min_rows_per_partition: 1,
        ..DataFusionConfig::default()
    };
    let op = ExpressionOperator::new("expr", "", select, filter, vec![]).unwrap();
    let plan = PipelineBuilder::new("p9-s32-cov")
        .unwrap()
        .with_datafusion_config(cfg)
        .add_node("expr", Box::new(op))
        .unwrap()
        .compile_batch(&udfs)
        .unwrap();
    let in_key = plan.external_inputs().keys().next().unwrap().clone();
    let out_key = plan.external_outputs().keys().next().unwrap().clone();
    let res = plan
        .execute(
            BTreeMap::from([(in_key, batch.clone())]),
            ExecutionOptions::default(),
        )
        .await
        .unwrap();
    concat_batch(&res.outputs[&out_key])
}

async fn assert_sql_and_expr_parity(select: &[&str], filter: Option<&str>, batch: &Batch) {
    let sql = match filter {
        Some(f) => format!("SELECT {} FROM input WHERE {f}", select.join(", ")),
        None => format!("SELECT {} FROM input", select.join(", ")),
    };
    let expected = run_df_sql(&sql, batch, false).await;
    let native_sql = run_df_sql(&sql, batch, true).await;
    assert_records_equal(&native_sql, &expected);
    let expr_out = run_expr_op(
        select.iter().map(|s| (*s).to_owned()).collect(),
        filter.map(str::to_owned),
        batch,
    )
    .await;
    assert_records_equal(&expr_out, &expected);
}

fn build_masked_filter_record(n: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::UInt64, false),
        Field::new("i64_col", DataType::Int64, false),
        Field::new("f64_col", DataType::Float64, false),
        Field::new("sym", DataType::Utf8, false),
        Field::new("seq_null", DataType::UInt64, true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(UInt64Array::from_iter_values(
                (0..n).map(|i| u64::try_from(i).unwrap()),
            )) as ArrayRef,
            Arc::new(Int64Array::from_iter_values(
                (0..n).map(|i| i64::try_from(i).unwrap() * 2 - 50),
            )),
            Arc::new(Float64Array::from_iter_values(
                (0..n).map(|i| f64::from(u32::try_from(i).unwrap()) * 0.5),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| format!("S{i}")),
            )),
            Arc::new(
                (0..n)
                    .map(|i| (i != 5).then(|| u64::try_from(i).unwrap()))
                    .collect::<UInt64Array>(),
            ),
        ],
    )
    .unwrap()
}

fn bitand_eq_pred(col: usize, mask: u64, expected: u64) -> BoolExpr {
    BoolExpr::CmpU64 {
        op: CmpOp::Eq,
        left: Box::new(UIntExpr::Binary {
            op: UIntArith::BitAnd,
            left: Box::new(UIntExpr::Col(col)),
            right: Box::new(UIntExpr::Lit(mask)),
        }),
        right: Box::new(UIntExpr::Lit(expected)),
    }
}

#[test]
fn p9_s32_fast_masked_filter_group_strides_irregular_and_fallbacks() {
    let n = 300_usize; // not divisible by 64 -> covers tail checking too
    let rec = build_masked_filter_record(n);
    let batches = [rec.clone(), rec.clone()];
    let slices = vec![(0_usize, 0..n), (1_usize, 0..n)];

    for (div, rem) in [(2_u64, 0_u64), (4, 1), (8, 3), (16, 5)] {
        let pred = BoolExpr::CmpU64 {
            op: CmpOp::Eq,
            left: Box::new(UIntExpr::Binary {
                op: UIntArith::Rem,
                left: Box::new(UIntExpr::Col(0)),
                right: Box::new(UIntExpr::Lit(div)),
            }),
            right: Box::new(UIntExpr::Lit(rem)),
        };
        let FastMaskedFilter::Matched(single) =
            try_eval_fast_masked_filter(&pred, &[0, 1, 2], &rec, &(0..n))
        else {
            panic!("expected strided match for div={div}");
        };
        let expected_len = (0..n)
            .filter(|i| (u64::try_from(*i).unwrap() % div) == rem)
            .count();
        assert_eq!(single[0].len(), expected_len);
        let FastMaskedFilter::Matched(grouped) =
            try_eval_fast_masked_filter_group(&pred, &[0, 1, 2], &batches, &slices)
        else {
            panic!("expected grouped strided match for div={div}");
        };
        assert_eq!(grouped[0].len(), expected_len * 2);
    }

    let irreg_rec = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("k", DataType::UInt64, false),
            Field::new("v", DataType::Float64, false),
        ])),
        vec![
            Arc::new(UInt64Array::from_iter_values(
                (0..n).map(|i| u64::try_from((i * i + i / 3) % 17).unwrap()),
            )) as ArrayRef,
            Arc::new(Float64Array::from_iter_values(
                (0..n).map(|i| f64::from(u32::try_from(i).unwrap())),
            )),
        ],
    )
    .unwrap();
    let bitand_pred = bitand_eq_pred(0, 3, 2);
    assert!(matches!(
        try_eval_fast_masked_filter(&bitand_pred, &[0, 1], &irreg_rec, &(0..n)),
        FastMaskedFilter::Matched(_)
    ));
    assert!(matches!(
        try_eval_fast_masked_filter_group(&bitand_pred, &[0, 1], &[irreg_rec], &[(0, 0..n)]),
        FastMaskedFilter::Matched(_)
    ));

    let empty_pred = bitand_eq_pred(0, 3, 9);
    assert!(matches!(
        try_eval_fast_masked_filter(&empty_pred, &[0], &rec, &(0..n)),
        FastMaskedFilter::Empty
    ));
    assert!(matches!(
        try_eval_fast_masked_filter_group(&empty_pred, &[0], &batches, &slices),
        FastMaskedFilter::Empty
    ));
    assert!(matches!(
        try_eval_fast_masked_filter(&bitand_pred, &[0, 3], &rec, &(0..n)),
        FastMaskedFilter::Unsupported
    ));
    assert!(matches!(
        try_eval_fast_masked_filter_group(&bitand_pred, &[0, 3], &batches, &slices),
        FastMaskedFilter::Unsupported
    ));
    assert!(matches!(
        try_eval_fast_masked_filter_group(&bitand_pred, &[0, 4], &batches, &slices),
        FastMaskedFilter::Unsupported
    ));
}

#[tokio::test]
async fn p9_s32_compound_modulo_temporal_and_typed_projections() {
    let (_rec, batch) = build_rich_batch(320);

    // 1. UInt64 & Int64 & Int32 modulo, BitAnd, CASE, COALESCE (slice + filtered selected).
    assert_sql_and_expr_parity(
        &[
            "seq % 3 AS u_rem3",
            "seq % 4 AS u_rem4",
            "u64_n % 5 AS un_rem5",
            "u64_n % 4 AS un_rem4",
            "seq % u64_div AS u_col_rem",
            "i64_v % 4 AS i_rem4",
            "i64_v % 5 AS i_rem5",
            "i32_v % 3 AS i32_rem3",
            "CASE WHEN i64_v > 0 THEN i64_v ELSE -1 END AS i_case",
            "COALESCE(i64_v, 0) AS i_coal",
            "CASE WHEN sym = 'S0' THEN 'HIT' ELSE COALESCE(sym, 'NONE') END AS u_case",
        ],
        Some("seq % 5 != 0 AND i64_v % 4 != -1 AND i64_v % 3 != 0"),
        &batch,
    )
    .await;

    // 2. Compound AND filter exercising all LeafPred variants (fill + and_leaf_flags).
    assert_sql_and_expr_parity(
        &[
            "seq",
            "x + y AS s",
            "CAST(i32_v AS BIGINT) + CAST(u32_v AS BIGINT) AS widened",
            "ABS(i64_v) AS abs_i",
            "-i64_v AS neg_i",
            "f32_v * 2.0 AS f32_scaled",
            "f64_v > 2.0 AS b_flag",
        ],
        Some(
            "f64_v > 1.5 AND f32_v < 20.0 AND i64_v >= -100 AND i32_v > -15 \
             AND seq >= 10 AND seq % 4 != 3 AND seq % 3 != 2 \
             AND i64_v % 4 != 1 AND i64_v % 5 != 2 AND sym IS NOT NULL \
             AND sym IN ('S0', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6')",
        ),
        &batch,
    )
    .await;

    // 3. Temporal comparisons across Timestamp(s/ms/us/ns), Date32, Date64 + nullable CmpInt/I32/U64.
    assert_sql_and_expr_parity(
        &["seq", "ts_s", "ts_ms", "ts_us", "ts_ns", "d32", "d64"],
        Some(
            "ts_s >= CAST('1970-01-01 00:05:00' AS TIMESTAMP) \
             AND d32 >= DATE '2022-01-15' AND i32_v < 10 AND u64_n > 20",
        ),
        &batch,
    )
    .await;

    // Also cover linear Utf8In (< 6 items) and reversed literal modulo comparison.
    assert_sql_and_expr_parity(
        &["seq", "sym"],
        Some("0 = seq % 2 AND sym IN ('S0', 'S1')"),
        &batch,
    )
    .await;
}

#[tokio::test]
async fn p9_s32_two_input_scales_static_simd_and_general_multi_output_tails() {
    // 150 rows is not a multiple of WIDTH (64), exercising both full tiles and tail loops.
    let (rec, batch) = build_rich_batch(150);

    // 1. TwoInputScales static SIMD kernel (4 outputs over shared x, y).
    let scales_select = [
        "x / y * 100.0 AS s_mul",
        "x + y / 2.0 AS s_add",
        "x - y / 4.0 AS s_sub",
        "x / (y + 1.0) AS s_div",
    ];
    let scales_sql = format!("SELECT {} FROM input", scales_select.join(", "));
    let tpl =
        super::NativeExprTemplate::from_query(&parse_select_query(&scales_sql).unwrap()).unwrap();
    let bound = super::bind_template(&tpl, &rec.schema(), None)
        .unwrap()
        .for_lanes(1);
    assert!(
        bound.multi_output.is_some(),
        "TwoInputScales 4-output kernel must admit on 1 lane"
    );
    assert_sql_and_expr_parity(&scales_select, None, &batch).await;

    // 2. General tiled multi-output (non-static) with Lit-left, Lit-right, Temp+Temp, ScaledProduct.
    let general_select = [
        "(x * y) / 100.0 + (x - low) AS g1",
        "(x * y) / 100.0 - (x - low) AS g2",
        "10.0 / ((x - low) + 1.0) + (x + low) * 0.5 AS g3",
        "((x + low) * 0.5) * ((x - low) + 1.0) AS g4",
    ];
    assert_sql_and_expr_parity(&general_select, None, &batch).await;
}

#[tokio::test]
async fn p9_s32_norminv_filtered_nonnull_dynamic_and_structural_rejections() {
    let (_rec, batch) = build_rich_batch(200);
    let norminv_expr = "CASE WHEN ((CAST(unit AS DOUBLE) > 0.0) AND (CAST(unit AS DOUBLE) < 1.0)) \
        THEN CASE WHEN (CAST(unit AS DOUBLE) < 0.02425) THEN \
            ((((((-0.007784894002430293 * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + -0.3223964580411365) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + -2.400758277161838) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + -2.549732539343734) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + 4.374664141464968) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + 2.938163982698783) / (((((0.007784695709041462 * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + 0.3224671290700398) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + 2.445134137142996) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE))) + 3.754408661907416) * SQRT(-2.0 * LN(CAST(unit AS DOUBLE)))) + 1.0)) \
        ELSE CASE WHEN (CAST(unit AS DOUBLE) > 0.97575) THEN \
            (-((((((-0.007784894002430293 * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + -0.3223964580411365) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + -2.400758277161838) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + -2.549732539343734) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + 4.374664141464968) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + 2.938163982698783) / (((((0.007784695709041462 * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + 0.3224671290700398) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + 2.445134137142996) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE))) + 3.754408661907416) * SQRT(-2.0 * LN(1.0 - CAST(unit AS DOUBLE)))) + 1.0))) \
        ELSE (((((((-39.69683028665376 * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + 220.9460984245205) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + -275.9285104469687) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + 138.357751867269) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + -30.66479806614716) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + 2.506628277459239) * (CAST(unit AS DOUBLE) - 0.5)) / (((((((-54.47609879822406 * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + 161.5858368580409) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + -155.6989798598866) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + 66.80131188771972) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)) + -13.28068155288572) * ((CAST(unit AS DOUBLE) - 0.5) * (CAST(unit AS DOUBLE) - 0.5)))) + 1.0)) END END \
        ELSE CAST(NULL AS DOUBLE) END AS z";
    // Non-null column with out-of-range values (0.0, 1.0) + WHERE filter (eval_norminv_sel) + dynamic Power/CastF32Expr.
    assert_sql_and_expr_parity(
        &[
            norminv_expr,
            "POWER(COALESCE(f64_v, 2.0), 2.0) AS p2",
            "CAST(f32_v + 1.0 AS DOUBLE) AS cf32",
        ],
        Some("seq % 2 = 0"),
        &batch,
    )
    .await;
    assert_sql_and_expr_parity(&[norminv_expr], None, &batch).await;

    // Structural rejection checks for try_match_norminv (mismatched AST must not fold).
    assert!(super::eval::norminv::try_match_norminv(&[], None).is_none());
    let dummy_cond = BoolExpr::Lit(Some(true));
    let dummy_val = FloatExpr::Binary {
        op: BinArith::Add,
        left: Box::new(FloatExpr::Col(0)),
        right: Box::new(FloatExpr::Lit(1.0)),
    };
    assert!(
        super::eval::norminv::try_match_norminv(
            &[(dummy_cond.clone(), dummy_val.clone())],
            Some(&FloatExpr::Lit(0.0))
        )
        .is_none()
    );
    assert!(super::eval::norminv::try_match_norminv(&[(dummy_cond, dummy_val)], None).is_none());
}

#[tokio::test]
async fn p11_s41_native_batch_binds_composite_rolling_predicates() {
    use datafusion::arrow::array::{BooleanArray, Float64Array, Int64Array, UInt64Array};
    let schema = Arc::new(Schema::new(vec![
        Field::new("signed", DataType::Float64, true),
        Field::new("flag", DataType::Boolean, true),
        Field::new("roll_sum", DataType::Int64, true),
        Field::new("roll_count", DataType::UInt64, false),
    ]));
    let record = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Float64Array::from(vec![
                Some(-2.5),
                Some(0.0),
                Some(3.5),
                Some(f64::NAN),
                None,
                Some(1.25),
            ])),
            Arc::new(BooleanArray::from(vec![
                Some(true),
                Some(false),
                None,
                Some(true),
                Some(false),
                Some(true),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(0),
                Some(1),
                Some(2),
                None,
                Some(4),
                Some(5),
            ])),
            Arc::new(UInt64Array::from(vec![0, 1, 3, 2, 4, 5])),
        ],
    )
    .unwrap();
    let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();

    let count_pos = r#"(CASE WHEN ((CAST("signed" AS DOUBLE) = CAST("signed" AS DOUBLE)) AND (NOT isnan(CAST(CAST("signed" AS DOUBLE) AS DOUBLE)))) THEN CAST((CAST("signed" AS DOUBLE) > 0.0) AS BIGINT) ELSE CAST(NULL AS BIGINT) END) AS cp"#;
    let bool_ind = r#"CAST((CASE WHEN isnan(CAST("flag" AS DOUBLE)) THEN CAST(NULL AS BOOLEAN) ELSE CAST("flag" AS BOOLEAN) END) AS BIGINT) AS bi"#;
    let all_true_post = r#"(CAST("roll_sum" AS BIGINT UNSIGNED) = "roll_count") AS at_out"#;

    let sql = format!("SELECT {count_pos}, {bool_ind}, {all_true_post} FROM input");
    let tpl = super::NativeExprTemplate::from_query(&parse_select_query(&sql).unwrap()).unwrap();
    let bound = super::bind_template(&tpl, &schema, None);
    assert!(
        bound.is_some(),
        "composite rolling pre/post expressions must bind natively without DataFusion fallback"
    );
    assert_sql_and_expr_parity(&[count_pos, bool_ind, all_true_post], None, &batch).await;
    assert_sql_and_expr_parity(
        &[count_pos, bool_ind, all_true_post],
        Some("roll_count >= 1"),
        &batch,
    )
    .await;
}

#[tokio::test]
async fn p11_s41_native_batch_fuses_composite_rolling_cases() {
    use datafusion::arrow::array::{BooleanArray, Float64Array, Int64Array};
    let schema = Arc::new(Schema::new(vec![
        Field::new("signed", DataType::Float64, true),
        Field::new("flag", DataType::Boolean, true),
        Field::new("roll_cnt", DataType::Int64, true),
        Field::new("roll_sum", DataType::Float64, true),
    ]));
    let record = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Float64Array::from(vec![
                Some(-2.5),
                Some(-0.0),
                Some(0.0),
                Some(3.5),
                Some(f64::NAN),
                None,
                Some(f64::INFINITY),
                Some(f64::NEG_INFINITY),
            ])),
            Arc::new(BooleanArray::from(vec![
                Some(true),
                Some(false),
                None,
                Some(true),
                Some(false),
                None,
                Some(true),
                Some(false),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(0),
                Some(1),
                Some(3),
                None,
                Some(-2),
                Some(4),
                Some(2),
                Some(0),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(0.0),
                Some(2.5),
                Some(9.0),
                Some(5.0),
                Some(1.0),
                None,
                Some(7.0),
                None,
            ])),
        ],
    )
    .unwrap();
    let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();

    let count_pos = r#"(CASE WHEN ((CAST("signed" AS DOUBLE) = CAST("signed" AS DOUBLE)) AND (NOT isnan(CAST(CAST("signed" AS DOUBLE) AS DOUBLE)))) THEN CAST((CAST("signed" AS DOUBLE) > 0.0) AS BIGINT) ELSE CAST(NULL AS BIGINT) END) AS cp"#;
    let pos_val = r#"(CASE WHEN ((CAST("signed" AS DOUBLE) = CAST("signed" AS DOUBLE)) AND (NOT isnan(CAST(CAST("signed" AS DOUBLE) AS DOUBLE)))) THEN (CASE WHEN (CAST("signed" AS DOUBLE) > 0.0) THEN CAST("signed" AS DOUBLE) ELSE 0.0 END) ELSE CAST(NULL AS DOUBLE) END) AS pv"#;
    let mean_post = r#"(CASE WHEN ("roll_cnt" > 0) THEN ("roll_sum" / CAST("roll_cnt" AS DOUBLE)) ELSE (CASE WHEN ("roll_cnt" = "roll_cnt") THEN 0.0 ELSE CAST(NULL AS DOUBLE) END) END) AS mp"#;
    let bool_ind = r#"CAST((CASE WHEN isnan(CAST("flag" AS DOUBLE)) THEN CAST(NULL AS BOOLEAN) ELSE CAST("flag" AS BOOLEAN) END) AS BIGINT) AS bi"#;

    let sql = format!("SELECT {bool_ind}, {count_pos}, {pos_val}, {mean_post} FROM input");
    let tpl = super::NativeExprTemplate::from_query(&parse_select_query(&sql).unwrap()).unwrap();
    let bound = super::bind_template(&tpl, &schema, None).expect("composite cases must bind");
    assert!(
        matches!(
            &bound.cols[0],
            super::OutputCol::Int(super::ir::IntExpr::CastBoolExpr(inner))
                if matches!(inner.as_ref(), BoolExpr::Col(1))
        ),
        "redundant isnan(CAST(bool AS DOUBLE)) guard must simplify directly to BoolExpr::Col, got {:?}",
        bound.cols[0]
    );
    assert_sql_and_expr_parity(&[bool_ind, count_pos, pos_val, mean_post], None, &batch).await;
}
