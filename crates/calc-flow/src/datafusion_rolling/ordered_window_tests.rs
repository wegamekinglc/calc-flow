use std::{collections::BTreeMap, sync::Arc};

use datafusion::arrow::{
    array::{Array, ArrayRef, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
    compute::concat_batches,
    datatypes::{DataType, Field, Schema, TimeUnit},
    record_batch::RecordBatch,
};

use crate::{Batch, BatchMetadata, DataFusionConfig, DataFusionRuntime};

const CS_MEAN_SQL: &str =
    "SELECT sequence, AVG(price) OVER (PARTITION BY event_time) AS value FROM input";

const SMA20_SQL: &str = "SELECT event_time, sequence, symbol, price, \
    CASE WHEN COUNT(price) OVER slow = 20 THEN AVG(price) OVER slow END AS value \
    FROM input WINDOW slow AS (PARTITION BY symbol ORDER BY event_time, sequence \
    ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)";

const DUAL_SMA_SQL: &str = "SELECT event_time, sequence, symbol, price, \
    CASE WHEN COUNT(price) OVER slow = 20 \
    THEN AVG(price) OVER fast - AVG(price) OVER slow END AS value \
    FROM input WINDOW slow AS (PARTITION BY symbol ORDER BY event_time, sequence \
    ROWS BETWEEN 19 PRECEDING AND CURRENT ROW), \
    fast AS (PARTITION BY symbol ORDER BY event_time, sequence \
    ROWS BETWEEN 4 PRECEDING AND CURRENT ROW)";

const CUMULATIVE_SQL: &str = "SELECT sequence, AVG(price) OVER (PARTITION BY symbol \
    ORDER BY event_time, sequence ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) \
    AS value FROM input";

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
            false,
        ),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("price", DataType::Float64, true),
    ]))
}

fn make_batch(rows: &[(i64, u64, &str, Option<f64>)], chunk: usize) -> Batch {
    let record = RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from_iter_values(rows.iter().map(|r| r.0))
                    .with_timezone("UTC"),
            ) as ArrayRef,
            Arc::new(UInt64Array::from_iter_values(rows.iter().map(|r| r.1))),
            Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.2))),
            Arc::new(rows.iter().map(|r| r.3).collect::<Float64Array>()),
        ],
    )
    .unwrap();
    let chunks = (0..record.num_rows())
        .step_by(chunk)
        .map(|start| record.slice(start, chunk.min(record.num_rows() - start)))
        .collect();
    Batch::table(chunks, BatchMetadata::default()).unwrap()
}

fn periodic_batch(rows: usize, entities: usize, chunk: usize) -> Batch {
    let symbols: Vec<String> = (0..entities).map(|i| format!("S{i:03}")).collect();
    let times = TimestampMicrosecondArray::from_iter_values(
        (0..rows).map(|i| i64::try_from(i / entities * 1_000_000).unwrap()),
    )
    .with_timezone("UTC");
    let seqs = UInt64Array::from_iter_values((0..rows).map(|i| u64::try_from(i).unwrap()));
    let keys = StringArray::from_iter_values((0..rows).map(|i| symbols[i % entities].as_str()));
    let prices = Float64Array::from_iter_values((0..rows).map(|i| {
        let a = f64::from(u32::try_from(i % 257).unwrap()) * 0.125;
        let b = f64::from(u32::try_from(i % entities).unwrap()) * 0.125;
        100.0 + a + b
    }));
    let record = RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(times) as ArrayRef,
            Arc::new(seqs),
            Arc::new(keys),
            Arc::new(prices),
        ],
    )
    .unwrap();
    let chunks = (0..rows)
        .step_by(chunk)
        .map(|start| record.slice(start, chunk.min(rows - start)))
        .collect();
    Batch::table(chunks, BatchMetadata::default()).unwrap()
}

async fn run_single(
    sql: &str,
    input: &Batch,
    partitions: usize,
    batch_size: usize,
    enable_rolling_rewrite: bool,
) -> (crate::DataFusionQueryMetric, RecordBatch) {
    let runtime = DataFusionRuntime::with_batch_templates(
        DataFusionConfig {
            batch_size,
            min_rows_per_partition: 1,
            target_partitions: partitions,
            enable_rolling_rewrite,
            ..DataFusionConfig::default()
        },
        Arc::default(),
        true,
    )
    .unwrap();
    let tables = BTreeMap::from([("input".to_owned(), input.clone())]);
    let output = runtime.sql(sql, &tables, None).await.unwrap();
    let payload = output.table_payload().unwrap();
    let combined = concat_batches(payload.schema(), payload.batches()).unwrap();
    (runtime.metrics().pop().unwrap(), combined)
}

fn sorted_by_sequence(batch: &RecordBatch) -> Vec<(u64, Option<u64>)> {
    let seq_idx = batch.schema().index_of("sequence").unwrap();
    let val_idx = batch.schema().index_of("value").unwrap();
    let seqs = batch
        .column(seq_idx)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    let vals = batch
        .column(val_idx)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let mut rows: Vec<(u64, Option<u64>)> = (0..batch.num_rows())
        .map(|i| {
            (
                seqs.value(i),
                (!vals.is_null(i)).then(|| vals.value(i).to_bits()),
            )
        })
        .collect();
    rows.sort_by_key(|(seq, _)| *seq);
    rows
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_cs_mean_matches_reference_across_split_runs_and_scales_parallel() {
    // Timestamp 1 spans 3 consecutive chunks (chunk = 2).
    let split = make_batch(
        &[
            (1, 0, "A", Some(1.25)),
            (1, 1, "B", Some(2.5)),
            (1, 2, "C", Some(3.75)),
            (1, 3, "D", Some(4.5)),
            (1, 4, "E", Some(5.0)),
            (2, 5, "A", Some(-0.0)),
            (2, 6, "B", Some(-0.0)),
            (3, 7, "A", Some(10.0)),
            (3, 8, "B", Some(20.0)),
            (3, 9, "C", Some(30.0)),
        ],
        2,
    );
    let (metric, actual) = run_single(CS_MEAN_SQL, &split, 4, 3, true).await;
    let (_, expected) = run_single(CS_MEAN_SQL, &split, 4, 3, false).await;
    assert!(
        metric.physical_plan.contains("CalcFlowOrderedCsMeanExec"),
        "{}",
        metric.physical_plan
    );
    assert_eq!(metric.rolling_rewritten_windows, 1);
    assert_eq!(metric.window_operator_count, 1);
    assert_eq!(metric.sort_operator_count, 0);
    assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));

    // Deterministic left-to-right summation across split chunks on non-associative floats.
    let cancel_a = make_batch(
        &[
            (1, 0, "A", Some(1e19)),
            (1, 1, "B", Some(1.0)),
            (1, 2, "C", Some(-1e19)),
            (1, 3, "D", Some(1.0)),
            (1, 4, "E", Some(2.0)),
        ],
        2,
    );
    let cancel_b = make_batch(
        &[
            (1, 0, "A", Some(1e19)),
            (1, 1, "B", Some(1.0)),
            (1, 2, "C", Some(-1e19)),
            (1, 3, "D", Some(1.0)),
            (1, 4, "E", Some(2.0)),
        ],
        5,
    );
    let (_, res_split) = run_single(CS_MEAN_SQL, &cancel_a, 4, 3, true).await;
    let (_, res_whole) = run_single(CS_MEAN_SQL, &cancel_b, 4, 3, true).await;
    assert_eq!(
        sorted_by_sequence(&res_split),
        sorted_by_sequence(&res_whole)
    );

    // Large parallel periodic workload.
    let large = periodic_batch(25_600, 64, 6_400);
    let (metric, actual) = run_single(CS_MEAN_SQL, &large, 4, 8192, true).await;
    let (_, expected) = run_single(CS_MEAN_SQL, &large, 4, 8192, false).await;
    assert!(
        metric.physical_plan.contains("CalcFlowOrderedCsMeanExec"),
        "{}",
        metric.physical_plan
    );
    assert!(
        metric.physical_plan.contains("parallelism=4"),
        "{}",
        metric.physical_plan
    );
    assert_eq!(metric.sort_operator_count, 0);
    assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));

    // Unsorted timestamps must fall back cleanly to DataFusion.
    let unsorted = make_batch(
        &[
            (2, 0, "A", Some(1.0)),
            (1, 1, "B", Some(2.0)),
            (2, 2, "C", Some(3.0)),
        ],
        3,
    );
    let (metric, actual) = run_single(CS_MEAN_SQL, &unsorted, 4, 8192, true).await;
    let (_, expected) = run_single(CS_MEAN_SQL, &unsorted, 4, 8192, false).await;
    assert!(!metric.physical_plan.contains("CalcFlowOrderedCsMeanExec"));
    assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_rolling_sma20_and_dual_sma_match_reference_and_scale_parallel() {
    for (sql, expected_windows) in [(SMA20_SQL, 2), (DUAL_SMA_SQL, 3)] {
        // Periodic with partial trailing tick (17_001 = 265 * 64 + 41).
        let partial = periodic_batch(17_001, 64, 6_400);
        let (metric, actual) = run_single(sql, &partial, 4, 8192, true).await;
        let (_, expected) = run_single(sql, &partial, 4, 8192, false).await;
        assert!(
            metric.physical_plan.contains("CalcFlowOrderedRollingExec"),
            "{}",
            metric.physical_plan
        );
        assert_eq!(metric.rolling_rewritten_windows, expected_windows);
        assert_eq!(metric.window_operator_count, 1);
        assert_eq!(metric.sort_operator_count, 0);
        assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));

        // Large parallel 4-lane periodic workload.
        let large = periodic_batch(25_600, 64, 6_400);
        let (metric, actual) = run_single(sql, &large, 4, 8192, true).await;
        let (_, expected) = run_single(sql, &large, 4, 8192, false).await;
        assert!(
            metric.physical_plan.contains("CalcFlowOrderedRollingExec"),
            "{}",
            metric.physical_plan
        );
        assert!(
            metric.physical_plan.contains("parallelism=4"),
            "{}",
            metric.physical_plan
        );
        assert_eq!(metric.sort_operator_count, 0);
        assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_average_periodic_scales_parallel_and_matches_reference() {
    let large = periodic_batch(25_600, 64, 6_400);
    let (metric, actual) = run_single(CUMULATIVE_SQL, &large, 4, 8192, true).await;
    let (_, expected) = run_single(CUMULATIVE_SQL, &large, 4, 8192, false).await;
    assert!(
        metric.physical_plan.contains("CalcFlowOrderedAvgExec"),
        "{}",
        metric.physical_plan
    );
    assert!(
        metric.physical_plan.contains("parallelism=4"),
        "{}",
        metric.physical_plan
    );
    assert_eq!(metric.rolling_rewritten_windows, 1);
    assert_eq!(metric.sort_operator_count, 0);
    assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_rolling_non_exact_floats_scale_entity_lanes_and_stay_bit_exact() {
    // Non-exact floats (0.1 + 1e19) run entity-lane parallel (parallelism=4) and stay bit-exact.
    let rows = 25_600_usize;
    let entities = 64_usize;
    let symbols: Vec<String> = (0..entities).map(|i| format!("S{i:03}")).collect();
    let non_exact_record = RecordBatch::try_new(
        schema(),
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
                if i % 1024 == 0 {
                    1e19
                } else if i % 1024 == 64 {
                    -1e19
                } else {
                    0.1 + f64::from(u32::try_from(i % 13).unwrap()) * 0.3
                }
            }))),
        ],
    )
    .unwrap();
    let non_exact = Batch::table(
        (0..rows)
            .step_by(6_400)
            .map(|s| non_exact_record.slice(s, 6_400.min(rows - s)))
            .collect(),
        BatchMetadata::default(),
    )
    .unwrap();
    for sql in [SMA20_SQL, DUAL_SMA_SQL, CUMULATIVE_SQL] {
        let (metric, actual) = run_single(sql, &non_exact, 4, 8192, true).await;
        let (serial_metric, serial) = run_single(sql, &non_exact, 1, 8192, true).await;
        let (_, expected) = run_single(sql, &non_exact, 1, 8192, false).await;
        assert!(serial_metric.physical_plan.contains("parallelism=1"));
        assert_eq!(sorted_by_sequence(&serial), sorted_by_sequence(&expected));
        assert!(
            metric.physical_plan.contains("parallelism=4"),
            "{}",
            metric.physical_plan
        );
        assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_rolling_handles_small_tail_indexed_layout_and_fallbacks() {
    // Small periodic batches (< window=20) exercise append_small_tail + unguarded & >= guards.
    let small_chunks = periodic_batch(320, 4, 12);
    let unguarded_diff = "SELECT event_time, sequence, symbol, price, \
        AVG(price) OVER fast - AVG(price) OVER slow AS value FROM input \
        WINDOW slow AS (PARTITION BY symbol ORDER BY event_time, sequence \
        ROWS BETWEEN 19 PRECEDING AND CURRENT ROW), \
        fast AS (PARTITION BY symbol ORDER BY event_time, sequence \
        ROWS BETWEEN 4 PRECEDING AND CURRENT ROW)";
    let gte_guard = "SELECT event_time, sequence, symbol, price, \
        CASE WHEN 10 <= COUNT(price) OVER slow THEN AVG(price) OVER slow END AS value \
        FROM input WINDOW slow AS (PARTITION BY symbol ORDER BY event_time, sequence \
        ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)";
    for sql in [SMA20_SQL, DUAL_SMA_SQL, unguarded_diff, gte_guard] {
        let (metric, actual) = run_single(sql, &small_chunks, 4, 17, true).await;
        let (_, expected) = run_single(sql, &small_chunks, 1, 17, false).await;
        assert!(metric.physical_plan.contains("CalcFlowOrderedRollingExec"));
        assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));
    }

    // Non-periodic entity sequence exercises Indexed layout with min_periods nulls.
    let irregular = make_batch(
        &(0..60_u64)
            .map(|i| {
                let sym = if i % 5 == 0 {
                    "A"
                } else if i % 3 == 0 {
                    "B"
                } else {
                    "C"
                };
                (
                    i64::try_from(i).unwrap(),
                    i,
                    sym,
                    Some(f64::from(u32::try_from(i).unwrap()) * 0.25),
                )
            })
            .collect::<Vec<_>>(),
        13,
    );
    for sql in [SMA20_SQL, DUAL_SMA_SQL] {
        let (metric, actual) = run_single(sql, &irregular, 4, 7, true).await;
        let (_, expected) = run_single(sql, &irregular, 1, 7, false).await;
        assert!(metric.physical_plan.contains("CalcFlowOrderedRollingExec"));
        assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));
    }

    // Nulls, NaN, and unsorted timestamps fall back cleanly.
    let with_null = make_batch(
        &[
            (1, 0, "A", None),
            (2, 1, "A", Some(1.0)),
            (3, 2, "A", Some(2.0)),
        ],
        3,
    );
    let with_nan = make_batch(
        &[
            (1, 0, "A", Some(f64::NAN)),
            (2, 1, "A", Some(1.0)),
            (3, 2, "A", Some(2.0)),
        ],
        3,
    );
    for bad in [&with_null, &with_nan] {
        for sql in [SMA20_SQL, DUAL_SMA_SQL, CS_MEAN_SQL] {
            let (metric, actual) = run_single(sql, bad, 4, 8192, true).await;
            let (_, expected) = run_single(sql, bad, 1, 8192, false).await;
            assert!(!metric.physical_plan.contains("CalcFlowOrdered"));
            assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));
        }
    }
}

fn int_key_batch(rows: usize, entities: usize, signed_key: bool) -> Batch {
    use datafusion::arrow::array::Int64Array;
    let key_type = if signed_key {
        DataType::Int64
    } else {
        DataType::UInt64
    };
    let s = Arc::new(Schema::new(vec![
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC"))),
            false,
        ),
        Field::new("sequence", DataType::Int64, false),
        Field::new("symbol", key_type, false),
        Field::new("price", DataType::Float64, false),
    ]));
    let times = TimestampMicrosecondArray::from_iter_values(
        (0..rows).map(|i| i64::try_from(i / entities * 1_000_000).unwrap()),
    )
    .with_timezone("UTC");
    let seqs = Int64Array::from_iter_values((0..rows).map(|i| i64::try_from(i).unwrap() - 10));
    let keys: ArrayRef = if signed_key {
        Arc::new(Int64Array::from_iter_values(
            (0..rows).map(|i| i64::try_from(i % entities).unwrap() - 4),
        ))
    } else {
        Arc::new(UInt64Array::from_iter_values(
            (0..rows).map(|i| u64::try_from(i % entities).unwrap() + 100),
        ))
    };
    let prices = Float64Array::from_iter_values((0..rows).map(|i| {
        if i % 17 == 0 {
            -0.0
        } else if i % 17 == 1 {
            0.0
        } else {
            f64::from(u32::try_from(i % 23).unwrap()) * 0.3 + 1.1
        }
    }));
    let rec = RecordBatch::try_new(
        s,
        vec![Arc::new(times), Arc::new(seqs), keys, Arc::new(prices)],
    )
    .unwrap();
    Batch::table(
        (0..rows)
            .step_by(4096)
            .map(|start| rec.slice(start, 4096.min(rows - start)))
            .collect(),
        BatchMetadata::default(),
    )
    .unwrap()
}

fn sorted_multi_cols(batch: &RecordBatch) -> Vec<(i64, Vec<Option<u64>>)> {
    use datafusion::arrow::array::Int64Array;
    let seq_idx = batch.schema().index_of("sequence").unwrap();
    let seqs: Vec<i64> = match batch.column(seq_idx).data_type() {
        DataType::UInt64 => batch
            .column(seq_idx)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values()
            .iter()
            .map(|&v| i64::try_from(v).unwrap())
            .collect(),
        DataType::Int64 => batch
            .column(seq_idx)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .to_vec(),
        other => panic!("unexpected seq type {other:?}"),
    };
    let mut rows = (0..batch.num_rows())
        .map(|r| {
            let vals = (0..batch.num_columns())
                .filter(|&c| c != seq_idx)
                .map(|c| {
                    let col = batch.column(c);
                    if col.is_null(r) {
                        return None;
                    }
                    match col.data_type() {
                        DataType::Float64 => Some(
                            col.as_any()
                                .downcast_ref::<Float64Array>()
                                .unwrap()
                                .value(r)
                                .to_bits(),
                        ),
                        DataType::Int64 => Some(
                            col.as_any()
                                .downcast_ref::<Int64Array>()
                                .unwrap()
                                .value(r)
                                .cast_unsigned(),
                        ),
                        _ => None,
                    }
                })
                .collect::<Vec<_>>();
            (seqs[r], vals)
        })
        .collect::<Vec<_>>();
    rows.sort_by_key(|(s, _)| *s);
    rows
}

const ARGMAX64_SQL: &str = "SELECT sequence, CAST(COUNT(*) OVER w - CAST(ARRAY_POSITION(ARRAY_AGG(price) OVER w, \
    MAX(price) OVER w) AS BIGINT) AS DOUBLE) AS value FROM input \
    WINDOW w AS (PARTITION BY symbol ORDER BY event_time, sequence \
    ROWS BETWEEN 63 PRECEDING AND CURRENT ROW)";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_arg_extrema_matches_datafusion_periodic_indexed_and_signed_zero() {
    let argmax64 = ARGMAX64_SQL;
    let argmax256 = argmax64.replace("63 PRECEDING", "255 PRECEDING");
    let argmin64 = argmax64.replace("MAX(price)", "MIN(price)");

    let signed_zero = make_batch(
        &[
            (1, 0, "A", Some(-0.0)),
            (2, 1, "A", Some(0.0)),
            (3, 2, "A", Some(0.0)),
            (4, 3, "A", Some(-0.0)),
            (5, 4, "A", Some(5.0)),
            (6, 5, "A", Some(5.0)),
        ],
        3,
    );
    for sql in [argmax64, argmin64.as_str()] {
        let (metric, actual) = run_single(sql, &signed_zero, 4, 8192, true).await;
        let (ref_m, expected) = run_single(sql, &signed_zero, 1, 8192, false).await;
        assert!(
            metric
                .physical_plan
                .contains("CalcFlowOrderedArgExtremaExec"),
            "{}",
            metric.physical_plan
        );
        assert!(
            !ref_m
                .physical_plan
                .contains("CalcFlowOrderedArgExtremaExec")
        );
        assert_eq!(metric.rolling_rewritten_windows, 1);
        assert_eq!(metric.window_operator_count, 1);
        assert_eq!(metric.sort_operator_count, 0);
        assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));
    }

    let large = periodic_batch(25_600, 32, 6_400);
    for sql in [argmax64, argmax256.as_str()] {
        let (metric, actual) = run_single(sql, &large, 4, 8192, true).await;
        let (_, expected) = run_single(sql, &large, 1, 8192, false).await;
        assert!(
            metric
                .physical_plan
                .contains("CalcFlowOrderedArgExtremaExec")
        );
        assert!(metric.physical_plan.contains("parallelism=4"));
        assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));
    }

    // Irregular indexed layout scaling with entity lanes.
    let irregular = make_batch(
        &(0..18_000_u64)
            .map(|i| {
                let sym = match i % 7 {
                    0 | 1 => "A",
                    2 | 3 => "B",
                    4 => "C",
                    5 => "D",
                    _ => "E",
                };
                (
                    i64::try_from(i).unwrap(),
                    i,
                    sym,
                    Some(f64::from(u32::try_from((i * 13) % 19).unwrap())),
                )
            })
            .collect::<Vec<_>>(),
        4_500,
    );
    let (metric, actual) = run_single(argmax64, &irregular, 4, 8192, true).await;
    let (_, expected) = run_single(argmax64, &irregular, 1, 8192, false).await;
    assert!(
        metric
            .physical_plan
            .contains("CalcFlowOrderedArgExtremaExec")
    );
    assert!(metric.physical_plan.contains("parallelism=4"));
    assert_eq!(sorted_by_sequence(&actual), sorted_by_sequence(&expected));
}

#[tokio::test]
async fn ordered_arg_extrema_reuses_only_released_serial_outputs() {
    const ROWS: usize = 16_384;
    const BYTES: usize = ROWS * size_of::<f64>();

    fn age_at_second_tick(output: &Batch) -> Float64Array {
        output.table_payload().unwrap().batches()[0]
            .column_by_name("value")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .slice(64, 1)
    }

    let templates = Arc::new(crate::datafusion_template::QueryTemplates::default());
    let runtime = || {
        DataFusionRuntime::with_batch_templates(
            DataFusionConfig {
                batch_size: 4096,
                target_partitions: 1,
                ..DataFusionConfig::default()
            },
            Arc::clone(&templates),
            true,
        )
        .unwrap()
    };
    let input = || periodic_batch(2 * ROWS + 1, 64, ROWS);
    let tables = BTreeMap::from([("input".to_owned(), input())]);
    let argmax = ARGMAX64_SQL.replace("63 PRECEDING", "255 PRECEDING");
    let argmin = argmax.replace("MAX(price)", "MIN(price)");
    let first = runtime().sql(&argmax, &tables, None).await.unwrap();
    let held = age_at_second_tick(&first);
    drop(first);

    // The held slice pins the first allocation. Only the second full batch
    // is recyclable, and the one-row tail is too small for the pool.
    let pool = templates
        .window_buffers
        .get()
        .expect("serial window buffers");
    assert_eq!(pool.idle_bytes(), BYTES);
    let second = runtime().sql(&argmin, &tables, None).await.unwrap();
    assert_eq!(pool.idle_bytes(), 0);
    assert_eq!(age_at_second_tick(&second), Float64Array::from(vec![1.0]));
    assert_eq!(held, Float64Array::from(vec![0.0]));
    assert_eq!(
        tables["input"].table_payload().unwrap().batches(),
        input().table_payload().unwrap().batches()
    );
    drop(second);
    assert_eq!(pool.idle_bytes(), 2 * BYTES);
    drop(held);
    assert_eq!(pool.idle_bytes(), 3 * BYTES);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_unique_matches_datafusion_signed_zero_large_window_and_int_keys() {
    let unique64_cast = "SELECT sequence, CAST(COUNT(DISTINCT price) OVER \
        (PARTITION BY symbol ORDER BY event_time, sequence \
        ROWS BETWEEN 63 PRECEDING AND CURRENT ROW) AS DOUBLE) AS value FROM input";
    let unique64_raw = "SELECT sequence, COUNT(DISTINCT price) OVER \
        (PARTITION BY symbol ORDER BY event_time, sequence \
        ROWS BETWEEN 63 PRECEDING AND CURRENT ROW) AS value FROM input";
    let unique256 = unique64_cast.replace("63 PRECEDING", "255 PRECEDING");

    // Verify exact DataFusion 56 -0.0 vs +0.0 distinctness.
    let signed_zero = make_batch(
        &[
            (1, 0, "A", Some(-0.0)),
            (2, 1, "A", Some(0.0)),
            (3, 2, "A", Some(-0.0)),
            (4, 3, "A", Some(1.5)),
            (5, 4, "A", Some(0.0)),
        ],
        2,
    );
    for sql in [unique64_cast, unique64_raw] {
        let (metric, actual) = run_single(sql, &signed_zero, 4, 8192, true).await;
        let (ref_m, expected) = run_single(sql, &signed_zero, 1, 8192, false).await;
        assert!(
            metric.physical_plan.contains("CalcFlowOrderedUniqueExec"),
            "{}",
            metric.physical_plan
        );
        assert!(!ref_m.physical_plan.contains("CalcFlowOrderedUniqueExec"));
        assert_eq!(metric.rolling_rewritten_windows, 1);
        assert_eq!(metric.window_operator_count, 1);
        assert_eq!(metric.sort_operator_count, 0);
        assert_eq!(sorted_multi_cols(&actual), sorted_multi_cols(&expected));
    }

    // Large periodic (stack <= 64 and HashMap <= 4096) + Int64/UInt64 keys & Int64 sequences.
    for signed in [true, false] {
        let batch = int_key_batch(25_600, 32, signed);
        for sql in [unique64_cast, unique256.as_str()] {
            let (metric, actual) = run_single(sql, &batch, 4, 8192, true).await;
            let (_, expected) = run_single(sql, &batch, 1, 8192, false).await;
            assert!(metric.physical_plan.contains("CalcFlowOrderedUniqueExec"));
            assert!(
                metric.physical_plan.contains("parallelism=4"),
                "{}",
                metric.physical_plan
            );
            assert_eq!(sorted_multi_cols(&actual), sorted_multi_cols(&expected));
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_rolling_sum_min_max_stddev_and_multi_window_match_datafusion() {
    let multi_sql = "SELECT sequence, \
        AVG(price) OVER w AS avg_v, \
        SUM(price) OVER w AS sum_v, \
        MIN(price) OVER w AS min_v, \
        MAX(price) OVER w AS max_v, \
        STDDEV(price) OVER w AS sd_v, \
        STDDEV_POP(price) OVER w AS sdp_v \
        FROM input WINDOW w AS (PARTITION BY symbol ORDER BY event_time, sequence \
        ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)";
    let w1_sql = "SELECT sequence, \
        SUM(price) OVER w AS sum_v, \
        STDDEV(price) OVER w AS sd_v, \
        STDDEV_POP(price) OVER w AS sdp_v \
        FROM input WINDOW w AS (PARTITION BY symbol ORDER BY event_time, sequence \
        ROWS BETWEEN CURRENT ROW AND CURRENT ROW)";

    // Int64 & UInt64 keys + Int64 sequences + -0.0 / non-exact floats.
    for signed in [true, false] {
        let batch = int_key_batch(20_480, 32, signed);
        for sql in [multi_sql, w1_sql] {
            let (metric, actual) = run_single(sql, &batch, 4, 8192, true).await;
            let (ref_m, expected) = run_single(sql, &batch, 1, 8192, false).await;
            assert!(
                metric.physical_plan.contains("CalcFlowOrderedRollingExec"),
                "{}",
                metric.physical_plan
            );
            assert!(
                metric.physical_plan.contains("parallelism=4"),
                "{}",
                metric.physical_plan
            );
            assert!(!ref_m.physical_plan.contains("CalcFlowOrderedRollingExec"));
            assert_eq!(metric.sort_operator_count, 0);
            assert_eq!(sorted_multi_cols(&actual), sorted_multi_cols(&expected));
        }
    }

    // Irregular Indexed layout with parallel entity lanes.
    let irregular = make_batch(
        &(0..18_000_u64)
            .map(|i| {
                let sym = match i % 5 {
                    0 | 1 => "A",
                    2 => "B",
                    3 => "C",
                    _ => "D",
                };
                (
                    i64::try_from(i).unwrap(),
                    i,
                    sym,
                    Some(0.1 + f64::from(u32::try_from(i % 29).unwrap()) * 0.3),
                )
            })
            .collect::<Vec<_>>(),
        4_500,
    );
    let (metric, actual) = run_single(multi_sql, &irregular, 4, 8192, true).await;
    let (_, expected) = run_single(multi_sql, &irregular, 1, 8192, false).await;
    assert!(metric.physical_plan.contains("CalcFlowOrderedRollingExec"));
    assert!(metric.physical_plan.contains("parallelism=4"));
    assert_eq!(sorted_multi_cols(&actual), sorted_multi_cols(&expected));
}

fn sorted_group_rows(batch: &RecordBatch) -> Vec<(String, Vec<String>)> {
    use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
    let fmts: Vec<_> = batch
        .columns()
        .iter()
        .map(|c| ArrayFormatter::try_new(c.as_ref(), &FormatOptions::default()).unwrap())
        .collect();
    let mut rows: Vec<(String, Vec<String>)> = (0..batch.num_rows())
        .map(|r| {
            let key = fmts[0].value(r).to_string();
            let rest = fmts[1..].iter().map(|f| f.value(r).to_string()).collect();
            (key, rest)
        })
        .collect();
    rows.sort();
    rows
}

#[tokio::test]
async fn small_group_by_rechecks_null_keys_and_unordered_admission() {
    let tables = |keys: Vec<Option<&str>>| {
        let record = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("symbol", DataType::Utf8, true),
                Field::new("price", DataType::Float64, false),
            ])),
            vec![
                Arc::new(StringArray::from(keys)),
                Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0])),
            ],
        )
        .unwrap();
        let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();
        BTreeMap::from([("input".to_owned(), batch)])
    };
    let sql = "SELECT symbol, SUM(price) AS value FROM input GROUP BY symbol";
    let valid = tables(vec![Some("a"), Some("a"), Some("b")]);
    let nullable = tables(vec![Some("a"), None, Some("b")]);
    {
        // Nullable keys are handled natively without replanning the cached template.
        let templates = Arc::default();
        let runtime = |allowed| {
            DataFusionRuntime::with_batch_templates(
                DataFusionConfig::default(),
                Arc::clone(&templates),
                allowed,
            )
            .unwrap()
        };
        runtime(true).sql(sql, &valid, None).await.unwrap();
        let next = runtime(true);
        let output = next.sql(sql, &nullable, None).await.unwrap();
        let metric = next.metrics().pop().unwrap();
        assert!(metric.physical_plan.contains("CalcFlowNativeGroupByExec"));
        assert_eq!(metric.physical_planning_count, 0);
        assert_eq!(output.num_rows(), 3);
        let payload = output.table_payload().unwrap();
        let actual = concat_batches(payload.schema(), payload.batches()).unwrap();
        let (_, expected) = run_single(sql, &nullable["input"], 1, 8192, false).await;
        assert_eq!(sorted_group_rows(&actual), sorted_group_rows(&expected));
    }
    {
        // Disabling unordered native admission still falls back cleanly and reuses the slot.
        let templates = Arc::default();
        let runtime = |allowed| {
            DataFusionRuntime::with_batch_templates(
                DataFusionConfig::default(),
                Arc::clone(&templates),
                allowed,
            )
            .unwrap()
        };
        runtime(true).sql(sql, &valid, None).await.unwrap();
        let next = runtime(false);
        let output = next.sql(sql, &valid, None).await.unwrap();
        let metric = next.metrics().pop().unwrap();
        assert!(!metric.physical_plan.contains("CalcFlowNativeGroupByExec"));
        assert_eq!(metric.physical_planning_count, 1);
        assert_eq!(output.num_rows(), 2);
        // A reusable fallback should occupy the same slot as the native plan.
        assert_eq!(templates.len(), 1);
        let repeat = runtime(false);
        let repeated = repeat.sql(sql, &valid, None).await.unwrap();
        assert_eq!(repeated.num_rows(), output.num_rows());
        assert_eq!(repeat.metrics().pop().unwrap().physical_planning_count, 0);
    }
}

#[tokio::test]
async fn small_group_by_reuses_planning_and_reads_each_input() {
    let templates = Arc::new(crate::datafusion_template::QueryTemplates::default());
    let sql = "SELECT symbol, SUM(price) AS value FROM input GROUP BY symbol";
    for (rows, groups, expected_plans) in [(100, 2, 1), (1_000, 25, 0), (40_000, 32, 1)] {
        let input = periodic_batch(rows, groups, 8_192);
        let runtime = DataFusionRuntime::with_batch_templates(
            DataFusionConfig::default(),
            Arc::clone(&templates),
            true,
        )
        .unwrap();
        let tables = BTreeMap::from([("input".to_owned(), input.clone())]);
        let result = runtime.sql(sql, &tables, None).await.unwrap();
        let metric = runtime.metrics().pop().unwrap();
        assert_eq!(metric.physical_planning_count, expected_plans);
        if expected_plans == 0 {
            assert_eq!(metric.session_state_create_ns, 0);
        }
        if rows == 40_000 {
            assert!(metric.physical_plan.contains("CalcFlowNativeGroupByExec"));
        }
        let payload = result.table_payload().unwrap();
        let actual = concat_batches(payload.schema(), payload.batches()).unwrap();
        let (_, expected) = run_single(sql, &input, 1, 8192, false).await;
        assert_eq!(sorted_group_rows(&actual), sorted_group_rows(&expected));
        assert_eq!(templates.retained_rows(), 0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_group_by_matches_datafusion_and_respects_gates() {
    use datafusion::arrow::array::Int64Array;
    let s = Arc::new(Schema::new(vec![
        Field::new("grp_str", DataType::Utf8, false),
        Field::new("grp_i64", DataType::Int64, false),
        Field::new("grp_u64", DataType::UInt64, false),
        Field::new("val_f", DataType::Float64, true),
        Field::new("val_i", DataType::Int64, true),
    ]));
    let n = 40_000_usize;
    let rec = RecordBatch::try_new(
        Arc::clone(&s),
        vec![
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| format!("G{:02}", i % 16)),
            )) as ArrayRef,
            Arc::new(Int64Array::from_iter_values(
                (0..n).map(|i| i64::try_from(i % 16).unwrap() - 8),
            )),
            Arc::new(UInt64Array::from_iter_values(
                (0..n).map(|i| u64::try_from(i % 16).unwrap()),
            )),
            Arc::new(
                (0..n)
                    .map(|i| {
                        if i % 16 == 15 || i % 7 == 0 {
                            None // all-null group or sparse null
                        } else {
                            Some(f64::from(u32::try_from(i % 64).unwrap()) * 0.25)
                        }
                    })
                    .collect::<Float64Array>(),
            ),
            Arc::new(
                (0..n)
                    .map(|i| (i % 16 != 15 && i % 5 != 0).then(|| i64::try_from(i % 100).unwrap()))
                    .collect::<Int64Array>(),
            ),
        ],
    )
    .unwrap();
    let batch = Batch::table(
        (0..n)
            .step_by(8_000)
            .map(|start| rec.slice(start, 8_000.min(n - start)))
            .collect(),
        BatchMetadata::default(),
    )
    .unwrap();

    for key_col in ["grp_str", "grp_i64", "grp_u64"] {
        let sql = format!(
            "SELECT {key_col}, COUNT(*) AS c_all, COUNT(val_f) AS c_f, \
             SUM(val_f) AS s_f, MIN(val_f) AS min_f, MAX(val_f) AS max_f, AVG(val_f) AS avg_f, \
             SUM(val_i) AS s_i, MIN(val_i) AS min_i, MAX(val_i) AS max_i, AVG(val_i) AS avg_i \
             FROM input GROUP BY {key_col}"
        );
        let (metric, actual) = run_single(&sql, &batch, 4, 8192, true).await;
        let (ref_m, expected) = run_single(&sql, &batch, 1, 8192, false).await;
        assert!(
            metric.physical_plan.contains("CalcFlowNativeGroupByExec"),
            "{}",
            metric.physical_plan
        );
        assert!(metric.physical_plan.contains("parallelism=4"));
        assert!(!ref_m.physical_plan.contains("CalcFlowNativeGroupByExec"));
        assert_eq!(actual.schema(), expected.schema());
        assert_eq!(sorted_group_rows(&actual), sorted_group_rows(&expected));
    }

    assert_high_cardinality_group_by_and_having_gate().await;
}

async fn assert_high_cardinality_group_by_and_having_gate() {
    // > 4096 distinct groups execute natively via the wide multi-group path and match DataFusion.
    let high_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::UInt64, false),
        Field::new("v", DataType::Float64, false),
    ]));
    let high_rec = RecordBatch::try_new(
        high_schema,
        vec![
            Arc::new(UInt64Array::from_iter_values(0..4_500_u64)) as ArrayRef,
            Arc::new(Float64Array::from_iter_values(
                (0..4_500_u32).map(f64::from),
            )),
        ],
    )
    .unwrap();
    let high = Batch::table(vec![high_rec], BatchMetadata::default()).unwrap();
    let high_sql = "SELECT k, SUM(v) AS s FROM input GROUP BY k";
    let (metric, actual) = run_single(high_sql, &high, 4, 8192, true).await;
    let (ref_m, expected) = run_single(high_sql, &high, 1, 8192, false).await;
    assert!(metric.physical_plan.contains("CalcFlowNativeGroupByExec"));
    assert!(!ref_m.physical_plan.contains("CalcFlowNativeGroupByExec"));
    assert_eq!(actual.num_rows(), 4_500);
    assert_eq!(sorted_group_rows(&actual), sorted_group_rows(&expected));

    // Unsupported HAVING clauses still fall back cleanly to DataFusion.
    let (having_metric, having_actual) = run_single(
        "SELECT k, SUM(v) AS s FROM input GROUP BY k HAVING SUM(v) >= 4490.0",
        &high,
        4,
        8192,
        true,
    )
    .await;
    assert!(
        !having_metric
            .physical_plan
            .contains("CalcFlowNativeGroupByExec")
    );
    assert_eq!(having_actual.num_rows(), 10);
}

fn build_dim_join_inputs() -> (Arc<Schema>, Batch, Batch) {
    use datafusion::arrow::array::Int64Array;
    let fact_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new("k_str", DataType::Utf8, true),
        Field::new("k_i64", DataType::Int64, true),
        Field::new("price", DataType::Float64, true),
    ]));
    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("k_str", DataType::Utf8, false),
        Field::new("k_i64", DataType::Int64, false),
        Field::new("factor", DataType::Float64, true),
        Field::new("label", DataType::Utf8, false),
    ]));
    let n = 40_000_usize;
    let fact_rec = RecordBatch::try_new(
        fact_schema,
        vec![
            Arc::new(UInt64Array::from_iter_values(0..u64::try_from(n).unwrap())) as ArrayRef,
            Arc::new(
                (0..n)
                    .map(|i| (i % 19 != 0).then(|| format!("K{:02}", i % 25)))
                    .collect::<StringArray>(),
            ),
            Arc::new(
                (0..n)
                    .map(|i| (i % 19 != 0).then(|| i64::try_from(i % 25).unwrap()))
                    .collect::<Int64Array>(),
            ),
            Arc::new(
                (0..n)
                    .map(|i| {
                        (i % 13 != 0).then(|| f64::from(u32::try_from(i % 100).unwrap()) * 0.5)
                    })
                    .collect::<Float64Array>(),
            ),
        ],
    )
    .unwrap();
    let fact = Batch::table(
        (0..n)
            .step_by(8_000)
            .map(|start| fact_rec.slice(start, 8_000.min(n - start)))
            .collect(),
        BatchMetadata::default(),
    )
    .unwrap();
    let dim_rec = RecordBatch::try_new(
        Arc::clone(&dim_schema),
        vec![
            Arc::new(StringArray::from_iter_values(
                (0..20).map(|i| format!("K{i:02}")),
            )) as ArrayRef,
            Arc::new(Int64Array::from_iter_values(0..20_i64)),
            Arc::new(
                (0..20)
                    .map(|i| (i != 7).then(|| f64::from(i) * 0.25 + 1.0))
                    .collect::<Float64Array>(),
            ),
            Arc::new(StringArray::from_iter_values(
                (0..20).map(|i| format!("L{i:02}")),
            )),
        ],
    )
    .unwrap();
    (
        dim_schema,
        fact,
        Batch::table(vec![dim_rec], BatchMetadata::default()).unwrap(),
    )
}

async fn run_dim_join(
    sql: &str,
    tables: &BTreeMap<String, Batch>,
    partitions: usize,
    enable_rolling_rewrite: bool,
) -> (crate::DataFusionQueryMetric, RecordBatch) {
    let rt = DataFusionRuntime::with_batch_templates(
        DataFusionConfig {
            batch_size: 8192,
            min_rows_per_partition: 1,
            target_partitions: partitions,
            enable_rolling_rewrite,
            ..DataFusionConfig::default()
        },
        Arc::default(),
        true,
    )
    .unwrap();
    let out = rt.sql(sql, tables, None).await.unwrap();
    let p = out.table_payload().unwrap();
    (
        rt.metrics().pop().unwrap(),
        concat_batches(p.schema(), p.batches()).unwrap(),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dimension_join_matches_datafusion_and_falls_back_on_duplicates() {
    use datafusion::arrow::array::Int64Array;
    let (dim_schema, fact, dim) = build_dim_join_inputs();
    let tables = BTreeMap::from([("fact".to_owned(), fact.clone()), ("dim".to_owned(), dim)]);
    for sql in [
        "SELECT f.id, d.label, f.price * d.factor + 1.5 AS adjusted \
         FROM fact f INNER JOIN dim d ON f.k_str = d.k_str",
        "SELECT f.id, d.label, f.price * d.factor AS adjusted \
         FROM fact f LEFT JOIN dim d ON f.k_i64 = d.k_i64",
    ] {
        let (metric, a) = run_dim_join(sql, &tables, 4, true).await;
        let (ref_m, b) = run_dim_join(sql, &tables, 1, false).await;
        assert!(
            metric.physical_plan.contains("CalcFlowDimensionJoinExec"),
            "{}",
            metric.physical_plan
        );
        assert!(metric.physical_plan.contains("parallelism=4"));
        assert!(!ref_m.physical_plan.contains("CalcFlowDimensionJoinExec"));
        assert_eq!(sorted_group_rows(&a), sorted_group_rows(&b));
    }

    // Duplicate right key must fall back cleanly to DataFusion.
    let dup_dim_rec = RecordBatch::try_new(
        dim_schema,
        vec![
            Arc::new(StringArray::from(vec!["K00", "K00"])) as ArrayRef,
            Arc::new(Int64Array::from(vec![0, 0])),
            Arc::new(Float64Array::from(vec![Some(2.0), Some(3.0)])),
            Arc::new(StringArray::from(vec!["L0", "L1"])),
        ],
    )
    .unwrap();
    let dup_tables = BTreeMap::from([
        ("fact".to_owned(), fact),
        (
            "dim".to_owned(),
            Batch::table(vec![dup_dim_rec], BatchMetadata::default()).unwrap(),
        ),
    ]);
    let (dup_m, _) = run_dim_join(
        "SELECT f.id, f.price * d.factor AS v FROM fact f INNER JOIN dim d ON f.k_str = d.k_str",
        &dup_tables,
        4,
        true,
    )
    .await;
    assert!(!dup_m.physical_plan.contains("CalcFlowDimensionJoinExec"));
}

fn make_test_sql_node(
    name: &str,
    sql: &str,
    in_schema: &Arc<Schema>,
    out_schema: &Arc<Schema>,
) -> crate::SqlOperator {
    use crate::{BatchKind, Port, SqlOperator};
    SqlOperator::new(name, sql, vec!["input".into()], vec![])
        .unwrap()
        .with_ports(
            vec![
                Port::with_schema_ref("input", BatchKind::Table, true, Some(Arc::clone(in_schema)))
                    .unwrap(),
            ],
            Port::with_schema_ref(
                "output",
                BatchKind::Table,
                true,
                Some(Arc::clone(out_schema)),
            )
            .unwrap(),
        )
        .unwrap()
}

fn make_test_expr_node(
    name: &str,
    exprs: Vec<String>,
    in_schema: &Arc<Schema>,
    out_schema: &Arc<Schema>,
) -> crate::ExpressionOperator {
    use crate::{BatchKind, ExpressionOperator, Port};
    ExpressionOperator::new(name, "", exprs, None, vec![])
        .unwrap()
        .with_ports(
            Port::with_schema_ref("input", BatchKind::Table, true, Some(Arc::clone(in_schema)))
                .unwrap(),
            Port::with_schema_ref(
                "output",
                BatchKind::Table,
                true,
                Some(Arc::clone(out_schema)),
            )
            .unwrap(),
        )
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multi_node_ordered_sql_scope_decouples_native_projection_and_terminal_sql() {
    use crate::{Edge, ExecutionOptions, PipelineBuilder, PortEndpoint, UdfRegistry};

    let in_schema = schema();
    let out_schema = Arc::new(Schema::new(vec![
        Field::new("sequence", DataType::UInt64, false),
        Field::new("value", DataType::Float64, true),
    ]));

    // Expression(computed) -> Sql1(projection) -> Sql2(ordered cumulative avg).
    let expr_op = make_test_expr_node(
        "prep",
        vec![
            "event_time".into(),
            "sequence".into(),
            "symbol".into(),
            "price * 1.0 AS price".into(),
        ],
        &in_schema,
        &in_schema,
    );
    let sql1 = make_test_sql_node(
        "sql_proj",
        "SELECT event_time, sequence, symbol, price * 2.0 + 1.0 AS price FROM input",
        &in_schema,
        &in_schema,
    );
    let sql2 = make_test_sql_node("sql_avg", CUMULATIVE_SQL, &in_schema, &out_schema);

    let plan = PipelineBuilder::new("multi-node-sql")
        .unwrap()
        .add_node("prep", Box::new(expr_op))
        .unwrap()
        .add_node("sql_proj", Box::new(sql1))
        .unwrap()
        .add_node("sql_avg", Box::new(sql2))
        .unwrap()
        .connect(Edge {
            source: PortEndpoint::new("prep", "output").unwrap(),
            target: PortEndpoint::new("sql_proj", "input").unwrap(),
        })
        .unwrap()
        .connect(Edge {
            source: PortEndpoint::new("sql_proj", "output").unwrap(),
            target: PortEndpoint::new("sql_avg", "input").unwrap(),
        })
        .unwrap()
        .compile_batch(&UdfRegistry::new().snapshot())
        .unwrap();
    let in_key = plan.single_external_input().unwrap().to_owned();
    let res = plan
        .execute(
            BTreeMap::from([(in_key, periodic_batch(128, 4, 64))]),
            ExecutionOptions::default(),
        )
        .await
        .unwrap();
    let proj_metric = res
        .datafusion_metrics
        .iter()
        .find(|m| m.node_id.as_deref() == Some("sql_proj"))
        .expect("sql_proj metric");
    let avg_metric = res
        .datafusion_metrics
        .iter()
        .find(|m| m.node_id.as_deref() == Some("sql_avg"))
        .expect("sql_avg metric");
    assert!(
        proj_metric
            .physical_plan
            .contains("CalcFlowNativeProjectionExec")
    );
    assert!(avg_metric.physical_plan.contains("CalcFlowOrderedAvgExec"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multi_node_ordered_sql_scope_blocks_unordered_when_downstream_computed() {
    use crate::{Edge, ExecutionOptions, PipelineBuilder, PortEndpoint, UdfRegistry};

    let in_schema = schema();
    let out_schema = Arc::new(Schema::new(vec![
        Field::new("sequence", DataType::UInt64, false),
        Field::new("value", DataType::Float64, true),
    ]));
    // Downstream non-pure-projection node must block unordered native on upstream SQL.
    let sql_up = make_test_sql_node("sql_up", CUMULATIVE_SQL, &in_schema, &out_schema);
    let expr_down = make_test_expr_node(
        "down",
        vec!["sequence".into(), "value * 2.0 AS value".into()],
        &out_schema,
        &out_schema,
    );
    let blocked_plan = PipelineBuilder::new("sql-then-expr")
        .unwrap()
        .add_node("sql_up", Box::new(sql_up))
        .unwrap()
        .add_node("down", Box::new(expr_down))
        .unwrap()
        .connect(Edge {
            source: PortEndpoint::new("sql_up", "output").unwrap(),
            target: PortEndpoint::new("down", "input").unwrap(),
        })
        .unwrap()
        .compile_batch(&UdfRegistry::new().snapshot())
        .unwrap();
    let in_key = blocked_plan.single_external_input().unwrap().to_owned();
    let blocked_res = blocked_plan
        .execute(
            BTreeMap::from([(in_key, periodic_batch(128, 4, 64))]),
            ExecutionOptions::default(),
        )
        .await
        .unwrap();
    let up_metric = blocked_res
        .datafusion_metrics
        .iter()
        .find(|m| m.node_id.as_deref() == Some("sql_up"))
        .expect("sql_up metric");
    assert!(!up_metric.physical_plan.contains("CalcFlowOrderedAvgExec"));
}

#[tokio::test]
async fn ordered_rolling_reuses_released_mean_columns_across_batch_runs() {
    const ROWS: usize = 65_536;
    const BYTES: usize = ROWS * size_of::<f64>();
    for sql in [SMA20_SQL, DUAL_SMA_SQL] {
        let templates = Arc::new(crate::datafusion_template::QueryTemplates::default());
        let runtime = || {
            DataFusionRuntime::with_batch_templates(
                DataFusionConfig {
                    batch_size: 8192,
                    min_rows_per_partition: 1,
                    target_partitions: 1,
                    enable_rolling_rewrite: true,
                    ..DataFusionConfig::default()
                },
                Arc::clone(&templates),
                true,
            )
            .unwrap()
        };
        let tables =
            |width| BTreeMap::from([("input".to_owned(), periodic_batch(2 * ROWS, width, ROWS))]);
        let first = runtime().sql(sql, &tables(64), None).await.unwrap();
        let pool = templates.window_buffers.get().unwrap();
        let held = first.table_payload().unwrap().batches()[0]
            .column_by_name("value")
            .unwrap()
            .slice(1024, 1);
        assert_eq!(pool.idle_bytes(), 0);
        drop(first);
        assert_eq!(pool.idle_bytes(), BYTES);

        // A different entity width changes the warmup boundary. Reuse only the
        // released allocation, with the new values and validity bitmap.
        let second = runtime().sql(sql, &tables(32), None).await.unwrap();
        assert_eq!(pool.idle_bytes(), 0);
        let values = second.table_payload().unwrap().batches()[0]
            .column_by_name("value")
            .unwrap();
        assert!(values.is_valid(1024));
        assert!(held.is_null(0));
        drop(second);
        assert_eq!(pool.idle_bytes(), 2 * BYTES);
        drop(held);
        assert_eq!(pool.idle_bytes(), 3 * BYTES);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn p11_s42_ordered_rolling_preserves_65536_batches_without_8k_chopping() {
    let input = periodic_batch(2 * 65_536, 64, 65_536);
    let tables = BTreeMap::from([("input".to_owned(), input.clone())]);

    for (sql, label) in [(SMA20_SQL, "sma20"), (DUAL_SMA_SQL, "dual_sma")] {
        for partitions in [1, 4] {
            let rt = DataFusionRuntime::with_batch_templates(
                DataFusionConfig {
                    batch_size: 8192,
                    min_rows_per_partition: 1,
                    target_partitions: partitions,
                    enable_rolling_rewrite: true,
                    ..DataFusionConfig::default()
                },
                Arc::default(),
                true,
            )
            .unwrap();
            let out = rt.sql(sql, &tables, None).await.unwrap();
            let out_batches = out.table_payload().unwrap().batches();
            assert!(
                out_batches.len() <= 4,
                "{label} ({partitions}T) chopped 2x65536 input into {} output batches",
                out_batches.len()
            );
            let (_, expected) = run_single(sql, &input, 1, 8192, false).await;
            let actual =
                concat_batches(out.table_payload().unwrap().schema(), out_batches).unwrap();
            assert_eq!(
                sorted_by_sequence(&actual),
                sorted_by_sequence(&expected),
                "{label} ({partitions}T) output mismatch"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn p11_s42_ordered_window_subchunk_offload_and_indexed_paths_match_datafusion() {
    let subchunk_batch = periodic_batch(16_384, 128, 4_096);
    let argmax520 = "SELECT sequence, CAST(COUNT(*) OVER w - CAST(ARRAY_POSITION(ARRAY_AGG(price) OVER w, \
        MAX(price) OVER w) AS BIGINT) AS DOUBLE) AS value FROM input \
        WINDOW w AS (PARTITION BY symbol ORDER BY event_time, sequence \
        ROWS BETWEEN 519 PRECEDING AND CURRENT ROW)";
    let unique520 = "SELECT sequence, COUNT(DISTINCT price) OVER \
        (PARTITION BY symbol ORDER BY event_time, sequence \
        ROWS BETWEEN 519 PRECEDING AND CURRENT ROW) AS value FROM input";
    let unique_seq = "SELECT sequence, COUNT(DISTINCT sequence) OVER \
        (PARTITION BY symbol ORDER BY event_time, sequence \
        ROWS BETWEEN 15 PRECEDING AND CURRENT ROW) AS value FROM input";

    for (sql, plan_name) in [
        (argmax520, "CalcFlowOrderedArgExtremaExec"),
        (unique520, "CalcFlowOrderedUniqueExec"),
        (CS_MEAN_SQL, "CalcFlowOrderedCsMeanExec"),
    ] {
        let (_, expected) = run_single(sql, &subchunk_batch, 1, 8192, false).await;
        for partitions in [1, 2] {
            let (metric, actual) = run_single(sql, &subchunk_batch, partitions, 8192, true).await;
            assert!(
                metric.physical_plan.contains(plan_name),
                "{}",
                metric.physical_plan
            );
            assert_eq!(sorted_multi_cols(&actual), sorted_multi_cols(&expected));
        }
    }

    // Irregular indexed unique (1-lane and 2-lane) plus UInt64 & Int64 value bit paths.
    let syms = ["A", "A", "B", "B", "C", "D", "E"];
    let irregular = make_batch(
        &(0..10_000_u64)
            .map(|i| {
                (
                    i64::try_from(i).unwrap(),
                    i,
                    syms[usize::try_from(i % 7).unwrap()],
                    Some(f64::from(u32::try_from((i * 13) % 17).unwrap())),
                )
            })
            .collect::<Vec<_>>(),
        2_500,
    );
    let unique64 = "SELECT sequence, COUNT(DISTINCT price) OVER \
        (PARTITION BY symbol ORDER BY event_time, sequence \
        ROWS BETWEEN 63 PRECEDING AND CURRENT ROW) AS value FROM input";
    for sql in [unique64, unique_seq] {
        let (_, expected) = run_single(sql, &irregular, 1, 8192, false).await;
        for partitions in [1, 2] {
            let (metric, actual) = run_single(sql, &irregular, partitions, 8192, true).await;
            assert!(
                metric.physical_plan.contains("CalcFlowOrderedUniqueExec"),
                "{}",
                metric.physical_plan
            );
            assert_eq!(sorted_multi_cols(&actual), sorted_multi_cols(&expected));
        }
    }
    let int_batch = int_key_batch(10_240, 16, true);
    let (_, exp_signed) = run_single(unique_seq, &int_batch, 1, 8192, false).await;
    let (metric_signed, act_signed) = run_single(unique_seq, &int_batch, 2, 8192, true).await;
    assert!(
        metric_signed
            .physical_plan
            .contains("CalcFlowOrderedUniqueExec")
    );
    assert_eq!(
        sorted_multi_cols(&act_signed),
        sorted_multi_cols(&exp_signed)
    );
}
