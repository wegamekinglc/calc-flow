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
async fn ordered_rolling_non_exact_floats_stay_serial_and_bit_exact() {
    // Non-exact floats (0.1 + 1e19) must fall back to parallelism=1 and stay bit-exact.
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
        let (_, expected) = run_single(sql, &non_exact, 1, 8192, false).await;
        assert!(
            metric.physical_plan.contains("parallelism=1"),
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
