use super::tests::{ASOF_SQL, asof_rows, batch, combined, nullable_batch, reference};
use crate::{Batch, DataFusionConfig, DataFusionRuntime};
use datafusion::arrow::{
    array::{Float64Array, UInt64Array},
    record_batch::RecordBatch,
};
use std::{collections::BTreeMap, sync::Arc};

const CUMULATIVE: &str = "SELECT sequence, AVG(price) OVER (PARTITION BY symbol ORDER BY event_time, sequence ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS value FROM input";

async fn finite_query(query: &str, left: &Batch, right: &Batch) -> (String, RecordBatch) {
    finite_query_config(query, left, right, 2, true).await
}

async fn finite_query_config(
    query: &str,
    left: &Batch,
    right: &Batch,
    batch_size: usize,
    enable_rolling_rewrite: bool,
) -> (String, RecordBatch) {
    let runtime = DataFusionRuntime::with_batch_templates(
        DataFusionConfig {
            batch_size,
            min_rows_per_partition: 1,
            target_partitions: 4,
            enable_rolling_rewrite,
            ..DataFusionConfig::default()
        },
        Arc::default(),
        true,
    )
    .unwrap();
    let inputs = if query == ASOF_SQL {
        BTreeMap::from([
            ("input".into(), left.clone()),
            ("reference".into(), right.clone()),
        ])
    } else {
        BTreeMap::from([("input".into(), left.clone())])
    };
    let output = runtime.sql(query, &inputs, None).await.unwrap();
    if runtime.metrics()[0]
        .physical_plan
        .contains("CalcFlowOrdered")
    {
        assert!(
            output
                .table_payload()
                .unwrap()
                .batches()
                .iter()
                .all(|b| b.num_rows() <= batch_size)
        );
    }
    (
        runtime.metrics()[0].physical_plan.clone(),
        combined(&output),
    )
}

#[tokio::test]
async fn ordered_average_is_incremental_across_blocks() {
    let left = batch(&[
        (1, 1, "A", Some(1.3)),
        (1, 2, "B", Some(7.0)),
        (2, 3, "A", Some(-2.1)),
        (3, 4, "A", Some(9.0)),
        (4, 5, "B", Some(0.25)),
    ]);
    let (name, result) = finite_query(CUMULATIVE, &left, &left).await;
    assert_eq!(
        asof_rows(&result),
        asof_rows(&reference(CUMULATIVE, &left, &left).await)
    );
    assert!(name.contains("CalcFlowOrderedAvgExec"), "{name}");
}

#[tokio::test]
async fn ordered_average_handles_cancelling_values_and_multiple_entities() {
    let left = batch(&[
        (1, 1, "A", Some(1e16)),
        (1, 2, "B", Some(-1e16)),
        (2, 3, "A", Some(1.0)),
        (2, 4, "B", Some(1e-9)),
        (3, 5, "A", Some(-1e16)),
        (3, 6, "B", Some(1e16)),
        (4, 7, "A", Some(3.0)),
        (4, 8, "B", Some(-1e16 + 2.0)),
        (5, 9, "A", Some(1e-9)),
        (5, 10, "B", Some(4.0)),
    ]);
    let expected = asof_rows(&reference(CUMULATIVE, &left, &left).await);
    for batch_size in [1, 2, 8] {
        for rewrite in [true, false] {
            let (name, result) =
                finite_query_config(CUMULATIVE, &left, &left, batch_size, rewrite).await;
            if rewrite {
                assert!(name.contains("CalcFlowOrderedAvgExec"), "{name}");
            }
            let actual = asof_rows(&result);
            assert_eq!(actual.len(), expected.len());
            for ((actual_sequence, actual_value), (expected_sequence, expected_value)) in
                actual.into_iter().zip(&expected)
            {
                assert_eq!(actual_sequence, *expected_sequence);
                match (actual_value, expected_value) {
                    (Some(actual_value), Some(expected_value)) => {
                        let tolerance =
                            1e-12 * actual_value.abs().max(expected_value.abs()).max(1.0);
                        assert!(
                            (actual_value - expected_value).abs() <= tolerance,
                            "batch_size {batch_size}, rewrite {rewrite}, sequence {actual_sequence}: {actual_value} != {expected_value}"
                        );
                    }
                    (actual_value, expected_value) => assert_eq!(actual_value, *expected_value),
                }
            }
        }
    }
}

#[tokio::test]
async fn ordered_asof_preserves_left_order_and_sequence_winner() {
    let left = batch(&[
        (1, 10, "A", None),
        (1, 11, "B", None),
        (1, 12, "A", None),
        (2, 13, "C", None),
        (4, 14, "C", None),
    ]);
    let right = batch(&[
        (1, 3, "A", Some(1.0)),
        (1, 4, "A", Some(2.0)),
        (1, 5, "A", Some(3.0)),
        (2, 6, "C", Some(4.0)),
        (3, 7, "C", Some(5.0)),
    ]);
    let (name, result) = finite_query(ASOF_SQL, &left, &right).await;
    assert_eq!(
        asof_rows(&result),
        asof_rows(&reference(ASOF_SQL, &left, &right).await)
    );
    assert_eq!(
        result.column(0).as_ref(),
        &UInt64Array::from(vec![10, 11, 12, 13, 14])
    );
    assert!(name.contains("CalcFlowOrderedAsofExec"), "{name}");
}

#[tokio::test]
async fn rejects_unordered_and_unproved_windows() {
    let ordered = batch(&[
        (1, 1, "B", Some(2.0)),
        (2, 2, "A", Some(1.0)),
        (3, 3, "B", Some(4.0)),
    ]);
    let scrambled = batch(&[
        (3, 3, "B", Some(4.0)),
        (1, 1, "B", Some(2.0)),
        (2, 2, "A", Some(1.0)),
    ]);
    let missing = batch(&[(1, 1, "A", None), (2, 2, "A", Some(7.0))]);
    let tied = batch(&[(1, 1, "A", Some(5.0)), (1, 1, "B", Some(7.0))]);
    for (query, left, right) in [
        (ASOF_SQL, &ordered, &scrambled),
        (ASOF_SQL, &scrambled, &ordered),
        (CUMULATIVE, &scrambled, &ordered),
        (CUMULATIVE, &missing, &ordered),
        (CUMULATIVE, &tied, &ordered),
    ] {
        let (name, result) = finite_query(query, left, right).await;
        assert!(!name.contains("CalcFlowOrdered"));
        assert_eq!(
            asof_rows(&result),
            asof_rows(&reference(query, left, right).await)
        );
    }
    let bounded = CUMULATIVE.replace("UNBOUNDED", "1");
    let (name, result) = finite_query(&bounded, &ordered, &ordered).await;
    assert!(!name.contains("CalcFlowOrderedAvgExec"), "{name}");
    assert!(name.contains("CalcFlowOrderedRollingExec"), "{name}");
    assert_eq!(
        asof_rows(&result),
        asof_rows(&reference(&bounded, &ordered, &ordered).await)
    );
    for query in [
        CUMULATIVE.replace("AVG", "SUM"),
        CUMULATIVE.replace("event_time,", "event_time DESC,"),
        format!("{CUMULATIVE} WHERE price > 1"),
        format!("{CUMULATIVE} ORDER BY sequence DESC"),
        CUMULATIVE.replace("AS value", "+ 1 AS value"),
    ] {
        let (name, result) = finite_query(&query, &ordered, &ordered).await;
        assert!(!name.contains("CalcFlowOrdered"));
        assert_eq!(
            asof_rows(&result),
            asof_rows(&reference(&query, &ordered, &ordered).await)
        );
    }
}

#[tokio::test]
async fn exact_match_checks_missing_and_nullable_sequence() {
    let left = batch(&[(1, 1, "A", None), (1, 2, "B", None), (2, 3, "C", None)]);
    let right = nullable_batch(&[
        (1, Some(7), "A", Some(1.0)),
        (1, None, "A", Some(9.0)),
        (1, Some(3), "B", None),
    ]);
    let (name, result) = finite_query(ASOF_SQL, &left, &right).await;
    assert!(name.contains("CalcFlowOrdered"));
    assert_eq!(
        asof_rows(&result),
        vec![(1, Some(9.0)), (2, None), (3, None)]
    );
    let (_, unmatched) = finite_query(ASOF_SQL, &left, &batch(&[])).await;
    assert_eq!(asof_rows(&unmatched), vec![(1, None), (2, None), (3, None)]);
}

#[tokio::test]
async fn oversized_timestamp_and_high_cardinality_fall_back() {
    let one = batch(&[(1, 1, "A", None)]);
    let wide = batch(&vec![(1, 2, "A", Some(4.0)); 4097]);
    let (name, result) = finite_query(ASOF_SQL, &one, &wide).await;
    assert!(name.contains("CalcFlowAsofJoinExec"));
    assert_eq!(asof_rows(&result), vec![(1, Some(4.0))]);
    let symbols = (0..4097).map(|n| n.to_string()).collect::<Vec<_>>();
    let rows = symbols
        .iter()
        .enumerate()
        .map(|(i, key)| (1, u64::try_from(i).unwrap(), key.as_str(), Some(1.0)))
        .collect::<Vec<_>>();
    let high = batch(&rows);
    let (name, result) = finite_query(CUMULATIVE, &high, &one).await;
    assert!(!name.contains("CalcFlowOrdered"));
    assert_eq!(result.num_rows(), 4097);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parallel_probes_merge_in_left_order_across_chunks() {
    let rows = (0..24_700_u32)
        .map(|i| (i64::from(i / 5), u64::from(i), "x", Some(f64::from(i))))
        .collect::<Vec<_>>();
    let input = batch(&rows);
    let runtime = DataFusionRuntime::with_batch_templates(
        DataFusionConfig {
            batch_size: 2048,
            target_partitions: 4,
            min_rows_per_partition: 1,
            ..DataFusionConfig::default()
        },
        Arc::default(),
        true,
    )
    .unwrap();
    let out = runtime
        .sql(
            ASOF_SQL,
            &BTreeMap::from([("input".into(), input.clone()), ("reference".into(), input)]),
            None,
        )
        .await
        .unwrap();
    let metric = &runtime.metrics()[0];
    assert!(metric.physical_plan.contains("parallelism=4"));
    assert_eq!(metric.output_partition_rows, vec![rows.len()]);
    let output = combined(&out);
    assert_eq!(
        output.column(0).as_ref(),
        &UInt64Array::from_iter_values(0..24700)
    );
    let expected =
        Float64Array::from_iter_values((0..24_700_u32).map(|i| f64::from(i / 5 * 5 + 4)));
    assert_eq!(output.column(1).as_ref(), &expected);
}

fn ordered_input() -> Batch {
    let rows = (0..16_384_u32)
        .map(|i| (i64::from(i / 4), u64::from(i), "A", Some(f64::from(i))))
        .collect::<Vec<_>>();
    batch(&rows)
}

async fn check_scheduling(sql: &str, release_worker: Option<tokio::sync::oneshot::Sender<()>>) {
    use futures::{FutureExt, StreamExt};
    let input = ordered_input();
    let mut tables = BTreeMap::from([("input".into(), input.clone())]);
    if sql == ASOF_SQL {
        tables.insert("reference".into(), input);
    }
    let runtime =
        DataFusionRuntime::with_batch_templates(DataFusionConfig::default(), Arc::default(), true)
            .unwrap();
    let context = runtime.context_for_rows(16_384, None, "not_evaluated");
    let query = crate::expression::parse_select_query(sql).unwrap();
    let prepared = runtime
        .prepare_query(context, &query, &tables, None)
        .await
        .unwrap();
    assert!(prepared.physical_plan.name().contains("CalcFlowOrdered"));
    let output_schema = Arc::downgrade(&prepared.physical_plan.schema());
    let mut stream = prepared
        .physical_plan
        .execute(0, Arc::clone(&prepared.task_ctx))
        .unwrap();
    drop(prepared);
    // Consuming the whole input must yield so a single worker can cancel it.
    let drain = async {
        while let Some(batch) = stream.next().await {
            batch.unwrap();
        }
    };
    assert!(drain.now_or_never().is_none());
    drop(stream);
    drop(release_worker);
    // A cancelled probe can still be running on a blocking worker. All
    // references to the per-query output schema must be released promptly.
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while output_schema.strong_count() > 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn ordered_serial_average_yields() {
    check_scheduling(CUMULATIVE, None).await;
}

#[test]
fn ordered_serial_probe_yields() {
    // Occupy the only blocking thread until the first poll and stream drop.
    // An inline probe would still complete immediately on the caller.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    let (ready, started) = tokio::sync::oneshot::channel();
    let (release, gate) = tokio::sync::oneshot::channel::<()>();
    let worker = runtime.spawn_blocking(move || {
        ready.send(()).unwrap();
        let _ = gate.blocking_recv();
    });
    started.blocking_recv().unwrap();
    runtime.block_on(check_scheduling(ASOF_SQL, Some(release)));
    runtime.block_on(worker).unwrap();
}

#[tokio::test]
async fn ordered_fragmented_inputs_fall_back() {
    let rows = ordered_input();
    let record = combined(&rows);
    let fragmented = Batch::table(
        (0..record.num_rows())
            .step_by(64)
            .map(|start| record.slice(start, 64))
            .collect(),
        crate::BatchMetadata::default(),
    )
    .unwrap();
    for (query, left, right) in [
        (CUMULATIVE, &fragmented, &rows),
        (ASOF_SQL, &rows, &fragmented),
        (ASOF_SQL, &fragmented, &rows),
    ] {
        let runtime = DataFusionRuntime::with_batch_templates(
            DataFusionConfig::default(),
            Arc::default(),
            true,
        )
        .unwrap();
        let mut bindings = BTreeMap::from([("input".into(), left.clone())]);
        if query == ASOF_SQL {
            bindings.insert("reference".into(), right.clone());
        }
        let output = runtime.sql(query, &bindings, None).await.unwrap();
        assert!(
            !runtime.metrics()[0]
                .physical_plan
                .contains("CalcFlowOrdered")
        );
        assert_eq!(output.num_rows(), rows.num_rows());
    }
}

#[tokio::test]
async fn ordered_asof_checks_all_right_peers_before_copying_aligned_values() {
    let left = batch(&[
        (1, 1, "A", None),
        (1, 2, "B", None),
        (2, 3, "A", None),
        (2, 4, "B", None),
    ]);
    // The first block looks aligned, but a later block contains the winner.
    let split = batch(&[
        (1, 1, "A", Some(1.0)),
        (1, 2, "B", Some(2.0)),
        (1, 4, "A", Some(4.0)),
        (2, 5, "A", Some(5.0)),
    ]);
    // Matching row counts alone do not prove uniqueness or key equality.
    let duplicate = batch(&[
        (1, 1, "A", Some(1.0)),
        (1, 2, "A", Some(2.0)),
        (2, 3, "B", Some(3.0)),
        (2, 4, "A", Some(4.0)),
    ]);
    for right in [&split, &duplicate] {
        let (name, output) = finite_query(ASOF_SQL, &left, right).await;
        assert!(name.contains("CalcFlowOrderedAsofExec"), "{name}");
        assert_eq!(
            asof_rows(&output),
            asof_rows(&reference(ASOF_SQL, &left, right).await)
        );
    }
}
