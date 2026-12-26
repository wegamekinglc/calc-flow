use std::{collections::BTreeMap, sync::Arc};

use datafusion::{
    arrow::{
        array::{ArrayRef, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
        compute::concat_batches,
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    },
    execution::memory_pool::{GreedyMemoryPool, MemoryPool},
};

use crate::{Batch, BatchMetadata, DataFusionConfig, DataFusionRuntime};

fn input() -> Batch {
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(TimestampMicrosecondArray::from_iter_values(
            (1..=30).chain(1..=30),
        )),
        Arc::new(UInt64Array::from_iter_values((1..=30).chain(1..=30))),
        Arc::new(StringArray::from_iter_values(
            std::iter::repeat_n("a", 30).chain(std::iter::repeat_n("b", 30)),
        )),
        Arc::new(Float64Array::from_iter_values(
            (1..=30).chain(101..=130).map(f64::from),
        )),
    ];
    let record = RecordBatch::try_new(schema, columns).unwrap();
    Batch::table(
        vec![record.slice(0, 17), record.slice(17, 43)],
        BatchMetadata::default(),
    )
    .unwrap()
}

#[tokio::test]
async fn p3_actual_sql_two_avg_frames_use_one_sorted_node_and_keep_datafusion_limits() {
    let tables = BTreeMap::from([("input".to_owned(), input())]);
    let query = "SELECT symbol, event_time, sequence, AVG(price) OVER (PARTITION BY symbol ORDER BY event_time, sequence ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS fast, AVG(price) OVER (PARTITION BY symbol ORDER BY event_time, sequence ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS slow FROM input ORDER BY symbol, event_time, sequence";
    let config = DataFusionConfig {
        batch_size: 3,
        target_partitions: 1,
        ..DataFusionConfig::default()
    };
    let reference = DataFusionRuntime::new(DataFusionConfig {
        enable_rolling_rewrite: false,
        ..config
    })
    .unwrap();
    let expected = reference.sql(query, &tables, None).await.unwrap();
    let runtime = DataFusionRuntime::new(config).unwrap();
    let actual = runtime.sql(query, &tables, None).await.unwrap();
    let metric = runtime.metrics().pop().unwrap();
    assert_eq!(metric.rolling_rewritten_windows, 2);
    assert!(
        metric
            .physical_plan
            .contains("CalcFlowRollingExec: windows=2, route=sorted_partitions"),
        "{}",
        metric.physical_plan
    );
    let actual = actual.table_payload().unwrap();
    assert!(actual.batches().len() > 1);
    let actual = concat_batches(actual.schema(), actual.batches()).unwrap();
    let expected = expected.table_payload().unwrap();
    let expected = concat_batches(expected.schema(), expected.batches()).unwrap();
    assert_eq!(
        actual.project(&[0, 1, 2]).unwrap(),
        expected.project(&[0, 1, 2]).unwrap()
    );
    for index in [3, 4] {
        let actual = actual
            .column(index)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let expected = expected
            .column(index)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!(
            actual
                .iter()
                .map(|value| value.map(f64::to_bits))
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.map(f64::to_bits))
                .collect::<Vec<_>>()
        );
    }
    let pool = Arc::new(GreedyMemoryPool::new(0));
    let bounded = DataFusionRuntime::with_benchmark_pool(config, pool.clone()).unwrap();
    assert!(bounded.sql(query, &tables, None).await.is_err());
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn mixed_non_count_windows_rewrite_eligible_rolling_and_preserve_ordering() {
    let tables = BTreeMap::from([("input".to_owned(), input())]);
    let query = "SELECT symbol, event_time, sequence, \
        AVG(price) OVER (PARTITION BY symbol ORDER BY event_time, sequence ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS fast, \
        SUM(price) OVER (PARTITION BY symbol ORDER BY event_time) AS run_sum, \
        AVG(price) OVER (PARTITION BY symbol) AS part_avg \
        FROM input ORDER BY symbol, event_time, sequence";
    let config = DataFusionConfig {
        batch_size: 8,
        target_partitions: 2,
        min_rows_per_partition: 1,
        ..DataFusionConfig::default()
    };
    let reference = DataFusionRuntime::new(DataFusionConfig {
        enable_rolling_rewrite: false,
        ..config
    })
    .unwrap();
    let expected = reference.sql(query, &tables, None).await.unwrap();
    let runtime = DataFusionRuntime::new(config).unwrap();
    let actual = runtime.sql(query, &tables, None).await.unwrap();
    let metric = runtime.metrics().pop().unwrap();
    assert_eq!(metric.rolling_rewritten_windows, 1);
    assert_eq!(metric.sort_operator_count, 1, "{}", metric.physical_plan);
    assert!(metric.physical_plan.contains("CalcFlowRollingExec"));
    let actual = actual.table_payload().unwrap();
    let expected = expected.table_payload().unwrap();
    assert_eq!(
        concat_batches(actual.schema(), actual.batches()).unwrap(),
        concat_batches(expected.schema(), expected.batches()).unwrap()
    );
}

#[tokio::test]
async fn calc_flow_rolling_exec_with_new_children_preserves_output_ordering() {
    use datafusion::physical_plan::ExecutionPlanProperties;

    let runtime = DataFusionRuntime::new(DataFusionConfig {
        target_partitions: 1,
        ..DataFusionConfig::default()
    })
    .unwrap();
    let ctx = runtime.incremental_planner_context(60);
    let batch = input();
    let records = batch.table_payload().unwrap().batches().to_vec();
    let schema = batch.table_payload().unwrap().schema().clone();
    let mem = datafusion::datasource::MemTable::try_new(schema, vec![records]).unwrap();
    ctx.register_table("input", Arc::new(mem)).unwrap();
    let df = ctx
        .sql(
            "SELECT symbol, event_time, sequence, \
             AVG(price) OVER (PARTITION BY symbol ORDER BY event_time, sequence ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS fast \
             FROM input",
        )
        .await
        .unwrap();
    let plan = df.create_physical_plan().await.unwrap();
    let rolling = find_rolling_exec(&plan).expect("CalcFlowRollingExec present");
    let before = rolling.output_ordering().cloned();
    assert!(before.is_some());
    let child = Arc::clone(rolling.children()[0]);
    #[allow(deprecated)]
    let rebuilt = rolling.with_new_children(vec![child]).unwrap();
    assert_eq!(rebuilt.output_ordering().cloned(), before);
}

#[tokio::test]
async fn filtered_sliding_window_is_never_rewritten_beside_eligible_window() {
    let tables = BTreeMap::from([("input".to_owned(), input())]);
    let query = "SELECT symbol, event_time, sequence, \
        AVG(price) FILTER (WHERE price > 15.0) OVER (PARTITION BY symbol ORDER BY event_time ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS filtered_avg, \
        AVG(price) OVER (PARTITION BY symbol ORDER BY event_time, sequence ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS fast \
        FROM input ORDER BY symbol, event_time, sequence";
    let config = DataFusionConfig {
        target_partitions: 1,
        ..DataFusionConfig::default()
    };
    let expected = DataFusionRuntime::new(DataFusionConfig {
        enable_rolling_rewrite: false,
        ..config
    })
    .unwrap()
    .sql(query, &tables, None)
    .await
    .unwrap();
    let runtime = DataFusionRuntime::new(config).unwrap();
    let actual = runtime.sql(query, &tables, None).await.unwrap();
    let metric = runtime.metrics().pop().unwrap();
    assert_eq!(metric.rolling_rewritten_windows, 1);
    let actual = actual.table_payload().unwrap();
    let expected = expected.table_payload().unwrap();
    assert_eq!(
        concat_batches(actual.schema(), actual.batches()).unwrap(),
        concat_batches(expected.schema(), expected.batches()).unwrap()
    );
}

fn find_rolling_exec(
    plan: &Arc<dyn datafusion::physical_plan::ExecutionPlan>,
) -> Option<Arc<dyn datafusion::physical_plan::ExecutionPlan>> {
    if plan.name() == "CalcFlowRollingExec" {
        return Some(Arc::clone(plan));
    }
    for child in plan.children() {
        if let Some(found) = find_rolling_exec(child) {
            return Some(found);
        }
    }
    None
}
