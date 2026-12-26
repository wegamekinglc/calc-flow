use super::*;
use crate::{BatchMetadata, expression::parse_select_query};
use datafusion::arrow::array::{ArrayRef, Int64Array, StringArray};

fn stage(sql: &str) -> ChainStageSpec {
    let query = parse_select_query(sql).unwrap();
    ChainStageSpec {
        stage: ChainStageTemplate::Native(Arc::new(
            NativeExprTemplate::from_query(&query).unwrap(),
        )),
        input_schema: None,
        output_schema: None,
    }
}

#[tokio::test]
async fn shared_columns_stay_fused_across_chunk_groups() {
    // Charging all five backing buffers per chunk would exceed 1 GiB.
    let input = |rows| {
        let data: ArrayRef = Arc::new(Int64Array::from_iter_values(rows));
        RecordBatch::try_from_iter(["a", "b", "c", "d", "e"].map(|name| (name, Arc::clone(&data))))
            .unwrap()
    };
    let full = input(0..500_000);
    let shared = (0..full.num_rows())
        .step_by(8192)
        .map(|start| full.slice(start, (full.num_rows() - start).min(8192)))
        .collect();
    let separate = (0..500_000)
        .step_by(8192)
        .map(|start| input(start..(start + 8192).min(500_000)))
        .collect();
    let stages = [
        stage("SELECT *, a + b AS subtotal FROM input"),
        stage("SELECT subtotal + e AS total FROM input"),
    ];
    for (records, workers) in [(vec![full], 4), (shared, 1), (separate, 4)] {
        let batch = Batch::table(records, BatchMetadata::default()).unwrap();
        let output = try_execute_fused_chain(&stages, &batch, workers)
            .await
            .unwrap()
            .expect("visible slices fit the per-stage budget");
        assert_eq!(output.stage_output_rows, [500_000, 500_000]);
        assert_eq!(output.lanes, workers);
        let records = output.batch.table_payload().unwrap().batches();
        assert_eq!(records.len(), 62);
        let last = records.last().unwrap();
        let values = last
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(values.value(last.num_rows() - 1), 3 * 499_999);
    }
}

#[test]
fn stage_budget_counts_visible_strings_and_nulls_at_the_limit() {
    let data: ArrayRef = Arc::new(StringArray::from(vec![
        Some("before"),
        Some("abc"),
        None,
        Some("after"),
    ]));
    let sliced = RecordBatch::try_from_iter([("s", data.slice(1, 2))]).unwrap();
    // Three i32 offsets, three string bytes and one validity byte.
    let start = MAX_SQL_RESULT_BYTES - 16;
    let mut rows = [MAX_SQL_RESULT_ROWS - 2];
    let mut bytes = [start];
    record_stage_budget(&sliced, 0, &mut rows, &mut bytes).unwrap();
    assert_eq!(rows, [MAX_SQL_RESULT_ROWS]);
    assert_eq!(bytes, [MAX_SQL_RESULT_BYTES]);
    assert!(record_stage_budget(&sliced, 0, &mut [0], &mut [start + 1]).is_err());
    assert!(record_stage_budget(&sliced, 0, &mut [MAX_SQL_RESULT_ROWS - 1], &mut [0]).is_err());
    assert!(record_stage_budget(&sliced, 0, &mut [0], &mut [usize::MAX]).is_err());
}

#[test]
fn merged_groups_enforce_the_budget_of_every_stage() {
    let group = |rows, bytes| ChunkGroupStats {
        records: Vec::new(),
        stage_rows: vec![rows, 1],
        stage_bytes: vec![bytes, 8],
    };
    let merge = |rows, bytes| {
        merge_group_stats(
            vec![
                group(MAX_SQL_RESULT_ROWS - 1, MAX_SQL_RESULT_BYTES - 8),
                group(rows, bytes),
            ],
            2,
        )
    };
    assert!(merge(1, 8).is_ok());
    assert!(merge(1, 9).is_err());
    assert!(merge(2, 8).is_err());
}

#[tokio::test]
async fn filtered_chain_accounts_for_rows_after_each_stage() {
    let data: ArrayRef = Arc::new(Int64Array::from_iter_values(0..16));
    let shared = RecordBatch::try_from_iter([("n", data)]).unwrap();
    let independent = RecordBatch::try_from_iter([(
        "n",
        Arc::new(Int64Array::from_iter_values(16..24)) as ArrayRef,
    )])
    .unwrap();
    let batch = Batch::table(
        vec![shared.slice(0, 8), shared.slice(8, 8), independent],
        BatchMetadata::default(),
    )
    .unwrap();
    let stages = [
        stage("SELECT n, n + n AS twice FROM input WHERE n >= 8"),
        stage("SELECT twice + n AS total FROM input WHERE n < 19"),
    ];
    let result = try_execute_fused_chain(&stages, &batch, 1)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(result.stage_output_rows, [16, 11]);
    assert_eq!(result.lanes, 1);
    let records = result.batch.table_payload().unwrap().batches();
    assert_eq!(records.len(), 2);
    let tail = records[1]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(tail.values().as_ref(), &[48, 51, 54]);
}

#[test]
fn stage_budget_includes_nested_child_values_and_counts_aliases_separately() {
    use datafusion::arrow::{array::ListArray, datatypes::Int64Type};

    let list: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>([
        Some(vec![Some(1), Some(2)]),
        None,
    ]));
    let record = RecordBatch::try_from_iter([("a", Arc::clone(&list)), ("b", list)]).unwrap();
    let mut bytes = [0];
    record_stage_budget(&record, 0, &mut [0], &mut bytes).unwrap();
    // Each alias includes three offsets, the list validity and both child values.
    assert_eq!(bytes, [2 * (12 + 1 + 16)]);
    // Slicing a list retains its child array, which Arrow still counts.
    let tail = record.slice(1, 1);
    let mut bytes = [0];
    record_stage_budget(&tail, 0, &mut [0], &mut bytes).unwrap();
    assert_eq!(bytes, [2 * (8 + 1 + 16)]);
}
