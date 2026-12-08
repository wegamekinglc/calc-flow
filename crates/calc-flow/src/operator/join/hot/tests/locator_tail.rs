use super::*;
use crate::operator::join::runs::GLOBAL_LOCATOR_COPY_ROWS;
use datafusion::arrow::{compute::concat_batches, datatypes::Int64Type, ipc::reader::FileReader};
use std::io::Cursor;

const ROWS: u64 = 65_536;
const GROUP_ROWS: u64 = 64;
const CUT: u64 = 49_152;
const FIRST_TIME: i64 = -32_768;

fn time(row: u64) -> i64 {
    FIRST_TIME + i64::try_from(row).unwrap()
}

fn operator() -> StreamJoinOperator {
    let spec = StreamJoinSpec::inner(
        ["symbol"],
        ["symbol"],
        "event_time",
        "event_time",
        JoinTimeBounds::from_micros(0, 0).unwrap(),
        JoinStateLimits::new(ROWS, 64 << 20, ROWS).unwrap(),
    )
    .unwrap()
    .with_prefixes("left", "right")
    .unwrap();
    let mut operator =
        StreamJoinOperator::new("hot", quote_schema(), quote_schema(), spec).unwrap();
    operator.enable_native_checkpoint().unwrap();
    operator
}

fn admission() -> RecordBatch {
    let names: Vec<_> = (0..ROWS / GROUP_ROWS)
        .map(|group| format!("S{group:04}"))
        .collect();
    RecordBatch::try_new(
        quote_schema(),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from_iter_values((0..ROWS).map(time))
                    .with_timezone("UTC"),
            ),
            Arc::new(UInt64Array::from_iter_values(0..ROWS)),
            Arc::new(StringArray::from_iter_values((0..ROWS).map(|row| {
                names[usize::try_from(row / GROUP_ROWS).unwrap()].as_str()
            }))),
            Arc::new(Float64Array::from_iter_values((0..ROWS).map(|_| 1.0))),
        ],
    )
    .unwrap()
}

async fn feed(
    operator: &mut StreamJoinOperator,
    job: &StreamJobContext,
    ingress: &str,
    record: RecordBatch,
) -> Vec<crate::StreamMessage> {
    let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
    operator
        .process_data(
            ingress,
            Batch::table(vec![record], BatchMetadata::default()).unwrap(),
            &hot_context(job),
            &mut collector,
        )
        .await
        .unwrap();
    collector.drain("output")
}

async fn advance(operator: &mut StreamJoinOperator, job: &StreamJobContext, row: u64) -> usize {
    GLOBAL_LOCATOR_COPY_ROWS.set(0);
    operator
        .on_ingress_progress(
            "right",
            &hot_progress_context(job, time(row), crate::EdgeBudget::default()),
        )
        .await
        .unwrap();
    GLOBAL_LOCATOR_COPY_ROWS.get()
}

fn verify_wire(
    snapshot: &crate::OperatorStateSnapshot,
    first: u64,
    head: u64,
    retained_rows: u64,
    retained_bytes: u64,
) {
    let control: serde_json::Value =
        serde_json::from_slice(snapshot.segments["control"].bytes()).unwrap();
    let left = &control["sides"][0];
    assert_eq!(left["expiration_head"], head);
    assert_eq!(left["rows"], retained_rows);
    assert_eq!(left["bytes"], retained_bytes);

    let index = FileReader::try_new(
        Cursor::new(snapshot.segments["left/expiration"].bytes()),
        None,
    )
    .unwrap()
    .next()
    .unwrap()
    .unwrap();
    assert_eq!(index.num_rows(), usize::try_from(ROWS - first).unwrap());
    assert!(
        index
            .column(2)
            .as_primitive::<Int64Type>()
            .values()
            .iter()
            .copied()
            .eq((first..ROWS).map(time))
    );
    assert!(
        index
            .column(3)
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .eq(first..ROWS)
    );
    assert!(
        index
            .column(6)
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .all(|value| *value == head)
    );
    assert!(
        index
            .column(7)
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .all(|value| *value == ROWS - first)
    );
}

fn verify_matches(
    operator: &StreamJoinOperator,
    input: &RecordBatch,
    messages: Vec<crate::StreamMessage>,
) {
    let schema = operator.output_ports()[0].schema().unwrap();
    let mut batches = Vec::new();
    for message in &messages {
        batches.extend_from_slice(
            message
                .as_data()
                .unwrap()
                .table_payload()
                .unwrap()
                .batches(),
        );
    }
    let actual = concat_batches(schema, &batches).unwrap();
    let expected = RecordBatch::try_new(
        schema.clone(),
        input
            .columns()
            .iter()
            .chain(input.columns())
            .cloned()
            .collect(),
    )
    .unwrap();
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn watermark_reclaims_global_expiration_without_copying_live_rows() {
    let job = StreamJobContext::new(
        1,
        "fingerprint",
        JsonMap::new(),
        None,
        CancellationToken::new(),
    );
    let mut original = operator();
    let input = admission();
    assert!(
        feed(&mut original, &job, "left", input.clone())
            .await
            .is_empty()
    );
    assert_eq!(advance(&mut original, &job, CUT - 1).await, 0);
    let before = original.status().left;
    assert_eq!(before.evicted_rows, CUT - 1);
    assert_eq!(before.retained_rows, ROWS - CUT + 1);
    let old_cut = native_snapshot(&mut original).await;
    verify_wire(
        &old_cut,
        0,
        CUT - 1,
        before.retained_rows,
        before.retained_bytes,
    );

    let mut restored_before = operator();
    restored_before.restore_native(&old_cut).unwrap();
    assert_eq!(
        restored_before.status().left.retained_bytes,
        before.retained_bytes
    );
    let copied = [
        advance(&mut original, &job, CUT).await,
        advance(&mut restored_before, &job, CUT).await,
    ];
    let after = restored_before.status().left;
    assert_eq!(after.evicted_rows, CUT);
    assert_eq!(after.retained_rows, ROWS - CUT);
    assert!(after.retained_bytes < before.retained_bytes);
    assert_eq!(original.status().left.retained_bytes, after.retained_bytes);
    let new_cut = native_snapshot(&mut restored_before).await;
    verify_wire(&new_cut, CUT, 0, after.retained_rows, after.retained_bytes);

    let mut restored_after = operator();
    restored_after.restore_native(&new_cut).unwrap();
    assert_eq!(
        restored_after.status().left.retained_bytes,
        after.retained_bytes
    );
    let live = input.slice(
        usize::try_from(CUT).unwrap(),
        usize::try_from(ROWS - CUT).unwrap(),
    );
    for mut owner in [original, restored_before, restored_after] {
        let matches = feed(&mut owner, &job, "right", live.clone()).await;
        verify_matches(&owner, &live, matches);
    }
    assert_eq!(
        copied,
        [0, 0],
        "explicit copies of live global expiration locators"
    );
}
