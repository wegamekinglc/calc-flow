use super::{
    JoinSide, JoinStateLimits, JoinTimeBounds,
    runs::{
        Incoming, RouteInput, RunOutputContext, RunState, count_hot_keys, merge_visits,
        reset_merge_visits, reset_run_lookups, run_lookups,
    },
};
use crate::operator::keyed::{GroupId, KeySchema, KeyStore, MORSEL_ROWS};
use crate::{Batch, DataFusionConfig, DataFusionRuntime, EdgeBudget, EventTime};
use datafusion::arrow::{
    array::{Array, ArrayRef, DictionaryArray, Int32Array, Int64Array, ListArray, StringArray},
    datatypes::{DataType, Field, Int32Type, Int64Type, Schema},
    record_batch::RecordBatch,
};
use std::sync::Arc;

fn record(keys: &[i64], values: &[i64]) -> RecordBatch {
    RecordBatch::try_from_iter(vec![
        ("key", Arc::new(Int64Array::from(keys.to_vec())) as ArrayRef),
        (
            "value",
            Arc::new(Int64Array::from(values.to_vec())) as ArrayRef,
        ),
    ])
    .unwrap()
}

fn incoming(
    record: &RecordBatch,
    groups: Vec<GroupId>,
    times: &[i64],
    row_ids: &[u64],
    retain: Vec<bool>,
    next_row_id: u64,
) -> Incoming {
    let input = RouteInput::new(
        record,
        &[],
        times.iter().copied().map(EventTime::from_micros).collect(),
        row_ids.to_vec(),
        datafusion::arrow::array::BooleanArray::from(retain),
        next_row_id,
    )
    .unwrap();
    Incoming::new(input, groups).unwrap()
}

fn state(match_limit: u64) -> RunState {
    RunState::new(
        "run-test",
        JoinStateLimits::new(100, 1_000_000, match_limit).unwrap(),
        JoinTimeBounds::from_micros(0, 0).unwrap(),
    )
    .unwrap()
}

pub(super) fn output_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("left_value", DataType::Int64, false),
        Field::new("right_value", DataType::Int64, false),
    ]))
}

fn output_record(batch: &Batch) -> &RecordBatch {
    &batch.table_payload().unwrap().batches()[0]
}

fn sequences(output: &[Batch]) -> Vec<u64> {
    output
        .iter()
        .map(|batch| batch.metadata().sequence())
        .collect()
}

fn values(batch: &Batch, column: usize) -> Vec<i64> {
    output_record(batch)
        .column(column)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .values()
        .to_vec()
}

#[test]
fn test_run_probe_orders_locators_by_time_then_physical_row_id() {
    let mut state = state(100);
    let left = record(&[1, 1, 1], &[10, 11, 12]);
    let left = incoming(
        &left,
        vec![GroupId::new(0).unwrap(); 3],
        &[20, 10, 20],
        &[0, 1, 2],
        vec![true; 3],
        3,
    );
    let seeded = state
        .apply(
            JoinSide::Left,
            left,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::new(100, 1_000_000).unwrap(),
        )
        .unwrap();
    assert!(seeded.is_empty());

    let right = record(&[1, 1], &[100, 101]);
    let right = incoming(
        &right,
        vec![GroupId::new(0).unwrap(); 2],
        &[20, 10],
        &[0, 1],
        vec![false; 2],
        2,
    );
    let output = state
        .apply(
            JoinSide::Right,
            right,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::new(100, 1_000_000).unwrap(),
        )
        .unwrap();
    assert_eq!(output.len(), 1);
    assert_eq!(values(&output[0], 0), [10, 12, 11]);
    assert_eq!(values(&output[0], 1), [100, 100, 101]);
    assert_eq!(sequences(&output), [0]);
    assert_eq!(state.rows(JoinSide::Left), 3);
    assert_eq!(state.rows(JoinSide::Right), 0);
}

#[test]
fn test_prepared_outputs_release_unretained_input_before_commit() {
    let (mut state, _) = fanout_state(2);
    let right = record(&[1], &[100]);
    let key = Arc::downgrade(right.column(0));
    let input = incoming(
        &right,
        vec![GroupId::new(0).unwrap()],
        &[10],
        &[0],
        vec![false],
        1,
    );
    drop(right);
    let prepared = state
        .prepare_batch_sync(
            JoinSide::Right,
            vec![input],
            RunOutputContext::new(&output_schema(), Some(&[1, 3]), 2, EdgeBudget::default()),
            &mut || Ok(()),
        )
        .unwrap();
    assert_eq!(key.strong_count(), 0);
    assert_eq!(prepared.matched_rows(), 2);
    assert_eq!(state.next_row_id(JoinSide::Right), 0);
    let output = prepared.commit(&mut state).unwrap();
    assert_eq!(values(&output[0][0], 0), [0, 1]);
    assert_eq!(values(&output[0][0], 1), [100, 100]);
    assert_eq!(sequences(&output[0]), [0]);
    assert_eq!(state.next_row_id(JoinSide::Right), 1);
}

#[test]
fn test_later_morsel_sequence_overflow_fails_before_emission() {
    let (mut state, first) = fanout_state(3);
    state.restore_counters([3, 0], u64::MAX - 3, 0);
    let second = incoming(
        &record(&[1], &[200]),
        vec![GroupId::new(0).unwrap()],
        &[10],
        &[1],
        vec![false],
        2,
    );
    let error = state
        .prepare_batch_sync(
            JoinSide::Right,
            vec![first, second],
            RunOutputContext::new(
                &output_schema(),
                Some(&[1, 3]),
                2,
                EdgeBudget::new(1, 4096).unwrap(),
            ),
            &mut || Ok(()),
        )
        .err()
        .expect("second morsel exceeds the output sequence range");
    assert!(
        error.to_string().contains("output sequence overflowed"),
        "{error}"
    );
    assert_eq!(state.next_output_sequence(), u64::MAX - 3);
    assert_eq!(state.next_row_id(JoinSide::Right), 0);
}

#[test]
fn test_stale_unmatched_morsel_cannot_rewind_row_ids() {
    let mut state = state(10);
    let row = record(&[1], &[100]);
    let schema = output_schema();
    let prepare = |state: &mut RunState, row_id| {
        let input = incoming(
            &row,
            vec![GroupId::new(0).unwrap()],
            &[10],
            &[row_id],
            vec![false],
            row_id + 1,
        );
        state
            .prepare_batch_sync(
                JoinSide::Right,
                vec![input],
                RunOutputContext::new(&schema, Some(&[1, 3]), 2, EdgeBudget::default()),
                &mut || Ok(()),
            )
            .unwrap()
    };
    let empty = state
        .prepare_batch_sync(
            JoinSide::Right,
            Vec::new(),
            RunOutputContext::new(&schema, Some(&[1, 3]), 2, EdgeBudget::default()),
            &mut || Ok(()),
        )
        .unwrap();
    let earlier = prepare(&mut state, 0);
    let newer = prepare(&mut state, 1);
    newer.commit(&mut state).unwrap();
    assert!(earlier.commit(&mut state).is_err());
    assert!(empty.commit(&mut state).unwrap().is_empty());
    assert_eq!(state.next_row_id(JoinSide::Right), 2);
    assert_eq!(state.next_output_sequence(), 0);
}

#[test]
fn test_anti_empty_physical_message_can_commit_after_frontier_moves() {
    let mut state = state(10);
    let schema = record(&[], &[]).schema();
    let empty_batch =
        Batch::table(vec![record(&[], &[])], crate::BatchMetadata::default()).unwrap();
    let mut output = RunOutputContext::new(&schema, None, 2, EdgeBudget::default());
    output.join_type = super::StreamJoinType::LeftAnti;
    output.anti_left = Some(super::runs::AntiInput {
        batch: &empty_batch,
        null_ids: &[],
        retained_columns: None,
    });
    let empty = state
        .prepare_batch_sync(JoinSide::Left, Vec::new(), output, &mut || Ok(()))
        .unwrap();
    state
        .apply(
            JoinSide::Left,
            fanout_input(1, 0, true),
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    assert!(empty.commit(&mut state).unwrap().is_empty());
    assert_eq!(state.next_row_id(JoinSide::Left), 1);
}

#[test]
fn test_stale_left_semi_witness_cannot_commit_after_left_eviction() {
    let (mut state, right) = fanout_state(2);
    let schema = record(&[1], &[1]).schema();
    let mut output = RunOutputContext::new(&schema, None, 2, EdgeBudget::default());
    output.join_type = super::StreamJoinType::LeftSemi;
    let prepared = state
        .prepare_batch_sync(JoinSide::Right, vec![right], output, &mut || Ok(()))
        .unwrap();
    assert_eq!(prepared.matched_rows(), 2);
    state.evict_end(JoinSide::Left).unwrap();
    let error = prepared
        .commit(&mut state)
        .expect_err("eviction invalidated the witness positions");
    assert!(error.to_string().contains("stale"), "{error}");
    assert_eq!(state.next_output_sequence(), 0);
    assert_eq!(state.next_row_id(JoinSide::Right), 0);
}

#[test]
fn test_probe_storage_after_many_retired_runs() {
    fn bytes(retired: u64) -> u64 {
        let mut state = state(10);
        let schema = output_schema();
        let output = RunOutputContext::new(&schema, Some(&[1, 3]), 2, EdgeBudget::default());
        let left = record(&[1], &[8]);
        let group = GroupId::new(0).unwrap();
        for row in 0..=retired {
            let batch = incoming(&left, vec![group], &[10], &[row], vec![true], row + 1);
            state
                .apply_checked(JoinSide::Left, batch, output, &mut || Ok(()))
                .unwrap();
            if row < retired {
                assert_eq!(state.evict_end(JoinSide::Left).unwrap().retired_runs, 1);
            }
        }
        let probe = incoming(
            &record(&[1; 3], &[21, 22, 23]),
            vec![group; 3],
            &[10; 3],
            &[0, 1, 2],
            vec![false; 3],
            3,
        );
        let mut result = None;
        let cost = allocation_counter::measure(|| {
            result = Some(
                state
                    .apply_checked(JoinSide::Right, probe, output, &mut || Ok(()))
                    .unwrap(),
            );
        });
        let result = result.unwrap();
        assert_eq!(sequences(&result), [0]);
        assert_eq!(values(&result[0], 0), [8; 3]);
        assert_eq!(values(&result[0], 1), [21, 22, 23]);
        cost.bytes_total
    }
    let fresh = bytes(0);
    let aged = bytes(4096);
    println!("three-row probe after 0 vs 4096 retired runs allocated {fresh} and {aged} bytes");
    assert!(aged <= fresh * 2, "fresh={fresh}, aged={aged}");
}

#[test]
fn test_retained_run_shares_dense_input_buffers() {
    let record = record(&[1, 1], &[10, 11]);
    let expected = record
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let left = incoming(
        &record,
        vec![GroupId::new(0).unwrap(); 2],
        &[10, 20],
        &[0, 1],
        vec![true; 2],
        2,
    );
    let mut state = state(100);
    state
        .apply(
            JoinSide::Left,
            left,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let retained = state.retained(JoinSide::Left);
    let actual = retained[0]
        .2
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert!(std::ptr::eq(
        actual.values().as_ptr(),
        expected.values().as_ptr()
    ));
}

#[test]
fn test_match_limit_rejects_before_run_or_frontier_commit() {
    let mut state = state(1);
    let left = record(&[1, 1, 1], &[10, 11, 12]);
    let left = incoming(
        &left,
        vec![GroupId::new(0).unwrap(); 3],
        &[20, 10, 20],
        &[0, 1, 2],
        vec![true; 3],
        3,
    );
    state
        .apply(
            JoinSide::Left,
            left,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let before = state.snapshot();

    let right = record(&[1], &[100]);
    let right = incoming(
        &right,
        vec![GroupId::new(0).unwrap()],
        &[20],
        &[0],
        vec![true],
        1,
    );
    let error = state
        .apply(
            JoinSide::Right,
            right,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap_err();
    assert!(error.to_string().contains("match limit"));
    assert_eq!(state.rows(JoinSide::Right), 0);
    assert_eq!(state.next_row_id(JoinSide::Right), 0);
    assert_eq!(state.next_output_sequence(), 0);
    assert_eq!(state.snapshot().fingerprint(), before.fingerprint());
}

#[test]
fn test_probe_cursor_memory_is_bounded_by_the_morsel() {
    fn bytes(group: GroupId) -> u64 {
        let mut state = state(10);
        let left = incoming(&record(&[1], &[8]), vec![group], &[10], &[0], vec![true], 1);
        let schema = output_schema();
        let output = RunOutputContext::new(&schema, Some(&[1, 3]), 2, EdgeBudget::default());
        state
            .apply_checked(JoinSide::Left, left, output, &mut || Ok(()))
            .unwrap();
        let right = incoming(
            &record(&[1; 3], &[21, 22, 23]),
            vec![group; 3],
            &[10; 3],
            &[0, 1, 2],
            vec![false; 3],
            3,
        );
        let mut result = None;
        let cost = allocation_counter::measure(|| {
            result = Some(
                state
                    .apply_checked(JoinSide::Right, right, output, &mut || Ok(()))
                    .unwrap(),
            );
        });
        let result = result.unwrap();
        assert_eq!(sequences(&result), [0]);
        assert_eq!(values(&result[0], 0), [8; 3]);
        assert_eq!(values(&result[0], 1), [21, 22, 23]);
        cost.bytes_total
    }
    let dense = bytes(GroupId::new(0).unwrap());
    let sparse = bytes(GroupId::new(32_768).unwrap());
    println!("three-row probe allocated {dense} bytes for key 0 and {sparse} for key 32768");
    assert!(sparse <= dense * 2, "dense={dense}, sparse={sparse}");
}

#[test]
fn test_sparse_cursor_handles_time_reversal_and_missing_keys() {
    let mut state = state(10);
    let group = GroupId::new(32_768).unwrap();
    let missing = GroupId::new(32_769).unwrap();
    let schema = output_schema();
    let output = RunOutputContext::new(&schema, Some(&[1, 3]), 2, EdgeBudget::default());
    let left = incoming(
        &record(&[1; 2], &[8, 9]),
        vec![group; 2],
        &[10, 15],
        &[0, 1],
        vec![true; 2],
        2,
    );
    state
        .apply_checked(JoinSide::Left, left, output, &mut || Ok(()))
        .unwrap();
    let right = incoming(
        &record(&[1, 2, 1], &[21, 22, 23]),
        vec![group, missing, group],
        &[15, 15, 10],
        &[0, 1, 2],
        vec![false; 3],
        3,
    );
    let result = state
        .apply_checked(JoinSide::Right, right, output, &mut || Ok(()))
        .unwrap();
    assert_eq!(sequences(&result), [0]);
    assert_eq!(values(&result[0], 0), [9, 8]);
    assert_eq!(values(&result[0], 1), [21, 23]);
}

#[test]
fn test_shared_key_routing_preserves_sparse_ids_and_skips_retention_work() {
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let mut keys = KeyStore::new(
        KeySchema::groupable(vec![Arc::new(Field::new("key", DataType::Int64, false))]).unwrap(),
        runtime.incremental_reservation("join-run-test"),
    );
    let left_record = record(&[1, 1], &[10, 11]);
    let left = Incoming::route(
        RouteInput::new(
            &left_record,
            &[0],
            vec![EventTime::from_micros(10), EventTime::from_micros(10)],
            vec![0, 2],
            datafusion::arrow::array::BooleanArray::from(vec![true, false]),
            3,
        )
        .unwrap(),
        &mut keys,
        &mut || Ok(()),
    )
    .unwrap();
    let mut state = state(100);
    state
        .apply(
            JoinSide::Left,
            left,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    assert_eq!(state.rows(JoinSide::Left), 1);
    assert_eq!(state.next_row_id(JoinSide::Left), 3);

    let right_record = record(&[1], &[100]);
    let right = Incoming::route(
        RouteInput::new(
            &right_record,
            &[0],
            vec![EventTime::from_micros(10)],
            vec![0],
            datafusion::arrow::array::BooleanArray::from(vec![false]),
            1,
        )
        .unwrap(),
        &mut keys,
        &mut || Ok(()),
    )
    .unwrap();
    let output = state
        .apply(
            JoinSide::Right,
            right,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    assert_eq!(values(&output[0], 0), [10]);
    assert_eq!(state.rows(JoinSide::Right), 0);
}

#[test]
fn test_retained_row_and_byte_limits_reject_the_whole_run() {
    let source = record(&[1, 1], &[10, 11]);
    let make_incoming = || {
        incoming(
            &source,
            vec![GroupId::new(0).unwrap(); 2],
            &[10, 10],
            &[0, 1],
            vec![true, true],
            2,
        )
    };
    let mut rows_limited = RunState::new(
        "row-limit",
        JoinStateLimits::new(1, 1_000_000, 100).unwrap(),
        JoinTimeBounds::from_micros(0, 0).unwrap(),
    )
    .unwrap();
    rows_limited
        .apply(
            JoinSide::Left,
            make_incoming(),
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap_err();
    assert_eq!(rows_limited.rows(JoinSide::Left), 0);
    assert_eq!(rows_limited.next_row_id(JoinSide::Left), 0);

    let mut measured = state(100);
    measured
        .apply(
            JoinSide::Left,
            make_incoming(),
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let bytes = measured.bytes(JoinSide::Left);
    let mut bytes_limited = RunState::new(
        "byte-limit",
        JoinStateLimits::new(100, u64::try_from(bytes - 1).unwrap(), 100).unwrap(),
        JoinTimeBounds::from_micros(0, 0).unwrap(),
    )
    .unwrap();
    bytes_limited
        .apply(
            JoinSide::Left,
            make_incoming(),
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap_err();
    assert_eq!(bytes_limited.rows(JoinSide::Left), 0);
    assert_eq!(bytes_limited.bytes(JoinSide::Left), 0);
    assert_eq!(bytes_limited.next_row_id(JoinSide::Left), 0);
}

pub(super) fn fanout_input(rows: usize, first_value: i64, retain: bool) -> Incoming {
    let values = (0..rows)
        .map(|row| first_value + i64::try_from(row).unwrap())
        .collect::<Vec<_>>();
    incoming(
        &record(&vec![1; rows], &values),
        vec![GroupId::new(0).unwrap(); rows],
        &vec![10; rows],
        &(0..rows as u64).collect::<Vec<_>>(),
        vec![retain; rows],
        rows as u64,
    )
}

fn fanout_state_with_rows(left_rows: usize, right_rows: usize) -> (RunState, Incoming) {
    let mut state = state(100);
    state
        .apply(
            JoinSide::Left,
            fanout_input(left_rows, 0, true),
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    (state, fanout_input(right_rows, 100, false))
}

fn fanout_state(rows: usize) -> (RunState, Incoming) {
    fanout_state_with_rows(rows, 1)
}

#[test]
fn test_chunked_interval_output_reads_only_projected_match_coordinates() {
    let mut reads = Vec::new();
    for projection in [&[3][..], &[1], &[], &[1, 3]] {
        let mut state = RunState::new(
            "projected-interval",
            JoinStateLimits::new(100, 1_000_000, 100).unwrap(),
            JoinTimeBounds::from_micros(1, 1).unwrap(),
        )
        .unwrap();
        let schema = output_schema();
        state
            .apply(
                JoinSide::Left,
                fanout_input(8, 0, true),
                &schema,
                Some(&[1, 3]),
                2,
                EdgeBudget::default(),
            )
            .unwrap();
        let fields: Vec<_> = projection
            .iter()
            .map(|&index| Arc::clone(&schema.fields()[index / 2]))
            .collect();
        let schema = Arc::new(Schema::new(fields));
        let probe = incoming(
            &record(&[1; 11], &(100..111).collect::<Vec<_>>()),
            vec![GroupId::new(0).unwrap(); 11],
            &[11; 11],
            &(0..11).collect::<Vec<_>>(),
            vec![false; 11],
            11,
        );
        super::output_gather::COORDINATE_READS.set(0);
        let mut batches = Vec::new();
        let allocations = allocation_counter::measure(|| {
            batches = state
                .apply(
                    JoinSide::Right,
                    probe,
                    &schema,
                    Some(projection),
                    2,
                    EdgeBudget::new(7, 1_000_000).unwrap(),
                )
                .unwrap();
        });
        let visits = super::output_gather::COORDINATE_READS.get();
        println!("projection {projection:?} reads={visits} allocations={allocations:?}");
        reads.push(visits);
        assert_projected_fanout(&batches, projection);
    }
    // Eight retained rows for each incoming row span 22 windows across 13 chunks.
    assert_eq!(reads, [22, 88, 0, 110]);
}

fn assert_projected_fanout(batches: &[Batch], projection: &[usize]) {
    assert_eq!(sequences(batches), (0..13).collect::<Vec<_>>());
    for (chunk, batch) in batches.iter().enumerate() {
        let rows = chunk * 7..((chunk + 1) * 7).min(88);
        assert_eq!(batch.num_rows(), rows.len());
        assert_eq!(output_record(batch).num_columns(), projection.len());
        for (ordinal, &index) in projection.iter().enumerate() {
            let expected: Vec<_> = rows
                .clone()
                .map(|row| if index < 2 { row % 8 } else { 100 + row / 8 })
                .map(|value| i64::try_from(value).unwrap())
                .collect();
            assert_eq!(values(batch, ordinal), expected);
        }
    }
}

#[test]
fn test_chunked_run_gather_reads_each_incoming_match_span_once() {
    let (mut state, right) = fanout_state_with_rows(8, 11);
    super::output_gather::COORDINATE_READS.set(0);
    let output = state
        .apply(
            JoinSide::Right,
            right,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::new(7, 1_000_000).unwrap(),
        )
        .unwrap();
    let visits = super::output_gather::COORDINATE_READS.get();
    let expected = (100..111)
        .flat_map(|right| (0..8).map(move |left| (left, right)))
        .collect::<Vec<_>>();
    assert_eq!(sequences(&output), (0..13).collect::<Vec<_>>());
    for (record, pairs) in output.iter().zip(expected.chunks(7)) {
        let actual: Vec<_> = values(record, 0)
            .into_iter()
            .zip(values(record, 1))
            .collect();
        assert_eq!(actual, pairs);
    }
    assert_eq!(output.len(), 13);
    // A row can span two output chunks, so count incoming spans in each chunk.
    let spans: usize = expected
        .chunks(7)
        .map(|chunk| {
            1 + chunk
                .windows(2)
                .filter(|pair| pair[0].1 != pair[1].1)
                .count()
        })
        .sum();
    assert_eq!(spans, 22);
    assert_eq!(visits, expected.len() + spans);
}

fn estimated(batch: &Batch) -> usize {
    Batch::table(vec![output_record(batch).clone()], batch.metadata().clone())
        .unwrap()
        .estimated_bytes()
        .unwrap()
}

#[test]
fn test_selection_materialization_preflights_row_and_byte_chunks() {
    let (mut state, right) = fanout_state(3);
    let output = state
        .apply(
            JoinSide::Right,
            right,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::new(2, 1_000_000).unwrap(),
        )
        .unwrap();
    assert_eq!(
        output.iter().map(Batch::num_rows).collect::<Vec<_>>(),
        [2, 1]
    );
    assert_eq!(sequences(&output), [0, 1]);
    assert_eq!(
        output
            .iter()
            .flat_map(|record| values(record, 0))
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );

    let (mut state, right) = fanout_state(3);
    let whole = state
        .apply(
            JoinSide::Right,
            right,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let whole_bytes = estimated(&whole[0]);
    let (mut state, right) = fanout_state(3);
    let split = state
        .apply(
            JoinSide::Right,
            right,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::new(100, whole_bytes - 1).unwrap(),
        )
        .unwrap();
    assert!(split.len() > 1);
    for batch in &split {
        assert!(estimated(batch) < whole_bytes);
    }
}

#[test]
fn test_one_byte_short_output_row_does_not_commit_input() {
    let (mut measured, right) = fanout_state(1);
    let output = measured
        .apply(
            JoinSide::Right,
            right,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let row_bytes = estimated(&output[0]);

    let (mut state, right) = fanout_state(1);
    let before = state.snapshot();
    let error = state
        .apply(
            JoinSide::Right,
            right,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::new(100, row_bytes - 1).unwrap(),
        )
        .unwrap_err();
    assert!(error.to_string().contains("output row"));
    assert_eq!(state.rows(JoinSide::Right), 0);
    assert_eq!(state.next_row_id(JoinSide::Right), 0);
    assert_eq!(state.next_output_sequence(), 0);
    assert_eq!(state.snapshot().fingerprint(), before.fingerprint());
}

fn complex_left(label_index: i32, value: i64) -> RecordBatch {
    let labels = DictionaryArray::<Int32Type>::new(
        Int32Array::from(vec![label_index]),
        Arc::new(StringArray::from(vec!["left-a", "left-b", "unused"])),
    );
    let lists = ListArray::from_iter_primitive::<Int64Type, _, _>([Some(vec![Some(value)])]);
    RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("key", DataType::Int64, false),
            Field::new(
                "label",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                false,
            ),
            Field::new("items", lists.data_type().clone(), false),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(labels),
            Arc::new(lists),
        ],
    )
    .unwrap()
}

#[test]
fn test_multi_owner_take_interleave_preserves_dictionary_and_nested_payloads() {
    let dictionary = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    let list = DataType::List(Arc::new(Field::new("item", DataType::Int64, true)));
    let schema = Arc::new(Schema::new(vec![
        Field::new("left_label", dictionary.clone(), false),
        Field::new("left_items", list, false),
        Field::new("right_value", DataType::Int64, false),
    ]));
    let mut state = state(100);
    for (label, value, row_id) in [(0, 7, 0), (1, 8, 1)] {
        let record = complex_left(label, value);
        let left = incoming(
            &record,
            vec![GroupId::new(0).unwrap()],
            &[10],
            &[row_id],
            vec![true],
            row_id + 1,
        );
        state
            .apply(
                JoinSide::Left,
                left,
                &schema,
                Some(&[1, 2, 4]),
                3,
                EdgeBudget::default(),
            )
            .unwrap();
    }
    let right_record = record(&[1], &[100]);
    let right = incoming(
        &right_record,
        vec![GroupId::new(0).unwrap()],
        &[10],
        &[0],
        vec![false],
        1,
    );
    super::reset_join_work();
    let output = state
        .apply(
            JoinSide::Right,
            right,
            &schema,
            Some(&[1, 2, 4]),
            3,
            EdgeBudget::default(),
        )
        .unwrap();
    let work = super::join_work();
    assert!(work.output_column_interleaves >= 2);
    assert!(work.output_column_takes >= 1);

    let labels = output_record(&output[0])
        .column(0)
        .as_any()
        .downcast_ref::<DictionaryArray<Int32Type>>()
        .unwrap();
    assert_eq!(
        labels.values().len(),
        2,
        "unused dictionary values are detached"
    );
    let labels =
        datafusion::arrow::compute::cast(output_record(&output[0]).column(0), &DataType::Utf8)
            .unwrap();
    let labels = labels.as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!((labels.value(0), labels.value(1)), ("left-a", "left-b"));
    let items = output_record(&output[0])
        .column(1)
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    for (row, expected) in [7, 8].into_iter().enumerate() {
        assert_eq!(
            items
                .value(row)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .as_ref(),
            [expected]
        );
    }
    assert_eq!(values(&output[0], 2), [100, 100]);
}

pub(super) fn eviction_state() -> RunState {
    let mut state = RunState::new(
        "run-test",
        JoinStateLimits::new(100, 1_000_000, 100).unwrap(),
        JoinTimeBounds::from_micros(10, 10).unwrap(),
    )
    .unwrap();
    for (values, times, first_id) in [([30, 10], [30, 10], 0), ([20, 40], [20, 40], 2)] {
        let record = record(&[1, 1], &values);
        let left = incoming(
            &record,
            vec![GroupId::new(0).unwrap(); 2],
            &times,
            &[first_id, first_id + 1],
            vec![true, true],
            first_id + 2,
        );
        state
            .apply(
                JoinSide::Left,
                left,
                &output_schema(),
                Some(&[1, 3]),
                2,
                EdgeBudget::default(),
            )
            .unwrap();
    }
    state
}

#[test]
fn test_tiny_ordered_append_merges_without_visiting_every_old_identity() {
    const ROWS: i64 = 256;
    let mut state = RunState::new(
        "ordered-merge",
        JoinStateLimits::new(1024, 1_000_000, 1024).unwrap(),
        JoinTimeBounds::from_micros(1000, 1000).unwrap(),
    )
    .unwrap();
    let group = GroupId::new(0).unwrap();
    let apply = |state: &mut RunState, side, times: &[i64], ids: &[u64], values: &[i64]| {
        let rows = times.len();
        let batch = incoming(
            &record(&vec![1; rows], values),
            vec![group; rows],
            times,
            ids,
            vec![true; rows],
            ids.last().unwrap() + 1,
        );
        state
            .apply(
                side,
                batch,
                &output_schema(),
                Some(&[1, 3]),
                2,
                EdgeBudget::default(),
            )
            .unwrap()
    };
    let times = (0..ROWS).collect::<Vec<_>>();
    let ids = (0..u64::try_from(ROWS).unwrap()).collect::<Vec<_>>();
    apply(&mut state, JoinSide::Left, &times, &ids, &times);
    super::runs::IDENTITY_READS.set(0);
    apply(
        &mut state,
        JoinSide::Left,
        &[ROWS - 1],
        &[u64::try_from(ROWS).unwrap()],
        &[ROWS],
    );
    let reads = super::runs::IDENTITY_READS.get();
    let matched = apply(&mut state, JoinSide::Right, &[0], &[0], &[7]);
    assert_eq!(values(&matched[0], 0), (0..=ROWS).collect::<Vec<_>>());
    assert_eq!(values(&matched[0], 1), vec![7; times.len() + 1]);
    assert!(
        reads <= 32,
        "{reads} locator identity reads on an ordered append"
    );
    eprintln!("ordered one-row append identity reads: {reads}");
}

#[test]
fn test_prefix_eviction_and_snapshot_continue_bitwise() {
    let mut state = eviction_state();
    let none = state
        .evict(JoinSide::Left, 5, EventTime::from_micros(15))
        .unwrap();
    assert_eq!(none.expired_rows, 0);
    assert_eq!(state.rows(JoinSide::Left), 4);

    let expired = state
        .evict(JoinSide::Left, 5, EventTime::from_micros(16))
        .unwrap();
    assert_eq!(expired.expired_rows, 1);
    assert_eq!(expired.retired_runs, 0);
    assert_eq!(state.rows(JoinSide::Left), 3);

    let snapshot = state.snapshot();
    let mut restored = RunState::restore(snapshot).unwrap();
    assert_eq!(
        restored.snapshot().fingerprint(),
        state.snapshot().fingerprint()
    );
    let right_record = record(&[1], &[100]);
    let make_right = || {
        incoming(
            &right_record,
            vec![GroupId::new(0).unwrap()],
            &[20],
            &[0],
            vec![true],
            1,
        )
    };
    let expected = state
        .apply(
            JoinSide::Right,
            make_right(),
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let actual = restored
        .apply(
            JoinSide::Right,
            make_right(),
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    assert_eq!(sequences(&actual), sequences(&expected));
    assert!(
        actual
            .iter()
            .map(output_record)
            .eq(expected.iter().map(output_record))
    );
    assert_eq!(values(&actual[0], 0), [20, 30]);
    assert_eq!(
        restored.snapshot().fingerprint(),
        state.snapshot().fingerprint()
    );

    let ended = restored.evict_end(JoinSide::Left).unwrap();
    assert_eq!(ended.expired_rows, 3);
    assert_eq!(ended.retired_runs, 2);
    assert_eq!(restored.rows(JoinSide::Left), 0);
    assert_eq!(restored.bytes(JoinSide::Left), 0);
    assert_eq!(restored.evict_end(JoinSide::Left).unwrap().expired_rows, 0);
    RunState::restore(restored.snapshot()).unwrap();
}

#[test]
fn test_cancellation_before_morsel_leaves_run_state_unchanged() {
    let mut state = state(100);
    let before = state.snapshot();
    let source = record(&[1], &[10]);
    let left = incoming(
        &source,
        vec![GroupId::new(0).unwrap()],
        &[10],
        &[0],
        vec![true],
        1,
    );
    state
        .apply_checked(
            JoinSide::Left,
            left,
            RunOutputContext::new(&output_schema(), Some(&[1, 3]), 2, EdgeBudget::default()),
            &mut || {
                Err(crate::CalcFlowError::Cancelled {
                    run_id: "run-test".into(),
                })
            },
        )
        .unwrap_err();
    assert_eq!(state.rows(JoinSide::Left), 0);
    assert_eq!(state.next_row_id(JoinSide::Left), 0);
    assert_eq!(state.next_output_sequence(), 0);
    assert_eq!(state.snapshot().fingerprint(), before.fingerprint());
}

#[test]
fn test_production_morsels_share_one_atomic_match_limit_and_commit() {
    let make_state = state;
    let mut state = state(1);
    let left_record = record(&[1], &[10]);
    let left = incoming(
        &left_record,
        vec![GroupId::new(0).unwrap()],
        &[10],
        &[0],
        vec![true],
        1,
    );
    state
        .apply(
            JoinSide::Left,
            left,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let right_record = record(&[1, 1], &[100, 101]);
    let make_right = |row| {
        incoming(
            &right_record.slice(row, 1),
            vec![GroupId::new(0).unwrap()],
            &[10],
            &[row as u64],
            vec![false],
            row as u64 + 1,
        )
    };
    let before = state.snapshot();
    let error = state
        .prepare_batch_sync(
            JoinSide::Right,
            vec![make_right(0), make_right(1)],
            RunOutputContext::new(&output_schema(), Some(&[1, 3]), 2, EdgeBudget::default()),
            &mut || Ok(()),
        )
        .err()
        .expect("two morsels share one match limit");
    assert!(error.to_string().contains("match limit"));
    assert_eq!(state.next_row_id(JoinSide::Right), 0);
    assert_eq!(state.next_output_sequence(), 0);
    assert_eq!(state.snapshot().fingerprint(), before.fingerprint());

    drop(state);
    let mut accepted = make_state(100);
    let left = incoming(
        &left_record,
        vec![GroupId::new(0).unwrap()],
        &[10],
        &[0],
        vec![true],
        1,
    );
    accepted
        .apply(
            JoinSide::Left,
            left,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let prepared = accepted
        .prepare_batch_sync(
            JoinSide::Right,
            vec![make_right(0), make_right(1)],
            RunOutputContext::new(&output_schema(), Some(&[1, 3]), 2, EdgeBudget::default()),
            &mut || Ok(()),
        )
        .unwrap();
    let [first, second] = prepared.outputs() else {
        panic!("each morsel must produce one output");
    };
    let (first, second) = (first[0].metadata(), second[0].metadata());
    assert_eq!((first.sequence(), second.sequence()), (0, 1));
    assert_eq!(
        (
            std::ptr::eq(first.source(), second.source()),
            std::ptr::eq(first.attributes(), second.attributes()),
        ),
        (true, true),
        "source and attributes should share storage across the input",
    );
    assert_eq!(accepted.rows(JoinSide::Right), 0);
    assert_eq!(accepted.next_output_sequence(), 0);
    prepared.commit(&mut accepted).unwrap();
    assert_eq!(accepted.next_row_id(JoinSide::Right), 2);
    assert_eq!(accepted.next_output_sequence(), 2);
}

#[test]
fn test_morsel_preparation_chains_across_unretained_rows() {
    let mut state = state(100);
    let make_left = |value, time, row_id, retain| {
        incoming(
            &record(&[1], &[value]),
            vec![GroupId::new(0).unwrap()],
            &[time],
            &[row_id],
            vec![retain],
            row_id + 1,
        )
    };
    let prepared = state
        .prepare_batch_sync(
            JoinSide::Left,
            vec![
                make_left(10, 10, 0, true),
                make_left(20, 20, 1, false),
                make_left(30, 30, 2, true),
            ],
            RunOutputContext::new(&output_schema(), Some(&[1, 3]), 2, EdgeBudget::default()),
            &mut || Ok(()),
        )
        .unwrap();
    prepared.commit(&mut state).unwrap();
    assert_eq!(state.rows(JoinSide::Left), 2);

    let right = incoming(
        &record(&[1], &[100]),
        vec![GroupId::new(0).unwrap()],
        &[10],
        &[0],
        vec![false],
        1,
    );
    let output = state
        .apply(
            JoinSide::Right,
            right,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    assert_eq!(values(&output[0], 0), [10]);
    RunState::restore(state.snapshot()).unwrap();
}

#[test]
fn test_batch_merge_sorts_out_of_order_runs_like_sequential_appends() {
    let first = || {
        incoming(
            &record(&[1, 1], &[20, 10]),
            vec![GroupId::new(0).unwrap(); 2],
            &[20, 10],
            &[0, 1],
            vec![true; 2],
            2,
        )
    };
    let second = || {
        incoming(
            &record(&[1], &[15]),
            vec![GroupId::new(0).unwrap()],
            &[15],
            &[2],
            vec![true],
            3,
        )
    };
    let mut batched = state(100);
    let prepared = batched
        .prepare_batch_sync(
            JoinSide::Left,
            vec![first(), second()],
            RunOutputContext::new(&output_schema(), Some(&[1, 3]), 2, EdgeBudget::default()),
            &mut || Ok(()),
        )
        .unwrap();
    prepared.commit(&mut batched).unwrap();

    let mut sequential = state(100);
    for incoming in [first(), second()] {
        sequential
            .apply(
                JoinSide::Left,
                incoming,
                &output_schema(),
                Some(&[1, 3]),
                2,
                EdgeBudget::default(),
            )
            .unwrap();
    }
    assert_eq!(
        batched.locators(JoinSide::Left),
        sequential.locators(JoinSide::Left)
    );
    assert_eq!(
        batched.snapshot().fingerprint(),
        sequential.snapshot().fingerprint()
    );
    RunState::restore(batched.snapshot()).unwrap();
}

#[test]
fn test_run_interval_large_batch_emits_every_match() {
    let rows = 10_000usize;
    let make = |keys: &mut KeyStore, retain: bool| {
        let values = (0..rows)
            .map(|row| i64::try_from(row % 64).unwrap())
            .collect::<Vec<_>>();
        let record = record(&values, &values);
        (0..rows)
            .step_by(MORSEL_ROWS)
            .map(|start| {
                let end = (start + MORSEL_ROWS).min(rows);
                let times = (start..end)
                    .map(|row| EventTime::from_micros(i64::try_from(row / 64).unwrap() * 1_000_000))
                    .collect::<Vec<_>>();
                Incoming::route(
                    RouteInput::new(
                        &record.slice(start, end - start),
                        &[0],
                        times,
                        (start..end).map(|row| row as u64).collect(),
                        datafusion::arrow::array::BooleanArray::from(
                            (start..end)
                                .map(|row| retain || row / 64 >= 151)
                                .collect::<Vec<_>>(),
                        ),
                        end as u64,
                    )?,
                    keys,
                    &mut || Ok(()),
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .unwrap()
    };
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let mut keys = KeyStore::new(
        KeySchema::groupable(vec![Arc::new(Field::new("key", DataType::Int64, false))]).unwrap(),
        runtime.incremental_reservation("join-run-large-test"),
    );
    let mut state = RunState::new(
        "run-large-interval",
        JoinStateLimits::new(100_000, 1 << 30, 1_000_000).unwrap(),
        JoinTimeBounds::from_micros(5_000_000, 5_000_000).unwrap(),
    )
    .unwrap();
    for left in make(&mut keys, true) {
        state
            .apply(
                JoinSide::Left,
                left,
                &output_schema(),
                None,
                2,
                EdgeBudget::default(),
            )
            .unwrap();
    }
    let sequential = state.snapshot().fingerprint();
    reset_merge_visits();
    let mut batched = RunState::new(
        "run-large-interval",
        JoinStateLimits::new(100_000, 1 << 30, 1_000_000).unwrap(),
        JoinTimeBounds::from_micros(5_000_000, 5_000_000).unwrap(),
    )
    .unwrap();
    let left = batched
        .prepare_batch_sync(
            JoinSide::Left,
            make(&mut keys, true),
            RunOutputContext::new(&output_schema(), None, 2, EdgeBudget::default()),
            &mut || Ok(()),
        )
        .unwrap();
    left.commit(&mut batched).unwrap();
    assert_eq!(merge_visits(), 2 * rows);
    assert_eq!(
        batched.locators(JoinSide::Left),
        state.locators(JoinSide::Left)
    );
    assert_eq!(batched.snapshot().fingerprint(), sequential);
    RunState::restore(batched.snapshot()).unwrap();
    reset_run_lookups();
    let prepared = batched
        .prepare_batch_sync(
            JoinSide::Right,
            make(&mut keys, false),
            RunOutputContext::new(&output_schema(), None, 2, EdgeBudget::default()),
            &mut || Ok(()),
        )
        .unwrap();
    assert_eq!(prepared.matched_rows(), 108_080);
    assert_eq!(run_lookups(), 7);
    assert_eq!(prepared.outputs().iter().map(Vec::len).sum::<usize>(), 3);
}

fn assert_hot_route_matches_full_routing(record: &RecordBatch, field: Field) {
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let schema = KeySchema::groupable(vec![Arc::new(field)]).unwrap();
    let mut expected = KeyStore::new(
        schema.clone(),
        runtime.incremental_reservation("expected-hot-route"),
    );
    let mut actual = KeyStore::new(schema, runtime.incremental_reservation("actual-hot-route"));
    let routed = expected
        .route_with_limit(&[record.column(0).clone()], record.num_rows(), &mut || {
            Ok(())
        })
        .unwrap();
    let mut expected_counts = std::collections::BTreeMap::<_, usize>::new();
    for group in routed {
        *expected_counts.entry(group).or_default() += 1;
    }
    let mut actual_counts = std::collections::BTreeMap::new();
    count_hot_keys(record, &[0], &mut actual, &mut actual_counts).unwrap();
    assert_eq!(actual_counts, expected_counts);
    assert_eq!(actual.canonical_bytes(), expected.canonical_bytes());
}

#[test]
fn test_hot_dictionary_routing_matches_full_key_routing() {
    for values in [
        StringArray::from(vec!["a", "b", "a", "c", "b", "a"]),
        StringArray::from(vec![Some("a"), None, Some("a")]),
        StringArray::from(Vec::<&str>::new()),
    ] {
        let record = RecordBatch::try_from_iter([("key", Arc::new(values) as ArrayRef)]).unwrap();
        assert_hot_route_matches_full_routing(&record, Field::new("key", DataType::Utf8, false));
    }
    assert_hot_route_matches_full_routing(
        &record(&[1, 9, 1], &[10, 99, 11]),
        Field::new("key", DataType::Int64, false),
    );
}

#[test]
fn test_hot_dictionary_routing_admits_new_keys_after_existing_groups() {
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let schema =
        KeySchema::groupable(vec![Arc::new(Field::new("key", DataType::Utf8, false))]).unwrap();
    let mut expected = KeyStore::new(
        schema.clone(),
        runtime.incremental_reservation("expected-existing-hot-route"),
    );
    let mut actual = KeyStore::new(
        schema,
        runtime.incremental_reservation("actual-existing-hot-route"),
    );
    let existing = RecordBatch::try_from_iter([(
        "key",
        Arc::new(StringArray::from(vec!["existing"])) as ArrayRef,
    )])
    .unwrap();
    for keys in [&mut expected, &mut actual] {
        keys.route_with_limit(&[existing.column(0).clone()], 1, &mut || Ok(()))
            .unwrap();
    }
    let record =
        RecordBatch::try_from_iter([("key", Arc::new(StringArray::from(vec!["new"])) as ArrayRef)])
            .unwrap();
    let expected_id = expected
        .route_with_limit(&[record.column(0).clone()], 2, &mut || Ok(()))
        .unwrap()[0];
    let mut counts = std::collections::BTreeMap::new();
    count_hot_keys(&record, &[0], &mut actual, &mut counts).unwrap();
    assert_eq!(counts, std::collections::BTreeMap::from([(expected_id, 1)]));
    assert_eq!(actual.canonical_bytes(), expected.canonical_bytes());
}

#[test]
fn test_eviction_releases_locator_indexes_for_a_small_live_tail() {
    const ROWS: usize = 4096;
    const KEEP: usize = 8;
    let limits = JoinStateLimits::new(8192, 4_000_000, 8192).unwrap();
    let bounds = JoinTimeBounds::from_micros(0, 0).unwrap();
    let mut state = RunState::new("compact-locators", limits, bounds).unwrap();
    let equal_key = GroupId::new(0).unwrap();
    let times: Vec<_> = (0..ROWS).map(|i| i64::try_from(i).unwrap()).collect();
    let ids: Vec<_> = (0..ROWS).map(|i| u64::try_from(i).unwrap()).collect();
    let left = incoming(
        &record(&vec![0; ROWS], &times),
        vec![equal_key; ROWS],
        &times,
        &ids,
        vec![true; ROWS],
        u64::try_from(ROWS).unwrap(),
    );
    state
        .apply(
            JoinSide::Left,
            left,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let before = state.bytes(JoinSide::Left);
    let retained_times = &times[ROWS - KEEP..];
    let wm = EventTime::from_micros(retained_times[0]);
    let expired = state.evict(JoinSide::Left, 0, wm).unwrap();
    assert_eq!(expired.expired_rows, ROWS - KEEP);
    assert_eq!(state.rows(JoinSide::Left), KEEP);
    let after = state.bytes(JoinSide::Left);
    let mut restored = RunState::restore(state.snapshot()).unwrap();
    let right = incoming(
        &record(&[0], &[99]),
        vec![equal_key],
        &retained_times[..1],
        &[0],
        vec![true],
        1,
    );
    let matched = restored
        .apply(
            JoinSide::Right,
            right,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    assert_eq!(values(&matched[0], 0), [retained_times[0]]);
    assert_eq!(values(&matched[0], 1), [99]);
    eprintln!("eviction {ROWS} -> {KEEP} retained bytes {before} -> {after}");
    assert!(after < before / 16, "retained {after} of {before} bytes");
}

#[test]
fn test_dense_routing_retains_only_key_groups_for_compact_input() {
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let mut keys = KeyStore::new(
        KeySchema::groupable(vec![Arc::new(Field::new("key", DataType::Int64, false))]).unwrap(),
        runtime.incremental_reservation("compact-route"),
    );
    let rows = MORSEL_ROWS;
    let n = i64::try_from(rows).unwrap();
    let record = record(&vec![1; rows], &(0..n).collect::<Vec<_>>());
    drop(
        keys.route_with_limit_cached(&[record.column(0).clone()], usize::MAX, &mut || Ok(()))
            .unwrap(),
    );
    let times = vec![EventTime::from_micros(10); rows];
    let ids = (0..u64::try_from(rows).unwrap())
        .map(|row| row * 2)
        .collect::<Vec<_>>();
    let next = ids.last().unwrap() + 2;
    let retain = datafusion::arrow::array::BooleanArray::from(vec![true; rows]);
    let mut routed = None;
    let allocations = allocation_counter::measure(|| {
        routed = Some(
            Incoming::route(
                RouteInput::new(&record, &[0], times, ids, retain, next).unwrap(),
                &mut keys,
                &mut || Ok(()),
            )
            .unwrap(),
        );
    });
    let mut state = RunState::new(
        "compact-route",
        JoinStateLimits::new(8192, 16 << 20, 8192).unwrap(),
        JoinTimeBounds::from_micros(0, 0).unwrap(),
    )
    .unwrap();
    state
        .apply(
            JoinSide::Left,
            routed.unwrap(),
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    assert_eq!(state.rows(JoinSide::Left), rows);
    assert_eq!(state.next_row_id(JoinSide::Left), next);
    assert!(
        state
            .locators(JoinSide::Left)
            .into_iter()
            .map(|(_, _, id, _, _)| id)
            .eq((0..next).step_by(2))
    );
    let probe = incoming(
        &record.slice(0, 1),
        vec![GroupId::new(0).unwrap()],
        &[10],
        &[9],
        vec![false],
        10,
    );
    let output = state
        .apply(
            JoinSide::Right,
            probe,
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let matches = output
        .iter()
        .flat_map(|batch| values(batch, 0))
        .collect::<Vec<_>>();
    assert_eq!(matches, (0..n).collect::<Vec<_>>());
    assert!(
        output
            .iter()
            .flat_map(|batch| values(batch, 1))
            .all(|value| value == 0)
    );
    eprintln!("Compact Join morsel routing {allocations:?}");
    assert!(allocations.bytes_current <= i64::try_from(rows * size_of::<GroupId>()).unwrap() + 256);
}

#[test]
fn test_stream_perf_fanout_prepares_ranges_before_delivery() {
    let (mut state, right) = fanout_state(5);
    let schema = output_schema();
    let mut output =
        RunOutputContext::new(&schema, Some(&[1, 3]), 2, EdgeBudget::new(2, 1024).unwrap());
    output.defer_fanout = true;
    let prepared = state
        .prepare_batch_sync(JoinSide::Right, vec![right], output, &mut || Ok(()))
        .unwrap();
    assert_eq!(prepared.matched_rows(), 5);
    assert!(prepared.outputs().iter().all(Vec::is_empty));
    assert_eq!(state.next_output_sequence(), 0);
    assert_eq!(state.rows(JoinSide::Right), 0);
}

#[derive(Default)]
struct RangeCollector {
    batches: Vec<Batch>,
    reject: Option<usize>,
}

#[async_trait::async_trait]
impl crate::StreamCollector for RangeCollector {
    async fn emit(&mut self, port: &str, batch: Batch) -> crate::Result<()> {
        assert_eq!(port, "output");
        if self.reject == Some(self.batches.len()) {
            return Err(crate::CalcFlowError::Cancelled {
                run_id: "test".into(),
            });
        }
        self.batches.push(batch);
        Ok(())
    }
}

#[tokio::test]
async fn test_run_delivery_refusal_retains_frontiers_and_order_on_retry() {
    let (mut state, _) = fanout_state(5);
    let schema = output_schema();
    let mut output =
        RunOutputContext::new(&schema, Some(&[1, 3]), 2, EdgeBudget::new(2, 1024).unwrap());
    output.defer_fanout = true;
    let right = || fanout_input(1, 100, true);
    let job = crate::StreamJobContext::new(
        1,
        "join",
        crate::JsonMap::new(),
        None,
        crate::CancellationToken::new(),
    );
    let context = crate::StreamOperatorContext::new(&job, "join", None);
    let prepare = |state: &mut RunState| {
        state
            .prepare_batch_sync(JoinSide::Right, vec![right()], output, &mut || Ok(()))
            .unwrap()
    };
    let mut refused = prepare(&mut state);
    assert!(refused.outputs().iter().all(Vec::is_empty));
    let mut sink = RangeCollector {
        reject: Some(1),
        ..RangeCollector::default()
    };
    assert!(
        refused
            .emit(&state, output, &context, &mut sink)
            .await
            .is_err()
    );
    assert!(refused.commit(&mut state).is_err());
    assert_eq!(sequences(&sink.batches), [0]);
    assert_eq!(state.next_output_sequence(), 0);
    assert_eq!(state.rows(JoinSide::Right), 0);
    let mut retry = prepare(&mut state);
    let mut sink = RangeCollector::default();
    retry
        .emit(&state, output, &context, &mut sink)
        .await
        .unwrap();
    retry.commit(&mut state).unwrap();
    assert_eq!(sequences(&sink.batches), [0, 1, 2]);
    assert_eq!(
        sink.batches
            .iter()
            .flat_map(|batch| values(batch, 0))
            .collect::<Vec<_>>(),
        [0, 1, 2, 3, 4]
    );
    assert_eq!(state.next_output_sequence(), 3);
    assert_eq!(state.rows(JoinSide::Right), 1);
}

#[test]
fn test_run_fanout_rejects_late_oversized_utf8_before_delivery() {
    let (mut state, _) = fanout_state(2);
    let group = GroupId::new(0).unwrap();
    let source = RecordBatch::try_from_iter(vec![
        ("key", Arc::new(Int64Array::from(vec![1, 1])) as ArrayRef),
        (
            "payload",
            Arc::new(StringArray::from(vec!["ok", "x".repeat(128).as_str()])) as ArrayRef,
        ),
    ])
    .unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "payload",
        DataType::Utf8,
        false,
    )]));
    let right = incoming(&source, vec![group; 2], &[10; 2], &[0, 1], vec![true; 2], 2);
    let mut output = RunOutputContext::new(&schema, Some(&[3]), 2, EdgeBudget::new(2, 64).unwrap());
    output.defer_fanout = true;
    let before = state.snapshot().fingerprint();
    let error = state
        .prepare_batch_sync(JoinSide::Right, vec![right], output, &mut || Ok(()))
        .err()
        .unwrap();
    assert!(error.to_string().contains("output row"), "{error}");
    assert_eq!(before, state.snapshot().fingerprint());
}

fn deferred_fanout(rows: usize) -> (RunState, Incoming) {
    let mut state = RunState::new(
        "deferred-fanout",
        JoinStateLimits::new(1024, 4_000_000, 100_000).unwrap(),
        JoinTimeBounds::from_micros(0, 0).unwrap(),
    )
    .unwrap();
    state
        .apply(
            JoinSide::Left,
            fanout_input(rows, 0, true),
            &output_schema(),
            Some(&[1, 3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    (state, fanout_input(256, 100, false))
}

#[test]
fn fixed_fanout_plan_does_not_allocate_per_output_chunk() {
    let (mut state, right) = deferred_fanout(256);
    let schema = output_schema();
    let mut output =
        RunOutputContext::new(&schema, Some(&[1, 3]), 2, EdgeBudget::new(64, 16).unwrap());
    output.defer_fanout = true;
    let mut input = Some(vec![right]);
    let mut prepared = None;
    let cost = allocation_counter::measure(|| {
        prepared = Some(
            state
                .prepare_batch_sync(JoinSide::Right, input.take().unwrap(), output, &mut || {
                    Ok(())
                })
                .unwrap(),
        );
    });
    let prepared = prepared.unwrap();
    assert_eq!(prepared.matched_rows(), 65_536);
    assert!(prepared.outputs().is_empty());
    assert_eq!(state.next_output_sequence(), 0);
    assert!(cost.bytes_max < 32 * 1024, "{cost:?}");
}

#[test]
fn fixed_fanout_delivery_only_prepares_one_wave_before_refusal_or_cancellation() {
    use crate::runtime::streaming::morsel_pool::JobMorselOwner;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .build()
        .unwrap();
    let owner = JobMorselOwner::new(1, 2, Arc::default());
    owner.set_worker_limit_for_test(2);
    let schema = output_schema();
    let mut output =
        RunOutputContext::new(&schema, Some(&[1, 3]), 2, EdgeBudget::new(1, 1024).unwrap());
    output.defer_fanout = true;
    for (managed, cancelled) in [(true, false), (true, true), (false, false)] {
        let (mut state, right) = deferred_fanout(256);
        let token = crate::CancellationToken::new();
        let mut job =
            crate::StreamJobContext::new(1, "join", crate::JsonMap::new(), None, token.clone());
        if managed {
            job = job.with_morsel_owner(owner.clone());
        } else {
            state.set_finite_parallel_workers(2);
        }
        let context = crate::StreamOperatorContext::new(&job, "join", None);
        let mut prepared = state
            .prepare_batch_sync(JoinSide::Right, vec![right], output, &mut || Ok(()))
            .unwrap();
        if cancelled {
            token.cancel();
        }
        let mut sink = RangeCollector {
            reject: (!cancelled).then_some(0),
            ..RangeCollector::default()
        };
        let cost = allocation_counter::measure(|| {
            let result = runtime.block_on(prepared.emit(&state, output, &context, &mut sink));
            assert!(
                matches!(result, Err(crate::CalcFlowError::Cancelled { .. })),
                "{result:?}"
            );
        });
        assert!(sink.batches.is_empty());
        assert!(prepared.commit(&mut state).is_err());
        assert_eq!(state.next_output_sequence(), 0);
        // 65,536 output chunks would need 2 MiB just for their job descriptors.
        assert!(cost.bytes_max < 256 * 1024, "{cost:?}");
    }
    runtime.block_on(owner.close_and_drain()).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fixed_fanout_parallel_waves_keep_sequences_across_pieces() {
    check_fanout_delivery(2).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn test_single_worker_fanout_keeps_sequences_without_starting_pool() {
    check_fanout_delivery(0).await;
}

async fn check_fanout_delivery(expected_workers: usize) {
    use crate::runtime::streaming::morsel_pool::JobMorselOwner;

    let owner = JobMorselOwner::new(1, 4, Arc::default());
    owner.set_worker_limit_for_test(4);
    let job = crate::StreamJobContext::new(
        1,
        "join",
        crate::JsonMap::new(),
        None,
        crate::CancellationToken::new(),
    )
    .with_morsel_owner(owner.clone());
    let context = crate::StreamOperatorContext::new(&job, "join", None);
    let schema = output_schema();
    let mut output = RunOutputContext::new(
        &schema,
        Some(&[1, 3]),
        2,
        EdgeBudget::new(12_000, 1 << 20).unwrap(),
    );
    output.defer_fanout = true;
    let (mut state, _) = deferred_fanout(256);
    for start in [0, 6] {
        let first_row = state.next_row_id(JoinSide::Right);
        let pieces = [0, 128].map(|offset| {
            let first_value = 100 + i64::try_from(offset).unwrap();
            let values = (first_value..first_value + 128).collect::<Vec<_>>();
            let ids = first_row + offset..first_row + offset + 128;
            incoming(
                &record(&[1; 128], &values),
                vec![GroupId::new(0).unwrap(); 128],
                &[10; 128],
                &ids.clone().collect::<Vec<_>>(),
                vec![false; 128],
                ids.end,
            )
        });
        let mut prepared = state
            .prepare_batch_sync(JoinSide::Right, Vec::from(pieces), output, &mut || Ok(()))
            .unwrap();
        let mut sink = RangeCollector::default();
        prepared
            .emit(&state, output, &context, &mut sink)
            .await
            .unwrap();
        prepared.commit(&mut state).unwrap();
        assert_eq!(
            sequences(&sink.batches),
            (start..start + 6).collect::<Vec<_>>()
        );
        assert_eq!(
            sink.batches.iter().map(Batch::num_rows).collect::<Vec<_>>(),
            [12_000, 12_000, 8768, 12_000, 12_000, 8768]
        );
        assert!(
            sink.batches
                .iter()
                .flat_map(|b| values(b, 1))
                .eq((0..65_536).map(|i| 100 + i / 256))
        );
    }
    assert_eq!(owner.started_workers(), expected_workers);
    owner.close_and_drain().await.unwrap();
}

#[test]
fn fixed_fanout_delivery_bounds_temporary_coordinates() {
    let (mut state, right) = deferred_fanout(256);
    let schema = output_schema();
    let mut output = RunOutputContext::new(
        &schema,
        Some(&[1, 3]),
        2,
        EdgeBudget::new(32_768, 1 << 20).unwrap(),
    );
    output.defer_fanout = true;
    let mut prepared = state
        .prepare_batch_sync(JoinSide::Right, vec![right], output, &mut || Ok(()))
        .unwrap();
    let job = crate::StreamJobContext::new(
        1,
        "join",
        crate::JsonMap::new(),
        None,
        crate::CancellationToken::new(),
    );
    let context = crate::StreamOperatorContext::new(&job, "join", None);
    let mut sink = RangeCollector::default();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let cost = allocation_counter::measure(|| {
        runtime
            .block_on(prepared.emit(&state, output, &context, &mut sink))
            .unwrap();
    });
    assert_eq!(sequences(&sink.batches), [0, 1]);
    for (chunk, batch) in sink.batches.iter().enumerate() {
        for (i, (left, right)) in values(batch, 0)
            .into_iter()
            .zip(values(batch, 1))
            .enumerate()
        {
            assert_eq!(left, i64::try_from(i % 256).unwrap());
            assert_eq!(
                right,
                100 + i64::try_from((chunk * 32_768 + i) / 256).unwrap()
            );
        }
    }
    // Both output chunks remain with the consumer. Allow one 32-bit coordinate
    // array for the active chunk plus metadata and executor bookkeeping.
    assert!(
        cost.bytes_max < 65_536 * 16 + 32_768 * 4 + 32 * 1024,
        "{cost:?}"
    );
}

#[tokio::test]
async fn deferred_fanout_preserves_projected_order_and_partial_chunks() {
    let job = crate::StreamJobContext::new(
        1,
        "join",
        crate::JsonMap::new(),
        None,
        crate::CancellationToken::new(),
    );
    let context = crate::StreamOperatorContext::new(&job, "join", None);
    for projection in [&[3, 1, 3][..], &[1], &[3], &[]] {
        let (mut state, right) = fanout_state_with_rows(8, 11);
        let fields = projection
            .iter()
            .enumerate()
            .map(|(i, _)| Field::new(format!("p{i}"), DataType::Int64, false))
            .collect::<Vec<_>>();
        let schema = Arc::new(Schema::new(fields));
        let mut output = RunOutputContext::new(
            &schema,
            Some(projection),
            2,
            EdgeBudget::new(7, 1024).unwrap(),
        );
        output.defer_fanout = true;
        let mut plan = state
            .prepare_batch_sync(JoinSide::Right, vec![right], output, &mut || Ok(()))
            .unwrap();
        assert!(plan.outputs().is_empty());
        let mut sink = RangeCollector::default();
        plan.emit(&state, output, &context, &mut sink)
            .await
            .unwrap();
        plan.commit(&mut state).unwrap();
        assert_projected_fanout(&sink.batches, projection);
        assert_eq!(state.next_output_sequence(), 13);
    }
}

#[tokio::test]
async fn deferred_utf8_gather_uses_live_right_offsets_after_expiry() {
    let mut state = state(10);
    let strings = ["first---", "expired-", "second--", "third---"];
    let source = RecordBatch::try_from_iter(vec![
        ("key", Arc::new(Int64Array::from(vec![1; 4])) as ArrayRef),
        (
            "value",
            Arc::new(StringArray::from(strings.to_vec())) as ArrayRef,
        ),
    ])
    .unwrap();
    let right = incoming(
        &source,
        vec![GroupId::new(0).unwrap(); 4],
        &[10, 2, 10, 10],
        &[0, 1, 2, 3],
        vec![true; 4],
        4,
    );
    let schema = Arc::new(Schema::new(vec![Field::new(
        "value",
        DataType::Utf8,
        false,
    )]));
    state
        .apply(
            JoinSide::Right,
            right,
            &schema,
            Some(&[3]),
            2,
            EdgeBudget::default(),
        )
        .unwrap();
    let expired = state
        .evict(JoinSide::Right, 0, EventTime::from_micros(10))
        .unwrap();
    assert_eq!(expired.expired_rows, 1);
    let mut output = RunOutputContext::new(&schema, Some(&[3]), 2, EdgeBudget::new(2, 24).unwrap());
    output.defer_fanout = true;
    let mut plan = state
        .prepare_batch_sync(
            JoinSide::Left,
            vec![fanout_input(1, 0, false)],
            output,
            &mut || Ok(()),
        )
        .unwrap();
    assert!(plan.outputs().is_empty());
    let job = crate::StreamJobContext::new(
        1,
        "join",
        crate::JsonMap::new(),
        None,
        crate::CancellationToken::new(),
    );
    let context = crate::StreamOperatorContext::new(&job, "join", None);
    let mut sink = RangeCollector::default();
    plan.emit(&state, output, &context, &mut sink)
        .await
        .unwrap();
    plan.commit(&mut state).unwrap();
    assert_eq!(sequences(&sink.batches), [0, 1, 2]);
    for (batch, expected) in sink
        .batches
        .iter()
        .zip([strings[0], strings[2], strings[3]])
    {
        assert_eq!(batch.num_rows(), 1);
        assert!(batch.estimated_bytes().unwrap() <= 24);
        let column = output_record(batch)
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(column.value(0), expected);
    }
}

#[test]
fn p9_s31_monotonic_expiration_append_is_linear_not_quadratic() {
    let mut state = RunState::new(
        "p9-s31-exp-linear",
        JoinStateLimits::new(100_000, 1 << 30, 1_000_000).unwrap(),
        JoinTimeBounds::from_micros(5_000_000, 5_000_000).unwrap(),
    )
    .unwrap();
    let batch_rows = 256usize;
    let batches = 6usize;
    let schema = output_schema();
    for b in 0..batches {
        let start = b * batch_rows;
        let ids: Vec<i64> = (0..batch_rows)
            .map(|i| i64::try_from(i % 16).unwrap())
            .collect();
        let vals: Vec<i64> = (0..batch_rows)
            .map(|i| i64::try_from(start + i).unwrap())
            .collect();
        let record = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("key", DataType::Int64, false),
                Field::new("value", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(ids)) as ArrayRef,
                Arc::new(Int64Array::from(vals)) as ArrayRef,
            ],
        )
        .unwrap();
        let groups: Vec<GroupId> = (0..batch_rows)
            .map(|i| GroupId::new(i % 16).unwrap())
            .collect();
        let times: Vec<i64> = (0..batch_rows)
            .map(|i| i64::try_from(start + i).unwrap() * 10)
            .collect();
        let row_ids: Vec<u64> = (0..batch_rows).map(|i| (start + i) as u64).collect();
        let inc = incoming(
            &record,
            groups,
            &times,
            &row_ids,
            vec![true; batch_rows],
            (start + batch_rows) as u64,
        );
        if b == batches - 1 {
            reset_merge_visits();
        }
        state
            .apply(JoinSide::Left, inc, &schema, None, 2, EdgeBudget::default())
            .unwrap();
    }
    // Bucket merges visit previous bucket rows (5*256 + 256 = 1536),
    // while monotonic expiration append must NOT re-copy all 5*256 previous rows.
    // On main, expiration alone adds another 1536 visits (total 3072).
    assert!(
        merge_visits() <= 2_100,
        "expected linear monotonic expiration append, got {} total merge visits",
        merge_visits()
    );
}

#[test]
fn p9_s31_dense_dimension_and_lookup_exceed_4096_keys() {
    let mut state = RunState::new(
        "p9-s31-dense-dim",
        JoinStateLimits::new(100_000, 1 << 30, 1_000_000).unwrap(),
        JoinTimeBounds::from_micros(5_000_000, 5_000_000).unwrap(),
    )
    .unwrap();
    let total_rows = 8_192usize;
    for chunk in 0..2usize {
        let start = chunk * MORSEL_ROWS;
        let keys: Vec<i64> = (start..start + MORSEL_ROWS)
            .map(|i| i64::try_from(i).unwrap())
            .collect();
        let vals: Vec<i64> = (start..start + MORSEL_ROWS)
            .map(|i| i64::try_from(i * 2).unwrap())
            .collect();
        let record = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("key", DataType::Int64, false),
                Field::new("value", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(keys)) as ArrayRef,
                Arc::new(Int64Array::from(vals)) as ArrayRef,
            ],
        )
        .unwrap();
        let groups: Vec<GroupId> = (start..start + MORSEL_ROWS)
            .map(|i| GroupId::new(i).unwrap())
            .collect();
        let times = vec![0i64; MORSEL_ROWS];
        let row_ids: Vec<u64> = (start..start + MORSEL_ROWS).map(|i| i as u64).collect();
        let right = incoming(
            &record,
            groups,
            &times,
            &row_ids,
            vec![true; MORSEL_ROWS],
            (start + MORSEL_ROWS) as u64,
        );
        state
            .apply(
                JoinSide::Right,
                right,
                &output_schema(),
                None,
                2,
                EdgeBudget::default(),
            )
            .unwrap();
    }
    assert!(
        state.bucket_lookup_is_dense_for_test(JoinSide::Right, total_rows),
        "BucketLookup should remain dense for 8,192 keys instead of falling back to BTreeMap"
    );
}

fn hot_band_input(
    rows: usize,
    seq_start: u64,
    time_start: i64,
    price_scale: f64,
    retain: bool,
) -> Incoming {
    use datafusion::arrow::array::{Float64Array, UInt64Array};
    let seqs: Vec<u64> = (seq_start..seq_start + rows as u64).collect();
    let prices: Vec<f64> = (0..rows)
        .map(|i| (f64::from(u32::try_from(i % 17).unwrap()) + 1.0) * price_scale)
        .collect();
    let record = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("sequence", DataType::UInt64, false),
            Field::new("price", DataType::Float64, false),
        ])),
        vec![
            Arc::new(UInt64Array::from(seqs)) as ArrayRef,
            Arc::new(Float64Array::from(prices)) as ArrayRef,
        ],
    )
    .unwrap();
    let groups = vec![GroupId::new(0).unwrap(); rows];
    let times: Vec<i64> = (0..rows)
        .map(|i| time_start + i64::try_from(i).unwrap())
        .collect();
    let row_ids: Vec<u64> = (seq_start..seq_start + rows as u64).collect();
    incoming(
        &record,
        groups,
        &times,
        &row_ids,
        vec![retain; rows],
        seq_start + rows as u64,
    )
}

fn hot_band_output(schema: &Arc<Schema>, budget: EdgeBudget) -> RunOutputContext<'_> {
    let mut ctx = RunOutputContext::new(schema, None, 2, budget);
    ctx.product = Some(super::HotProjection {
        sequence: 0,
        right_sequence: Some(2),
        left_price: 1,
        right_price: 3,
    });
    ctx
}

fn hot_band_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("sequence", DataType::UInt64, false),
        Field::new("right_sequence", DataType::UInt64, false),
        Field::new("value", DataType::Float64, false),
    ]))
}

#[test]
fn p11_s40_hot_projection_straddling_two_runs_reuses_two_slot_cache() {
    let mut state = RunState::new(
        "p11-s40-two-slot",
        JoinStateLimits::new(100_000, 1 << 30, 1_000_000).unwrap(),
        JoinTimeBounds::from_micros(100, 100).unwrap(),
    )
    .unwrap();
    let schema = hot_band_schema();
    let output = hot_band_output(&schema, EdgeBudget::new(64_000, 64 << 20).unwrap());
    // Seed two separate left runs so every right row straddles both runs.
    state
        .apply_checked(
            JoinSide::Left,
            hot_band_input(4, 0, 0, 2.0, true),
            output,
            &mut || Ok(()),
        )
        .unwrap();
    state
        .apply_checked(
            JoinSide::Left,
            hot_band_input(4, 4, 4, 2.0, true),
            output,
            &mut || Ok(()),
        )
        .unwrap();
    super::runs::reset_projected_operand_reads();
    let batches = state
        .apply_checked(
            JoinSide::Right,
            hot_band_input(64, 100, 4, 3.0, false),
            output,
            &mut || Ok(()),
        )
        .unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 512);
    assert_eq!(
        super::runs::projected_operand_reads(),
        2,
        "2-slot cache should read each straddled run operand slice only once"
    );
}
