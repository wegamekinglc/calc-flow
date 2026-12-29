use super::{ColumnarState, Selection};
use crate::operator::asof::{
    AsofJoinSide, AsofStateLimits, StreamAsofJoinSpec,
    admission::{AcceptedRows, PreparedRecord, ValidatedInput, times as input_times},
    schema,
};
use crate::{Result, StreamingFailureReason};
use datafusion::arrow::{
    array::{Array, Int64Array, StringArray, TimestampMicrosecondArray},
    datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit},
    record_batch::RecordBatch,
};
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use std::{sync::Arc, time::Duration};

fn input_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new(
            "time",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("sequence", DataType::Int64, false),
        Field::new("value", DataType::Utf8, true),
    ]))
}

pub(super) fn spec(tolerance: u64, rows: u64, bytes: u64) -> StreamAsofJoinSpec {
    let side = |prefix: &str| {
        AsofJoinSide::new(
            vec!["key".into()],
            "time".into(),
            vec!["sequence".into()],
            prefix.into(),
        )
        .unwrap()
    };
    StreamAsofJoinSpec::new(
        side("left"),
        side("right"),
        Duration::from_micros(tolerance),
        AsofStateLimits::new(rows, bytes).unwrap(),
    )
    .unwrap()
}

pub(super) fn record(rows: &[(i64, i64, i64, Option<&str>)]) -> RecordBatch {
    RecordBatch::try_new(
        input_schema(),
        vec![
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|row| row.0))),
            Arc::new(
                TimestampMicrosecondArray::from_iter_values(rows.iter().map(|row| row.1))
                    .with_timezone("UTC"),
            ),
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|row| row.2))),
            Arc::new(StringArray::from(
                rows.iter().map(|row| row.3).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap()
}

pub(super) fn state(declaration: &StreamAsofJoinSpec, pool: &Arc<dyn MemoryPool>) -> ColumnarState {
    ColumnarState::new(
        "asof-columnar-test",
        declaration,
        [input_schema(), input_schema()],
        pool,
    )
    .unwrap()
}

fn output_schema(declaration: &StreamAsofJoinSpec) -> SchemaRef {
    schema::output_schema(declaration, &input_schema(), &input_schema()).unwrap()
}

fn select(state: &ColumnarState, frontier: Option<i64>, ended: bool, limit: usize) -> Selection {
    state.select_prefix(state.finalizable_len(frontier, ended, limit))
}

pub(super) fn admit(state: &mut ColumnarState, side: usize, input: &RecordBatch) -> Result<()> {
    state.admit(
        PreparedRecord::Input(input),
        ValidatedInput {
            index: side,
            watermark: None,
            accepted: input.num_rows() as u64,
        },
        &mut || Ok(()),
    )
}

fn with_next_run(
    segments: &mut std::collections::BTreeMap<String, crate::StateSegment>,
    next_run: u64,
) {
    let id = "asof-columnar-v1-control";
    let mut control = serde_json::from_slice::<serde_json::Value>(segments[id].bytes()).unwrap();
    control["next_run"] = serde_json::json!(next_run);
    segments.insert(
        id.into(),
        crate::StateSegment::new(serde_json::to_vec(&control).unwrap()),
    );
}

fn keys_only_snapshot(
    declaration: &StreamAsofJoinSpec,
) -> std::collections::BTreeMap<String, crate::StateSegment> {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(declaration, &pool);
    // Older v11 checkpoints retained a key dictionary even after all runs retired.
    state
        .restore_keys(&record(&[(1, 5, 1, Some("old"))]).project(&[0]).unwrap())
        .unwrap();
    state.finish_restore(1);
    state.capture(1 << 20).unwrap()
}

impl ColumnarState {
    fn materialize(
        &self,
        selection: &Selection,
        schema: &SchemaRef,
        projection: Option<&[(usize, usize)]>,
    ) -> Result<RecordBatch> {
        self.plan_output(selection, projection)?.materialize(schema)
    }

    fn output_charge(
        &self,
        selection: &Selection,
        projection: Option<&[(usize, usize)]>,
    ) -> Result<usize> {
        Ok(self.plan_output(selection, projection)?.charge)
    }
}

#[test]
fn test_visible_latest_right_row_skips_binary_search_only_when_safe() {
    let _ = super::state::take_latest_binary_searches();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    {
        let declaration = spec(5, 100, 1 << 20);
        let mut state = state(&declaration, &pool);
        admit(
            &mut state,
            1,
            &record(&[
                (1, 1, 10, Some("first")),
                (1, 3, 20, Some("middle")),
                (1, 5, 30, Some("latest")),
            ]),
        )
        .unwrap();
        admit(
            &mut state,
            0,
            &record(&[(1, 5, 100, Some("left")), (2, 5, 200, Some("empty"))]),
        )
        .unwrap();
        let selection = select(&state, None, true, 10);
        assert_eq!(selection.matched(), 1);
        assert_eq!(super::state::take_latest_binary_searches(), 0);
    }
    {
        let declaration = spec(0, 100, 1 << 20);
        let mut state = state(&declaration, &pool);
        admit(&mut state, 1, &record(&[(1, 5, 1, Some("future"))])).unwrap();
        admit(&mut state, 0, &record(&[(1, 4, 1, Some("left"))])).unwrap();
        assert_eq!(select(&state, None, true, 10).matched(), 0);
        assert_eq!(super::state::take_latest_binary_searches(), 1);
    }
    {
        let declaration = spec(5, 100, 1 << 20);
        let mut state = state(&declaration, &pool);
        admit(&mut state, 1, &record(&[(1, 5, 1, Some("old"))])).unwrap();
        admit(&mut state, 0, &record(&[(1, 11, 1, Some("left"))])).unwrap();
        assert_eq!(select(&state, None, true, 10).matched(), 0);
        assert_eq!(super::state::take_latest_binary_searches(), 0);
    }
}

#[test]
fn test_columnar_restore_rejects_exhausted_run_id() {
    let declaration = spec(0, 100, 1 << 20);
    let mut segments = keys_only_snapshot(&declaration);
    with_next_run(&mut segments, u64::MAX);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    assert!(
        ColumnarState::restore(
            "asof-columnar-test",
            &declaration,
            &[input_schema(), input_schema()],
            &pool,
            &segments,
        )
        .is_err()
    );
}

#[test]
fn test_columnar_admission_reports_exhausted_run_id_without_partial_run() {
    let declaration = spec(0, 100, 1 << 20);
    let mut segments = keys_only_snapshot(&declaration);
    with_next_run(&mut segments, u64::MAX - 1);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut restored = ColumnarState::restore(
        "asof-columnar-test",
        &declaration,
        &[input_schema(), input_schema()],
        &pool,
        &segments,
    )
    .unwrap();
    admit(&mut restored, 1, &record(&[(1, 6, 1, Some("last"))])).unwrap();
    let error = admit(&mut restored, 1, &record(&[(1, 7, 1, Some("overflow"))]))
        .expect_err("exhausted run ID");
    assert!(matches!(
        error,
        crate::CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::AsofCounterOverflow,
            ..
        }
    ));
    assert_eq!(restored.state_rows(), 1);
}

#[test]
fn test_columnar_restore_rejects_forged_run_charges() {
    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut original = state(&declaration, &pool);
    admit(&mut original, 1, &record(&[(1, 5, 1, Some("payload"))])).unwrap();
    let segments = original.capture(1 << 20).unwrap();
    for field in ["payload_charge", "identity_charge"] {
        let mut damaged = segments.clone();
        let id = "asof-columnar-v1-control";
        let mut control = serde_json::from_slice::<serde_json::Value>(damaged[id].bytes()).unwrap();
        let current = control["runs"][0][field].as_u64().unwrap();
        control["runs"][0][field] = serde_json::json!(current - 1);
        damaged.insert(
            id.into(),
            crate::StateSegment::new(serde_json::to_vec(&control).unwrap()),
        );
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        assert!(
            ColumnarState::restore(
                "asof-columnar-test",
                &declaration,
                &[input_schema(), input_schema()],
                &pool,
                &damaged,
            )
            .is_err(),
            "forged {field}"
        );
    }
}

#[test]
fn test_aligned_exact_runs_match_physical_rows_in_pending_order_without_index_probes() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let declaration = spec(5, 1024, 1 << 20);
    let mut state = state(&declaration, &pool);
    // Physical row order differs from the pending order within each timestamp.
    let rows = (0..64)
        .flat_map(|time| [3, 1, 2, 0].map(|key| (key, time, time, None)))
        .collect::<Vec<_>>();
    let probes = rows
        .iter()
        .map(|&(key, time, seq, value)| (key, time, seq + 100, value))
        .collect::<Vec<_>>();
    admit(&mut state, 1, &record(&rows)).unwrap();
    admit(&mut state, 0, &record(&probes)).unwrap();
    assert!(state.complete_alignment(probes.len()).is_none());

    super::state::CANDIDATE_TIME_READS.set(0);
    let selection = select(&state, None, true, probes.len());
    let reads = super::state::CANDIDATE_TIME_READS.replace(0);
    assert_eq!(selection.matched(), probes.len());
    assert_eq!(
        selection.right[..4]
            .iter()
            .map(|row| row.row)
            .collect::<Vec<_>>(),
        [3, 1, 2, 0]
    );
    let output = state
        .materialize(&selection, &output_schema(&declaration), None)
        .unwrap();
    assert_eq!(output.column(0), output.column(4));
    assert_eq!(output.column(1), output.column(5));
    assert_eq!(
        reads, 0,
        "aligned runs should need no per-key timestamp probes"
    );
}

#[test]
fn test_aligned_time_ties_still_choose_the_highest_right_sequence() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let declaration = spec(0, 100, 1 << 20);
    let mut state = state(&declaration, &pool);
    let rows = record(&[
        (1, 10, 9, None),
        (2, 10, 1, None),
        (1, 10, 3, None),
        (2, 11, 1, None),
    ]);
    admit(&mut state, 0, &rows).unwrap();
    admit(&mut state, 1, &rows).unwrap();
    assert!(state.complete_alignment(4).is_none());
    let selection = select(&state, None, true, 4);
    assert_eq!(selection.matched(), 4);
    assert_eq!(
        selection
            .right
            .iter()
            .map(|row| row.row)
            .collect::<Vec<_>>(),
        [0, 0, 1, 3]
    );
}

#[test]
fn test_complete_aligned_runs_reuse_projected_columns_with_the_same_working_charge() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let declaration = spec(0, 1024, 1 << 20);
    let mut state = state(&declaration, &pool);
    let rows = (0..64)
        .flat_map(|time| [0, 1, 2, 3].map(|key| (key, time, time, Some("value"))))
        .collect::<Vec<_>>();
    let record = record(&rows);
    admit(&mut state, 0, &record).unwrap();
    admit(&mut state, 1, &record).unwrap();

    assert!(state.complete_alignment(rows.len() - 1).is_none());
    let alignment = state.complete_alignment(rows.len()).unwrap();
    let selection = state.select_prefix(rows.len());
    let schema = output_schema(&declaration);
    let projection = [(1, 3), (0, 2)];
    let projected = Arc::new(Schema::new(vec![
        schema.field(7).clone(),
        schema.field(2).clone(),
    ]));
    let old = state.plan_output(&selection, Some(&projection)).unwrap();
    let new = state
        .plan_aligned_output(alignment, Some(&projection))
        .unwrap();
    assert_eq!(new.charge, old.charge);
    assert_eq!(
        new.materialize(&projected).unwrap(),
        old.materialize(&projected).unwrap()
    );
    state.commit_alignment(alignment).unwrap();
    assert_eq!(state.finalizable_len(None, true, usize::MAX), 0);
    assert!(state.complete_alignment(rows.len()).is_none());
}

#[test]
fn test_aligned_runs_exclude_retired_right_payloads() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let declaration = spec(0, 100, 1 << 20);
    let mut state = state(&declaration, &pool);
    let rows = record(&[
        (1, 5, 1, None),
        (1, 8, 2, None),
        (1, 10, 3, None),
        (1, 12, 4, None),
    ]);
    admit(&mut state, 1, &rows).unwrap();
    assert_eq!(
        state
            .evict(super::Progress {
                left_watermark: Some(10),
                ..Default::default()
            })
            .payloads,
        2
    );
    admit(&mut state, 0, &rows).unwrap();
    let selection = select(&state, None, true, 4);
    assert_eq!(
        selection.right_validity.iter().collect::<Vec<_>>(),
        [false, false, true, true]
    );
}

#[test]
fn test_ordered_historical_probes_bound_dense_steps_and_sparse_jumps() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
    let declaration = spec(1, 12_000, 16 << 20);
    let mut state = state(&declaration, &pool);
    let rows = (0..2048)
        .flat_map(|time| (0..4).map(move |key| (key, time * 2, time, None)))
        .collect::<Vec<_>>();
    admit(&mut state, 1, &record(&rows)).unwrap();
    let probes = (0..128)
        .chain(2000..2016)
        .flat_map(|time| (0..4).map(move |key| (key, time * 2 + 1, time, None)))
        .collect::<Vec<_>>();
    admit(&mut state, 0, &record(&probes)).unwrap();

    super::state::CANDIDATE_TIME_READS.set(0);
    let selection = select(&state, None, true, probes.len());
    let reads = super::state::CANDIDATE_TIME_READS.replace(0);
    let output = state
        .materialize(&selection, &output_schema(&declaration), None)
        .unwrap();
    assert_eq!(selection.matched(), probes.len());
    assert_eq!(output.column(0), output.column(4));
    assert_eq!(output.column(2), output.column(6));
    // A dense probe opens one new time boundary. Each key also has a sparse jump.
    assert!(reads <= probes.len() + 4 * 20, "{reads} timestamp reads");

    #[cfg(feature = "benchmark-internals")]
    {
        state.set_legacy_latest_lookup_for_benchmark(true);
        let _ = super::state::take_latest_binary_searches();
        let legacy = select(&state, None, true, probes.len());
        assert_eq!(super::state::take_latest_binary_searches(), probes.len());
        assert_eq!(legacy.right, selection.right);
        assert_eq!(legacy.right_validity, selection.right_validity);
    }
}

#[test]
fn cached_probe_boundaries_preserve_ties_tolerance_and_time_extremes() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 22));
    let declaration = spec(2, 64, 1 << 20);
    let mut state = state(&declaration, &pool);
    let right = [i64::MIN, -2, 0, 0, 8, 14, i64::MAX]
        .into_iter()
        .zip(0_i64..)
        .map(|(time, sequence)| (1, time, sequence, None))
        .collect::<Vec<_>>();
    let times = [
        i64::MIN,
        i64::MIN + 1,
        -4,
        -3,
        -2,
        -1,
        0,
        0,
        2,
        3,
        7,
        8,
        10,
        13,
        14,
        i64::MAX,
    ];
    let left = times
        .into_iter()
        .zip(0_i64..)
        .map(|(time, sequence)| (1, time, sequence, None))
        .collect::<Vec<_>>();
    admit(&mut state, 1, &record(&right)).unwrap();
    admit(&mut state, 0, &record(&left)).unwrap();
    let matches = select(&state, None, true, left.len());
    let output = state
        .materialize(&matches, &output_schema(&declaration), None)
        .unwrap();
    let sequences = output
        .column(6)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(
        sequences.iter().collect::<Vec<_>>(),
        [
            Some(0),
            Some(0),
            None,
            None,
            Some(1),
            Some(1),
            Some(3),
            Some(3),
            Some(3),
            None,
            None,
            Some(4),
            Some(4),
            None,
            Some(5),
            Some(6),
        ]
    );
}

#[test]
fn test_candidate_reuses_visible_tail_time_at_inclusive_tolerance() {
    let declaration = spec(1, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let max = i64::MAX;
    let reads = [(max - 3, 2), (max, 3)].map(|(left_time, expected_index)| {
        let mut state = state(&declaration, &pool);
        let right = record(&[
            (1, i64::MIN, 0, Some("first")),
            (1, max - 4, 1, Some("older tie")),
            (1, max - 4, 2, Some("newer tie")),
            (1, max - 1, 3, None),
        ]);
        admit(&mut state, 1, &right).unwrap();
        admit(&mut state, 0, &record(&[(1, left_time, 0, None)])).unwrap();
        super::state::CANDIDATE_TIME_READS.set(0);
        let selection = select(&state, None, true, 1);
        let reads = super::state::CANDIDATE_TIME_READS.replace(0);
        assert_eq!(selection.matched(), 1);
        let output = state
            .materialize(&selection, &output_schema(&declaration), None)
            .unwrap();
        let expected_right = right.slice(expected_index, 1);
        assert_eq!(&output.columns()[4..], expected_right.columns());
        reads
    });
    let [historical, latest] = reads;
    eprintln!("ASOF candidate right timestamp reads: historical={historical}, latest={latest}");
    assert!(historical <= 5);
    assert_eq!(latest, 1);
}

#[test]
fn test_candidate_is_greatest_time_and_sequence_inside_inclusive_tolerance() {
    let declaration = spec(5, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    admit(
        &mut state,
        1,
        &record(&[(1, 10, 1, Some("10a")), (1, 5, 2, Some("5b"))]),
    )
    .unwrap();
    admit(
        &mut state,
        1,
        &record(&[
            (1, 5, 1, Some("5a")),
            (1, 10, 2, Some("10b")),
            (1, 20, 1, Some("20")),
        ]),
    )
    .unwrap();
    admit(
        &mut state,
        0,
        &record(&[
            (1, 4, 1, Some("before")),
            (1, 9, 1, Some("ties")),
            (1, 10, 1, Some("equal-time")),
            (1, 15, 1, Some("lower-bound")),
            (1, 16, 1, Some("expired")),
        ]),
    )
    .unwrap();

    let selection = select(&state, Some(100), false, 100);
    let output = state
        .materialize(&selection, &output_schema(&declaration), None)
        .unwrap();
    let right_times = output
        .column(5)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .unwrap();
    let right_sequences = output
        .column(6)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let right_values = output
        .column(7)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let expected = [
        None,
        Some((5, 2, "5b")),
        Some((10, 2, "10b")),
        Some((10, 2, "10b")),
        None,
    ];
    for (row, expected) in expected.into_iter().enumerate() {
        assert_eq!(right_times.is_valid(row), expected.is_some());
        if let Some((time, sequence, value)) = expected {
            assert_eq!(right_times.value(row), time);
            assert_eq!(right_sequences.value(row), sequence);
            assert_eq!(right_values.value(row), value);
        }
    }
}

#[test]
fn test_pending_output_uses_typed_key_order_across_runs_not_group_birth_order() {
    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    admit(
        &mut state,
        0,
        &record(&[
            // Each key appends in order; the combined left input does not.
            (2, 5, 0, Some("key-2")),
            (1, 4, 2, Some("sequence-2")),
            (1, 5, 0, Some("key-1-time-5")),
        ]),
    )
    .unwrap();
    admit(&mut state, 0, &record(&[(1, 4, 1, Some("sequence-1"))])).unwrap();

    let selection = select(&state, None, true, 100);
    let output = state
        .materialize(&selection, &output_schema(&declaration), None)
        .unwrap();
    let keys = output
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let times = output
        .column(1)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .unwrap();
    let sequences = output
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let values = output
        .column(3)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(keys.values().as_ref(), [1, 1, 1, 2]);
    assert_eq!(times.values().as_ref(), [4, 4, 5, 5]);
    assert_eq!(sequences.values().as_ref(), [1, 2, 0, 0]);
    assert_eq!(
        values.iter().collect::<Vec<_>>(),
        vec![
            Some("sequence-1"),
            Some("sequence-2"),
            Some("key-1-time-5"),
            Some("key-2"),
        ]
    );
    for column in 4..output.num_columns() {
        assert_eq!(output.column(column).null_count(), 4);
    }
}

#[test]
fn test_ready_prefix_respects_row_limits_and_timestamp_extremes() {
    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    assert_eq!(state.finalizable_len(Some(0), false, 8), 0);
    let input = [
        (1, i64::MAX, 0, None),
        (1, 0, 2, None),
        (1, 0, 1, None),
        (1, i64::MIN, 0, None),
    ];
    admit(&mut state, 0, &record(&input)).unwrap();
    super::take_finality_probes();
    assert_eq!(state.finalizable_len(None, false, 4), 0);
    assert_eq!(state.finalizable_len(Some(i64::MIN), true, 2), 2);
    assert_eq!(state.finalizable_len(None, true, usize::MAX), 4);
    assert_eq!(state.finalizable_len(Some(i64::MAX), false, 0), 0);
    assert_eq!(super::take_finality_probes(), 0);
    assert_eq!(state.finalizable_len(Some(i64::MIN), false, 4), 0);
    assert_eq!(state.finalizable_len(Some(0), false, 4), 1);
    assert_eq!(state.finalizable_len(Some(i64::MAX), false, usize::MAX), 3);
    assert_eq!(state.finalizable_len(Some(1), false, 1), 1);
    assert_eq!(state.finalizable_len(Some(1), false, 2), 2);
}

#[test]
fn test_strict_finality_commits_only_the_closed_prefix_and_eof_drains() {
    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    admit(
        &mut state,
        0,
        &record(&[(1, 10, 1, Some("open-at-10")), (1, 11, 1, Some("eleven"))]),
    )
    .unwrap();

    assert_eq!(select(&state, Some(10), false, 100).len(), 0);
    let closed = select(&state, Some(11), false, 100);
    assert_eq!(closed.len(), 1);
    state.commit(&closed).unwrap();
    assert_eq!(select(&state, Some(11), false, 100).len(), 0);

    let ended = select(&state, None, true, 100);
    assert_eq!(ended.len(), 1);
    let output = state
        .materialize(&ended, &output_schema(&declaration), None)
        .unwrap();
    let times = output
        .column(1)
        .as_any()
        .downcast_ref::<TimestampMicrosecondArray>()
        .unwrap();
    assert_eq!(times.value(0), 11);
    state.commit(&ended).unwrap();
    assert_eq!(state.state_rows(), 0);
}

#[test]
fn test_fresh_charge_skips_dense_tight_group_columns_and_counts_sparse_input_once() {
    let declaration = spec(0, 8_192, 16 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
    let mut state = state(&declaration, &pool);
    let batch = |start| {
        record(
            &(start..start + 1_024)
                .map(|row| (row % 64, row / 64, row, None))
                .collect::<Vec<_>>(),
        )
    };
    let mut work = |side, input: &RecordBatch| {
        super::state::PROJECTED_GROUP_VISITS.set(0);
        super::state::PROJECTED_COUNT_UPDATES.set(0);
        admit(&mut state, side, input).unwrap();
        (
            super::state::PROJECTED_GROUP_VISITS.replace(0),
            super::state::PROJECTED_COUNT_UPDATES.replace(0),
        )
    };
    for start in [0, 1_024] {
        let input = batch(start);
        for side in [0, 1] {
            assert_eq!(
                work(side, &input),
                (0, 0),
                "dense fresh append on side {side}"
            );
        }
    }
    let sparse = record(&[(12, 100, 3_000, None)]);
    for side in [0, 1] {
        assert_eq!(work(side, &sparse), (1, 1), "sparse append on side {side}");
    }
}

#[test]
fn test_fresh_projection_reclaims_only_the_touched_restored_right_slots() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 22));
    let mut source = state(&spec(0, 128, 1 << 20), &pool);
    admit(&mut source, 1, &record(&[(1, 1, 1, None), (2, 1, 2, None)])).unwrap();
    let mut capacities = source.index_capacities();
    let slot = u64::try_from(size_of::<super::RowLocator>()).unwrap();
    capacities.right_payloads[0] += 3 * slot;
    capacities.right_identities[0] += slot;
    capacities.right_identities[1] += 5 * slot;
    source.restore_index_capacities(&capacities).unwrap();
    let segments = source.capture(1 << 20).unwrap();
    let restore = |limit| {
        ColumnarState::restore(
            "asof-columnar-test",
            &spec(0, 128, limit),
            &[input_schema(), input_schema()],
            &pool,
            &segments,
        )
        .unwrap()
    };
    let input = record(
        &(2..10)
            .map(|time| (1, time, time, None))
            .collect::<Vec<_>>(),
    );
    let mut reference = restore(1 << 20);
    admit(&mut reference, 1, &input).unwrap();
    let retained = reference.persistent_bytes();
    let after = reference.index_capacities();
    assert_eq!(after.right_payloads, [9 * slot, slot]);
    assert_eq!(after.right_identities, [9 * slot, 6 * slot]);
    let limit =
        u64::try_from(retained).unwrap() + 2 * u64::try_from(input.num_rows()).unwrap() * slot;
    let mut exact = restore(limit);
    admit(&mut exact, 1, &input).unwrap();
    assert_eq!(exact.persistent_bytes(), retained);
    let mut short = restore(limit - 1);
    assert!(matches!(
        admit(&mut short, 1, &input),
        Err(crate::CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::AsofStateLimitExceeded,
            ..
        })
    ));
    assert_eq!(short.persistent_bytes(), source.persistent_bytes());
}

#[test]
fn test_restore_charge_counts_mixed_right_liveness_at_the_exact_limit() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let right = record(&[
        (1, 18, 0, None),
        (1, 19, 1, None),
        (1, 20, 2, None),
        (2, 16, 0, None),
        (3, 25, 0, None),
    ]);
    let mixed_run = || {
        let mut source = state(&spec(10, 100, 1 << 20), &pool);
        admit(&mut source, 1, &right).unwrap();
        source.evict(super::Progress {
            left_watermark: Some(20),
            right_watermark: Some(17),
            ..super::Progress::default()
        });
        source.right_runs.remove(&0).unwrap()
    };
    let keys = record(&[(1, 0, 0, None), (2, 0, 0, None), (3, 0, 0, None)])
        .project(&[0])
        .unwrap();
    let empty_index = |limit| {
        let mut target = state(&spec(10, 100, limit), &pool);
        target.restore_keys(&keys).unwrap();
        target
    };
    let run = mixed_run();
    let key_bytes = empty_index(1 << 20).persistent_bytes();
    // Three payload and four identity locators each need one index and one staging slot.
    let bytes = key_bytes
        + run.charge()
        + size_of::<super::run::Run>()
        + 2 * (3 + 4) * size_of::<super::RowLocator>();
    let limit = u64::try_from(bytes).unwrap();
    let mut short = empty_index(limit - 1);
    assert!(matches!(
        short.restore_run(1, 0, run),
        Err(crate::CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::AsofStateLimitExceeded,
            ..
        })
    ));
    assert_eq!(short.persistent_bytes(), key_bytes);
    assert_eq!(short.state_rows(), 0);

    let mut exact = empty_index(limit);
    exact.restore_run(1, 0, mixed_run()).unwrap();
    assert_eq!(exact.state_rows(), 5);
    assert_eq!(exact.identity_only_rows(), 2);
    assert_eq!(exact.right_payload_rows(), 3);
    assert_eq!(
        exact.persistent_bytes(),
        bytes - 7 * size_of::<super::RowLocator>()
    );
}

#[test]
fn test_sparse_fresh_indexes_retain_only_the_charged_locator_slots() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let rows = (0..64).map(|key| (key, key, 0, None)).collect::<Vec<_>>();
    let input = record(&rows);
    let slot = u64::try_from(size_of::<super::RowLocator>()).unwrap();
    for side in [0, 1] {
        let mut admitted = state(&spec(0, 100, 1 << 20), &pool);
        admit(&mut admitted, side, &input).unwrap();
        let capacities = admitted.index_capacities();
        if side == 0 {
            assert_eq!(capacities.left, vec![slot; rows.len()]);
        } else {
            assert_eq!(capacities.right_payloads, vec![slot; rows.len()]);
            assert_eq!(capacities.right_identities, vec![slot; rows.len()]);
        }

        let retained = admitted.persistent_bytes();
        let exact =
            u64::try_from(retained).unwrap() + 2 * u64::try_from(rows.len()).unwrap() * slot;
        let mut short = state(&spec(0, 100, exact - 1), &pool);
        assert!(matches!(
            admit(&mut short, side, &input),
            Err(crate::CalcFlowError::OperatorReason {
                reason_code: StreamingFailureReason::AsofStateLimitExceeded,
                ..
            })
        ));
        assert_eq!(short.persistent_bytes(), 0);
        assert_eq!(short.state_rows(), 0);
        let mut tight = state(&spec(0, 100, exact), &pool);
        admit(&mut tight, side, &input).unwrap();
        assert_eq!(tight.persistent_bytes(), retained);
    }
}

#[test]
fn test_partial_commit_does_not_grow_singleton_locator_columns() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&spec(0, 100, 1 << 20), &pool);
    admit(&mut state, 0, &record(&[(1, 7, 0, None), (2, 8, 0, None)])).unwrap();
    let slot = u64::try_from(size_of::<super::RowLocator>()).unwrap();
    let mut capacities = state.index_capacities();
    capacities.left.fill(slot);
    state.restore_index_capacities(&capacities).unwrap();
    let prefix = select(&state, None, true, 1);
    state.commit(&prefix).unwrap();
    assert_eq!(state.index_capacities().left, [0, slot]);
}

#[test]
fn test_restore_preserves_explicit_spare_capacity_from_older_checkpoints() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut source = state(&spec(0, 100, 1 << 20), &pool);
    admit(&mut source, 1, &record(&[(1, 7, 0, None)])).unwrap();
    let mut capacities = source.index_capacities();
    capacities.right_identities[0] = u64::try_from(64 * size_of::<super::RowLocator>()).unwrap();
    source.restore_index_capacities(&capacities).unwrap();
    let bytes = u64::try_from(source.persistent_bytes()).unwrap();
    let segments = source.capture(1 << 20).unwrap();
    let restored = ColumnarState::restore(
        "asof-columnar-test",
        &spec(0, 100, bytes),
        &[input_schema(), input_schema()],
        &pool,
        &segments,
    )
    .unwrap();
    assert_eq!(u64::try_from(restored.persistent_bytes()).unwrap(), bytes);
    assert_eq!(restored.capture(1 << 20).unwrap(), segments);
}

#[test]
fn test_admission_after_partial_commit_reuses_reclaimed_capacity() {
    let declaration = spec(0, 2_000, 16 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
    let mut state = state(&declaration, &pool);
    let rows = (0..1_024)
        .map(|row| (1, row, row, Some("pending")))
        .collect::<Vec<_>>();
    admit(&mut state, 0, &record(&rows)).unwrap();
    let prefix = select(&state, None, true, 1_000);
    state.commit(&prefix).unwrap();
    admit(&mut state, 0, &record(&[(1, 2_000, 2_000, Some("next"))])).unwrap();
    assert_eq!(state.pending_left_rows(), 25);
}

#[test]
fn test_admission_charge_uses_visible_offsets_and_reserves_validity_for_every_selection() {
    let input = record(&[
        (1, 0, 1, Some("outside")),
        (2, 1, 2, Some("visible")),
        (1, 2, 3, None),
        (2, 3, 4, Some("")),
        (1, 4, 5, Some("outside")),
    ])
    .slice(1, 3);
    let full = AcceptedRows::all(3);
    let partial = AcceptedRows {
        count: 2,
        mask: Some(vec![false, true, true]),
    };
    assert_eq!(
        super::run::logical_array_selection_charge(input.column(3), &full),
        128 + 4 * 4 + 7 + 1
    );
    assert_eq!(
        super::run::logical_array_selection_charge(input.column(3), &partial),
        128 + 3 * 4 + 1
    );
    assert_eq!(
        super::run::logical_array_selection_charge(input.column(0), &full),
        128 + 3 * 8 + 1
    );
}

#[test]
fn test_partial_record_charge_matches_masked_pricing_for_sliced_variable_columns() {
    use datafusion::arrow::array::{ArrayRef, BinaryArray, LargeBinaryArray, LargeStringArray};

    let base = record(&[
        (0, 0, 0, None),
        (1, 4, 1, Some("dropped")),
        (2, 6, 2, Some("selected")),
        (3, 5, 3, None),
        (4, 3, 4, Some("dropped")),
    ]);
    let strings = [None, Some(""), None, Some("long value"), Some("x")];
    let bytes = strings.map(|value| value.map(str::as_bytes));
    let extra: [(&str, ArrayRef); 3] = [
        ("binary", Arc::new(BinaryArray::from_iter(bytes))),
        ("large_binary", Arc::new(LargeBinaryArray::from_iter(bytes))),
        ("large_text", Arc::new(LargeStringArray::from_iter(strings))),
    ];
    let mut fields = base.schema().fields().to_vec();
    let mut columns = base.columns().to_vec();
    for (name, column) in extra {
        fields.push(Arc::new(Field::new(name, column.data_type().clone(), true)));
        columns.push(column);
    }
    let record = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
        .unwrap()
        .slice(1, 4);
    let declaration = spec(0, 100, 1 << 20);
    let input = ValidatedInput {
        index: 0,
        watermark: Some(5),
        accepted: 2,
    };
    let selected = AcceptedRows::for_record(&record, declaration.left(), input);
    assert_eq!(
        input
            .record_charge(&record, declaration.left(), false, &mut || Ok(()))
            .unwrap(),
        super::run::logical_record_selection_charge(&record, &selected)
    );
}

#[test]
fn test_fresh_compacted_run_builds_its_dense_locators_in_one_allocation() {
    let declaration = spec(0, 1024, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    let rows = (0..257)
        .map(|time| (1, time, time, None))
        .collect::<Vec<_>>();
    admit(&mut state, 0, &record(&rows)).unwrap();
    let (&id, run) = state.left_runs.first_key_value().unwrap();
    let mut locators = Vec::new();
    let allocations = allocation_counter::measure(|| {
        locators = super::run::Run::fresh_locators(id, run.rows()).collect();
    });
    assert_eq!(locators.len(), rows.len());
    assert!(
        locators
            .iter()
            .enumerate()
            .all(|(row, locator)| locator.run == id && locator.row as usize == row)
    );
    assert_eq!(allocations.count_total, 1);
}

#[test]
fn test_full_admission_prices_sliced_payload_without_scanning_a_row_mask_per_column() {
    let declaration = spec(0, 1024, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    let input = record(&[
        (1, 0, 1, Some("discarded prefix")),
        (2, 10, 1, Some("visible")),
        (3, 10, 1, None),
        (1, 11, 2, Some("")),
        (2, 12, 2, Some("discarded suffix")),
    ])
    .slice(1, 3);
    super::run::MASKED_CHARGE_ROWS.set(0);
    admit(&mut state, 0, &input).unwrap();
    assert_eq!(state.pending_left_rows(), 3);
    assert_eq!(super::run::MASKED_CHARGE_ROWS.replace(0), 0);
}

#[test]
fn test_late_drop_excludes_rows_before_key_birth_and_retains_watermark_equality() {
    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    state
        .admit(
            PreparedRecord::Input(&record(&[
                (2, 4, 1, Some("late")),
                (1, 5, 1, Some("equal")),
            ])),
            ValidatedInput {
                index: 1,
                watermark: Some(5),
                accepted: 1,
            },
            &mut || Ok(()),
        )
        .unwrap();
    assert_eq!(state.right_payload_rows(), 1);
    assert_eq!(state.keys.len(), 1);
    let (_, run) = state.right_runs.first_key_value().unwrap();
    let retained_times = input_times(run.payload_record().unwrap(), declaration.right()).values();
    assert_eq!(run.times(), &[5]);
    assert_eq!(run.times().as_ptr(), retained_times.as_ptr());
    admit(&mut state, 0, &record(&[(1, 5, 1, Some("left"))])).unwrap();
    let selection = select(&state, Some(6), false, 10);
    assert_eq!(selection.matched(), 1);
}

#[test]
fn test_duplicate_and_row_limit_refusal_roll_back_new_key_births() {
    let declaration = spec(0, 1, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    admit(&mut state, 1, &record(&[(1, 5, 1, Some("resident"))])).unwrap();
    let error = admit(&mut state, 1, &record(&[(1, 5, 1, Some("duplicate"))]))
        .expect_err("resident duplicate");
    assert!(matches!(
        error,
        crate::CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::AsofDuplicateIdentity,
            ..
        }
    ));
    assert_eq!(state.state_rows(), 1);
    assert_eq!(state.keys.len(), 1);

    let error =
        admit(&mut state, 1, &record(&[(2, 6, 1, Some("new-key"))])).expect_err("row limit");
    assert!(matches!(
        error,
        crate::CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::AsofStateLimitExceeded,
            ..
        }
    ));
    assert_eq!(state.state_rows(), 1);
    assert_eq!(state.keys.len(), 1);
}

fn route_string_groups(keys: StringArray) -> (Vec<usize>, usize) {
    use crate::operator::keyed::{hash_calls, reset_hash_calls};

    let rows = keys.len();
    let values = record(
        &(0..rows)
            .map(|row| (0, i64::try_from(row).unwrap(), 0, None))
            .collect::<Vec<_>>(),
    );
    let mut columns = values.columns().to_vec();
    columns[0] = Arc::new(keys);
    let mut fields = input_schema().fields().to_vec();
    fields[0] = Arc::new(Field::new("key", DataType::Utf8, false));
    let schema = Arc::new(Schema::new(fields));
    let input = RecordBatch::try_new(schema.clone(), columns).unwrap();
    let declaration = spec(0, u64::try_from(rows).unwrap(), 1 << 26);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 26));
    let mut state =
        ColumnarState::new("asof", &declaration, [schema.clone(), schema], &pool).unwrap();
    reset_hash_calls();
    admit(&mut state, 0, &input).unwrap();
    let run = state.left_runs.values().next().unwrap();
    (
        run.groups()
            .iter()
            .map(crate::operator::keyed::GroupId::index)
            .collect(),
        hash_calls(),
    )
}

#[test]
fn repeated_string_key_morsels_reuse_only_exact_previous_groups() {
    use crate::operator::keyed::MORSEL_ROWS;

    let rows = 3 * MORSEL_ROWS + 17;
    // The concatenated bytes match even where the string boundaries change.
    let keys = StringArray::from_iter_values((0..rows).map(|row| {
        let pair = if row < 2 * MORSEL_ROWS {
            ["a", "bc"]
        } else {
            ["ab", "c"]
        };
        pair[row % 2]
    }));
    let (groups, hashes) = route_string_groups(keys);
    for (row, group) in groups.into_iter().enumerate() {
        let offset = if row < 2 * MORSEL_ROWS { 0 } else { 2 };
        assert_eq!(group, offset + row % 2);
    }
    assert_eq!(hashes, 2, "only the two distinct key morsels need routing");
}

#[test]
fn wide_repeated_string_keys_keep_chunked_routing() {
    use crate::operator::keyed::{MORSEL_ROWS, VARIABLE_STEP_BYTES};

    let value = "x".repeat(VARIABLE_STEP_BYTES / MORSEL_ROWS + 1);
    let rows = 2 * MORSEL_ROWS;
    let keys = StringArray::from_iter_values(std::iter::repeat_n(value.as_str(), rows));
    let (groups, hashes) = route_string_groups(keys);
    assert_eq!(groups, vec![0; rows]);
    assert_eq!(hashes, 2);
}

#[test]
fn test_ordered_interleaved_identity_admission_is_linear_on_both_sides() {
    const KEYS: i64 = 64;
    const ROWS: usize = 1024;
    let input = |start: usize| {
        record(
            &(start..start + ROWS)
                .map(|i| {
                    let sequence = i64::try_from(i).unwrap();
                    (sequence % KEYS, sequence / KEYS, sequence, Some("p"))
                })
                .collect::<Vec<_>>(),
        )
    };
    let spec = spec(0, 4096, 1 << 25);
    for side in 0..2 {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 25));
        let mut state = state(&spec, &pool);
        super::state::PENDING_COMPARISONS.set(0);
        admit(&mut state, side, &input(0)).unwrap();
        let initial_pending = super::state::PENDING_COMPARISONS.replace(0);
        super::state::ADMISSION_IDENTITY_COMPARISONS.set(0);
        super::state::INDEX_IDENTITY_COMPARISONS.set(0);
        admit(&mut state, side, &input(ROWS)).unwrap();
        let comparisons = super::state::ADMISSION_IDENTITY_COMPARISONS.replace(0);
        if side == 0 {
            let appended_pending = super::state::PENDING_COMPARISONS.replace(0);
            assert_eq!(
                (initial_pending, appended_pending, comparisons),
                (0, 1, 0),
                "ordered left rows should need only the resident merge boundary"
            );
        } else {
            assert_eq!(comparisons, ROWS, "one comparison per right row");
        }
        let index_comparisons = super::state::INDEX_IDENTITY_COMPARISONS.replace(0);
        let columns = if side == 0 { 1 } else { 2 };
        assert!(
            index_comparisons <= usize::try_from(KEYS).unwrap() * columns,
            "ordered installation revisited identities {index_comparisons} times on side {side}"
        );
        assert_eq!(state.state_rows(), 2 * ROWS);
    }
}

#[test]
fn test_left_run_order_is_checked_against_typed_ranks_when_keys_are_added() {
    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    admit(&mut state, 0, &record(&[(9, 0, 0, None)])).unwrap();
    // New keys arrive in increasing birth order but decreasing signed key order.
    admit(
        &mut state,
        0,
        &record(&[(9, 1, 0, None), (-2, 1, 0, None), (-3, 1, 0, None)]),
    )
    .unwrap();
    super::state::PENDING_COMPARISONS.set(0);
    admit(
        &mut state,
        0,
        &record(&[(-3, 2, 3, None), (-3, 2, 4, None), (9, 2, 0, None)]),
    )
    .unwrap();
    assert_eq!(super::state::PENDING_COMPARISONS.replace(0), 1);
    let selected = select(&state, None, true, 100);
    let output = state
        .materialize(&selected, &output_schema(&declaration), None)
        .unwrap();
    let keys = output
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(keys.values().as_ref(), [9, -3, -2, 9, -3, -3, 9]);
}

#[test]
fn test_per_key_identity_order_accepts_overlap_and_rejects_nonadjacent_duplicates() {
    let declaration = spec(0, 20, 1 << 20);
    for side in 0..2 {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let mut state = state(&declaration, &pool);
        admit(
            &mut state,
            side,
            &record(&[(1, 5, 1, None), (2, 2, 1, None), (1, 5, 3, None)]),
        )
        .unwrap();
        admit(
            &mut state,
            side,
            &record(&[(2, 2, 2, None), (1, 5, 2, None)]),
        )
        .unwrap();
        let error = admit(
            &mut state,
            side,
            &record(&[(2, 4, 1, None), (1, 5, 1, None)]),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            crate::CalcFlowError::OperatorReason {
                reason_code: StreamingFailureReason::AsofDuplicateIdentity,
                ..
            }
        ));
        assert_eq!(state.state_rows(), 5);
    }
}

#[test]
fn test_duplicate_inside_one_batch_installs_no_partial_run() {
    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    let error = admit(
        &mut state,
        0,
        &record(&[(1, 5, 1, Some("first")), (1, 5, 1, Some("duplicate"))]),
    )
    .expect_err("batch duplicate");
    assert!(matches!(
        error,
        crate::CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::AsofDuplicateIdentity,
            ..
        }
    ));
    assert_eq!(state.state_rows(), 0);
    assert_eq!(state.keys.len(), 0);
}

#[test]
fn test_eviction_preserves_equality_then_retires_payload_before_identity() {
    let declaration = spec(5, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    admit(&mut state, 1, &record(&[(1, 5, 1, Some("right"))])).unwrap();
    admit(&mut state, 0, &record(&[(1, 10, 1, Some("left"))])).unwrap();

    let equality = state.evict(super::Progress {
        left_watermark: Some(10),
        right_watermark: Some(5),
        ..super::Progress::default()
    });
    assert_eq!(equality, super::EvictionSummary::default());
    let selection = select(&state, Some(11), false, 10);
    assert_eq!(selection.matched(), 1);
    state.commit(&selection).unwrap();

    let payload = state.evict(super::Progress {
        left_watermark: Some(11),
        right_watermark: Some(5),
        ..super::Progress::default()
    });
    assert_eq!(
        payload,
        super::EvictionSummary {
            payloads: 1,
            identities: 0,
        }
    );
    assert_eq!(state.state_rows(), 1);
    assert_eq!(state.right_payload_rows(), 0);
    assert_eq!(state.identity_only_rows(), 1);

    let identity = state.evict(super::Progress {
        left_watermark: Some(11),
        right_watermark: Some(6),
        ..super::Progress::default()
    });
    assert_eq!(
        identity,
        super::EvictionSummary {
            payloads: 0,
            identities: 1,
        }
    );
    assert_eq!(state.state_rows(), 0);
    assert_eq!(state.persistent_bytes(), 0);
    assert_eq!(pool.reserved(), 0);
    let run_frontier = state.next_run;
    assert!(matches!(
        state.capture(1),
        Err(crate::CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::AsofWorkspaceLimitExceeded,
            ..
        })
    ));
    let segments = state.capture(1 << 20).unwrap();
    let mut state = ColumnarState::restore(
        "asof-columnar-test",
        &declaration,
        &[input_schema(), input_schema()],
        &pool,
        &segments,
    )
    .unwrap();
    assert_eq!(state.next_run, run_frontier);
    assert_eq!(state.capture(1 << 20).unwrap(), segments);
    admit(&mut state, 0, &record(&[(2, 20, 1, Some("new"))])).unwrap();
    assert!(state.next_run > run_frontier);
    let selection = select(&state, Some(21), false, 10);
    assert_eq!(selection.matched(), 0);
    state.commit(&selection).unwrap();
    assert_eq!(state.persistent_bytes(), 0);
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn test_unchanged_singleton_columns_skip_the_next_eviction_sweep() {
    let declaration = spec(5, 8_192, 16 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 << 20));
    let mut state = state(&declaration, &pool);
    let rows = (0..4_096)
        .map(|key| (key, 100, 0, Some("right")))
        .collect::<Vec<_>>();
    admit(&mut state, 1, &record(&rows)).unwrap();
    let progress = |watermark| super::Progress {
        left_watermark: Some(watermark),
        right_watermark: Some(watermark),
        ..super::Progress::default()
    };
    let visits = &super::state::PREFIX_BUCKET_VISITS;
    visits.set([0; 2]);
    assert_eq!(state.evict(progress(1)), super::EvictionSummary::default());
    assert_eq!(visits.replace([0; 2]), [4_096; 2]);
    let bytes = state.persistent_bytes();
    let saved = state.capture(16 << 20).unwrap();

    assert_eq!(state.evict(progress(2)), super::EvictionSummary::default());
    assert_eq!(state.state_rows(), rows.len());
    assert_eq!(state.right_payload_rows(), rows.len());
    assert_eq!(state.persistent_bytes(), bytes);
    assert_eq!(state.capture(16 << 20).unwrap(), saved);
    assert_eq!(visits.replace([0; 2]), [0; 2]);
}

#[test]
fn test_right_expiry_proofs_follow_left_only_keys_and_right_admission() {
    let declaration = spec(5, 32, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let mut state = state(&declaration, &pool);
    admit(
        &mut state,
        1,
        &record(&[(1, 100, 0, None), (2, 200, 0, None)]),
    )
    .unwrap();
    let progress = |left, right| super::Progress {
        left_watermark: Some(left),
        right_watermark: Some(right),
        ..super::Progress::default()
    };
    assert_eq!(
        state.evict(progress(1, 1)),
        super::EvictionSummary::default()
    );
    admit(&mut state, 0, &record(&[(3, 3, 0, None)])).unwrap();
    let visits = &super::state::PREFIX_BUCKET_VISITS;
    visits.set([0; 2]);
    assert_eq!(
        state.evict(progress(500, 2)),
        super::EvictionSummary::default()
    );
    assert_eq!(visits.replace([0; 2]), [0; 2]);

    admit(&mut state, 1, &record(&[(4, 3, 0, None)])).unwrap();
    let evicted = state.evict(progress(500, 4));
    assert_eq!((evicted.identities, evicted.payloads), (1, 0));
    let output = select(&state, Some(4), false, 1);
    assert_eq!((output.len(), output.matched()), (1, 0));
    state.commit(&output).unwrap();
    let evicted = state.evict(progress(500, 4));
    assert_eq!((evicted.identities, evicted.payloads), (0, 3));
    assert_eq!((state.state_rows(), state.identity_only_rows()), (2, 2));
}

#[test]
fn test_right_expiry_proves_singleton_axes_independently() {
    let declaration = spec(9, 32, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let mut state = state(&declaration, &pool);
    let right = [(1, 3, 0, None), (1, 4, 0, None), (2, 10, 0, None)];
    admit(&mut state, 1, &record(&right)).unwrap();
    let progress = |left_watermark, right| super::Progress {
        left_watermark,
        right_watermark: Some(right),
        ..super::Progress::default()
    };
    assert_eq!(state.evict(progress(Some(1), 5)).identities, 2);
    assert_eq!(
        state.evict(progress(Some(2), 6)),
        super::EvictionSummary::default()
    );
    let visits = &super::state::PREFIX_BUCKET_VISITS;
    visits.set([0; 2]);
    assert_eq!(
        state.evict(progress(Some(3), 7)),
        super::EvictionSummary::default()
    );
    assert_eq!(visits.replace([0; 2]), [0, 0]);
    assert_eq!(
        state.evict(progress(None, 8)),
        super::EvictionSummary::default()
    );
    assert_eq!(visits.replace([0; 2]), [0; 2]);
    assert_eq!(state.right_payload_rows(), 3);
    assert_eq!(state.evict(progress(Some(4), 8)).payloads, 1);
    assert_eq!(visits.replace([0; 2]), [0, 2]);
    assert_eq!(state.right_payload_rows(), 2);
}

#[test]
fn test_right_expiry_proof_preserves_wide_tolerance_and_end() {
    let tolerance = 9_007_199_254_740_991;
    let declaration = spec(tolerance, 32, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let mut state = state(&declaration, &pool);
    let first = i64::MAX - i64::try_from(tolerance).unwrap();
    admit(
        &mut state,
        1,
        &record(&[(1, first, 0, None), (2, first + 1, 0, None)]),
    )
    .unwrap();
    let progress = |left, right| super::Progress {
        left_watermark: Some(left),
        right_watermark: Some(right),
        ..super::Progress::default()
    };
    assert_eq!(
        state.evict(progress(i64::MAX - 1, first)),
        super::EvictionSummary::default()
    );
    let visits = &super::state::PREFIX_BUCKET_VISITS;
    visits.set([0; 2]);
    assert_eq!(
        state.evict(progress(i64::MAX, first)),
        super::EvictionSummary::default()
    );
    assert_eq!(visits.replace([0; 2]), [0; 2]);
    let evicted = state.evict(progress(i64::MAX, first + 1));
    assert_eq!((evicted.identities, evicted.payloads), (1, 0));
    assert_eq!(visits.replace([0; 2]), [2, 0]);
    let evicted = state.evict(super::Progress {
        left_ended: true,
        right_ended: true,
        ..super::Progress::default()
    });
    assert_eq!((evicted.identities, evicted.payloads), (1, 2));
    assert_eq!(state.persistent_bytes(), 0);
}

#[test]
fn test_right_expiry_proof_is_invalidated_by_restored_spare_capacity() {
    let declaration = spec(5, 32, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let mut source = state(&declaration, &pool);
    admit(&mut source, 1, &record(&[(1, 100, 0, None)])).unwrap();
    admit(&mut source, 0, &record(&[(2, 100, 0, None)])).unwrap();
    let progress = super::Progress {
        left_watermark: Some(1),
        right_watermark: Some(1),
        ..super::Progress::default()
    };
    assert_eq!(source.evict(progress), super::EvictionSummary::default());
    let mut capacities = source.index_capacities();
    let spare = size_of::<super::RowLocator>();
    capacities.right_payloads[1] = spare as u64;
    capacities.right_identities[1] = spare as u64;
    source.restore_index_capacities(&capacities).unwrap();
    let saved = source.capture(1 << 20).unwrap();
    let restored = ColumnarState::restore(
        "asof-columnar-test",
        &declaration,
        &[input_schema(), input_schema()],
        &pool,
        &saved,
    )
    .unwrap();
    let visits = &super::state::PREFIX_BUCKET_VISITS;
    for mut state in [source, restored] {
        let prior_bytes = state.persistent_bytes();
        assert_eq!(state.capture(1 << 20).unwrap(), saved);
        visits.set([0; 2]);
        assert_eq!(state.evict(progress), super::EvictionSummary::default());
        assert_eq!(visits.replace([0; 2]), [2; 2]);
        assert_eq!(state.persistent_bytes(), prior_bytes - 2 * spare);
        assert_eq!(state.evict(progress), super::EvictionSummary::default());
        assert_eq!(visits.replace([0; 2]), [0; 2]);
    }
}

#[test]
fn right_only_watermark_expires_complete_identity_runs_without_scattering() {
    let declaration = spec(0, 256, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 << 20));
    let mut source = state(&declaration, &pool);
    for start in [0_i64, 32] {
        let rows = (start..start + 32)
            .map(|t| (t % 4, t, t, None))
            .collect::<Vec<_>>();
        admit(&mut source, 1, &record(&rows)).unwrap();
    }
    let right_only = |watermark| super::Progress {
        right_watermark: Some(watermark),
        ..super::Progress::default()
    };
    let first = source.evict(right_only(16));
    assert_eq!((first.payloads, first.identities), (0, 16));
    let saved = source.capture(1 << 20).unwrap();
    let mut restored = ColumnarState::restore(
        "asof-columnar-test",
        &declaration,
        &[input_schema(), input_schema()],
        &pool,
        &saved,
    )
    .unwrap();
    super::state::RETIRED_IDENTITY_LOCATORS.set(0);
    let all = restored.evict(right_only(64));
    assert_eq!((all.payloads, all.identities), (0, 48));
    assert_eq!(super::state::RETIRED_IDENTITY_LOCATORS.get(), 0);
    assert_eq!(restored.evict(right_only(65)).identities, 0);
    assert_eq!(restored.right_payload_rows(), 64);
    let saved = restored.capture(1 << 20).unwrap();
    let mut restored = ColumnarState::restore(
        "asof-columnar-test",
        &declaration,
        &[input_schema(), input_schema()],
        &pool,
        &saved,
    )
    .unwrap();
    let left = (0..64).map(|t| (t % 4, t, t, None)).collect::<Vec<_>>();
    admit(&mut restored, 0, &record(&left)).unwrap();
    let selection = select(&restored, None, true, 64);
    assert_eq!(selection.matched(), 64);
}

#[test]
fn small_right_watermark_steps_only_touch_remaining_identity_rows() {
    let declaration = spec(0, 256, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 << 20));
    let mut state = state(&declaration, &pool);
    let right_only = |watermark| super::Progress {
        right_watermark: Some(watermark),
        ..super::Progress::default()
    };
    let rows = (0..64).map(|t| (0, t, t, None)).collect::<Vec<_>>();
    admit(&mut state, 1, &record(&rows)).unwrap();
    assert_eq!(state.evict(right_only(63)).identities, 63);
    super::state::BULK_IDENTITY_RUN_VISITS.set(0);
    assert_eq!(state.evict(right_only(64)).identities, 1);
    assert_eq!(super::state::BULK_IDENTITY_RUN_VISITS.get(), 0);
    for time in 64..128 {
        admit(&mut state, 1, &record(&[(0, time, time, None)])).unwrap();
        assert_eq!(state.evict(right_only(time + 1)).identities, 1);
    }
    assert_eq!(state.evict(right_only(130)).identities, 0);
    assert_eq!(super::state::BULK_IDENTITY_RUN_VISITS.get(), 0);
    assert_eq!(state.right_payload_rows(), 128);
}

#[test]
fn right_only_watermark_reclaims_restored_spare_on_empty_columns() {
    let declaration = spec(0, 64, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
    let right_only = |watermark| super::Progress {
        right_watermark: Some(watermark),
        ..super::Progress::default()
    };
    for new_identities in [false, true] {
        let mut source = state(&declaration, &pool);
        admit(&mut source, 1, &record(&[(1, 0, 0, None)])).unwrap();
        admit(&mut source, 0, &record(&[(2, 0, 0, None)])).unwrap();
        assert_eq!(source.evict(right_only(1)).identities, 1);
        if new_identities {
            admit(&mut source, 1, &record(&[(1, 1, 1, None), (1, 2, 2, None)])).unwrap();
        }
        let mut capacity = source.index_capacities();
        let slot = size_of::<super::RowLocator>() as u64;
        assert_eq!(capacity.right_payloads[1], 0);
        assert_eq!(capacity.right_identities[1], 0);
        capacity.right_payloads[1] = slot;
        capacity.right_identities[1] = slot;
        source.restore_index_capacities(&capacity).unwrap();
        let saved = source.capture(1 << 20).unwrap();
        let mut restored = ColumnarState::restore(
            "asof-columnar-test",
            &declaration,
            &[input_schema(), input_schema()],
            &pool,
            &saved,
        )
        .unwrap();
        let before = restored.persistent_bytes();
        super::state::BULK_IDENTITY_RUN_VISITS.set(0);
        let evicted = restored.evict(right_only(3));
        assert_eq!(
            super::state::BULK_IDENTITY_RUN_VISITS.get(),
            2 * usize::from(new_identities)
        );
        assert_eq!(
            (evicted.payloads, evicted.identities),
            (0, 2 * u64::from(new_identities))
        );
        let after = restored.index_capacities();
        assert_eq!(after.right_identities[1], 0);
        assert_eq!(after.right_payloads[1], 0);
        assert!(before - restored.persistent_bytes() >= 2 * size_of::<super::RowLocator>());
    }
}

#[test]
fn expired_payload_prefix_keeps_identities_without_copying_locators() {
    let declaration = spec(0, 4_096, 8 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 << 20));
    let mut state = state(&declaration, &pool);
    let rows = (0..2_048)
        .map(|i| (i % 4, i, i, Some("right")))
        .collect::<Vec<_>>();
    admit(&mut state, 1, &record(&rows)).unwrap();

    let allocations = allocation_counter::measure(|| {
        let retired = state.evict(super::Progress {
            left_watermark: Some(2_048),
            ..super::Progress::default()
        });
        assert_eq!((retired.payloads, retired.identities), (2_048, 0));
    });
    assert_eq!(
        (state.state_rows(), state.identity_only_rows()),
        (2_048, 2_048)
    );
    assert_eq!(state.right_payload_rows(), 0);
    assert!(
        allocations.bytes_total <= 2_048,
        "payload retirement allocated {} bytes with all identities live",
        allocations.bytes_total
    );
}

#[test]
fn signed_identity_only_rows_restore_after_cold_and_cached_eviction() {
    use super::run::SequenceColumn;

    let declaration = spec(0, 256, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 << 20));
    let input = record(&[(1, 2, -1, None), (1, 2, i64::MIN, None)]);
    for cached in [false, true] {
        let mut source = state(&declaration, &pool);
        admit(&mut source, 1, &input).unwrap();
        if cached {
            source.capture(1 << 20).unwrap();
        }
        let retired = source.evict(super::Progress {
            left_watermark: Some(3),
            ..super::Progress::default()
        });
        assert_eq!((retired.payloads, retired.identities), (2, 0));
        let snapshot = source.capture(1 << 20).unwrap();
        assert_eq!(snapshot, source.capture(1 << 20).unwrap());
        let run = source.right_runs.first_key_value().unwrap().1;
        if cached {
            assert!(matches!(run.sequences(), SequenceColumn::Binary(_)));
        } else {
            assert!(matches!(run.sequences(), SequenceColumn::Int64(_, None)));
        }
        let mut restored = ColumnarState::restore(
            "asof-columnar-test",
            &declaration,
            &[input_schema(), input_schema()],
            &pool,
            &snapshot,
        )
        .unwrap();
        for state in [&mut source, &mut restored] {
            assert!(matches!(
                admit(state, 1, &input),
                Err(crate::CalcFlowError::OperatorReason {
                    reason_code: StreamingFailureReason::AsofDuplicateIdentity,
                    ..
                })
            ));
        }
    }
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn fully_expired_right_runs_retire_without_copying_locator_columns() {
    let declaration = spec(5, 8_192, 8 << 20);
    for cleared_identities in [false, true] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 << 20));
        let mut state = state(&declaration, &pool);
        for start in [0, 2_048_i64] {
            let rows = (start..start + 2_048)
                .map(|i| (i % 4, i, i, Some("right")))
                .collect::<Vec<_>>();
            admit(&mut state, 1, &record(&rows)).unwrap();
        }
        admit(&mut state, 0, &record(&[(1, 10_000, 0, Some("pending"))])).unwrap();
        if cleared_identities {
            let allocations = allocation_counter::measure(|| {
                let retired = state.evict(super::Progress {
                    right_watermark: Some(5_000),
                    ..super::Progress::default()
                });
                assert_eq!((retired.payloads, retired.identities), (0, 4_096));
            });
            assert!(
                allocations.bytes_total <= 2_048,
                "identity retirement allocated {} bytes with all payloads live",
                allocations.bytes_total
            );
        }
        let mut retired = super::EvictionSummary::default();
        let allocations = allocation_counter::measure(|| {
            retired = state.evict(super::Progress {
                left_watermark: Some(5_000),
                right_watermark: Some(5_000),
                ..super::Progress::default()
            });
        });
        assert_eq!(retired.payloads, 4_096);
        assert_eq!(
            retired.identities,
            if cleared_identities { 0 } else { 4_096 }
        );
        assert_eq!((state.state_rows(), state.right_payload_rows()), (1, 0));
        assert_eq!(state.identity_only_rows(), 0);
        let selection = select(&state, Some(10_001), false, 1);
        assert_eq!((selection.len(), selection.matched()), (1, 0));
        state.commit(&selection).unwrap();
        assert_eq!(pool.reserved(), 0);
        assert!(
            allocations.bytes_total <= 2_048,
            "fully retired right index allocated {} bytes",
            allocations.bytes_total
        );
    }
}

#[test]
fn pending_left_and_equal_right_watermark_preserve_last_keys_boundary_match() {
    let declaration = spec(5, 16, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 22));
    let mut state = state(&declaration, &pool);
    admit(
        &mut state,
        1,
        &record(&[(1, 1, 0, None), (2, 20, 0, Some("boundary"))]),
    )
    .unwrap();
    admit(&mut state, 0, &record(&[(2, 25, 0, None)])).unwrap();
    let evicted = state.evict(super::Progress {
        left_watermark: Some(100),
        right_watermark: Some(20),
        ..super::Progress::default()
    });
    assert_eq!((evicted.payloads, evicted.identities), (1, 1));
    assert_eq!((state.state_rows(), state.right_payload_rows()), (2, 1));
    let segments = state.capture(1 << 20).unwrap();
    let restored = ColumnarState::restore(
        "asof-columnar-test",
        &declaration,
        &[input_schema(), input_schema()],
        &pool,
        &segments,
    )
    .unwrap();
    let selection = select(&restored, Some(26), false, 1);
    assert_eq!(selection.matched(), 1);
    let output = restored
        .materialize(&selection, &output_schema(&declaration), None)
        .unwrap();
    let values = output
        .column(7)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(values.value(0), "boundary");
}

#[test]
fn test_eviction_drops_dominated_prefix_but_keeps_newest_tie_at_threshold() {
    let declaration = spec(60, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    admit(
        &mut state,
        1,
        &record(&[
            (1, 0, 1, Some("old")),
            (1, 10, 1, Some("lower-sequence")),
            (1, 10, 2, Some("winner")),
        ]),
    )
    .unwrap();
    admit(&mut state, 0, &record(&[(1, 10, 1, Some("left"))])).unwrap();
    let evicted = state.evict(super::Progress {
        left_watermark: Some(10),
        ..super::Progress::default()
    });
    assert_eq!(
        evicted,
        super::EvictionSummary {
            payloads: 2,
            identities: 0,
        }
    );
    assert_eq!(state.right_payload_rows(), 1);
    let selection = select(&state, Some(11), false, 10);
    let output = state
        .materialize(&selection, &output_schema(&declaration), None)
        .unwrap();
    let values = output
        .column(7)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(values.value(0), "winner");
}

#[test]
fn test_right_eof_drops_duplicate_identity_but_not_useful_payload() {
    let declaration = spec(5, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    admit(&mut state, 1, &record(&[(1, 10, 1, Some("right"))])).unwrap();
    let evicted = state.evict(super::Progress {
        right_ended: true,
        ..super::Progress::default()
    });
    assert_eq!(
        evicted,
        super::EvictionSummary {
            payloads: 0,
            identities: 1,
        }
    );
    assert_eq!(state.state_rows(), 1);
    assert_eq!(state.right_payload_rows(), 1);
    assert_eq!(state.identity_only_rows(), 0);
}

#[test]
fn test_composite_sequence_threshold_uses_aggregate_extent() {
    let half = i32::MAX as usize / 2;
    assert_eq!(super::run::sequence_tuple_copy_count([half, half]), 1);
    assert_eq!(
        super::run::sequence_tuple_copy_count([half + 1, half + 1]),
        2
    );
}

#[test]
fn test_large_sequence_branch_reserves_an_additional_encoding_copy() {
    assert_eq!(super::run::sequence_copy_count(i32::MAX as usize), 1);
    assert_eq!(super::run::sequence_copy_count(i32::MAX as usize + 1), 2);
}

#[test]
fn test_string_sequence_encoding_is_reserved_before_row_conversion() {
    let declaration = spec(0, 100, 80_000);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(80_000));
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new(
            "time",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("sequence", DataType::Utf8, false),
        Field::new("value", DataType::Utf8, true),
    ]));
    let mut state = ColumnarState::new(
        "asof-columnar-test",
        &declaration,
        [schema.clone(), schema.clone()],
        &pool,
    )
    .unwrap();
    let input = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![1])),
            Arc::new(TimestampMicrosecondArray::from(vec![5]).with_timezone("UTC")),
            Arc::new(StringArray::from(vec!["s".repeat(48_000)])),
            Arc::new(StringArray::from(vec!["payload"])),
        ],
    )
    .unwrap();
    let allocations = allocation_counter::measure(|| {
        let error = admit(&mut state, 1, &input).expect_err("sequence encoding exceeds workspace");
        assert!(matches!(
            error,
            crate::CalcFlowError::OperatorReason {
                reason_code: StreamingFailureReason::AsofWorkspaceLimitExceeded,
                ..
            }
        ));
    });
    assert!(
        allocations.bytes_max < 80_000,
        "sequence encoded before workspace refusal: {allocations:?}"
    );
}

#[test]
fn test_oversized_resident_duplicate_precedes_workspace_refusal() {
    let declaration = spec(0, 100, 40_000);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(40_000));
    let mut state = state(&declaration, &pool);
    admit(&mut state, 1, &record(&[(1, 5, 1, Some("resident"))])).unwrap();
    let large = "x".repeat(48_000);
    let error =
        admit(&mut state, 1, &record(&[(1, 5, 1, Some(&large))])).expect_err("resident duplicate");
    assert!(matches!(
        error,
        crate::CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::AsofDuplicateIdentity,
            ..
        }
    ));
    assert_eq!(state.state_rows(), 1);
}

#[test]
fn test_oversized_admission_is_rejected_before_payload_copy() {
    let declaration = spec(0, 100, 40_000);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(40_000));
    let mut state = state(&declaration, &pool);
    let large = "x".repeat(48_000);
    let input = record(&[(1, 5, 1, Some(&large))]);
    let allocations = allocation_counter::measure(|| {
        let error = admit(&mut state, 1, &input).expect_err("oversized input");
        assert!(matches!(
            error,
            crate::CalcFlowError::OperatorReason {
                reason_code: StreamingFailureReason::AsofWorkspaceLimitExceeded,
                ..
            }
        ));
    });
    assert!(
        allocations.bytes_max < 40_000,
        "payload was allocated before refusal: {allocations:?}"
    );
}

#[test]
fn test_sliced_payload_does_not_retain_large_backing_allocation() {
    let declaration = spec(10, 100, 16 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
    let mut state = state(&declaration, &pool);
    let input = record(&[
        (1, 99, 1, Some(&"x".repeat(4 * 1024 * 1024))),
        (1, 100, 2, Some("z")),
        (1, 101, 3, Some(&"x".repeat(4 * 1024 * 1024))),
    ]);
    let input = input.slice(1, 1);
    admit(&mut state, 1, &input).unwrap();
    let (_, run) = state.right_runs.first_key_value().unwrap();
    let retained_times = input_times(run.payload_record().unwrap(), declaration.right()).values();
    let source_times = input_times(&input, declaration.right()).values();
    assert_ne!(retained_times.as_ptr(), source_times.as_ptr());
    assert_eq!(retained_times.inner().capacity(), size_of::<i64>());
    assert_eq!(run.times().as_ptr(), retained_times.as_ptr());
    assert!(state.persistent_bytes() < 16_384);
}

#[test]
fn test_oversized_assembled_timestamp_buffer_is_not_shared_for_identity() {
    use datafusion::execution::memory_pool::MemoryConsumer;

    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    let mut times = Vec::with_capacity(1_024);
    times.push(5);
    let input = record(&[(1, 5, 1, Some("payload"))]);
    let mut columns = input.columns().to_vec();
    columns[1] = Arc::new(TimestampMicrosecondArray::new(times.into(), None).with_timezone("UTC"));
    let assembled = RecordBatch::try_new(input.schema(), columns).unwrap();
    let times = input_times(&assembled, declaration.right()).values();
    assert!(times.inner().capacity() > times.inner().len());
    let payload_times = times.as_ptr();

    state
        .admit(
            PreparedRecord::Assembled {
                record: assembled,
                workspace: MemoryConsumer::new("assembled ASOF test").register(&pool),
            },
            ValidatedInput {
                index: 1,
                watermark: None,
                accepted: 1,
            },
            &mut || Ok(()),
        )
        .unwrap();
    let (_, run) = state.right_runs.first_key_value().unwrap();
    assert_eq!(run.times(), &[5]);
    assert_ne!(run.times().as_ptr(), payload_times);
}

#[test]
fn test_one_byte_short_state_pool_rejects_without_partial_key_or_run() {
    let declaration = spec(0, 100, 1 << 20);
    let input = record(&[(1, 5, 1, Some("payload"))]);
    let reference: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut complete = state(&declaration, &reference);
    admit(&mut complete, 1, &input).unwrap();
    let required = reference.reserved();
    assert!(required > 1);

    let tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(required - 1));
    let mut state = state(&declaration, &tight);
    let error = admit(&mut state, 1, &input).expect_err("one-byte-short state");
    assert!(matches!(
        error,
        crate::CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::AsofStateLimitExceeded,
            ..
        }
    ));
    assert_eq!(state.state_rows(), 0);
    assert_eq!(state.keys.len(), 0);
}

#[test]
fn test_single_run_projection_reuses_indices_across_asof_columns() {
    let declaration = spec(2, 4096, 8 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 << 20));
    let mut state = state(&declaration, &pool);
    let left_rows = (0..1024)
        .map(|t| (i64::from(t != 1022), t, t, None))
        .collect::<Vec<_>>();
    let right_rows = (4..1024)
        .step_by(4)
        .flat_map(|t| [(1, t, 1, None), (1, t, 2, None)])
        .collect::<Vec<_>>();
    let left = record(&left_rows);
    admit(&mut state, 1, &record(&right_rows)).unwrap();
    admit(&mut state, 0, &left).unwrap();
    let selection = select(&state, None, true, 1024);
    let schema = Arc::new(
        output_schema(&declaration)
            .project(&[0, 1, 2, 4, 5, 6])
            .unwrap(),
    );
    let projection = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)];
    let mut output = None;
    let measured = allocation_counter::measure(|| {
        output = Some(
            state
                .materialize(&selection, &schema, Some(&projection))
                .unwrap(),
        );
    });
    let matches = (0i64..1024)
        .map(|time| (time >= 4 && time != 1022 && time % 4 <= 2).then_some(time - time % 4));
    let mut columns = left.columns()[..3].to_vec();
    columns.push(Arc::new(
        matches
            .clone()
            .map(|m| m.map(|_| 1))
            .collect::<Int64Array>(),
    ));
    columns.push(Arc::new(
        matches
            .clone()
            .collect::<TimestampMicrosecondArray>()
            .with_timezone("UTC"),
    ));
    columns.push(Arc::new(
        matches.map(|m| m.map(|_| 2)).collect::<Int64Array>(),
    ));
    let output = output.unwrap();
    assert_eq!(output, RecordBatch::try_new(schema, columns).unwrap());
    let keys = output
        .column(3)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(
        keys.values()[0],
        0,
        "a missing match must not copy a right key into the null slot"
    );
    eprintln!("1024-row single-run ASOF projection: {measured:?}");
    assert!(measured.bytes_total <= 80 * 1024, "{measured:?}");
}

#[test]
fn left_only_projection_skips_unused_right_gather_indices() {
    let declaration = spec(2_048, 4_096, 8 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 << 20));
    let mut state = state(&declaration, &pool);
    admit(&mut state, 1, &record(&[(1, 0, 1, None)])).unwrap();
    let rows = (0..2_048).map(|t| (1, t, t, None)).collect::<Vec<_>>();
    let left = record(&rows);
    admit(&mut state, 0, &left).unwrap();
    let selection = select(&state, None, true, rows.len());
    assert_eq!(selection.matched(), rows.len());
    let schema = Arc::new(left.schema().project(&[2]).unwrap());
    let allocations = allocation_counter::measure(|| {
        let output = state
            .materialize(&selection, &schema, Some(&[(0, 2)]))
            .unwrap();
        assert_eq!(output.column(0), left.column(2));
    });
    assert!(allocations.bytes_total < 2_048, "{allocations:?}");
}

#[test]
fn test_projection_interleaves_multiple_owners_and_explicit_unmatched_validity() {
    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    admit(&mut state, 1, &record(&[(1, 5, 1, Some("right-5"))])).unwrap();
    admit(&mut state, 1, &record(&[(1, 6, 2, Some("right-6"))])).unwrap();
    admit(&mut state, 0, &record(&[(1, 5, 1, Some("left-5"))])).unwrap();
    admit(
        &mut state,
        0,
        &record(&[(1, 6, 1, Some("left-6")), (1, 7, 1, Some("left-7"))]),
    )
    .unwrap();
    let selection = select(&state, None, true, 10);
    let projected_schema = Arc::new(Schema::new(vec![
        Field::new("right_value", DataType::Utf8, true),
        Field::new("left_value", DataType::Utf8, true),
        Field::new("right_sequence", DataType::Int64, true),
    ]));
    let output = state
        .materialize(
            &selection,
            &projected_schema,
            Some(&[(1, 3), (0, 3), (1, 2)]),
        )
        .unwrap();
    let right = output
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let left = output
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let sequence = output
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(
        right.iter().collect::<Vec<_>>(),
        vec![Some("right-5"), Some("right-6"), None]
    );
    assert_eq!(
        left.iter().collect::<Vec<_>>(),
        vec![Some("left-5"), Some("left-6"), Some("left-7")]
    );
    assert_eq!(
        sequence.iter().collect::<Vec<_>>(),
        vec![Some(1), Some(2), None]
    );
}

mod charge;

#[test]
fn test_complete_asof_runs_share_columns_and_preserve_multi_run_order() {
    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    for side in [0, 1] {
        admit(
            &mut state,
            side,
            &record(&[(1, 0, 0, None), (1, 1, 1, Some("A"))]),
        )
        .unwrap();
        admit(&mut state, side, &record(&[(1, 2, 2, Some("B"))])).unwrap();
    }
    let schema = output_schema(&declaration).project(&[3, 7]).unwrap();
    let schema = Arc::new(schema);
    let columns = [(0, 3), (1, 3)];
    let first = select(&state, None, true, 2);
    let output = state.materialize(&first, &schema, Some(&columns)).unwrap();
    for (side, locators) in [&first.left, &first.right].into_iter().enumerate() {
        let owner = state.run(side, locators[0].run).payload_record().unwrap();
        assert!(Arc::ptr_eq(output.column(side), owner.column(3)));
    }
    let all = select(&state, None, true, 3);
    let output = state.materialize(&all, &schema, Some(&columns)).unwrap();
    let expected = StringArray::from(vec![None, Some("A"), Some("B")]);
    for column in output.columns() {
        assert_eq!(
            column.as_any().downcast_ref::<StringArray>().unwrap(),
            &expected
        );
    }
}

#[test]
fn test_restored_asof_projection_releases_unselected_ipc_payload() {
    let declaration = spec(0, 100, 32 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 << 20));
    let mut source = state(&declaration, &pool);
    let wide = "x".repeat(1 << 20);
    admit(&mut source, 0, &record(&[(1, 1, 9, Some(&wide))])).unwrap();
    let snapshot = source.capture(32 << 20).unwrap();
    let mut restored = ColumnarState::restore(
        "asof-columnar-test",
        &declaration,
        &[input_schema(), input_schema()],
        &pool,
        &snapshot,
    )
    .unwrap();
    let schema = Arc::new(output_schema(&declaration).project(&[2]).unwrap());
    let selected = select(&restored, None, true, 1);
    let output = restored
        .materialize(&selected, &schema, Some(&[(0, 2)]))
        .unwrap();
    let input = restored
        .run(0, selected.left[0].run)
        .payload_record()
        .unwrap();
    let allocation = input.column(2).to_data().buffers()[0].data_ptr();
    assert_eq!(
        allocation,
        input.column(3).to_data().buffers()[1].data_ptr()
    );
    assert_ne!(
        allocation,
        output.column(0).to_data().buffers()[0].data_ptr()
    );
    assert_eq!(
        output
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        9
    );

    restored.commit(&selected).unwrap();
    admit(&mut restored, 0, &record(&[(2, 3, 11, None)])).unwrap();
    let fresh = select(&restored, None, true, 1);
    let output = restored
        .materialize(&fresh, &schema, Some(&[(0, 2)]))
        .unwrap();
    let input = restored.run(0, fresh.left[0].run).payload_record().unwrap();
    assert!(Arc::ptr_eq(input.column(2), output.column(0)));
}

#[test]
fn test_final_left_commit_retires_runs_and_preserves_restored_right_state() {
    let declaration = spec(0, 64, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut source = state(&declaration, &pool);
    admit(&mut source, 1, &record(&[(2, 8, 0, Some("right"))])).unwrap();
    for time in [1, 3] {
        admit(
            &mut source,
            0,
            &record(&[(1, time, 1, None), (2, time + 1, 2, None)]),
        )
        .unwrap();
    }
    let first = select(&source, None, true, 1);
    source.commit(&first).unwrap();
    let saved = source.capture(1 << 20).unwrap();
    let mut restored = ColumnarState::restore(
        "asof-columnar-test",
        &declaration,
        &[input_schema(), input_schema()],
        &pool,
        &saved,
    )
    .unwrap();
    let right = restored.index_capacities();
    let remaining = select(&restored, None, true, 3);
    super::state::COMMITTED_ROW_VISITS.set(0);
    restored.commit(&remaining).unwrap();
    assert_eq!(super::state::COMMITTED_ROW_VISITS.get(), 0);
    let after = restored.index_capacities();
    assert_eq!(after.pending, 0);
    assert_eq!(after.left, [0, 0]);
    assert_eq!(after.right_identities, right.right_identities);
    assert_eq!(after.right_payloads, right.right_payloads);
    assert_eq!(
        (restored.pending_left_rows(), restored.right_payload_rows()),
        (0, 1)
    );
    assert!(restored.left_runs.is_empty());
    let saved = restored.capture(1 << 20).unwrap();
    let mut round_trip = ColumnarState::restore(
        "asof-columnar-test",
        &declaration,
        &[input_schema(), input_schema()],
        &pool,
        &saved,
    )
    .unwrap();
    assert_eq!(round_trip.persistent_bytes(), restored.persistent_bytes());
    admit(&mut round_trip, 0, &record(&[(2, 8, 0, None)])).unwrap();
    assert_eq!(select(&round_trip, None, true, 1).matched(), 1);
}

#[test]
fn test_duplicate_left_commit_rejects_stale_selection_without_retiring_state() {
    let declaration = spec(0, 64, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = state(&declaration, &pool);
    admit(&mut state, 1, &record(&[(1, 1, 1, None)])).unwrap();
    admit(&mut state, 0, &record(&[(1, 1, 1, None)])).unwrap();
    let selection = select(&state, None, true, 1);
    state.commit(&selection).unwrap();
    let bytes = state.persistent_bytes();
    assert!(matches!(
        state.commit(&selection),
        Err(crate::CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::AsofProtocolError,
            ..
        })
    ));
    assert_eq!(state.persistent_bytes(), bytes);
    assert_eq!(state.right_payload_rows(), 1);
}

#[test]
fn signed_sequences_compare_without_allocating_canonical_rows_at_admission() {
    use super::run::SequenceColumn;
    let input = record(
        &(0..4096)
            .map(|i| (1, 1, i - 2048, None))
            .collect::<Vec<_>>(),
    );
    let names = ["sequence".to_owned()];
    let mut saved = None;
    let allocation = allocation_counter::measure(|| {
        let column = SequenceColumn::from_names(&input, &names).unwrap();
        assert!(column.compare(2047, &column, 2048).is_lt());
        saved = Some(column);
    });
    assert!(allocation.bytes_max < 2048, "{allocation:?}");
    assert_eq!(saved.unwrap().array().len(), input.num_rows());
}

#[test]
fn signed_sequences_encode_slices_without_temporary_row_offsets() {
    use super::run::SequenceColumn;
    use datafusion::arrow::{
        array::ArrayRef,
        row::{RowConverter, SortField},
    };

    let extrema = [i64::MIN, -256, -1, 0, 1, 256, i64::MAX];
    let mut values = vec![42];
    values.extend(extrema.iter().copied().cycle().take(4096));
    let data = Arc::new(Int64Array::from(values).slice(1, 4096)) as ArrayRef;
    let record = RecordBatch::try_from_iter([("seq", data.clone())]).unwrap();
    let names = ["seq".to_owned()];
    let encoded = SequenceColumn::from_names(&record, &names).unwrap();
    let binary = RowConverter::new(vec![SortField::new(DataType::Int64)])
        .unwrap()
        .convert_columns(&[data])
        .unwrap()
        .try_into_binary()
        .unwrap();
    let restored = SequenceColumn::from_array(&(Arc::new(binary.clone()) as ArrayRef)).unwrap();
    for (left, a) in extrema.iter().enumerate() {
        for (right, b) in extrema.iter().enumerate() {
            assert_eq!(encoded.compare(left, &encoded, right), a.cmp(b));
            assert_eq!(encoded.compare(left, &restored, right), a.cmp(b));
            assert_eq!(restored.compare(left, &encoded, right), a.cmp(b));
        }
    }
    assert_eq!(encoded.memory_size(), restored.memory_size());
    let mut captured = None;
    let allocation = allocation_counter::measure(|| {
        captured = Some(encoded.array());
    });
    let first = captured.unwrap().to_data();
    assert_eq!(first, binary.to_data());
    let second = encoded.array().to_data();
    assert!(
        first
            .buffers()
            .iter()
            .zip(second.buffers())
            .all(|(a, b)| a.ptr_eq(b))
    );
    // Build the final bytes and i32 offsets directly. No intermediate
    // usize offsets, row lengths or extra encoded copy should be needed.
    let limit = binary.get_array_memory_size() as u64 + 2048;
    assert!(allocation.bytes_total <= limit, "{allocation:?}");
}

#[test]
fn test_single_uint64_sequence_retains_values_until_checkpoint_encoding() {
    use super::run::SequenceColumn;
    use datafusion::arrow::{
        array::{ArrayRef, UInt64Array},
        row::{RowConverter, SortField},
    };

    let values = (0..4096).map(|i| u64::MAX - i).collect::<Vec<_>>();
    let data = Arc::new(UInt64Array::from(values)) as ArrayRef;
    let record = RecordBatch::try_from_iter([("seq", data.clone())]).unwrap();
    let names = ["seq".to_owned()];
    let mut saved = None;
    let allocation = allocation_counter::measure(|| {
        saved = Some(SequenceColumn::from_names(&record, &names).unwrap());
    });
    let saved = saved.unwrap();
    let canonical = RowConverter::new(vec![SortField::new(DataType::UInt64)])
        .unwrap()
        .convert_columns(&[data])
        .unwrap()
        .try_into_binary()
        .unwrap();
    let first = saved.array().to_data();
    let second = saved.array().to_data();
    assert_eq!(first, canonical.to_data());
    assert_eq!(saved.memory_size(), canonical.get_array_memory_size());
    assert!(
        allocation.bytes_max < 2048,
        "typed sequence admission should retain the existing values: {allocation:?}"
    );
    assert!(
        first
            .buffers()
            .iter()
            .zip(second.buffers())
            .all(|(a, b)| a.ptr_eq(b)),
        "repeated captures should reuse the canonical sequence buffers"
    );
}

fn uint64_sequence_record(rows: &[(i64, i64, u64)]) -> RecordBatch {
    use datafusion::arrow::array::UInt64Array;

    let values = record(
        &rows
            .iter()
            .map(|&(key, time, _)| (key, time, 0, None))
            .collect::<Vec<_>>(),
    );
    let mut fields = values.schema().fields().to_vec();
    fields[2] = Arc::new(Field::new("sequence", DataType::UInt64, false));
    let mut columns = values.columns().to_vec();
    columns[2] = Arc::new(UInt64Array::from_iter_values(rows.iter().map(|row| row.2)));
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

#[test]
fn test_expiring_uint64_runs_only_encode_surviving_identities() {
    use super::run::ENCODED_UINT64_ROWS;

    let input = uint64_sequence_record(&[(1, 20, 100), (2, 0, 200)]);
    let schemas = [input.schema(), input.schema()];
    let declaration = spec(0, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = ColumnarState::new("u64", &declaration, schemas.clone(), &pool).unwrap();
    admit(&mut state, 1, &input).unwrap();
    admit(&mut state, 1, &uint64_sequence_record(&[(1, 100, 300)])).unwrap();
    let watermark = |left, right| super::Progress {
        left_watermark: Some(left),
        right_watermark: Some(right),
        ..super::Progress::default()
    };
    ENCODED_UINT64_ROWS.set(0);
    assert_eq!(state.evict(watermark(1, 0)).payloads, 1);
    assert_eq!(ENCODED_UINT64_ROWS.get(), 0);
    assert_eq!(
        state.evict(watermark(21, 21)),
        super::EvictionSummary {
            payloads: 1,
            identities: 2
        }
    );
    assert_eq!(
        ENCODED_UINT64_ROWS.get(),
        0,
        "discarding a run must not encode its sequences"
    );
    assert_eq!(state.evict(watermark(101, 100)).payloads, 1);
    assert_eq!(state.identity_only_rows(), 1);
    assert_eq!(
        ENCODED_UINT64_ROWS.get(),
        1,
        "the sole surviving identity must own its encoding"
    );
    let snapshot = state.capture(1 << 20).unwrap();
    assert_eq!(ENCODED_UINT64_ROWS.get(), 1);
    let mut restored =
        ColumnarState::restore("u64", &declaration, &schemas, &pool, &snapshot).unwrap();
    assert!(matches!(
        admit(&mut restored, 1, &uint64_sequence_record(&[(1, 100, 300)])).unwrap_err(),
        crate::CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::AsofDuplicateIdentity,
            ..
        }
    ));
}

#[test]
fn test_uint64_sequence_restores_duplicates_and_retires_payload_before_identity() {
    use super::run::SequenceColumn;
    let batch = |sequences: &[u64]| {
        uint64_sequence_record(&sequences.iter().map(|&seq| (1, 5, seq)).collect::<Vec<_>>())
    };
    let input = batch(&[u64::MAX, 0, 255, 256, 1 << 63]);
    let schemas = [input.schema(), input.schema()];
    let declaration = spec(5, 100, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let mut state = ColumnarState::new("u64", &declaration, schemas.clone(), &pool).unwrap();
    admit(&mut state, 1, &input).unwrap();
    let snapshot = state.capture(1 << 20).unwrap();
    let mut restored =
        ColumnarState::restore("u64", &declaration, &schemas, &pool, &snapshot).unwrap();
    assert_eq!(restored.capture(1 << 20).unwrap(), snapshot);
    let error = admit(&mut restored, 1, &batch(&[256])).unwrap_err();
    assert!(matches!(
        error,
        crate::CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::AsofDuplicateIdentity,
            ..
        }
    ));
    let progress = super::Progress {
        left_watermark: Some(11),
        right_watermark: Some(5),
        ..super::Progress::default()
    };
    assert_eq!(state.evict(progress).payloads, input.num_rows() as u64);
    assert_eq!(restored.evict(progress).payloads, input.num_rows() as u64);
    let (_, run) = state.right_runs.first_key_value().unwrap();
    assert!(run.payload_record().is_none());
    assert!(matches!(run.sequences(), SequenceColumn::Binary(_)));
    assert_eq!(
        state.capture(1 << 20).unwrap(),
        restored.capture(1 << 20).unwrap()
    );
}

#[test]
fn test_typed_uint64_compares_with_old_arrow_rows_in_both_directions() {
    use super::run::SequenceColumn;
    use datafusion::arrow::{
        array::{ArrayRef, UInt64Array},
        row::{RowConverter, SortField},
    };

    let values = [0, 1, 255, 256, 1 << 63, u64::MAX];
    let converter = RowConverter::new(vec![SortField::new(DataType::UInt64)]).unwrap();
    let names = ["sequence".to_owned()];
    for len in 0..=values.len() {
        let data = Arc::new(UInt64Array::from(values[..len].to_vec())) as ArrayRef;
        let record = RecordBatch::try_from_iter([("sequence", data.clone())]).unwrap();
        let typed = SequenceColumn::from_names(&record, &names).unwrap();
        let binary = converter
            .convert_columns(&[data])
            .unwrap()
            .try_into_binary()
            .unwrap();
        let decoded = SequenceColumn::from_array(&(Arc::new(binary) as ArrayRef)).unwrap();
        assert_eq!(typed.memory_size(), decoded.memory_size());
        for left in 0..len {
            for right in 0..len {
                let expected = values[left].cmp(&values[right]);
                assert_eq!(typed.compare(left, &decoded, right), expected);
                assert_eq!(decoded.compare(left, &typed, right), expected);
            }
        }
    }
}

#[test]
fn test_stream_perf_partial_eviction_charges_each_run_once_per_column() {
    let declaration = spec(0, 256, 1 << 20);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 << 20));
    let mut source = state(&declaration, &pool);
    for start in [0_i64, 32] {
        let rows = (start..start + 32)
            .map(|t| (1, t, t, None))
            .collect::<Vec<_>>();
        admit(&mut source, 1, &record(&rows)).unwrap();
    }
    super::state::RETIRE_RUN_LOOKUPS.set(0);
    let expired = source.evict(super::Progress {
        left_watermark: Some(48),
        right_watermark: Some(48),
        ..super::Progress::default()
    });
    assert_eq!((expired.identities, expired.payloads), (48, 48));
    assert_eq!(super::state::RETIRE_RUN_LOOKUPS.get(), 4);
    let saved = source.capture(1 << 20).unwrap();
    let restored = ColumnarState::restore(
        "asof-columnar-test",
        &declaration,
        &[input_schema(), input_schema()],
        &pool,
        &saved,
    )
    .unwrap();
    assert_eq!(restored.right_payload_rows(), 16);
    assert_eq!(restored.persistent_bytes(), source.persistent_bytes());
}
