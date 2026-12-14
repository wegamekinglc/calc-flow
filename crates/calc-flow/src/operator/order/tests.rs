use super::*;
use crate::{CancellationToken, EdgeCollector, StreamJobContext};
use datafusion::arrow::{
    array::Int64Array,
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};

fn operator(limit: u64) -> BoundedOrderOperator {
    BoundedOrderOperator::new(
        "order",
        Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true)])),
        vec![
            SortKey::new(
                "x",
                crate::SortDirection::Ascending,
                crate::NullPlacement::Last,
            )
            .unwrap(),
        ],
        Some(1),
        SortSpec::bounded_source(crate::StateBudget::new(4, limit).unwrap()).unwrap(),
    )
    .unwrap()
}
fn raw(op: &BoundedOrderOperator) -> Batch {
    Batch::table(
        vec![
            RecordBatch::try_new(
                op.input[0].schema().unwrap().clone(),
                vec![Arc::new(Int64Array::from(vec![3, 1]))],
            )
            .unwrap(),
        ],
        crate::BatchMetadata::default(),
    )
    .unwrap()
}

#[test]
fn test_order_preserves_arrow_schema_metadata() {
    let field_metadata = std::collections::HashMap::from([("unit".to_owned(), "row".to_owned())]);
    let schema = Arc::new(Schema::new_with_metadata(
        vec![Field::new("x", DataType::Int64, true).with_metadata(field_metadata.clone())],
        std::collections::HashMap::from([("source".to_owned(), "orders".to_owned())]),
    ));
    let op = BoundedOrderOperator::new(
        "order",
        schema.clone(),
        vec![
            SortKey::new(
                "x",
                crate::SortDirection::Ascending,
                crate::NullPlacement::Last,
            )
            .unwrap(),
        ],
        Some(1),
        SortSpec::bounded_source(crate::StateBudget::new(4, 1 << 20).unwrap()).unwrap(),
    )
    .unwrap();
    let input = op.input[0].schema().unwrap();
    assert_eq!(input.metadata(), schema.metadata());
    assert_eq!(input.field(0).metadata(), schema.field(0).metadata());
}

#[tokio::test]
async fn test_stream_finalize_uses_morsels_after_gather_admission_closes() {
    let mut op = operator(8 << 20);
    let job = StreamJobContext::new(1, "order", JsonMap::new(), None, CancellationToken::new());
    job.gather_owner().close_admission();
    let context = StreamOperatorContext::new(&job, "order", None);
    let mut output = EdgeCollector::new(op.output_ports().to_vec());

    op.process_data("input", raw(&op), &context, &mut output)
        .await
        .unwrap();
    op.on_end(&context, &mut output).await.unwrap();
    let emitted = output.drain("output");
    assert_eq!(emitted.len(), 1);
    assert_eq!(emitted[0].as_data().unwrap().num_rows(), 1);

    drop((op, output, context));
    assert!(job.gather_owner().close_and_drain().await.is_empty());
    drop(job);
}

#[tokio::test]
async fn test_order_retained_candidate_container_stays_charged() {
    let mut op = operator(8 << 20);
    let declaration = op.pool.reserved();
    let job = StreamJobContext::new(1, "order", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "order", None);
    let mut output = EdgeCollector::new(op.output_ports().to_vec());
    op.process_data("input", raw(&op), &context, &mut output)
        .await
        .unwrap();
    let state = op.stream.as_ref().unwrap();
    let committed = state.history.iter().map(|h| h.charge()).sum::<usize>();
    assert!(
        op.pool.reserved() >= declaration + 4096 + committed + 64,
        "retained history Vec/Arc storage must keep its reservation after admission: declaration={declaration}, H={committed}, actual={}",
        op.pool.reserved()
    );
}

#[tokio::test]
async fn test_order_owned_budget_boundaries() {
    let finite = finite_peak(8 << 20, true).await;
    assert_eq!(finite_peak(finite, true).await, finite);
    finite_peak(finite - 1, false).await;

    let capture = capture_peak(8 << 20, true).await;
    assert_eq!(capture_peak(capture, true).await, capture);
    capture_peak(capture - 1, false).await;

    // The budget is serialized inside the checkpoint control. Keep the probe
    // and boundary cases at the same encoded digit width.
    let restore = restore_peak(999_999, true).await;
    assert!((100_001..=999_999).contains(&restore));
    assert_eq!(restore_peak(restore, true).await, restore);
    restore_peak(restore - 1, false).await;
}

async fn finite_peak(limit: u64, success: bool) -> u64 {
    let op = operator(limit);
    let declared = op.pool.reserved();
    let input = raw(&op);
    let run = crate::RunContext::new(JsonMap::new(), None, CancellationToken::new()).unwrap();
    let (pool, declaration) = op.finite_pool().unwrap();
    let result = op.finite(&input, &run, pool.clone(), declaration).await;
    assert_eq!(
        result.is_ok(),
        success,
        "finite peak {limit}: {:?}",
        result.as_ref().err()
    );
    let peak = u64::try_from(pool.take_peak()).unwrap();
    assert!(peak <= limit);
    drop(result);
    assert_eq!(pool.reserved(), 0);
    assert_eq!(op.pool.reserved(), declared);
    peak
}

async fn order_with_history(limit: u64) -> BoundedOrderOperator {
    let mut op = operator(limit);
    let job = StreamJobContext::new(1, "order", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "order", None);
    let mut output = EdgeCollector::new(op.output_ports().to_vec());
    op.process_data("input", raw(&op), &context, &mut output)
        .await
        .unwrap();
    op
}

async fn capture_peak(limit: u64, success: bool) -> u64 {
    let mut op = order_with_history(limit).await;
    let result = op.checkpoint(crate::Epoch::INITIAL);
    assert_eq!(
        result.is_ok(),
        success,
        "capture peak {limit}: {:?}",
        result.err()
    );
    let peak = u64::try_from(op.pool.take_peak()).unwrap();
    assert!(peak <= limit);
    let state = op.stream.as_ref().unwrap();
    assert_eq!(state.accepted, 2);
    assert!(!state.closed);
    peak
}

async fn restore_peak(limit: u64, success: bool) -> u64 {
    let mut source = order_with_history(limit).await;
    let capture = source.checkpoint(crate::Epoch::INITIAL).unwrap();
    let mut target = operator(limit);
    let result = StreamOperator::restore(&mut target, &capture);
    assert_eq!(
        result.is_ok(),
        success,
        "restore peak {limit}: {:?}",
        result.err()
    );
    let peak = u64::try_from(target.pool.take_peak()).unwrap();
    assert!(peak <= limit);
    let state = target.stream.as_ref().unwrap();
    assert_eq!(state.accepted, if success { 2 } else { 0 });
    assert!(!state.closed);
    peak
}

#[tokio::test]
async fn test_order_streaming_monotone_sequence_avoids_historical_sorts() {
    let mut op = sequenced_operator(8 << 20);
    let job = StreamJobContext::new(1, "order", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "order", None);
    let mut output = EdgeCollector::new(op.output_ports().to_vec());
    let before = sequence::SEQUENCE_SORTS.get();

    for (scores, sequences) in [([3, 1], [i64::MIN, -1]), ([1, 2], [0, i64::MAX])] {
        op.process_data(
            "input",
            sequenced_raw(&op, &[(scores.as_slice(), sequences.as_slice())]),
            &context,
            &mut output,
        )
        .await
        .unwrap();
    }
    assert!(output.drain("output").is_empty());
    op.on_end(&context, &mut output).await.unwrap();
    let emitted = output.drain("output");
    assert_eq!(emitted.len(), 1);
    let table = emitted[0].as_data().unwrap().table_payload().unwrap();
    assert_eq!(table.batches().len(), 1);
    let record = &table.batches()[0];
    assert_eq!(record.num_rows(), 1);
    assert_eq!(
        record
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        1
    );
    assert_eq!(
        record
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        -1
    );
    assert_eq!(sequence::SEQUENCE_SORTS.get() - before, 0);
}

fn sequenced_operator(limit: u64) -> BoundedOrderOperator {
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int64, true),
        Field::new("seq", DataType::Int64, false),
    ]));
    let spec = SortSpec::bounded_source(crate::StateBudget::new(32, limit).unwrap()).unwrap();
    sequenced_order(schema, spec)
}

fn sequenced_order(schema: SchemaRef, spec: SortSpec) -> BoundedOrderOperator {
    let by = vec![
        SortKey::new(
            "x",
            crate::SortDirection::Ascending,
            crate::NullPlacement::Last,
        )
        .unwrap(),
    ];
    BoundedOrderOperator::new(
        "order",
        schema,
        by,
        Some(1),
        spec.with_sequence_by(vec!["seq".into()]).unwrap(),
    )
    .unwrap()
}

fn sequenced_raw(op: &BoundedOrderOperator, rows: &[(&[i64], &[i64])]) -> Batch {
    let schema = op.input[0].schema().unwrap();
    let records = rows
        .iter()
        .map(|(scores, sequences)| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int64Array::from_iter_values(scores.iter().copied())),
                    Arc::new(Int64Array::from_iter_values(sequences.iter().copied())),
                ],
            )
            .unwrap()
        })
        .collect();
    Batch::table(records, crate::BatchMetadata::default()).unwrap()
}

#[test]
fn test_order_streaming_sequence_commits_proof_only_with_the_envelope() {
    let mut op = sequenced_operator(8 << 20);
    let job = StreamJobContext::new(1, "order", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "order", None);
    op.admit_data(sequenced_raw(&op, &[(&[1], &[10])]), &context)
        .unwrap();
    let before = op.checkpoint(crate::Epoch::INITIAL).unwrap();
    let sorts = sequence::SEQUENCE_SORTS.get();

    let duplicate = sequenced_raw(&op, &[(&[50], &[12]), (&[60], &[10])]);
    let error = op.admit_data(duplicate, &context).unwrap_err();
    assert!(error.to_string().contains("sequence tuple must be unique"));
    assert_eq!(sequence::SEQUENCE_SORTS.get(), sorts + 1);
    let after = op.checkpoint(crate::Epoch::INITIAL).unwrap();
    assert_eq!(after.inline_metadata, before.inline_metadata);
    assert_eq!(after.segments, before.segments);

    for (seq, expected_sorts) in [(11, 1), (9, 2), (13, 3)] {
        op.admit_data(sequenced_raw(&op, &[(&[2], &[seq])]), &context)
            .unwrap();
        assert_eq!(sequence::SEQUENCE_SORTS.get(), sorts + expected_sorts);
    }
    assert_eq!(op.stream.as_ref().unwrap().accepted, 4);
}

#[test]
fn test_order_streaming_monotone_sequence_preserves_exact_legacy_workspace() {
    let (peak, accepted, result) = stream_sequence_peak(8 << 20, false);
    result.unwrap();
    assert_eq!(accepted, 4);
    for limit in [8 << 20, peak, peak - 1] {
        let automatic = stream_sequence_peak(limit, false);
        let legacy = stream_sequence_peak(limit, true);
        assert_eq!(automatic, legacy);
        if limit >= peak {
            assert_eq!(automatic, (peak, 4, Ok(())));
        } else {
            assert_eq!(automatic.1, 2);
            assert!(automatic.2.unwrap_err().contains(&format!(
                "sequence validation workspace required={peak} bytes limit={limit}",
            )));
        }
    }
}

fn stream_sequence_peak(
    limit: u64,
    force_legacy: bool,
) -> (u64, usize, std::result::Result<(), String>) {
    let mut op = sequenced_operator(limit);
    let job = StreamJobContext::new(1, "order", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "order", None);
    op.ensure_stream().unwrap();
    if force_legacy {
        op.stream.as_mut().unwrap().sequence_frontier = SequenceFrontier::Disabled;
    }
    op.admit_data(sequenced_raw(&op, &[(&[1, 2], &[9, 10])]), &context)
        .unwrap();
    let result = op
        .admit_data(sequenced_raw(&op, &[(&[2, 3], &[11, 12])]), &context)
        .map_err(|error| error.to_string());
    (
        u64::try_from(op.pool.take_peak()).unwrap(),
        op.stream.as_ref().unwrap().accepted,
        result,
    )
}

#[test]
fn test_order_streaming_unsigned_frontier_uses_only_window_members() {
    use datafusion::arrow::array::{TimestampMicrosecondArray, UInt64Array};
    use datafusion::arrow::datatypes::TimeUnit;

    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int64, true),
        Field::new("seq", DataType::UInt64, false),
        Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
    ]));
    let window =
        SortWindow::new("ts", EventTime::from_micros(10), EventTime::from_micros(20)).unwrap();
    let spec =
        SortSpec::closed_window(window, crate::StateBudget::new(32, 8 << 20).unwrap()).unwrap();
    let mut op = sequenced_order(schema.clone(), spec);
    let record = |seq: Vec<u64>, ts: Vec<Option<i64>>| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(vec![1; seq.len()])),
                Arc::new(UInt64Array::from(seq)),
                Arc::new(TimestampMicrosecondArray::from(ts)),
            ],
        )
        .unwrap()
    };
    let job = StreamJobContext::new(1, "order", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "order", None);
    let sorts = sequence::SEQUENCE_SORTS.get();
    let unsigned = 1_u64 << 63;
    let first = record(vec![u64::MAX, unsigned, 0], vec![Some(9), Some(10), None]);
    let empty = record(vec![0], vec![Some(20)]);
    let last = record(vec![u64::MAX - 1, u64::MAX], vec![Some(16), Some(19)]);
    for records in [vec![first], vec![empty.clone()], vec![empty, last]] {
        let input = Batch::table(records, crate::BatchMetadata::default()).unwrap();
        op.admit_data(input, &context).unwrap();
    }
    assert_eq!(sequence::SEQUENCE_SORTS.get(), sorts);
    assert_eq!(op.stream.as_ref().unwrap().accepted, 3);
    let duplicate = record(vec![unsigned], vec![Some(18)]);
    let input = Batch::table(vec![duplicate], crate::BatchMetadata::default()).unwrap();
    assert!(
        op.admit_data(input, &context)
            .unwrap_err()
            .to_string()
            .contains("sequence tuple must be unique")
    );
    assert_eq!(op.stream.as_ref().unwrap().accepted, 3);
}

#[test]
fn test_order_streaming_restore_discards_a_stale_sequence_frontier() {
    let mut source = sequenced_operator(8 << 20);
    let mut target = sequenced_operator(8 << 20);
    let job = StreamJobContext::new(1, "order", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "order", None);
    source
        .admit_data(sequenced_raw(&source, &[(&[9], &[100])]), &context)
        .unwrap();
    let snapshot = source.checkpoint(crate::Epoch::INITIAL).unwrap();
    target
        .admit_data(sequenced_raw(&target, &[(&[2], &[1])]), &context)
        .unwrap();
    StreamOperator::restore(&mut target, &snapshot).unwrap();
    let error = target
        .admit_data(sequenced_raw(&target, &[(&[7], &[100])]), &context)
        .unwrap_err();
    assert!(error.to_string().contains("sequence tuple must be unique"));
    assert_eq!(target.stream.as_ref().unwrap().accepted, 1);
    let restored = target.checkpoint(crate::Epoch::INITIAL).unwrap();
    assert_eq!(restored.inline_metadata, snapshot.inline_metadata);
    assert_eq!(restored.segments, snapshot.segments);
}

#[test]
fn test_order_sequence_workspace_exact_boundary() {
    let peak = sequence_peak(8 << 20, true);
    assert_eq!(sequence_peak(peak, true), peak);
    sequence_peak(peak - 1, false);
}

fn sequence_peak(limit: u64, success: bool) -> u64 {
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int64, true),
        Field::new("seq", DataType::Int64, false),
    ]));
    let op = BoundedOrderOperator::new(
        "order",
        schema.clone(),
        vec![
            SortKey::new(
                "x",
                crate::SortDirection::Ascending,
                crate::NullPlacement::Last,
            )
            .unwrap(),
        ],
        Some(1),
        SortSpec::bounded_source(crate::StateBudget::new(4, limit).unwrap())
            .unwrap()
            .with_sequence_by(vec!["seq".into()])
            .unwrap(),
    )
    .unwrap();
    let raw = Batch::table(
        vec![
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from(vec![3, 1])),
                    Arc::new(Int64Array::from(vec![10, 11])),
                ],
            )
            .unwrap(),
        ],
        crate::BatchMetadata::default(),
    )
    .unwrap();
    let pool: Arc<dyn MemoryPool> = op.pool.clone();
    let history = op.finite_input(&raw, &pool, &|| Ok(())).unwrap();
    let result = op.validate_sequence(&history, &pool, &|| Ok(()));
    assert_eq!(result.is_ok(), success, "sequence peak {limit}: {result:?}");
    let peak = u64::try_from(op.pool.take_peak()).unwrap();
    assert!(peak <= limit);
    peak
}

#[test]
fn test_order_compacts_declaration_capacity_before_retaining_it() {
    let mut sequence = String::with_capacity(4 << 20);
    sequence.push_str("seq");
    let mut columns = Vec::with_capacity(4096);
    columns.push(sequence);
    let spec = SortSpec::bounded_source(crate::StateBudget::new(4, 1 << 20).unwrap())
        .unwrap()
        .with_sequence_by(columns)
        .unwrap();
    let mut by = Vec::with_capacity(4096);
    by.push(
        SortKey::new(
            "x",
            crate::SortDirection::Ascending,
            crate::NullPlacement::Last,
        )
        .unwrap(),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int64, true),
        Field::new("seq", DataType::Int64, false),
    ]));
    let op = BoundedOrderOperator::new("order", schema, by, Some(1), spec).unwrap();
    assert!(
        op.by.capacity() < 64,
        "unused comparator capacity must not remain retained outside the declaration quota"
    );
    let SortTies::Sequence { columns } = op.spec.ties() else {
        panic!("sequence");
    };
    assert!(
        columns.capacity() < 64 && columns[0].capacity() < 64,
        "unused sequence capacity must not remain retained outside the declaration quota"
    );
}

#[test]
fn test_order_concat_string_offset_preflight_boundaries() {
    assert!(work::validate_string_capacity(&DataType::Utf8, 0).is_ok());
    assert!(work::validate_string_capacity(&DataType::Utf8, i32::MAX as usize).is_ok());
    assert!(work::validate_string_capacity(&DataType::Utf8, i32::MAX as usize + 1).is_err());
    assert!(work::validate_string_capacity(&DataType::LargeUtf8, i32::MAX as usize + 1).is_ok());
}

#[tokio::test]
async fn test_retiring_finite_work_keeps_its_quota_until_the_owner_drops() {
    let mut op = operator(8 << 20);
    let (old_pool, declaration) = op.finite_pool().unwrap();
    let erased: Arc<dyn MemoryPool> = old_pool.clone();
    let history = op.finite_input(&raw(&op), &erased, &|| Ok(())).unwrap();
    let expected = declaration.size()
        + history.charge()
        + workspace_bound(&history, op.by.len() + op.columns.len()).unwrap();
    let work = op
        .final_work(history, erased, Arc::new(declaration))
        .unwrap();
    assert_eq!(old_pool.reserved(), expected);
    let run = crate::RunContext::new(JsonMap::new(), None, CancellationToken::new()).unwrap();
    let input = raw(&op);
    let output = BatchOperator::process(
        &mut op,
        &BTreeMap::from([("input".into(), input)]),
        &BatchOperatorContext { run: &run },
    )
    .await
    .unwrap();
    assert_eq!(output["output"].num_rows(), 1);
    assert_eq!(
        old_pool.reserved(),
        expected,
        "new execution must not reset or refund old worker owners"
    );
    drop(work);
    assert_eq!(old_pool.reserved(), 0);
}
