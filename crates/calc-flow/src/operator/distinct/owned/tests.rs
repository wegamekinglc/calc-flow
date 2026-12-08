use super::*;
use crate::state_memory_pool::OwnedStatePool;
use datafusion::{arrow::array::Int64Array, execution::memory_pool::UnboundedMemoryPool};
use std::cell::Cell;

thread_local! {static TARGET_ALLOCATIONS:Cell<usize>=const {Cell::new(0)};}
pub(super) fn before_target_allocation() {
    TARGET_ALLOCATIONS.with(|n| n.set(n.get() + 1));
}

#[test]
fn test_empty_history_reserves_all_array_descriptors_before_constructing_them() {
    let columns = (0..32).map(|n| format!("k{n}")).collect::<Vec<_>>();
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|name| Field::new(name, DataType::Int64, true))
            .collect::<Vec<_>>(),
    ));
    let quota = Arc::new(OwnedStatePool::new(
        Arc::new(UnboundedMemoryPool::default()),
        "empty distinct",
        "limit",
    ));
    quota.set_limit(Some(8192)).unwrap();
    let pool: Arc<dyn MemoryPool> = quota;
    TARGET_ALLOCATIONS.with(|n| n.set(0));
    assert!(combine(&[], &schema, &columns, &pool, &|| Ok(())).is_err());
    assert_eq!(
        TARGET_ALLOCATIONS.with(Cell::get),
        0,
        "raw empty arrays must not be allocated before their complete descriptor role is admitted"
    );
    assert_eq!(pool.reserved(), 0);
}

#[test]
fn test_distinct_declaration_compacts_owned_spec_strings() {
    use crate::{DistinctHistory, DistinctOperator, DistinctSpec, EventTime, StateBudget};
    let budget = StateBudget::new(2, 1 << 20).unwrap();
    let spec = DistinctSpec::closed_window(
        "ts",
        EventTime::from_micros(0),
        EventTime::from_micros(10),
        budget,
    )
    .unwrap();
    let mut wire = serde_json::to_value(spec).unwrap();
    let mut spare = String::with_capacity(8 << 20);
    spare.push_str("ts");
    wire["history"]["event_time_column"] = serde_json::Value::String(spare);
    let spec: DistinctSpec = serde_json::from_value(wire).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        Field::new("q", DataType::Int64, true),
    ]));
    let node = DistinctOperator::new("spec_owned", schema, vec!["q".into()], spec).unwrap();
    let DistinctHistory::ClosedWindow {
        event_time_column, ..
    } = node.spec.history()
    else {
        panic!("window required")
    };
    assert!(
        event_time_column.capacity() < 1024,
        "node must not retain an 8 MiB spare allocation as a two-byte configuration string"
    );
}

#[test]
fn test_copy_target_exact_budget_and_one_byte_short_reject_before_allocation() {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true)]));
    let raw = Batch::table(
        vec![RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1]))]).unwrap()],
        BatchMetadata::default(),
    )
    .unwrap();
    // Independent literal: schema/base 4610, record 256, column descriptor 256,
    // aligned i64 values 64, metadata 4096. No external parent-size inference.
    for (limit, succeeds) in [(9282, true), (9281, false)] {
        let quota = Arc::new(OwnedStatePool::new(
            Arc::new(UnboundedMemoryPool::default()),
            "test distinct",
            "limit",
        ));
        quota.set_limit(Some(limit)).unwrap();
        let pool: Arc<dyn MemoryPool> = quota.clone();
        TARGET_ALLOCATIONS.with(|n| n.set(0));
        let result = normalize(&raw, &["x".into()], &pool, None, &|| Ok(()));
        assert_eq!(result.is_ok(), succeeds);
        if let Ok(owned) = result {
            assert_eq!(owned.charge(), 9282);
            assert_eq!(TARGET_ALLOCATIONS.with(Cell::get), 2);
            assert_eq!(quota.take_peak(), 9282);
        } else {
            assert_eq!(
                TARGET_ALLOCATIONS.with(Cell::get),
                0,
                "schema/array target must not exist at B-1"
            );
        }
        assert_eq!(pool.reserved(), 0);
    }
}

async fn close_with_budget(limit: u64) -> (bool, usize, usize) {
    use crate::{
        CancellationToken, DataFusionConfig, DataFusionParallelismMode, DistinctOperator,
        DistinctSpec, EdgeCollector, Epoch, JsonMap, OperatorMetadata, StateBudget,
        StreamJobContext, StreamOperator, StreamOperatorContext,
    };
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true)]));
    let mut op = DistinctOperator::new(
        "peak",
        schema.clone(),
        vec!["x".into()],
        DistinctSpec::bounded_source(StateBudget::new(2, limit).unwrap()),
    )
    .unwrap();
    op.set_datafusion_config(DataFusionConfig {
        parallelism_mode: DataFusionParallelismMode::Fixed,
        target_partitions: 1,
        ..DataFusionConfig::default()
    });
    let job = StreamJobContext::new(1, "peak", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "peak", None);
    let mut output = EdgeCollector::new(op.output_ports().to_vec());
    TARGET_ALLOCATIONS.with(|n| n.set(0));
    let raw = Batch::table(
        vec![RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1, 1]))]).unwrap()],
        BatchMetadata::default(),
    )
    .unwrap();
    op.process_data("input", raw, &context, &mut output)
        .await
        .unwrap();
    let before = op.checkpoint(Epoch::INITIAL).unwrap();
    let result = op.on_end(&context, &mut output).await;
    if result.is_err() {
        assert!(output.drain("output").is_empty());
        assert!(!op.stream.as_ref().unwrap().closed);
        assert_eq!(op.stream.as_ref().unwrap().accepted, 2);
        assert_eq!(
            op.checkpoint(Epoch::INITIAL).unwrap().segments["control"],
            before.segments["control"]
        );
    } else {
        let batches = output.drain("output");
        assert_eq!(batches.len(), 1);
        let values = batches[0]
            .as_data()
            .unwrap()
            .table_payload()
            .unwrap()
            .batches()[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(values.iter().collect::<Vec<_>>(), vec![Some(1)]);
    }
    (
        result.is_ok(),
        op.pool.take_peak(),
        TARGET_ALLOCATIONS.with(Cell::get),
    )
}

#[tokio::test]
async fn test_query_and_compact_output_inclusive_peak_with_live_capture() {
    let (ok, peak, allocations) = close_with_budget(8 << 20).await;
    assert!(ok);
    assert_eq!(allocations, 4);
    let (ok, exact, allocations) = close_with_budget(peak as u64).await;
    assert!(ok, "exact measured lease schedule must fit inclusively");
    assert_eq!(exact, peak);
    assert_eq!(allocations, 4);
    let (ok, _, allocations) = close_with_budget(peak as u64 - 1).await;
    assert!(!ok);
    assert_eq!(
        allocations, 2,
        "B-1 must reject before compact schema/array target allocation"
    );
}

#[tokio::test]
async fn test_singleton_distinct_packs_duplicate_history_before_checkpoint() {
    use crate::{
        CalcFlowError, CancellationToken, DistinctOperator, DistinctSpec, EdgeCollector, Epoch,
        JsonMap, OperatorMetadata, StateBudget, StreamJobContext, StreamOperator,
        StreamOperatorContext, StreamingFailureReason,
    };
    const PREFIX_ROWS: usize = 257;
    const MAX_ROWS: u64 = 260;
    let schema = Arc::new(Schema::new(vec![
        Field::new("ignored", DataType::Boolean, false),
        Field::new("key", DataType::Int64, true),
    ]));
    let operator = || {
        DistinctOperator::new(
            "singletons",
            schema.clone(),
            vec!["key".into()],
            DistinctSpec::bounded_source(StateBudget::new(MAX_ROWS, 128 << 20).unwrap()),
        )
        .unwrap()
    };
    let token = CancellationToken::new();
    let job = StreamJobContext::new(1, "singletons", JsonMap::new(), None, token);
    let context = StreamOperatorContext::new(&job, "singletons", None);
    let mut op = operator();
    let mut output = EdgeCollector::new(op.output_ports().to_vec());
    let prefix = (0..PREFIX_ROWS)
        .map(|row| [Some(-3), None, Some(7), Some(-3)][row % 4])
        .collect::<Vec<_>>();
    let latest = BatchMetadata::new(
        "updated",
        u64::try_from(PREFIX_ROWS).unwrap(),
        JsonMap::from([("version".into(), 2.into())]),
    )
    .unwrap();

    TARGET_ALLOCATIONS.with(|n| n.set(0));
    for (row, value) in prefix.iter().enumerate() {
        let metadata = if row + 1 == PREFIX_ROWS {
            latest.clone()
        } else {
            BatchMetadata::new("input", u64::try_from(row).unwrap(), JsonMap::new()).unwrap()
        };
        let raw = singleton_fixture_batch(&schema, &[*value], metadata);
        let source_column = Arc::downgrade(raw.table_payload().unwrap().batches()[0].column(1));
        op.process_data("input", raw, &context, &mut output)
            .await
            .unwrap();
        assert!(source_column.upgrade().is_none());
    }
    let ingress_targets = TARGET_ALLOCATIONS.with(Cell::get);
    assert!(output.drain("output").is_empty());
    let snapshot = op.checkpoint(Epoch::INITIAL).unwrap();
    let packed_batches = assert_singleton_checkpoint(&snapshot, &prefix, &latest);

    let mut resumed = operator();
    resumed.restore(&snapshot).unwrap();
    for next in [&[Some(11)][..], &[Some(17), Some(11)]] {
        resumed
            .process_data(
                "input",
                singleton_fixture_batch(&schema, next, BatchMetadata::default()),
                &context,
                &mut output,
            )
            .await
            .unwrap();
    }
    let rejected = resumed
        .process_data(
            "input",
            singleton_fixture_batch(&schema, &[Some(99)], BatchMetadata::default()),
            &context,
            &mut output,
        )
        .await
        .unwrap_err();
    assert!(matches!(
        rejected,
        CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::StateBudgetExceeded,
            ..
        }
    ));
    assert_singleton_result(
        &mut resumed,
        &context,
        &mut output,
        &[None, Some(-3), Some(7), Some(11), Some(17)],
    )
    .await;
    assert_singleton_result(&mut op, &context, &mut output, &[None, Some(-3), Some(7)]).await;
    assert_eq!(
        ingress_targets, 0,
        "singleton ingress normalized Arrow targets"
    );
    assert_eq!(
        packed_batches, 1,
        "checkpoint did not coalesce singleton input"
    );
}

#[tokio::test]
async fn test_repeated_int64_batches_use_an_index_without_losing_checkpoint_rows() {
    use crate::{
        CancellationToken, DistinctOperator, DistinctSpec, EdgeCollector, Epoch, JsonMap,
        OperatorMetadata, StateBudget, StreamJobContext, StreamOperator, StreamOperatorContext,
    };

    let schema = Arc::new(Schema::new(vec![
        Field::new("ignored", DataType::Boolean, false),
        Field::new("key", DataType::Int64, true),
    ]));
    let operator = || {
        DistinctOperator::new(
            "indexed",
            schema.clone(),
            vec!["key".into()],
            DistinctSpec::bounded_source(StateBudget::new(513, 128 << 20).unwrap()),
        )
        .unwrap()
    };
    let job = StreamJobContext::new(1, "indexed", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "indexed", None);
    let mut op = operator();
    let mut output = EdgeCollector::new(op.output_ports().to_vec());

    let first = (0..256)
        .map(|row| [None, Some(i64::MIN), Some(-1), Some(i64::MAX)][row % 4])
        .collect::<Vec<_>>();
    let second = (0..256)
        .map(|row| [Some(i64::MAX), Some(7), None, Some(i64::MIN)][row % 4])
        .collect::<Vec<_>>();
    let latest =
        BatchMetadata::new("tail", 3, JsonMap::from([("version".into(), 2.into())])).unwrap();

    TARGET_ALLOCATIONS.with(|n| n.set(0));
    for (values, metadata) in [
        (first.as_slice(), BatchMetadata::default()),
        (second.as_slice(), BatchMetadata::default()),
        (&[][..], latest.clone()),
    ] {
        let raw = singleton_fixture_batch(&schema, values, metadata);
        let source_column = Arc::downgrade(raw.table_payload().unwrap().batches()[0].column(1));
        op.process_data("input", raw, &context, &mut output)
            .await
            .unwrap();
        assert!(source_column.upgrade().is_none());
    }
    let ingress_targets = TARGET_ALLOCATIONS.with(Cell::get);
    assert!(output.drain("output").is_empty());
    let history = first.into_iter().chain(second).collect::<Vec<_>>();
    let snapshot = op.checkpoint(Epoch::INITIAL).unwrap();
    assert_singleton_checkpoint(&snapshot, &history, &latest);

    assert_indexed_resume(operator(), &schema, &context, &mut output, &snapshot).await;

    let small_output =
        StreamOperatorContext::new(&job, "indexed", None).with_output_budget(crate::EdgeBudget {
            max_rows: 4,
            ..crate::EdgeBudget::default()
        });
    assert!(op.on_end(&small_output, &mut output).await.is_err());
    assert!(output.drain("output").is_empty());
    let after_rejection = op.checkpoint(Epoch::INITIAL).unwrap();
    assert_eq!(after_rejection.segments, snapshot.segments);

    TARGET_ALLOCATIONS.with(|n| n.set(0));
    assert_singleton_result(
        &mut op,
        &context,
        &mut output,
        &[None, Some(i64::MIN), Some(-1), Some(7), Some(i64::MAX)],
    )
    .await;
    let final_targets = TARGET_ALLOCATIONS.with(Cell::get);
    op.on_end(&context, &mut output).await.unwrap();
    assert!(output.drain("output").is_empty());
    assert_eq!(
        (ingress_targets, final_targets),
        (0, 0),
        "repeated Int64 keys still allocate Arrow normalization targets at ingress or EOF"
    );
}

async fn assert_indexed_resume(
    mut resumed: crate::DistinctOperator,
    schema: &SchemaRef,
    context: &crate::StreamOperatorContext<'_>,
    output: &mut crate::EdgeCollector,
    snapshot: &crate::OperatorStateSnapshot,
) {
    use crate::StreamOperator;

    resumed.restore(snapshot).unwrap();
    resumed
        .process_data(
            "input",
            singleton_fixture_batch(schema, &[Some(11)], BatchMetadata::default()),
            context,
            output,
        )
        .await
        .unwrap();
    let rejected = resumed
        .process_data(
            "input",
            singleton_fixture_batch(schema, &[Some(11)], BatchMetadata::default()),
            context,
            output,
        )
        .await
        .unwrap_err();
    assert!(matches!(
        rejected,
        crate::CalcFlowError::OperatorReason {
            reason_code: crate::StreamingFailureReason::StateBudgetExceeded,
            ..
        }
    ));
    assert_singleton_result(
        &mut resumed,
        context,
        output,
        &[
            None,
            Some(i64::MIN),
            Some(-1),
            Some(7),
            Some(11),
            Some(i64::MAX),
        ],
    )
    .await;
}

#[tokio::test]
async fn test_indexed_distinct_rolls_back_growth_and_preserves_history_on_escape() {
    use crate::{
        CalcFlowError, CancellationToken, DistinctOperator, DistinctSpec, EdgeCollector, Epoch,
        JsonMap, OperatorMetadata, StateBudget, StreamJobContext, StreamOperator,
        StreamOperatorContext, StreamingFailureReason,
    };

    const MAX_BYTES: u64 = 128 << 20;
    let schema = Arc::new(Schema::new(vec![
        Field::new("ignored", DataType::Boolean, false),
        Field::new("key", DataType::Int64, true),
    ]));
    let mut op = DistinctOperator::new(
        "indexed",
        schema.clone(),
        vec!["key".into()],
        DistinctSpec::bounded_source(StateBudget::new(768, MAX_BYTES).unwrap()),
    )
    .unwrap();
    let job = StreamJobContext::new(1, "indexed", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "indexed", None);
    let mut output = EdgeCollector::new(op.output_ports().to_vec());
    let prefix = vec![Some(-1); 256];
    let metadata = BatchMetadata::default();
    op.process_data(
        "input",
        singleton_fixture_batch(&schema, &prefix, metadata.clone()),
        &context,
        &mut output,
    )
    .await
    .unwrap();

    let original_charge = u64::try_from(op.pool.reserved()).unwrap();
    op.pool.set_limit(Some(original_charge + 511)).unwrap();
    let growth = singleton_fixture_batch(&schema, &[Some(-1)], metadata.clone());
    assert!(matches!(
        op.process_data("input", growth.clone(), &context, &mut output)
            .await,
        Err(CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::StateBudgetExceeded,
            ..
        })
    ));
    assert_eq!(op.stream.as_ref().unwrap().accepted, prefix.len());
    assert_eq!(u64::try_from(op.pool.reserved()).unwrap(), original_charge);

    op.pool.set_limit(Some(original_charge + 512)).unwrap();
    op.process_data("input", growth, &context, &mut output)
        .await
        .unwrap();
    op.pool.set_limit(Some(MAX_BYTES)).unwrap();

    let checks = Cell::new(0);
    let cancel_mid_batch = || {
        let checked = checks.get();
        checks.set(checked + 1);
        if checked > 0 {
            return Err(CalcFlowError::Cancelled {
                run_id: "indexed".into(),
            });
        }
        Ok(())
    };
    let raw = vec![None, Some(1)]
        .into_iter()
        .cycle()
        .take(257)
        .collect::<Vec<_>>();
    let raw = singleton_fixture_batch(&schema, &raw, metadata.clone());
    let state = op.stream.as_mut().unwrap();
    let index = state.indexed.as_mut().unwrap();
    assert!(matches!(
        index.append(&raw, 1, &state.pool, &cancel_mid_batch),
        Err(CalcFlowError::Cancelled { .. })
    ));
    let prefix = vec![Some(-1); 257];
    let snapshot = op.checkpoint(Epoch::INITIAL).unwrap();
    assert_singleton_checkpoint(&snapshot, &prefix, &metadata);

    let escape = (0..128).map(Some).collect::<Vec<_>>();
    let raw = singleton_fixture_batch(&schema, &escape, metadata.clone());
    op.process_data("input", raw, &context, &mut output)
        .await
        .unwrap();
    assert!(op.stream.as_ref().unwrap().indexed.is_none());
    let history = prefix
        .into_iter()
        .chain(escape.iter().copied())
        .collect::<Vec<_>>();
    let snapshot = op.checkpoint(Epoch::INITIAL).unwrap();
    assert_singleton_checkpoint(&snapshot, &history, &metadata);

    let expected = std::iter::once(Some(-1)).chain(escape).collect::<Vec<_>>();
    assert_singleton_result(&mut op, &context, &mut output, &expected).await;
}

#[tokio::test]
async fn test_indexed_distinct_escape_preserves_singleton_byte_admission() {
    use crate::{
        CancellationToken, DistinctOperator, DistinctSpec, EdgeCollector, Epoch, JsonMap,
        OperatorMetadata, StateBudget, StreamJobContext, StreamOperator, StreamOperatorContext,
    };

    const HIGH_BUDGET: u64 = 128 << 20;
    let schema = Arc::new(Schema::new(vec![
        Field::new("ignored", DataType::Boolean, false),
        Field::new("key", DataType::Int64, true),
    ]));
    let operator = |budget| {
        DistinctOperator::new(
            "escape",
            schema.clone(),
            vec!["key".into()],
            DistinctSpec::bounded_source(StateBudget::new(385, budget).unwrap()),
        )
        .unwrap()
    };
    let job = StreamJobContext::new(1, "escape", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "escape", None);
    let metadata = BatchMetadata::default();
    let mut prefix = vec![Some(0); 256];
    prefix.extend((1..128).map(Some));
    prefix.push(Some(0));
    let first = singleton_fixture_batch(&schema, &prefix, metadata.clone());
    let singleton = singleton_fixture_batch(&schema, &[Some(128)], metadata.clone());

    let mut probe = operator(HIGH_BUDGET);
    let mut output = EdgeCollector::new(probe.output_ports().to_vec());
    let key = probe.packed_key.take();
    probe
        .process_data("input", first.clone(), &context, &mut output)
        .await
        .unwrap();
    probe.packed_key = key;
    let first_peak = probe.pool.take_peak();
    probe
        .process_data("input", singleton.clone(), &context, &mut output)
        .await
        .unwrap();
    let exact = probe.pool.take_peak();
    assert!(probe.stream.as_ref().unwrap().packed.is_some());
    assert!(first_peak < exact);
    drop(probe);
    let exact = u64::try_from(exact).unwrap();

    let mut legacy = operator(exact);
    let mut indexed = operator(exact);
    let key = legacy.packed_key.take();
    legacy
        .process_data("input", first.clone(), &context, &mut output)
        .await
        .unwrap();
    legacy.packed_key = key;
    indexed
        .process_data("input", first, &context, &mut output)
        .await
        .unwrap();
    assert!(indexed.stream.as_ref().unwrap().indexed.is_some());

    legacy
        .process_data("input", singleton.clone(), &context, &mut output)
        .await
        .unwrap();
    assert!(legacy.stream.as_ref().unwrap().packed.is_some());
    let admitted = indexed
        .process_data("input", singleton, &context, &mut output)
        .await;
    assert!(output.drain("output").is_empty());

    prefix.push(Some(128));
    let expected = (0..=128).map(Some).collect::<Vec<_>>();
    legacy.pool.set_limit(Some(HIGH_BUDGET)).unwrap();
    legacy.pool.take_peak();
    let snapshot = legacy.checkpoint(Epoch::INITIAL).unwrap();
    assert_singleton_checkpoint(&snapshot, &prefix, &metadata);
    assert_singleton_result(&mut legacy, &context, &mut output, &expected).await;
    let legacy_final_peak = u64::try_from(legacy.pool.take_peak()).unwrap();

    assert!(
        admitted.is_ok(),
        "indexed history rejected a legacy singleton at its inclusive {exact}-byte budget: {admitted:?}"
    );
    let state = indexed.stream.as_ref().unwrap();
    assert!(state.indexed.is_some() && state.packed.is_some());
    indexed.pool.set_limit(Some(legacy_final_peak)).unwrap();
    let snapshot = indexed.checkpoint(Epoch::INITIAL).unwrap();
    assert_singleton_checkpoint(&snapshot, &prefix, &metadata);
    assert_singleton_result(&mut indexed, &context, &mut output, &expected).await;
}

#[tokio::test]
async fn test_indexed_distinct_merges_a_packed_suffix_before_arrow_admission() {
    use crate::{
        CancellationToken, DistinctOperator, DistinctSpec, EdgeCollector, Epoch, JsonMap,
        OperatorMetadata, StateBudget, StreamJobContext, StreamOperator, StreamOperatorContext,
    };

    let schema = Arc::new(Schema::new(vec![
        Field::new("ignored", DataType::Boolean, false),
        Field::new("key", DataType::Int64, true),
    ]));
    let mut op = DistinctOperator::new(
        "escape",
        schema.clone(),
        vec!["key".into()],
        DistinctSpec::bounded_source(StateBudget::new(400, 128 << 20).unwrap()),
    )
    .unwrap();
    let job = StreamJobContext::new(1, "escape", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "escape", None);
    let mut output = EdgeCollector::new(op.output_ports().to_vec());

    let mut history = vec![Some(0); 256];
    history.extend((1..128).map(Some));
    let prefix = singleton_fixture_batch(&schema, &history, BatchMetadata::default());
    op.process_data("input", prefix, &context, &mut output)
        .await
        .unwrap();

    let metadata = |sequence: u64, stage: i64| {
        BatchMetadata::new(
            "escape",
            sequence,
            JsonMap::from([("stage".into(), stage.into())]),
        )
        .unwrap()
    };
    for (value, sequence) in [(Some(128), 1), (None, 2)] {
        let packed = singleton_fixture_batch(&schema, &[value], metadata(sequence, 1_i64));
        op.process_data("input", packed, &context, &mut output)
            .await
            .unwrap();
        history.push(value);
    }
    let state = op.stream.as_ref().unwrap();
    assert!(state.indexed.is_some() && state.packed.is_some());
    let before = op.checkpoint(Epoch::INITIAL).unwrap();
    assert_eq!(
        assert_singleton_checkpoint(&before, &history, &metadata(2, 1_i64)),
        1
    );

    let values = [Some(129), None];
    let incoming = singleton_fixture_batch(&schema, &values, metadata(3, 2_i64));
    op.process_data("input", incoming, &context, &mut output)
        .await
        .unwrap();
    history.extend(values);
    let state = op.stream.as_ref().unwrap();
    assert!(state.indexed.is_none() && state.packed.is_none());
    let after = op.checkpoint(Epoch::INITIAL).unwrap();
    assert_eq!(
        assert_singleton_checkpoint(&after, &history, &metadata(3, 2_i64)),
        2
    );

    let expected = std::iter::once(None)
        .chain((0..=129).map(Some))
        .collect::<Vec<_>>();
    assert_singleton_result(&mut op, &context, &mut output, &expected).await;
}

async fn assert_singleton_result(
    op: &mut crate::DistinctOperator,
    context: &crate::StreamOperatorContext<'_>,
    output: &mut crate::EdgeCollector,
    expected: &[Option<i64>],
) {
    use crate::StreamOperator;

    assert!(output.drain("output").is_empty());
    op.on_end(context, output).await.unwrap();
    let batches = output.drain("output");
    assert_eq!(batches.len(), 1);
    let mut actual = batches[0]
        .as_data()
        .unwrap()
        .table_payload()
        .unwrap()
        .batches()
        .iter()
        .flat_map(singleton_key_values)
        .collect::<Vec<_>>();
    actual.sort_unstable();
    assert_eq!(actual, expected);
}

fn singleton_key_values(record: &RecordBatch) -> Vec<Option<i64>> {
    record
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .iter()
        .collect()
}

fn singleton_fixture_batch(
    schema: &SchemaRef,
    values: &[Option<i64>],
    metadata: BatchMetadata,
) -> Batch {
    Batch::table(
        vec![
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(BooleanArray::from(vec![true; values.len()])),
                    Arc::new(Int64Array::from(values.to_vec())),
                ],
            )
            .unwrap(),
        ],
        metadata,
    )
    .unwrap()
}

fn assert_singleton_checkpoint(
    snapshot: &crate::OperatorStateSnapshot,
    prefix: &[Option<i64>],
    latest: &BatchMetadata,
) -> usize {
    use datafusion::arrow::ipc::reader::FileReader;
    use std::io::Cursor;

    assert_eq!(snapshot.inline_metadata["state_layout"], 2);
    let control: serde_json::Value =
        serde_json::from_slice(snapshot.segments["control"].bytes()).unwrap();
    assert_eq!(control["accepted_rows"], prefix.len());
    assert_eq!(control["retained_rows"], prefix.len());
    let metadata: BatchMetadata =
        serde_json::from_slice(snapshot.segments["metadata"].bytes()).unwrap();
    assert_eq!(&metadata, latest);
    let history =
        FileReader::try_new(Cursor::new(snapshot.segments["data"].bytes()), None).unwrap();
    assert_eq!(history.schema().fields().len(), 1);
    assert_eq!(history.schema().field(0).name(), "key");
    let batches = history.num_batches();
    let stored = history
        .flat_map(|record| singleton_key_values(&record.unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(stored, prefix);
    batches
}

#[tokio::test]
async fn test_singleton_distinct_mixed_admission_quota_failure_is_atomic() {
    use crate::{
        CalcFlowError, CancellationToken, DistinctOperator, DistinctSpec, EdgeCollector, Epoch,
        JsonMap, OperatorMetadata, StateBudget, StreamJobContext, StreamOperator,
        StreamOperatorContext, StreamingFailureReason,
    };

    let schema = Arc::new(Schema::new(vec![
        Field::new("ignored", DataType::Boolean, false),
        Field::new("key", DataType::Int64, true),
    ]));
    let spec = DistinctSpec::bounded_source(StateBudget::new(4, 8 << 20).unwrap());
    let mut op = DistinctOperator::new("quota", schema.clone(), vec!["key".into()], spec).unwrap();
    let job = StreamJobContext::new(1, "quota", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "quota", None);
    let mut output = EdgeCollector::new(op.output_ports().to_vec());
    let metadata = BatchMetadata::new("singleton", 4, JsonMap::new()).unwrap();
    op.process_data(
        "input",
        singleton_fixture_batch(&schema, &[None], metadata.clone()),
        &context,
        &mut output,
    )
    .await
    .unwrap();
    let before = op.checkpoint(Epoch::INITIAL).unwrap();

    let fallback = singleton_fixture_batch(&schema, &[Some(3), None], BatchMetadata::default());
    let pool: Arc<dyn MemoryPool> = op.pool.clone();
    let reserved = pool.reserved();
    let copy = normalize(
        &fallback,
        &op.columns,
        &pool,
        Some(op.spec.history()),
        &|| Ok(()),
    )
    .unwrap();
    // Quota permits the Arrow input copy before refusing the packed suffix.
    let limit = u64::try_from(pool.reserved()).unwrap();
    drop(copy);
    op.pool.set_limit(Some(limit)).unwrap();
    let failure = op
        .process_data("input", fallback.clone(), &context, &mut output)
        .await
        .unwrap_err();
    assert!(matches!(
        failure,
        CalcFlowError::OperatorReason {
            reason_code: StreamingFailureReason::StateBudgetExceeded,
            ..
        }
    ));
    assert_eq!(pool.reserved(), reserved);
    assert!(output.drain("output").is_empty());
    assert_eq!(
        op.checkpoint(Epoch::INITIAL).unwrap().segments,
        before.segments
    );

    op.pool.set_limit(Some(8 << 20)).unwrap();
    op.process_data("input", fallback, &context, &mut output)
        .await
        .unwrap();
    let batches = assert_singleton_checkpoint(
        &op.checkpoint(Epoch::INITIAL).unwrap(),
        &[None, Some(3), None],
        &BatchMetadata::default(),
    );
    assert_eq!(batches, 2);
    op.process_data(
        "input",
        singleton_fixture_batch(&schema, &[Some(-7)], metadata.clone()),
        &context,
        &mut output,
    )
    .await
    .unwrap();
    let batches = assert_singleton_checkpoint(
        &op.checkpoint(Epoch::INITIAL).unwrap(),
        &[None, Some(3), None, Some(-7)],
        &metadata,
    );
    assert_eq!(batches, 3);
}

#[tokio::test]
async fn test_alternating_singletons_fit_the_arrow_history_budget() {
    use crate::{DistinctOperator, DistinctSpec, StateBudget};

    let schema = Arc::new(Schema::new(vec![
        Field::new("ignored", DataType::Boolean, false),
        Field::new("key", DataType::Int64, true),
    ]));
    let operator = |bytes| {
        DistinctOperator::new(
            "alternating",
            schema.clone(),
            vec!["key".into()],
            DistinctSpec::bounded_source(StateBudget::new(15, bytes).unwrap()),
        )
        .unwrap()
    };

    let mut arrow = operator(8 << 20);
    arrow.packed_key = None;
    admit_alternating_batches(&mut arrow, &schema)
        .await
        .unwrap();
    let exact_arrow_peak = u64::try_from(arrow.pool.take_peak()).unwrap();

    let mut packed = operator(exact_arrow_peak);
    admit_alternating_batches(&mut packed, &schema)
        .await
        .unwrap();
    assert_eq!(packed.stream.as_ref().unwrap().accepted, 15);
    assert!(u64::try_from(packed.pool.take_peak()).unwrap() <= exact_arrow_peak);
}

async fn admit_alternating_batches(
    op: &mut crate::DistinctOperator,
    schema: &SchemaRef,
) -> Result<()> {
    use crate::{
        CancellationToken, EdgeCollector, JsonMap, OperatorMetadata, StreamJobContext,
        StreamOperator, StreamOperatorContext,
    };

    let token = CancellationToken::new();
    let job = StreamJobContext::new(1, "alternating", JsonMap::new(), None, token);
    let context = StreamOperatorContext::new(&job, "alternating", None);
    let mut output = EdgeCollector::new(op.output_ports().to_vec());
    let batches: &[&[Option<i64>]] = &[
        &[Some(1)],
        &[Some(2), None],
        &[None],
        &[Some(2), Some(3)],
        &[Some(2)],
        &[None, Some(1)],
        &[Some(3)],
        &[Some(1), Some(1)],
        &[None],
        &[Some(2), None],
    ];
    for values in batches {
        op.process_data(
            "input",
            singleton_fixture_batch(schema, values, BatchMetadata::default()),
            &context,
            &mut output,
        )
        .await?;
    }
    assert!(output.drain("output").is_empty());
    Ok(())
}

#[test]
fn test_singleton_distinct_uses_arrow_with_four_workers_and_rechecks_on_reset() {
    use crate::{DistinctOperator, DistinctSpec, StateBudget, StreamOperator};

    let schema = Arc::new(Schema::new(vec![
        Field::new("ignored", DataType::Boolean, false),
        Field::new("key", DataType::Int64, true),
    ]));
    let spec = DistinctSpec::bounded_source(StateBudget::new(2, 8 << 20).unwrap());
    let mut op =
        DistinctOperator::new("worker-gate", schema.clone(), vec!["key".into()], spec).unwrap();
    let runtime = |workers| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(workers)
            .enable_all()
            .build()
            .unwrap()
    };

    runtime(4).block_on(assert_singleton_worker_path(&mut op, &schema, 4, 4, 2));
    op.reset().unwrap();
    runtime(1).block_on(assert_singleton_worker_path(&mut op, &schema, 1, 0, 1));
}

async fn assert_singleton_worker_path(
    op: &mut crate::DistinctOperator,
    schema: &SchemaRef,
    workers: usize,
    expected_normalizations: usize,
    expected_records: usize,
) {
    use crate::{
        CancellationToken, EdgeCollector, Epoch, JsonMap, OperatorMetadata, StreamJobContext,
        StreamOperator, StreamOperatorContext,
    };

    assert_eq!(
        tokio::runtime::Handle::current().metrics().num_workers(),
        workers
    );
    let token = CancellationToken::new();
    let job = StreamJobContext::new(1, "worker-gate", JsonMap::new(), None, token);
    let context = StreamOperatorContext::new(&job, "worker-gate", None);
    let mut output = EdgeCollector::new(op.output_ports().to_vec());
    let metadata = BatchMetadata::default();
    let values = [Some(7), None];

    TARGET_ALLOCATIONS.with(|n| n.set(0));
    for value in values {
        let raw = singleton_fixture_batch(schema, &[value], metadata.clone());
        op.process_data("input", raw, &context, &mut output)
            .await
            .unwrap();
    }
    let targets = TARGET_ALLOCATIONS.with(Cell::get);
    let state = op.stream.as_ref().unwrap();
    assert_eq!(
        (state.packed.is_some(), targets),
        (workers == 1, expected_normalizations),
        "singleton storage route with {workers} Tokio workers",
    );
    let snapshot = op.checkpoint(Epoch::INITIAL).unwrap();
    assert_eq!(
        assert_singleton_checkpoint(&snapshot, &values, &metadata),
        expected_records,
    );
    assert_singleton_result(op, &context, &mut output, &[None, Some(7)]).await;
}

#[test]
fn test_singleton_distinct_defers_worker_check_until_single_record() {
    use crate::{
        CancellationToken, DistinctOperator, DistinctSpec, EdgeCollector, JsonMap,
        OperatorMetadata, StateBudget, StreamJobContext, StreamOperator, StreamOperatorContext,
    };

    let schema = Arc::new(Schema::new(vec![
        Field::new("ignored", DataType::Boolean, false),
        Field::new("key", DataType::Int64, true),
    ]));
    let spec = DistinctSpec::bounded_source(StateBudget::new(2, 8 << 20).unwrap());
    let mut op =
        DistinctOperator::new("record-gate", schema.clone(), vec!["key".into()], spec).unwrap();
    let token = CancellationToken::new();
    let job = StreamJobContext::new(1, "record-gate", JsonMap::new(), None, token);
    let context = StreamOperatorContext::new(&job, "record-gate", None);
    let mut output = EdgeCollector::new(op.output_ports().to_vec());
    let metadata = BatchMetadata::default();
    let singleton = singleton_fixture_batch(&schema, &[Some(7)], metadata.clone());
    let record = singleton.table_payload().unwrap().batches()[0].clone();
    let two_records = Batch::table(
        vec![record, RecordBatch::new_empty(schema.clone())],
        metadata.clone(),
    )
    .unwrap();

    assert!(tokio::runtime::Handle::try_current().is_err());
    futures::executor::block_on(op.process_data("input", two_records, &context, &mut output))
        .unwrap();
    assert!(op.stream.as_ref().unwrap().packed.is_none());
    assert_eq!(
        op.single_worker, None,
        "an envelope with an empty record must leave runtime admission undecided",
    );

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let raw = singleton_fixture_batch(&schema, &[None], metadata);
        TARGET_ALLOCATIONS.with(|n| n.set(0));
        op.process_data("input", raw, &context, &mut output)
            .await
            .unwrap();
        assert_eq!(TARGET_ALLOCATIONS.with(Cell::get), 0);
        assert!(op.stream.as_ref().unwrap().packed.is_some());
        assert_eq!(op.single_worker, Some(true));
        assert_singleton_result(&mut op, &context, &mut output, &[None, Some(7)]).await;
    });
}
