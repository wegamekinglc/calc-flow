use super::*;
use crate::{BatchMetadata, CancellationToken, DataFusionConfig, JsonMap, StreamJobContext};
use datafusion::arrow::array::StringArray;
use std::collections::BTreeMap;

const SQL: &str = "SELECT key, SUM(value) AS total, AVG(value) AS mean, MIN(value) AS lo, \
                   MAX(value) AS hi, COUNT(*) AS rows FROM events GROUP BY key";

fn input(keys: &[Option<&str>], values: &[Option<i64>]) -> Batch {
    let record = RecordBatch::try_from_iter(vec![
        (
            "key",
            Arc::new(StringArray::from(keys.to_vec())) as ArrayRef,
        ),
        (
            "value",
            Arc::new(Int64Array::from(values.to_vec())) as ArrayRef,
        ),
    ])
    .unwrap();
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

fn rows(records: &[RecordBatch]) -> Vec<Vec<ScalarValue>> {
    let mut rows = records
        .iter()
        .flat_map(|record| {
            (0..record.num_rows()).map(|row| {
                record
                    .columns()
                    .iter()
                    .map(|array| ScalarValue::try_from_array(array, row).unwrap())
                    .collect::<Vec<_>>()
            })
        })
        .collect::<Vec<_>>();
    rows.sort_by_key(|row| format!("{row:?}"));
    rows
}

async fn plan_for(runtime: &DataFusionRuntime, batch: &Batch, sql: &str) -> IncrementalSql {
    let query = crate::expression::parse_select_query(sql).unwrap();
    let schema = batch.table_payload().unwrap().schema().clone();
    IncrementalSql::plan(runtime, &query, "events", schema, "keyed-state")
        .await
        .unwrap()
        .unwrap()
}

fn snapshot_charge(plan: &IncrementalSql) -> usize {
    let state = plan.keyed_state.as_ref().unwrap();
    let slots = (0..state.group_count()).collect::<Vec<_>>();
    let charge = state.output_charge(None).unwrap();
    assert_eq!(charge, state.output_charge(Some(&slots)).unwrap());
    charge
}

fn context() -> StreamJobContext {
    StreamJobContext::new(
        992,
        "keyed-state",
        JsonMap::new(),
        None,
        CancellationToken::new(),
    )
}

async fn oracle(runtime: &DataFusionRuntime, history: &[RecordBatch]) -> Vec<Vec<ScalarValue>> {
    let expected = runtime
        .sql(
            SQL,
            &BTreeMap::from([(
                "events".into(),
                Batch::table(history.to_vec(), BatchMetadata::default()).unwrap(),
            )]),
            Some("keyed-state-oracle"),
        )
        .await
        .unwrap();
    rows(expected.table_payload().unwrap().batches())
}

#[tokio::test]
async fn test_dirty_grouped_charge_skips_temporary_group_ids() {
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let first = input(
        &[Some("a"), Some("unused"), None, Some("other")],
        &[Some(3), None, Some(4), Some(5)],
    );
    let mut plan = plan_for(&runtime, &first, SQL).await;
    let job = context();
    let context = StreamOperatorContext::new(&job, "keyed-state", None);
    let transaction = plan.update(&first, &context, "keyed-state").await.unwrap();
    let state = plan.keyed_state.as_ref().unwrap();
    let full = state.output_charge(None).unwrap();
    assert_eq!(full, state.per_value_charge_for_test(None).unwrap());
    let selected = Some([0, 2].as_slice());
    let expected = state.per_value_charge_for_test(selected).unwrap();
    let cost = allocation_counter::measure(|| {
        assert_eq!(state.output_charge(selected).unwrap(), expected);
    });
    assert_eq!(cost.count_total, 0, "{cost:?}");
    drop(transaction);
}

#[tokio::test]
async fn test_full_fixed_grouped_snapshot_charge_needs_no_slot_allocation() {
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let names = (1..CHUNK_ROWS)
        .map(|index| format!("group-{index}"))
        .collect::<Vec<_>>();
    let keys = std::iter::once(None)
        .chain(names.iter().map(|key| Some(key.as_str())))
        .collect::<Vec<_>>();
    let values = (0..CHUNK_ROWS)
        .map(|index| (index % 7 != 0).then(|| i64::try_from(index).unwrap()))
        .collect::<Vec<_>>();
    let first = input(&keys, &values);
    let mut plan = plan_for(&runtime, &first, SQL).await;
    let job = context();
    let context = StreamOperatorContext::new(&job, "keyed-state", None);
    let transaction = plan.update(&first, &context, "keyed-state").await.unwrap();
    let state = plan.keyed_state.as_ref().unwrap();
    let slots = (0..CHUNK_ROWS).collect::<Vec<_>>();
    assert_eq!(state.group_count(), CHUNK_ROWS);
    let expected = state.output_charge(Some(&slots)).unwrap();

    let transaction = transaction.keyed_state.as_ref().unwrap();
    let allocations = allocation_counter::measure(|| {
        assert_eq!(transaction.output_charge().unwrap(), expected);
    });
    assert_eq!(allocations.count_total, 0, "full charge: {allocations:?}");
}

#[tokio::test]
async fn test_full_grouped_snapshot_charge_includes_variable_scalar_bytes() {
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let record = RecordBatch::try_from_iter([
        (
            "key",
            Arc::new(Int64Array::from(vec![Some(1), None])) as ArrayRef,
        ),
        (
            "label",
            Arc::new(StringArray::from(vec![
                Some("variable-length minimum"),
                None,
            ])),
        ),
    ])
    .unwrap();
    let first = Batch::table(vec![record], BatchMetadata::default()).unwrap();
    let mut plan = plan_for(
        &runtime,
        &first,
        "SELECT key, MIN(label) AS lo, COUNT(*) AS rows FROM events GROUP BY key",
    )
    .await;
    let job = context();
    let context = StreamOperatorContext::new(&job, "keyed-state", None);
    let transaction = plan.update(&first, &context, "keyed-state").await.unwrap();
    let expected = snapshot_charge(&plan);
    assert_eq!(
        transaction
            .keyed_state
            .as_ref()
            .unwrap()
            .output_charge()
            .unwrap(),
        expected
    );
}

#[tokio::test]
async fn test_keyed_mixed_aggregates_match_prefix_rollback_and_restore() {
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let first = input(
        &[Some("a"), Some("b"), None, Some("a"), Some("b")],
        &[Some(3), None, Some(4), Some(5), Some(7)],
    );
    let second = input(
        &[Some("a"), Some("c"), None, Some("b")],
        &[Some(8), Some(9), None, Some(11)],
    );
    let empty = Batch::table(
        vec![first.table_payload().unwrap().batches()[0].slice(0, 0)],
        BatchMetadata::default(),
    )
    .unwrap();
    let mut plan = plan_for(&runtime, &first, SQL).await;
    assert!(plan.keyed_state.is_some());
    assert!(plan.groups.is_empty());
    assert!(plan.index.is_empty());
    let job = context();
    let context = StreamOperatorContext::new(&job, "keyed-state", None);
    let mut history = first.table_payload().unwrap().batches().to_vec();
    assert_eq!(snapshot_charge(&plan), 0);
    let transaction = plan.update(&first, &context, "keyed-state").await.unwrap();
    assert_eq!(rows(&transaction.records), oracle(&runtime, &history).await);
    plan.commit(transaction);
    let first_charge = snapshot_charge(&plan);
    let before = plan.export_native_state("keyed-state", || Ok(())).unwrap();

    let discarded = plan.update(&second, &context, "keyed-state").await.unwrap();
    let grown_charge = snapshot_charge(&plan);
    assert!(grown_charge > first_charge);
    drop(discarded);
    assert_eq!(snapshot_charge(&plan), first_charge);
    let after = plan.export_native_state("keyed-state", || Ok(())).unwrap();
    assert_eq!(before.records(), after.records());

    history.extend(second.table_payload().unwrap().batches().to_vec());
    let transaction = plan.update(&second, &context, "keyed-state").await.unwrap();
    assert_eq!(rows(&transaction.records), oracle(&runtime, &history).await);
    plan.commit(transaction);
    assert_eq!(snapshot_charge(&plan), grown_charge);
    let exported = plan.export_native_state("keyed-state", || Ok(())).unwrap();
    let mut restored = plan_for(&runtime, &first, SQL)
        .await
        .import_native_state(
            exported.records(),
            u64::try_from(first.num_rows() + second.num_rows()).unwrap(),
            true,
            || Ok(()),
            "keyed-state",
        )
        .unwrap();
    assert_eq!(snapshot_charge(&restored), grown_charge);
    let reexported = restored
        .export_native_state("keyed-state", || Ok(()))
        .unwrap();
    assert_eq!(exported.records(), reexported.records());

    history.extend(empty.table_payload().unwrap().batches().to_vec());
    let left = plan.update(&empty, &context, "keyed-state").await.unwrap();
    let right = restored
        .update(&empty, &context, "keyed-state")
        .await
        .unwrap();
    assert_eq!(rows(&left.records), rows(&right.records));
    assert_eq!(rows(&right.records), oracle(&runtime, &history).await);
    plan.commit(left);
    restored.commit(right);
    drop((before, after, exported, reexported, plan, restored));
    assert_eq!(runtime.incremental_memory_pool().reserved(), 0);
    assert_eq!(runtime.compact_state_bytes(), 0);
}

const FLOAT_UINT_SQL: &str = "SELECT key, SUM(fval) AS fsum, AVG(fval) AS favg, MIN(fval) AS flo, \
                              MAX(fval) AS fhi, SUM(uval) AS usum, MIN(uval) AS ulo, \
                              MAX(uval) AS uhi, COUNT(fval) AS fcnt, COUNT(*) AS rows \
                              FROM events GROUP BY key";

fn float_uint_input(keys: &[Option<&str>], fvals: &[Option<f64>], uvals: &[Option<u64>]) -> Batch {
    use datafusion::arrow::{
        array::{Float64Array, UInt64Array},
        datatypes::{DataType, Field, Schema},
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Utf8, true),
        Field::new("fval", DataType::Float64, true),
        Field::new("uval", DataType::UInt64, true),
    ]));
    let record = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(keys.to_vec())) as ArrayRef,
            Arc::new(Float64Array::from(fvals.to_vec())) as ArrayRef,
            Arc::new(UInt64Array::from(uvals.to_vec())) as ArrayRef,
        ],
    )
    .unwrap();
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

async fn oracle_sql(
    runtime: &DataFusionRuntime,
    sql: &str,
    history: &[RecordBatch],
) -> Vec<Vec<ScalarValue>> {
    let expected = runtime
        .sql(
            sql,
            &BTreeMap::from([(
                "events".into(),
                Batch::table(history.to_vec(), BatchMetadata::default()).unwrap(),
            )]),
            Some("keyed-state-oracle"),
        )
        .await
        .unwrap();
    rows(expected.table_payload().unwrap().batches())
}

#[tokio::test]
async fn test_keyed_float_uint_direct_merge_rollback_and_restore() {
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let first = float_uint_input(
        &[Some("a"), Some("b"), None, Some("a"), Some("b")],
        &[Some(1.5), None, Some(-0.0), Some(2.5), Some(f64::NAN)],
        &[Some(10), Some(20), None, Some(5), Some(3)],
    );
    let second = float_uint_input(
        &[Some("a"), Some("c"), None, Some("b")],
        &[Some(3.0), Some(0.25), Some(4.0), Some(1.0)],
        &[Some(2), Some(9), Some(7), None],
    );
    let mut plan = plan_for(&runtime, &first, FLOAT_UINT_SQL).await;
    let job = context();
    let ctx = StreamOperatorContext::new(&job, "keyed-state", None);
    let mut history = first.table_payload().unwrap().batches().to_vec();

    let tx1 = plan.update(&first, &ctx, "keyed-state").await.unwrap();
    assert_eq!(
        rows(&tx1.records),
        oracle_sql(&runtime, FLOAT_UINT_SQL, &history).await
    );
    plan.commit(tx1);
    let before = plan.export_native_state("keyed-state", || Ok(())).unwrap();

    // Roll back a second batch and confirm typed Float64/UInt64/Int64 columns + UndoLog restore identically.
    let discarded = plan.update(&second, &ctx, "keyed-state").await.unwrap();
    drop(discarded);
    let after = plan.export_native_state("keyed-state", || Ok(())).unwrap();
    assert_eq!(before.records(), after.records());

    history.extend(second.table_payload().unwrap().batches().to_vec());
    let tx2 = plan.update(&second, &ctx, "keyed-state").await.unwrap();
    assert_eq!(
        rows(&tx2.records),
        oracle_sql(&runtime, FLOAT_UINT_SQL, &history).await
    );
    plan.commit(tx2);

    let exported = plan.export_native_state("keyed-state", || Ok(())).unwrap();
    let restored = plan_for(&runtime, &first, FLOAT_UINT_SQL)
        .await
        .import_native_state(
            exported.records(),
            u64::try_from(first.num_rows() + second.num_rows()).unwrap(),
            true,
            || Ok(()),
            "keyed-state",
        )
        .unwrap();
    assert_eq!(
        exported.records(),
        restored
            .export_native_state("keyed-state", || Ok(()))
            .unwrap()
            .records()
    );
    drop((before, after, exported, plan, restored));
    assert_eq!(runtime.incremental_memory_pool().reserved(), 0);
    assert_eq!(runtime.compact_state_bytes(), 0);
}

#[tokio::test]
async fn test_keyed_float_uint_changelog_emits_typed_retractions_and_upserts() {
    use crate::{
        EdgeCollector, OperatorMetadata, SqlAggregateOutputMode, SqlOperator, StreamOperator,
    };

    let mut op =
        SqlOperator::new("changes", FLOAT_UINT_SQL, vec!["events".into()], Vec::new()).unwrap();
    op.set_aggregate_output_mode(SqlAggregateOutputMode::Changelog)
        .unwrap();
    let job = context();
    let ctx = StreamOperatorContext::new(&job, "changes", None);
    let first = float_uint_input(
        &[Some("a"), Some("b")],
        &[Some(2.0), Some(f64::NAN)],
        &[Some(4), Some(1)],
    );
    let second = float_uint_input(
        &[Some("a"), Some("b")],
        &[Some(3.0), None],
        &[Some(6), None],
    );

    let mut collector = EdgeCollector::new(op.output_ports().to_vec());
    op.process_data("events", first, &ctx, &mut collector)
        .await
        .unwrap();
    let first_batch = collector.drain("output").pop().unwrap();
    let first_rows = rows(
        first_batch
            .as_data()
            .unwrap()
            .table_payload()
            .unwrap()
            .batches(),
    );
    assert_eq!(first_rows.len(), 2);

    op.process_data("events", second, &ctx, &mut collector)
        .await
        .unwrap();
    let second_batch = collector.drain("output").pop().unwrap();
    let second_rows = rows(
        second_batch
            .as_data()
            .unwrap()
            .table_payload()
            .unwrap()
            .batches(),
    );
    // Both groups change (`a` updates sums/avg/min/max/counts; `b` increments `rows` count).
    assert_eq!(second_rows.len(), 4);
}

fn typed_merge_fixture() -> (Arc<Schema>, Batch, Batch) {
    use datafusion::arrow::{
        array::{
            BooleanArray, Float32Array, Int8Array, Int16Array, Int32Array, UInt8Array, UInt16Array,
            UInt32Array,
        },
        datatypes::{DataType, Field, Schema},
    };

    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Utf8, true),
        Field::new("i8v", DataType::Int8, true),
        Field::new("i16v", DataType::Int16, true),
        Field::new("i32v", DataType::Int32, true),
        Field::new("u8v", DataType::UInt8, true),
        Field::new("u16v", DataType::UInt16, true),
        Field::new("u32v", DataType::UInt32, true),
        Field::new("f32v", DataType::Float32, true),
        Field::new("bv", DataType::Boolean, true),
    ]));
    let batch1 = Batch::table(
        vec![
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringArray::from(vec![Some("a"), Some("b"), Some("a")])) as ArrayRef,
                    Arc::new(Int8Array::from(vec![Some(-5), None, Some(3)])),
                    Arc::new(Int16Array::from(vec![Some(-100), None, Some(250)])),
                    Arc::new(Int32Array::from(vec![Some(0b1101), None, Some(0b1011)])),
                    Arc::new(UInt8Array::from(vec![Some(0x0f), None, Some(0x33)])),
                    Arc::new(UInt16Array::from(vec![Some(0x00f0), None, Some(0x0f00)])),
                    Arc::new(UInt32Array::from(vec![Some(10), None, Some(20)])),
                    Arc::new(Float32Array::from(vec![
                        Some(-0.0_f32),
                        None,
                        Some(1.5_f32),
                    ])),
                    Arc::new(BooleanArray::from(vec![Some(true), None, Some(false)])),
                ],
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    let batch2 = Batch::table(
        vec![
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringArray::from(vec![Some("a"), Some("b"), Some("c")])) as ArrayRef,
                    Arc::new(Int8Array::from(vec![Some(-10), Some(7), None])),
                    Arc::new(Int16Array::from(vec![Some(500), Some(-1), None])),
                    Arc::new(Int32Array::from(vec![Some(0b1001), Some(6), None])),
                    Arc::new(UInt8Array::from(vec![Some(0x55), Some(1), None])),
                    Arc::new(UInt16Array::from(vec![Some(0x0001), Some(2), None])),
                    Arc::new(UInt32Array::from(vec![Some(5), Some(42), None])),
                    Arc::new(Float32Array::from(vec![
                        Some(f32::NAN),
                        Some(0.0_f32),
                        None,
                    ])),
                    Arc::new(BooleanArray::from(vec![Some(true), Some(false), None])),
                ],
            )
            .unwrap(),
        ],
        BatchMetadata::default(),
    )
    .unwrap();
    (schema, batch1, batch2)
}

#[tokio::test]
async fn test_keyed_typed_merge_kernels_cover_narrow_ints_f32_bool_bitops_and_avg_null() {
    const TYPED_SQL: &str = "SELECT key, \
        MIN(i8v) AS min_i8, MAX(i16v) AS max_i16, MIN(i32v) AS min_i32, \
        MAX(u8v) AS max_u8, MIN(u16v) AS min_u16, MAX(u32v) AS max_u32, \
        MIN(f32v) AS min_f32, MAX(f32v) AS max_f32, \
        MIN(bv) AS min_b, MAX(bv) AS max_b, \
        BIT_AND(i32v) AS band_i32, BIT_OR(u16v) AS bor_u16, BIT_XOR(u8v) AS bxor_u8, \
        AVG(i32v) AS avg_i32, COUNT(i32v) AS cnt_i32 \
        FROM events GROUP BY key";

    let (schema, batch1, batch2) = typed_merge_fixture();
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let mut plan = plan_for(&runtime, &batch1, TYPED_SQL).await;
    let job = context();
    let ctx = StreamOperatorContext::new(&job, "keyed-state", None);
    let mut history = batch1.table_payload().unwrap().batches().to_vec();

    let tx1 = plan.update(&batch1, &ctx, "keyed-state").await.unwrap();
    assert_eq!(
        rows(&tx1.records),
        oracle_sql(&runtime, TYPED_SQL, &history).await
    );
    plan.commit(tx1);
    let before = plan.export_native_state("keyed-state", || Ok(())).unwrap();

    let discarded = plan.update(&batch2, &ctx, "keyed-state").await.unwrap();
    drop(discarded);
    assert_eq!(
        before.records(),
        plan.export_native_state("keyed-state", || Ok(()))
            .unwrap()
            .records()
    );

    history.extend(batch2.table_payload().unwrap().batches().to_vec());
    let tx2 = plan.update(&batch2, &ctx, "keyed-state").await.unwrap();
    assert_eq!(
        rows(&tx2.records),
        oracle_sql(&runtime, TYPED_SQL, &history).await
    );
    plan.commit(tx2);

    let exported = plan.export_native_state("keyed-state", || Ok(())).unwrap();
    let mut restored = plan_for(&runtime, &batch1, TYPED_SQL)
        .await
        .import_native_state(
            exported.records(),
            u64::try_from(batch1.num_rows() + batch2.num_rows()).unwrap(),
            true,
            || Ok(()),
            "keyed-state",
        )
        .unwrap();
    let empty = Batch::table(
        vec![RecordBatch::new_empty(schema)],
        BatchMetadata::default(),
    )
    .unwrap();
    let check_tx = restored.update(&empty, &ctx, "keyed-state").await.unwrap();
    assert_eq!(
        rows(&check_tx.records),
        oracle_sql(&runtime, TYPED_SQL, &history).await
    );
    restored.commit(check_tx);
}
