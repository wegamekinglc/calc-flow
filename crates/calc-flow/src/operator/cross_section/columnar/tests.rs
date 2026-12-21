use super::*;

#[test]
fn canonical_cycles_skip_scalar_tie_checks_on_sliced_input() {
    let cycle = ["", "a", "ab", "é"];
    let times = TimestampMicrosecondArray::from_iter_values((0..2_056).map(|row| row / 4));
    let entities = StringArray::from_iter_values(cycle.into_iter().cycle().take(2_056));
    let sequences = UInt64Array::from(vec![0; 2_049]);
    let keys = Keys {
        times: &times.slice(4, 2_049),
        entities: &entities.slice(4, 2_049),
        sequences: &sequences,
    };
    ENTITY_READS.set(0);
    assert!(keys.is_canonical(Some(EventTime::from_micros(0))));
    assert!(
        ENTITY_READS.get() <= cycle.len(),
        "scalar entity reads = {}",
        ENTITY_READS.get()
    );
    assert!(!keys.is_canonical(Some(EventTime::from_micros(1))));
}

#[test]
fn changed_cycles_keep_timestamp_entity_and_sequence_order() {
    let cycle = [Some("a"), Some("bb"), Some("ccc"), Some("dddd")];
    let entities = cycle.into_iter().cycle().take(2_049).collect::<Vec<_>>();
    let times = (0..2_049).map(|row| row / 4).collect::<Vec<i64>>();
    let canonical = |times: Vec<i64>, entities: Vec<Option<&str>>, last_sequence: u64| {
        let mut sequences = vec![0; times.len()];
        sequences[2_047] = last_sequence;
        Keys {
            times: &TimestampMicrosecondArray::from(times),
            entities: &StringArray::from(entities),
            sequences: &UInt64Array::from(sequences),
        }
        .is_canonical(None)
    };
    let mut stalled = times.clone();
    stalled[2_048] = 511;
    assert!(!canonical(stalled, entities.clone(), 0));
    let mut reversed = times.clone();
    reversed[2_046] = 510;
    assert!(!canonical(reversed, entities.clone(), 0));
    let mut offsets = entities.clone();
    offsets[2_046] = Some("cccdddd");
    offsets[2_047] = Some("");
    assert!(!canonical(times.clone(), offsets, 0));
    let mut changed = entities;
    changed[2_047] = Some("aaaa");
    assert!(!canonical(times.clone(), changed.clone(), 0));
    changed[2_047] = None;
    assert!(!canonical(times.clone(), changed.clone(), 0));
    changed[2_047] = Some("ccc");
    assert!(!canonical(times.clone(), changed.clone(), 0));
    assert!(canonical(times, changed, 1));
}

#[test]
fn disordered_periodic_reorder_keeps_event_time_buffer_zero_copy() {
    use datafusion::arrow::datatypes::{Field, TimeUnit};

    let period = 8_u32;
    let rows = 2_048_u32;
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("price", DataType::Float64, false),
    ]));
    let cycle = ["s7", "s3", "s0", "s5", "s2", "s6", "s1", "s4"];
    let times =
        TimestampMicrosecondArray::from_iter_values((0..rows).map(|r| i64::from(r / period)))
            .with_timezone("UTC");
    let symbols = StringArray::from_iter_values(cycle.into_iter().cycle().take(rows as usize));
    let sequences = UInt64Array::from_iter_values(0..u64::from(rows));
    let prices = Float64Array::from_iter_values((0..rows).map(|r| f64::from(r) + 0.25));
    let record = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(times) as ArrayRef,
            Arc::new(symbols),
            Arc::new(sequences),
            Arc::new(prices),
        ],
    )
    .unwrap();
    let spec: crate::CrossSectionSpec = serde_json::from_value(serde_json::json!({
        "configuration_version": 1, "state_layout_version": 1,
        "event_time": "ts", "entity_by": ["symbol"], "sequence_by": ["sequence"],
        "partition_by": [], "grouping": {"kind": "exact_time"},
        "outputs": [{"kind": "mean", "primitive_version": 1, "input": "price", "output": "avg", "min_samples": 1}],
        "allowed_lateness_micros": 0, "late_policy": {"kind": "error", "scope": "envelope"},
        "value_policy": "nan_exclude_preserve_v1"
    }))
    .unwrap();
    let operator = crate::CrossSectionOperator::new("cs", schema, spec).unwrap();
    let reordered =
        ordered_record(std::slice::from_ref(&record), &operator.compiled, None).unwrap();
    assert!(
        Arc::ptr_eq(reordered.column(0), record.column(0)),
        "within-timestamp periodic reorder must keep event_time zero-copy"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_cs_mean_uses_morsel_workers_and_matches_scalar_reference() {
    use datafusion::arrow::datatypes::{Field, TimeUnit};

    use crate::{
        Batch, BatchMetadata, CancellationToken, EdgeCollector, JsonMap, OperatorMetadata,
        StreamJobContext, StreamOperator, StreamOperatorContext,
        runtime::streaming::morsel_pool::JobMorselOwner,
    };

    let period = 32_u32;
    let rows = 131_072_u32;
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("price", DataType::Float64, true),
    ]));
    let names: Vec<String> = (0..period).map(|i| format!("SYM_{i:03}")).collect();
    let times =
        TimestampMicrosecondArray::from_iter_values((0..rows).map(|r| i64::from(r / period) * 100))
            .with_timezone("UTC");
    let symbols =
        StringArray::from_iter_values((0..rows).map(|r| names[(r % period) as usize].as_str()));
    let sequences = UInt64Array::from_iter_values(0..u64::from(rows));
    let prices: Float64Array = (0..rows)
        .map(|r| match r {
            10 => Some(f64::NAN),
            100 | 301 => Some(f64::INFINITY),
            200 | 302 => Some(f64::NEG_INFINITY),
            300 => None,
            _ => Some(f64::from(r % 97) * 0.125 + 100.0),
        })
        .collect();
    let record = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(times) as ArrayRef,
            Arc::new(symbols),
            Arc::new(sequences),
            Arc::new(prices),
        ],
    )
    .unwrap();
    let spec: crate::CrossSectionSpec = serde_json::from_value(serde_json::json!({
        "configuration_version": 1, "state_layout_version": 1,
        "event_time": "ts", "entity_by": ["symbol"], "sequence_by": ["sequence"],
        "partition_by": [], "grouping": {"kind": "exact_time"},
        "outputs": [{"kind": "mean", "primitive_version": 1, "input": "price", "output": "avg", "min_samples": 1}],
        "allowed_lateness_micros": 0, "late_policy": {"kind": "error", "scope": "envelope"},
        "value_policy": "nan_exclude_preserve_v1"
    }))
    .unwrap();
    let mut op = crate::CrossSectionOperator::new("cs", Arc::clone(&schema), spec.clone()).unwrap();
    let expected = build_record(&record, &op.compiled, op.output_schema(), "cs").unwrap();

    let morsels = JobMorselOwner::new(23, 4, Arc::default());
    let job = StreamJobContext::new(23, "cs-par", JsonMap::new(), None, CancellationToken::new())
        .with_morsel_owner(morsels.clone());
    let ctx = StreamOperatorContext::new(&job, "cs", None);
    let mut collector = EdgeCollector::new(op.output_ports().to_vec());
    let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();
    op.process_data("input", batch, &ctx, &mut collector)
        .await
        .unwrap();
    op.on_end(&ctx, &mut collector).await.unwrap();
    assert!(
        morsels.started_workers() >= 2,
        "parallel cs_mean should launch morsel workers, got {}",
        morsels.started_workers()
    );
    let emitted: Vec<RecordBatch> = collector
        .drain("output")
        .into_iter()
        .filter_map(crate::StreamMessage::into_data)
        .flat_map(|b| b.table_payload().unwrap().batches().to_vec())
        .collect();
    let actual = concat_batches(op.output_schema(), &emitted).unwrap();
    assert_eq!(actual, expected);
    let _ = morsels.close_and_drain().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_disordered_periodic_reorder_matches_serial_and_keeps_times_zero_copy() {
    use datafusion::arrow::datatypes::{Field, TimeUnit};

    use crate::{
        CancellationToken, JsonMap, StreamJobContext, StreamOperatorContext,
        runtime::streaming::morsel_pool::JobMorselOwner,
    };

    let period = 8_u32;
    let rows = 65_536_u32;
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("price", DataType::Float64, false),
    ]));
    let cycle = ["s7", "s3", "s0", "s5", "s2", "s6", "s1", "s4"];
    let times =
        TimestampMicrosecondArray::from_iter_values((0..rows).map(|r| i64::from(r / period)))
            .with_timezone("UTC");
    let symbols = StringArray::from_iter_values(cycle.into_iter().cycle().take(rows as usize));
    let sequences = UInt64Array::from_iter_values(0..u64::from(rows));
    let prices = Float64Array::from_iter_values((0..rows).map(|r| f64::from(r % 251) + 0.5));
    let record = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(times) as ArrayRef,
            Arc::new(symbols),
            Arc::new(sequences),
            Arc::new(prices),
        ],
    )
    .unwrap();
    let spec: crate::CrossSectionSpec = serde_json::from_value(serde_json::json!({
        "configuration_version": 1, "state_layout_version": 1,
        "event_time": "ts", "entity_by": ["symbol"], "sequence_by": ["sequence"],
        "partition_by": [], "grouping": {"kind": "exact_time"},
        "outputs": [{"kind": "mean", "primitive_version": 1, "input": "price", "output": "avg", "min_samples": 1}],
        "allowed_lateness_micros": 0, "late_policy": {"kind": "error", "scope": "envelope"},
        "value_policy": "nan_exclude_preserve_v1"
    }))
    .unwrap();
    let op = crate::CrossSectionOperator::new("cs", schema, spec).unwrap();
    let serial = ordered_record(std::slice::from_ref(&record), &op.compiled, None).unwrap();

    let morsels = JobMorselOwner::new(29, 4, Arc::default());
    let job = StreamJobContext::new(
        29,
        "cs-reorder",
        JsonMap::new(),
        None,
        CancellationToken::new(),
    )
    .with_morsel_owner(morsels.clone());
    let ctx = StreamOperatorContext::new(&job, "cs", None);
    let parallel = ordered_record_async(std::slice::from_ref(&record), &op.compiled, None, &ctx)
        .await
        .unwrap()
        .unwrap();
    assert!(Arc::ptr_eq(parallel.column(0), record.column(0)));
    assert_eq!(parallel, serial);
    assert!(morsels.started_workers() >= 2);
    let _ = morsels.close_and_drain().await;
}
