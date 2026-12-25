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

fn phase52_schema() -> Arc<Schema> {
    use datafusion::arrow::datatypes::{Field, TimeUnit};
    Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
        Field::new("fill", DataType::Float64, true),
    ]))
}

fn phase52_x_value(tick: u32, ent: u32) -> f64 {
    match (tick, ent) {
        (0, _) => 42.0,
        (1, 3) => f64::NAN,
        (2, 5) => f64::INFINITY,
        (3, 5) => f64::NEG_INFINITY,
        (4, 0) => -0.0,
        (4, 1) => 0.0,
        _ => f64::from((tick * 7 + ent * 13) % 23) * 0.25 - 2.0,
    }
}

fn phase52_record(rows: u32, period: u32) -> RecordBatch {
    let names: Vec<String> = (0..period).map(|i| format!("E{i:03}")).collect();
    let times =
        TimestampMicrosecondArray::from_iter_values((0..rows).map(|r| i64::from(r / period) * 100))
            .with_timezone("UTC");
    let symbols =
        StringArray::from_iter_values((0..rows).map(|r| names[(r % period) as usize].as_str()));
    let sequences = UInt64Array::from_iter_values(0..u64::from(rows));
    let xs =
        Float64Array::from_iter_values((0..rows).map(|r| phase52_x_value(r / period, r % period)));
    let ys = Float64Array::from_iter_values((0..rows).map(|r| {
        let tick = r / period;
        let ent = r % period;
        if tick == 5 && ent == 2 {
            f64::NAN
        } else {
            10.0 + f64::from((tick * 5 + ent * 11) % 29) * 0.125
        }
    }));
    let fill: Float64Array = (0..rows)
        .map(|r| {
            if r.is_multiple_of(17) {
                None
            } else if r == 7 {
                Some(f64::NAN)
            } else {
                Some(f64::from(r % 31) * 0.5 + 1.0)
            }
        })
        .collect();
    RecordBatch::try_new(
        phase52_schema(),
        vec![
            Arc::new(times) as ArrayRef,
            Arc::new(symbols),
            Arc::new(sequences),
            Arc::new(xs),
            Arc::new(ys),
            Arc::new(fill),
        ],
    )
    .unwrap()
}

fn phase52_outputs_json() -> Vec<(&'static str, serde_json::Value)> {
    vec![
        (
            "rank_asc_avg",
            serde_json::json!([{"kind": "rank", "primitive_version": 1, "input": "x", "output": "v", "direction": "ascending", "tie_method": "average", "null_placement": "exclude", "min_samples": 1}]),
        ),
        (
            "rank_desc_min_null_first",
            serde_json::json!([{"kind": "rank", "primitive_version": 1, "input": "fill", "output": "v", "direction": "descending", "tie_method": "min", "null_placement": "first", "min_samples": 2}]),
        ),
        (
            "percentile_max_null_last",
            serde_json::json!([{"kind": "percentile", "primitive_version": 1, "input": "fill", "output": "v", "direction": "ascending", "tie_method": "max", "null_placement": "last", "min_samples": 2}]),
        ),
        (
            "winsorize",
            serde_json::json!([{"kind": "winsorize", "primitive_version": 1, "input": "x", "output": "v", "min_samples": 2, "lower": 0.05, "upper": 0.95}]),
        ),
        (
            "winsorize_nullable",
            serde_json::json!([{"kind": "winsorize", "primitive_version": 1, "input": "fill", "output": "v", "min_samples": 2, "lower": 0.1, "upper": 0.9}]),
        ),
        (
            "demean",
            serde_json::json!([{"kind": "demean", "primitive_version": 1, "input": "x", "output": "v", "min_samples": 1}]),
        ),
        (
            "zscore",
            serde_json::json!([{"kind": "zscore", "primitive_version": 1, "input": "x", "output": "v", "min_samples": 2, "ddof": 1}]),
        ),
        (
            "mean",
            serde_json::json!([{"kind": "mean", "primitive_version": 1, "input": "x", "output": "v", "min_samples": 1}]),
        ),
        (
            "mean_fill",
            serde_json::json!([{"kind": "mean_fill", "primitive_version": 1, "input": "fill", "output": "v", "min_samples": 1}]),
        ),
        (
            "residual_f64",
            serde_json::json!([{"kind": "residual", "primitive_version": 1, "input": "x", "independent": "y", "output": "v", "min_samples": 2}]),
        ),
        (
            "residual_u64",
            serde_json::json!([{"kind": "residual", "primitive_version": 1, "input": "x", "independent": "sequence", "output": "v", "min_samples": 2}]),
        ),
        (
            "top_no_ties",
            serde_json::json!([{"kind": "top", "primitive_version": 1, "input": "x", "output": "v", "count": 8, "include_ties": false, "min_samples": 1}]),
        ),
        (
            "top_ties",
            serde_json::json!([{"kind": "top", "primitive_version": 1, "input": "x", "output": "v", "count": 8, "include_ties": true, "min_samples": 1}]),
        ),
        (
            "bottom_no_ties",
            serde_json::json!([{"kind": "bottom", "primitive_version": 1, "input": "fill", "output": "v", "count": 8, "include_ties": false, "min_samples": 1}]),
        ),
        (
            "bottom_ties",
            serde_json::json!([{"kind": "bottom", "primitive_version": 1, "input": "x", "output": "v", "count": 8, "include_ties": true, "min_samples": 1}]),
        ),
        (
            "top_quantile",
            serde_json::json!([{"kind": "top_quantile", "primitive_version": 1, "input": "x", "output": "v", "fraction": 0.25, "min_samples": 1}]),
        ),
        (
            "bottom_quantile",
            serde_json::json!([{"kind": "bottom_quantile", "primitive_version": 1, "input": "fill", "output": "v", "fraction": 0.25, "min_samples": 1}]),
        ),
        (
            "multi_output",
            serde_json::json!([
                {"kind": "rank", "primitive_version": 1, "input": "x", "output": "r", "direction": "ascending", "tie_method": "average", "null_placement": "exclude", "min_samples": 1},
                {"kind": "zscore", "primitive_version": 1, "input": "x", "output": "z", "min_samples": 2, "ddof": 1},
                {"kind": "demean", "primitive_version": 1, "input": "x", "output": "d", "min_samples": 1},
                {"kind": "winsorize", "primitive_version": 1, "input": "x", "output": "w", "min_samples": 2, "lower": 0.05, "upper": 0.95},
                {"kind": "residual", "primitive_version": 1, "input": "x", "independent": "y", "output": "res", "min_samples": 2}
            ]),
        ),
    ]
}

fn phase52_spec(outputs: &serde_json::Value) -> crate::CrossSectionSpec {
    serde_json::from_value(serde_json::json!({
        "configuration_version": 1, "state_layout_version": 1,
        "event_time": "ts", "entity_by": ["symbol"], "sequence_by": ["sequence"],
        "partition_by": [], "grouping": {"kind": "exact_time"},
        "outputs": outputs,
        "allowed_lateness_micros": 0, "late_policy": {"kind": "error", "scope": "envelope"},
        "value_policy": "nan_exclude_preserve_v1"
    }))
    .unwrap()
}

fn assert_record_bit_equal(label: &str, actual: &RecordBatch, expected: &RecordBatch) {
    assert_eq!(actual.schema(), expected.schema(), "{label}: schema");
    assert_eq!(actual.num_rows(), expected.num_rows(), "{label}: rows");
    for col_idx in 0..actual.num_columns() {
        let a = actual.column(col_idx);
        let b = expected.column(col_idx);
        if let (Some(fa), Some(fb)) = (
            a.as_any().downcast_ref::<Float64Array>(),
            b.as_any().downcast_ref::<Float64Array>(),
        ) {
            let a_bits: Vec<Option<u64>> = (0..fa.len())
                .map(|i| fa.is_valid(i).then(|| fa.value(i).to_bits()))
                .collect();
            let b_bits: Vec<Option<u64>> = (0..fb.len())
                .map(|i| fb.is_valid(i).then(|| fb.value(i).to_bits()))
                .collect();
            assert_eq!(a_bits, b_bits, "{label}: float col {col_idx} bit mismatch");
        } else {
            assert_eq!(a, b, "{label}: col {col_idx} mismatch");
        }
    }
}

fn reference_grouped_record(
    record: &RecordBatch,
    compiled: &CompiledCrossSectionSpec,
    output_schema: &SchemaRef,
) -> RecordBatch {
    let stamps = times(record, compiled).values();
    let derived = grouped_columns(record, groups(stamps), compiled);
    let columns = record.columns().iter().cloned().chain(derived).collect();
    RecordBatch::try_new(Arc::clone(output_schema), columns).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_batch_and_stream_cross_section_cover_all_operators_bit_exact() {
    use std::collections::BTreeMap;

    use crate::{
        Batch, BatchMetadata, BatchOperator, BatchOperatorContext, CancellationToken,
        EdgeCollector, JsonMap, OperatorMetadata, RunContext, StreamJobContext, StreamOperator,
        StreamOperatorContext, runtime::streaming::morsel_pool::JobMorselOwner,
    };

    let record = phase52_record(70_400, 64);
    let schema = record.schema();
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    let input_batch = Batch::table(vec![record.clone()], BatchMetadata::default()).unwrap();

    for (label, outputs) in phase52_outputs_json() {
        let spec = phase52_spec(&outputs);
        let mut op = crate::CrossSectionOperator::new("cs", Arc::clone(&schema), spec).unwrap();
        let expected = reference_grouped_record(&record, &op.compiled, op.output_schema());
        let actual_batch = op
            .process(
                &BTreeMap::from([("input".into(), input_batch.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let payload = actual_batch.table_payload().unwrap();
        if label != "mean" {
            assert!(
                payload.batches().len() > 1,
                "{label}: expected parallel batch cross-section slices, got {} batch(es)",
                payload.batches().len()
            );
        }
        let combined = concat_batches(payload.schema(), payload.batches()).unwrap();
        assert_record_bit_equal(label, &combined, &expected);

        if matches!(
            label,
            "rank_asc_avg" | "zscore" | "residual_f64" | "multi_output"
        ) {
            let morsels = JobMorselOwner::new(31, 4, Arc::default());
            let job = StreamJobContext::new(
                31,
                "cs-par-all",
                JsonMap::new(),
                None,
                CancellationToken::new(),
            )
            .with_morsel_owner(morsels.clone());
            let ctx = StreamOperatorContext::new(&job, "cs", None);
            let mut collector = EdgeCollector::new(op.output_ports().to_vec());
            op.process_data("input", input_batch.clone(), &ctx, &mut collector)
                .await
                .unwrap();
            op.on_end(&ctx, &mut collector).await.unwrap();
            assert!(
                morsels.started_workers() >= 2,
                "{label}: expected parallel stream morsels, got {}",
                morsels.started_workers()
            );
            let emitted: Vec<RecordBatch> = collector
                .drain("output")
                .into_iter()
                .filter_map(crate::StreamMessage::into_data)
                .flat_map(|b| b.table_payload().unwrap().batches().to_vec())
                .collect();
            let stream_rec = concat_batches(op.output_schema(), &emitted).unwrap();
            assert_record_bit_equal(label, &stream_rec, &expected);
            let _ = morsels.close_and_drain().await;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_batch_canonical_verify_covers_large_record() {
    use std::collections::BTreeMap;

    use crate::{
        Batch, BatchMetadata, BatchOperator, BatchOperatorContext, CancellationToken, RunContext,
    };

    let record = phase52_record(131_072, 64);
    let schema = record.schema();
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    for kind in ["demean", "mean"] {
        let spec = phase52_spec(
            &serde_json::json!([{"kind": kind, "primitive_version": 1, "input": "x", "output": "v", "min_samples": 1}]),
        );
        let mut op = crate::CrossSectionOperator::new("cs", Arc::clone(&schema), spec).unwrap();
        let expected = reference_grouped_record(&record, &op.compiled, op.output_schema());
        let out = op
            .process(
                &BTreeMap::from([(
                    "input".into(),
                    Batch::table(vec![record.clone()], BatchMetadata::default()).unwrap(),
                )]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let payload = out.table_payload().unwrap();
        assert!(payload.batches().len() > 1, "{kind} parallel large batch");
        let combined = concat_batches(payload.schema(), payload.batches()).unwrap();
        assert_record_bit_equal(kind, &combined, &expected);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn serial_cross_section_fast_ops_match_reference_oracle() {
    use std::collections::BTreeMap;

    use crate::{
        Batch, BatchMetadata, BatchOperator, BatchOperatorContext, CancellationToken, RunContext,
    };

    let record = phase52_record(512, 8);
    let schema = record.schema();
    let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
    let input_batch = Batch::table(vec![record.clone()], BatchMetadata::default()).unwrap();

    for (label, outputs) in phase52_outputs_json() {
        let spec = phase52_spec(&outputs);
        let mut op = crate::CrossSectionOperator::new("cs", Arc::clone(&schema), spec).unwrap();
        let expected = reference_grouped_record(&record, &op.compiled, op.output_schema());
        let out = op
            .process(
                &BTreeMap::from([("input".into(), input_batch.clone())]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let payload = out.table_payload().unwrap();
        assert_eq!(payload.batches().len(), 1);
        assert_record_bit_equal(label, &payload.batches()[0], &expected);
    }
}

fn partitioned_test_record(timestamps: usize, entities: usize, sectors: usize) -> RecordBatch {
    use datafusion::arrow::datatypes::{Field, TimeUnit};
    let rows = timestamps * entities;
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("entity", DataType::Utf8, false),
        Field::new("sector", DataType::Utf8, true),
        Field::new("seq", DataType::UInt64, false),
        Field::new("x", DataType::Float64, true),
    ]));
    let mut times = Vec::with_capacity(rows);
    let mut ents = Vec::with_capacity(rows);
    let mut partitions: Vec<Option<String>> = Vec::with_capacity(rows);
    let mut seqs = Vec::with_capacity(rows);
    let mut xs = Vec::with_capacity(rows);
    let mut seq = 0_u64;
    for t in 0..timestamps {
        let ts = 1_700_000_000_000_000_i64 + i64::try_from(t).unwrap() * 1_000_000;
        for e in 0..entities {
            times.push(ts);
            ents.push(format!("E{e:05}"));
            let sec = if (e + t).is_multiple_of(19) {
                None
            } else {
                Some(format!("SEC_{:02}", (e * 7 + 3) % sectors))
            };
            partitions.push(sec);
            seqs.push(seq);
            xs.push(if seq.is_multiple_of(23) {
                None
            } else {
                let scaled = u32::try_from((seq * 37) % 1000).unwrap();
                Some(f64::from(scaled) * 0.1 - 50.0)
            });
            seq += 1;
        }
    }
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")),
            Arc::new(StringArray::from(ents)),
            Arc::new(StringArray::from(partitions)),
            Arc::new(UInt64Array::from(seqs)),
            Arc::new(Float64Array::from(xs)),
        ],
    )
    .unwrap()
}

fn partitioned_test_spec() -> crate::CrossSectionSpec {
    serde_json::from_value(serde_json::json!({
        "configuration_version": 1,
        "state_layout_version": 1,
        "event_time": "event_time",
        "entity_by": ["entity"],
        "partition_by": ["sector"],
        "sequence_by": ["seq"],
        "grouping": {"kind": "exact_time"},
        "outputs": [
            {"kind": "rank", "primitive_version": 1, "input": "x", "output": "rk",
             "direction": "ascending", "tie_method": "average", "null_placement": "exclude", "min_samples": 2},
            {"kind": "zscore", "primitive_version": 1, "input": "x", "output": "zs", "min_samples": 2, "ddof": 1},
            {"kind": "demean", "primitive_version": 1, "input": "x", "output": "dm", "min_samples": 2}
        ],
        "allowed_lateness_micros": 0,
        "late_policy": {"kind": "drop", "metrics_version": 1},
        "value_policy": "nan_exclude_preserve_v1"
    }))
    .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_partitioned_cross_section_matches_serial_multi_and_single_stamp() {
    use std::collections::BTreeMap;

    use crate::{
        Batch, BatchMetadata, BatchOperator, BatchOperatorContext, CancellationToken, RunContext,
    };

    for (label, record) in [
        ("multi_stamp", partitioned_test_record(180, 200, 8)),
        ("single_stamp", partitioned_test_record(1, 36_000, 12)),
    ] {
        let schema = record.schema();
        let spec = partitioned_test_spec();
        let mut op = crate::CrossSectionOperator::new("cs", Arc::clone(&schema), spec).unwrap();
        let expected =
            eval_partitioned_slice(record.clone(), 2, &op.compiled, op.output_schema(), "cs")
                .unwrap();
        let run = RunContext::new(BTreeMap::new(), None, CancellationToken::new()).unwrap();
        let out = op
            .process(
                &BTreeMap::from([(
                    "input".into(),
                    Batch::table(vec![record], BatchMetadata::default()).unwrap(),
                )]),
                &BatchOperatorContext { run: &run },
            )
            .await
            .unwrap()
            .remove("output")
            .unwrap();
        let payload = out.table_payload().unwrap();
        assert!(
            payload.batches().len() > 1,
            "{label} should split into parallel lanes"
        );
        let combined = concat_batches(payload.schema(), payload.batches()).unwrap();
        assert_record_bit_equal(label, &combined, &expected);
    }
}
