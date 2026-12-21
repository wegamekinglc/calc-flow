use std::{collections::BTreeMap, sync::Arc, time::Duration};

use datafusion::arrow::{
    array::{Array, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
    compute::concat_batches,
    datatypes::{DataType, Field, Schema, TimeUnit},
    record_batch::RecordBatch,
};

use super::{HotProjection, JoinStateLimits, JoinTimeBounds, StreamJoinOperator, StreamJoinSpec};
use crate::{
    Batch, BatchMetadata, CancellationToken, EdgeBudget, EdgeCollector, EventTime, IngressProgress,
    IngressProgressSnapshot, IngressState, JsonMap, OperatorMetadata, StreamJobContext,
    StreamOperator, StreamOperatorContext,
    operator::ingress::{Preparation, Sender},
    runtime::streaming::morsel_pool::JobMorselOwner,
};

fn quote_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
    ]))
}

fn dim_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new("factor", DataType::Float64, false),
        Field::new("sequence", DataType::UInt64, false),
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
    ]))
}

fn hot_out_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("sequence", DataType::UInt64, false),
        Field::new("value", DataType::Float64, true),
    ]))
}

fn build_dim_operator(span_micros: u64, limits: JoinStateLimits, hot: bool) -> StreamJoinOperator {
    let spec = StreamJoinSpec::inner(
        ["symbol"],
        ["symbol"],
        "event_time",
        "event_time",
        JoinTimeBounds::from_micros(span_micros, 0).unwrap(),
        limits,
    )
    .unwrap();
    let mut op = StreamJoinOperator::new("join", quote_schema(), dim_schema(), spec).unwrap();
    op.enable_run_core();
    if hot {
        op.set_hot_projection(
            HotProjection {
                sequence: 1,
                right_sequence: None,
                left_price: 3,
                right_price: 4 + 1,
            },
            hot_out_schema(),
        )
        .unwrap();
        op.set_terminal_hot_output_packing(true);
    }
    op
}

fn dim_batch(entities: usize, nan_first: bool) -> Batch {
    let symbols: Vec<String> = (0..entities).map(|i| format!("S{i:03}")).collect();
    let factors: Vec<f64> = (0..entities)
        .map(|i| {
            if nan_first && i == 0 {
                f64::NAN
            } else {
                1.0 + f64::from(u32::try_from(i).unwrap()) * 0.125
            }
        })
        .collect();
    let record = RecordBatch::try_new(
        dim_schema(),
        vec![
            Arc::new(StringArray::from_iter_values(
                symbols.iter().map(String::as_str),
            )),
            Arc::new(Float64Array::from(factors)),
            Arc::new(UInt64Array::from_iter_values(
                (0..entities).map(|i| u64::try_from(i).unwrap()),
            )),
            Arc::new(TimestampMicrosecondArray::from(vec![0_i64; entities]).with_timezone("UTC")),
        ],
    )
    .unwrap();
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

fn quotes_batch(rows: usize, entities: usize, periodic: bool, missing_last: bool) -> Batch {
    let symbols: Vec<String> = (0..entities).map(|i| format!("S{i:03}")).collect();
    let sym_col: Vec<&str> = (0..rows)
        .map(|i| {
            if missing_last && i + 1 == rows {
                "MISSING"
            } else if periodic {
                symbols[i % entities].as_str()
            } else {
                symbols[(i.wrapping_mul(37) + 11) % entities].as_str()
            }
        })
        .collect();
    let record = RecordBatch::try_new(
        quote_schema(),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from_iter_values(
                    (0..rows).map(|i| i64::try_from((i / entities) * 1_000_000).unwrap()),
                )
                .with_timezone("UTC"),
            ),
            Arc::new(UInt64Array::from_iter_values(
                (0..rows).map(|i| u64::try_from(i).unwrap()),
            )),
            Arc::new(StringArray::from(sym_col)),
            Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                100.0 + f64::from(u32::try_from(i % 257).unwrap()) * 0.25
            }))),
        ],
    )
    .unwrap();
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

fn job_with_morsels(workers: usize) -> StreamJobContext {
    let morsels = JobMorselOwner::new(77, workers, Arc::default());
    StreamJobContext::new(
        77,
        "dim-join-test",
        JsonMap::new(),
        None,
        CancellationToken::new(),
    )
    .with_morsel_owner(morsels)
}

fn progress(left_wm: Option<i64>, right_wm: Option<i64>) -> IngressProgressSnapshot {
    let mut map = BTreeMap::new();
    map.insert(
        "left".into(),
        IngressProgress::new(IngressState::Active, left_wm.map(EventTime::from_micros)),
    );
    map.insert(
        "right".into(),
        IngressProgress::new(IngressState::Active, right_wm.map(EventTime::from_micros)),
    );
    IngressProgressSnapshot::new(map)
}

async fn run_stream_join_with_prep(
    op: &mut StreamJoinOperator,
    dim: &Batch,
    quotes: &Batch,
    left_wm: Option<i64>,
    right_wm: Option<i64>,
    job: &StreamJobContext,
) -> (RecordBatch, crate::StreamJoinStatus) {
    let budget = EdgeBudget::new(1_000_000, 64 << 20).unwrap();
    let mut collector = EdgeCollector::new(op.output_ports().to_vec());
    let right_ctx =
        StreamOperatorContext::with_ingress_progress(job, "join", None, progress(None, None))
            .with_output_budget(budget);
    op.process_data("right", dim.clone(), &right_ctx, &mut collector)
        .await
        .unwrap();

    let plan = op.ingress_plan("left").unwrap();
    let (sender, prep) = Preparation::join_stream_channel();
    let Sender::JoinStream(tx) = sender else {
        unreachable!()
    };
    let left_ctx = StreamOperatorContext::with_ingress_progress(
        job,
        "join",
        None,
        progress(left_wm, right_wm),
    )
    .with_output_budget(budget)
    .with_ingress_preparation(Some(&prep));
    tokio::try_join!(
        plan.prepare_stream(quotes, &tx),
        op.process_data("left", quotes.clone(), &left_ctx, &mut collector),
    )
    .unwrap();
    let emitted = collector.drain("output");
    let schema = op.output_ports()[0].schema().unwrap().clone();
    let mut recs = Vec::new();
    for msg in emitted {
        if let Some(batch) = msg.as_data() {
            recs.extend_from_slice(batch.table_payload().unwrap().batches());
        }
    }
    let combined = if recs.is_empty() {
        RecordBatch::new_empty(schema)
    } else {
        concat_batches(&schema, &recs).unwrap()
    };
    (combined, op.status())
}

fn col_bits(batch: &RecordBatch) -> (Vec<u64>, Vec<Option<u64>>) {
    let seq = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .values()
        .to_vec();
    let val = batch
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let bits = (0..val.len())
        .map(|i| (!val.is_null(i)).then(|| val.value(i).to_bits()))
        .collect();
    (seq, bits)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_dimension_join_matches_standard_for_periodic_and_random_keys() {
    let entities = 64;
    let rows = 70_016;
    let span = u64::try_from((rows / entities + 2) * 1_000_000).unwrap();
    let limits = JoinStateLimits::new(rows as u64 + 128, 1 << 30, rows as u64 + 128).unwrap();
    let dim = dim_batch(entities, false);
    for periodic in [true, false] {
        let quotes = quotes_batch(rows, entities, periodic, false);
        let job_fast = job_with_morsels(4);
        let mut fast = build_dim_operator(span, limits, true);
        let (fast_rec, fast_status) = run_stream_join_with_prep(
            &mut fast,
            &dim,
            &quotes,
            Some(0),
            Some(i64::try_from(span).unwrap()),
            &job_fast,
        )
        .await;

        // Reference without HotProjection forces standard RunCore + CleanMicros admission.
        let job_ref = job_with_morsels(1);
        let mut standard = build_dim_operator(span, limits, false);
        let (ref_rec, ref_status) = run_stream_join_with_prep(
            &mut standard,
            &dim,
            &quotes,
            Some(0),
            Some(i64::try_from(span).unwrap()),
            &job_ref,
        )
        .await;
        assert_eq!(fast_rec.num_rows(), rows);
        assert_eq!(ref_rec.num_rows(), rows);
        assert_eq!(
            fast_status.emitted_match_rows,
            ref_status.emitted_match_rows
        );
        assert_eq!(fast_status.left.retained_rows, 0);
        assert_eq!(fast_status.right.retained_rows, entities as u64);

        let (fast_seq, fast_val) = col_bits(&fast_rec);
        let ref_seq = ref_rec
            .column_by_name("left__sequence")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values()
            .to_vec();
        let ref_p = ref_rec
            .column_by_name("left__price")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .values();
        let ref_f = ref_rec
            .column_by_name("right__factor")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .values();
        let expected_val: Vec<Option<u64>> = ref_p
            .iter()
            .zip(ref_f)
            .map(|(&p, &f)| Some((p * f).to_bits()))
            .collect();
        assert_eq!(fast_seq, ref_seq);
        assert_eq!(fast_val, expected_val);
        job_fast
            .morsel_owner()
            .unwrap()
            .close_and_drain()
            .await
            .unwrap();
        job_ref
            .morsel_owner()
            .unwrap()
            .close_and_drain()
            .await
            .unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parallel_dimension_join_fallbacks_preserve_drained_join_stream_without_hanging() {
    let entities = 8;
    let rows = 65_600;
    let span = u64::try_from((rows / entities + 2) * 1_000_000).unwrap();
    let limits = JoinStateLimits::new(rows as u64 + 128, 1 << 30, rows as u64 + 128).unwrap();
    let job = job_with_morsels(2);

    // 1. Missing key triggers fallback AFTER draining JoinStream CleanMicros.
    let mut op_miss = build_dim_operator(span, limits, true);
    let (rec_miss, status_miss) = tokio::time::timeout(
        Duration::from_secs(5),
        run_stream_join_with_prep(
            &mut op_miss,
            &dim_batch(entities, false),
            &quotes_batch(rows, entities, true, true),
            Some(0),
            Some(i64::try_from(span).unwrap()),
            &job,
        ),
    )
    .await
    .expect("missing-key fallback must not deadlock");
    assert_eq!(rec_miss.num_rows(), rows - 1);
    assert_eq!(status_miss.emitted_match_rows, (rows - 1) as u64);

    // 2. Late rows trigger fallback AFTER draining JoinStream CleanMicros.
    let mut op_late = build_dim_operator(span, limits, true);
    let (rec_late, status_late) = tokio::time::timeout(
        Duration::from_secs(5),
        run_stream_join_with_prep(
            &mut op_late,
            &dim_batch(entities, false),
            &quotes_batch(rows, entities, true, false),
            Some(10_000_000),
            Some(i64::try_from(span).unwrap()),
            &job,
        ),
    )
    .await
    .expect("late-row fallback must not deadlock");
    assert!(status_late.left.late_rows > 0);
    assert_eq!(
        rec_late.num_rows() as u64 + status_late.left.late_rows,
        rows as u64
    );

    // 3. Retained rows (right watermark = None) trigger fallback cleanly.
    let mut op_retain = build_dim_operator(span, limits, true);
    let (rec_retain, status_retain) = tokio::time::timeout(
        Duration::from_secs(5),
        run_stream_join_with_prep(
            &mut op_retain,
            &dim_batch(entities, false),
            &quotes_batch(rows, entities, true, false),
            Some(0),
            None,
            &job,
        ),
    )
    .await
    .expect("retained-row fallback must not deadlock");
    assert_eq!(rec_retain.num_rows(), rows);
    assert_eq!(status_retain.left.retained_rows, rows as u64);

    // 4. Right NaN factor triggers fallback cleanly.
    let mut op_nan = build_dim_operator(span, limits, true);
    let (rec_nan, _) = tokio::time::timeout(
        Duration::from_secs(5),
        run_stream_join_with_prep(
            &mut op_nan,
            &dim_batch(entities, true),
            &quotes_batch(rows, entities, true, false),
            Some(0),
            Some(i64::try_from(span).unwrap()),
            &job,
        ),
    )
    .await
    .expect("NaN-factor fallback must not deadlock");
    assert_eq!(rec_nan.num_rows(), rows);

    // 5. Sliced input record must own delivered sequence buffer (never pin parent).
    let oversized = quotes_batch(rows + 64, entities, true, false);
    let sliced_rec = oversized.table_payload().unwrap().batches()[0].slice(4, rows);
    let parent_seq_ptr = sliced_rec.column(1).to_data().buffers()[0].data_ptr();
    let sliced = Batch::table(vec![sliced_rec], BatchMetadata::default()).unwrap();
    let mut op_sliced = build_dim_operator(span, limits, true);
    let (rec_sliced, _) = run_stream_join_with_prep(
        &mut op_sliced,
        &dim_batch(entities, false),
        &sliced,
        Some(0),
        Some(i64::try_from(span).unwrap()),
        &job,
    )
    .await;
    assert_eq!(rec_sliced.num_rows(), rows);
    assert_ne!(
        rec_sliced.column(0).to_data().buffers()[0].data_ptr(),
        parent_seq_ptr
    );
    job.morsel_owner().unwrap().close_and_drain().await.unwrap();
}
