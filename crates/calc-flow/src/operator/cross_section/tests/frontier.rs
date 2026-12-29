use super::*;
use crate::EdgeCollector;

fn frontier_record(times: Vec<i64>) -> RecordBatch {
    let rows = times.len();
    RecordBatch::try_new(
        Arc::new(input_schema()),
        vec![
            Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")),
            Arc::new(StringArray::from(vec!["entity"; rows])),
            Arc::new(StringArray::from(vec!["industry"; rows])),
            Arc::new(UInt64Array::from(vec![1; rows])),
            Arc::new(Float64Array::from(vec![7.0; rows])),
        ],
    )
    .unwrap()
}

async fn feed_frontier_record(
    operator: &mut CrossSectionOperator,
    times: Vec<i64>,
    context: &StreamOperatorContext<'_>,
    output: &mut EdgeCollector,
) {
    operator
        .process_data("input", mean_batch(frontier_record(times)), context, output)
        .await
        .unwrap();
    assert!(operator.state.pending_columnar.is_empty());
}

#[tokio::test]
async fn nonclosing_watermarks_probe_only_the_frontier_endpoints() {
    const GROUPS: usize = 16_384;
    const TICKS: i64 = 32;
    let mut operator =
        CrossSectionOperator::new("features", Arc::new(input_schema()), valid_spec()).unwrap();
    let job = mean_job();
    let context = StreamOperatorContext::new(&job, "features", None);
    let mut output = EdgeCollector::new(operator.output_ports().to_vec());
    let times = 100..100 + i64::try_from(GROUPS).unwrap();
    feed_frontier_record(
        &mut operator,
        times.clone().rev().collect(),
        &context,
        &mut output,
    )
    .await;
    assert_eq!(operator.state.groups.len(), GROUPS);
    let before = operator.checkpoint(Epoch::new(1).unwrap()).unwrap();

    GROUP_FINALITY_PROBES.set(0);
    for tick in 0..TICKS {
        operator
            .on_watermark(EventTime::from_micros(tick), &context, &mut output)
            .await
            .unwrap();
        assert!(output.drain("output").is_empty());
    }
    let probes = GROUP_FINALITY_PROBES.replace(0);
    let after = operator.checkpoint(Epoch::new(2).unwrap()).unwrap();
    assert_eq!(after.segments.len(), 1);
    assert!(after.segments.values().eq(before.segments.values()));
    assert_eq!(after.inline_metadata["next_output_sequence"], 0);

    StreamOperator::reset(&mut operator).unwrap();
    StreamOperator::restore(&mut operator, &after).unwrap();
    let last = EventTime::from_micros(TICKS - 1);
    assert_eq!(operator.state.last_input_watermark, Some(last));
    let context = StreamOperatorContext::new(&job, "features", Some(last));
    operator.on_end(&context, &mut output).await.unwrap();
    let messages = output.drain("output");
    let [message] = messages.as_slice() else {
        panic!("expected one final message");
    };
    let batch = message.as_data().unwrap();
    let canonical = frontier_record(times.collect());
    let mut columns = canonical.columns().to_vec();
    columns.push(Arc::new(Float64Array::from(vec![1.0; GROUPS])));
    let expected = RecordBatch::try_new(operator.output_schema().clone(), columns).unwrap();
    assert_eq!(batch.metadata().sequence(), 0);
    assert_eq!(batch.table_payload().unwrap().batches(), &[expected]);

    assert!(
        probes <= usize::try_from(2 * TICKS).unwrap(),
        "{probes} group finality probes for {TICKS} nonclosing watermarks"
    );
}

#[tokio::test]
async fn overflowing_last_group_rejects_watermarks_without_removing_any_rows() {
    for (grouping, times, reason) in [
        (
            CrossSectionGroupingSpec::ExactTime,
            vec![100, i64::MAX],
            "finality coordinate overflowed",
        ),
        (
            CrossSectionGroupingSpec::FixedBucket { width_micros: 1 },
            vec![100, i64::MAX],
            "bucket end overflowed",
        ),
        // An earlier finality error takes precedence over the tail's bucket error.
        (
            CrossSectionGroupingSpec::FixedBucket { width_micros: 1 },
            vec![100, i64::MAX - 1, i64::MAX],
            "finality coordinate overflowed",
        ),
    ] {
        let mut spec = valid_spec();
        spec.grouping = grouping;
        spec.allowed_lateness_micros = 1;
        let mut operator =
            CrossSectionOperator::new("features", Arc::new(input_schema()), spec).unwrap();
        let job = mean_job();
        let context = StreamOperatorContext::new(&job, "features", None);
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        let groups = times.len();
        feed_frontier_record(&mut operator, times, &context, &mut output).await;
        let charge = operator.state.charge;
        for tick in [99, 102] {
            let error = operator
                .on_watermark(EventTime::from_micros(tick), &context, &mut output)
                .await
                .unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
            assert!(output.drain("output").is_empty());
            assert_eq!(operator.state.groups.len(), groups);
            assert_eq!(operator.state.identity_groups.len(), groups);
            assert_eq!(operator.state.charge.rows, charge.rows);
            assert_eq!(operator.state.charge.bytes, charge.bytes);
            assert!(operator.state.last_input_watermark.is_none());
        }
    }
}

#[tokio::test]
async fn closing_one_group_checks_only_the_prefix_and_tail() {
    let mut operator =
        CrossSectionOperator::new("features", Arc::new(input_schema()), valid_spec()).unwrap();
    let job = mean_job();
    let context = StreamOperatorContext::new(&job, "features", None);
    let mut output = EdgeCollector::new(operator.output_ports().to_vec());
    feed_frontier_record(
        &mut operator,
        (100..356).rev().collect(),
        &context,
        &mut output,
    )
    .await;
    GROUP_FINALITY_PROBES.set(0);
    let closed = operator.take_closing_groups(100, "features").unwrap();
    let probes = GROUP_FINALITY_PROBES.replace(0);
    assert_eq!(closed.len(), 1);
    assert_eq!(operator.state.groups.len(), 255);
    assert!(probes <= 3, "finality probes = {probes}");
}
