//! Paired CrossSection watermark cases with Arrow and checkpoint oracles.
//!
//! Run `stream_cross_section_frontier CASE [--check]` for a JSON observation.
//! The timer covers only the calls to `on_watermark`.

use std::{io::Cursor, sync::Arc, time::Instant};

use calc_flow::{
    Batch, BatchMetadata, CROSS_SECTION_CONFIGURATION_VERSION, CROSS_SECTION_STATE_LAYOUT_VERSION,
    CancellationToken, CrossSectionGroupingSpec, CrossSectionOperator, CrossSectionOutputSpec,
    CrossSectionSpec, CrossSectionValuePolicy, EdgeCollector, Epoch, EventTime, JsonMap,
    LatePolicySpec, NullPlacement, OperatorMetadata, OperatorStateSnapshot, RankTieMethod,
    SortDirection, StateBudget, StreamJobContext, StreamOperator, StreamOperatorContext,
};
use datafusion::{
    arrow::{
        array::{Float64Array, Int64Array, TimestampMicrosecondArray},
        datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit},
        ipc::{reader::FileReader, writer::StreamWriter},
        record_batch::RecordBatch,
    },
    common::ScalarValue,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const NODE: &str = "cross_section";
const GROUPS: usize = 16_384;
const TICKS: i64 = 32;
const START: i64 = 100;

struct Case {
    groups: usize,
    watermarks: std::ops::Range<i64>,
    closed: usize,
}

fn case(name: &str) -> Case {
    let last = START + i64::try_from(GROUPS).unwrap() - 1;
    let (groups, watermarks, closed) = match name {
        "many-nonclosing" => (GROUPS, 0..TICKS, 0),
        "single-nonclosing" => (1, 0..TICKS, 0),
        "empty" => (0, 0..TICKS, 0),
        "close-first" => (GROUPS, START..START + 1, 1),
        "close-all" => (GROUPS, last..last + 1, GROUPS),
        _ => panic!("unknown CrossSection frontier case {name}"),
    };
    Case {
        groups,
        watermarks,
        closed,
    }
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(
            "time",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("entity", DataType::Int64, false),
        Field::new("partition", DataType::Int64, false),
        Field::new("sequence", DataType::Int64, false),
        Field::new("value", DataType::Float64, false),
    ]))
}

fn operator(schema: &SchemaRef) -> CrossSectionOperator {
    let spec = CrossSectionSpec {
        configuration_version: CROSS_SECTION_CONFIGURATION_VERSION,
        state_layout_version: CROSS_SECTION_STATE_LAYOUT_VERSION,
        event_time: "time".into(),
        entity_by: vec!["entity".into()],
        partition_by: vec!["partition".into()],
        sequence_by: vec!["sequence".into()],
        grouping: CrossSectionGroupingSpec::ExactTime,
        outputs: vec![CrossSectionOutputSpec::Rank {
            primitive_version: 1,
            input: "value".into(),
            output: "rank".into(),
            direction: SortDirection::Ascending,
            tie_method: RankTieMethod::Average,
            null_placement: NullPlacement::Exclude,
            min_samples: 1,
        }],
        allowed_lateness_micros: 0,
        late_policy: LatePolicySpec::Drop { metrics_version: 1 },
        value_policy: CrossSectionValuePolicy::NanExcludePreserveV1,
    };
    CrossSectionOperator::new(NODE, schema.clone(), spec).unwrap()
}

fn input(schema: &SchemaRef, times: impl Iterator<Item = i64>) -> RecordBatch {
    let times: Vec<i64> = times.collect();
    RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from_iter_values(times.iter().copied())
                    .with_timezone("UTC"),
            ),
            Arc::new(Int64Array::from_iter_values(times.iter().map(|t| t % 13))),
            Arc::new(Int64Array::from_iter_values(times.iter().map(|t| t % 11))),
            Arc::new(Int64Array::from_iter_values(times.iter().copied())),
            Arc::new(Float64Array::from_iter_values(
                times
                    .iter()
                    .map(|t| f64::from(i32::try_from(t % 17).unwrap())),
            )),
        ],
    )
    .unwrap()
}

fn assert_budget(operator: &mut CrossSectionOperator, fixture: &RecordBatch, rows: usize) -> u64 {
    if rows == 0 {
        operator
            .set_state_budget(StateBudget::new(1, 1).unwrap())
            .unwrap();
        return 0;
    }
    // The logical map allowance is fixed. All owned keys have fixed width.
    let per_row = 256
        + fixture
            .columns()
            .iter()
            .map(|column| ScalarValue::try_from_array(column, 0).unwrap().size())
            .sum::<usize>();
    let bytes = u64::try_from(rows * per_row).unwrap();
    let rows = u64::try_from(rows).unwrap();
    assert!(
        operator
            .set_state_budget(StateBudget::new(rows, bytes - 1).unwrap())
            .is_err()
    );
    operator
        .set_state_budget(StateBudget::new(rows, bytes).unwrap())
        .unwrap();
    bytes
}

fn verify_batch(output: &mut EdgeCollector, expected: &RecordBatch, sequence: u64) {
    let messages = output.drain("output");
    if expected.num_rows() == 0 {
        assert!(messages.is_empty());
        return;
    }
    let [message] = messages.as_slice() else {
        panic!("expected one complete CrossSection output");
    };
    let batch = message.as_data().unwrap();
    assert_eq!(batch.metadata().source(), NODE);
    assert_eq!(batch.metadata().sequence(), sequence);
    assert_eq!(
        batch.table_payload().unwrap().batches(),
        std::slice::from_ref(expected)
    );
}

fn verify_checkpoint(snapshot: &OperatorStateSnapshot, remaining: &RecordBatch) -> Option<String> {
    assert_eq!(
        snapshot.segments.len(),
        usize::from(remaining.num_rows() > 0)
    );
    snapshot.segments.values().next().map(|segment| {
        let mut reader = FileReader::try_new(Cursor::new(segment.bytes()), None).unwrap();
        let record = reader.next().unwrap().unwrap();
        assert!(reader.next().is_none());
        assert_eq!(record.columns().len(), remaining.columns().len() + 1);
        assert_eq!(&record.columns()[1..], remaining.columns());
        segment.sha256().to_owned()
    })
}

fn arrow_digest(record: &RecordBatch) -> String {
    let mut bytes = Vec::new();
    let mut writer = StreamWriter::try_new(&mut bytes, record.schema().as_ref()).unwrap();
    writer.write(record).unwrap();
    writer.finish().unwrap();
    drop(writer);
    hex::encode(Sha256::digest(bytes))
}

async fn observe(case: &Case, check: bool) -> Value {
    let job = StreamJobContext::new(
        1,
        "f".repeat(64),
        JsonMap::new(),
        None,
        CancellationToken::new(),
    );
    let schema = schema();
    let mut cross = operator(&schema);
    let mut output = EdgeCollector::new(cross.output_ports().to_vec());
    let times = START..START + i64::try_from(case.groups).unwrap();
    let reversed = input(&schema, times.clone().rev());
    let canonical = input(&schema, times);
    cross
        .process_data(
            "input",
            Batch::table(vec![reversed], BatchMetadata::default()).unwrap(),
            &StreamOperatorContext::new(&job, NODE, None),
            &mut output,
        )
        .await
        .unwrap();
    let before = assert_budget(&mut cross, &canonical, case.groups);
    assert!(output.drain("output").is_empty());

    let frontiers = case
        .watermarks
        .clone()
        .map(|micros| {
            let time = EventTime::from_micros(micros);
            (time, StreamOperatorContext::new(&job, NODE, Some(time)))
        })
        .collect::<Vec<_>>();
    let start = Instant::now();
    for (time, context) in &frontiers {
        cross
            .on_watermark(*time, context, &mut output)
            .await
            .unwrap();
    }
    let seconds = start.elapsed().as_secs_f64();

    let mut columns = canonical.columns().to_vec();
    columns.push(Arc::new(Float64Array::from(vec![1.0; case.groups])));
    let expected =
        RecordBatch::try_new(cross.output_ports()[0].schema().unwrap().clone(), columns).unwrap();
    verify_batch(&mut output, &expected.slice(0, case.closed), 0);
    let remaining = case.groups - case.closed;
    let after = assert_budget(&mut cross, &canonical, remaining);
    let snapshot = cross.checkpoint(Epoch::new(1).unwrap()).unwrap();
    let segment = verify_checkpoint(&snapshot, &canonical.slice(case.closed, remaining));
    let (last, context) = frontiers.last().unwrap();
    let sequence = u64::from(case.closed > 0);
    assert_eq!(
        snapshot.inline_metadata["last_input_watermark"],
        last.as_micros()
    );
    assert_eq!(snapshot.inline_metadata["next_output_sequence"], sequence);

    let mut restored = operator(&schema);
    restored.restore(&snapshot).unwrap();
    assert_eq!(assert_budget(&mut restored, &canonical, remaining), after);
    restored.on_end(context, &mut output).await.unwrap();
    verify_batch(
        &mut output,
        &expected.slice(case.closed, remaining),
        sequence,
    );
    assert!(
        restored
            .checkpoint(Epoch::new(2).unwrap())
            .unwrap()
            .segments
            .is_empty()
    );
    json!({
        "seconds": (!check).then_some(seconds),
        "last_watermark": last.as_micros(),
        "closed_groups": case.closed,
        "remaining_groups": remaining,
        "resident_bytes_before": before,
        "resident_bytes_after": after,
        "checkpoint_sha256": segment,
        "ordered_arrow_rows": expected.num_rows(),
        "ordered_arrow_sha256": arrow_digest(&expected),
    })
}

fn main() {
    // Arguments select a local benchmark case; they do not authorize access.
    let args = std::env::args().skip(1).collect::<Vec<_>>(); // nosemgrep: args
    let (name, check) = match args.as_slice() {
        [] => ("many-nonclosing", false),
        [flag] if flag == "--bench" => ("many-nonclosing", false),
        [name] => (name.as_str(), false),
        [name, flag] if flag == "--check" => (name.as_str(), true),
        _ => panic!("expected CASE or CASE --check"),
    };
    let case = case(name);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let observation = runtime.block_on(observe(&case, check));
    println!(
        "{}",
        json!({
            "fixture": "cross-section-frontier-v1",
            "case": name,
            "ticks": case.watermarks.end - case.watermarks.start,
            "check_only": check,
            "threads": runtime.metrics().num_workers(),
            "observation": observation,
        })
    );
}
