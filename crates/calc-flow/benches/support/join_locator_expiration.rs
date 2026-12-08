//! Fixed paired Join handler workloads with Arrow and native checkpoint verification.
//!
//! `--locator-expiration CASE [--samples N | --check]` writes one JSON object.
//! Use `--check` separately to inspect the checkpoint indexes on both sides of
//! the handler call. Sample timings exclude setup, checkpoints and verification.

use std::io::Cursor;
use std::sync::Arc;
use std::time::{Duration, Instant};

use calc_flow::{
    Batch, BatchMetadata, EdgeCollector, Epoch, EventTime, JoinStateLimits, JoinTimeBounds,
    OperatorMetadata, StreamJoinOperator, StreamJoinSpec, StreamJoinStatus, StreamOperator,
};
use datafusion::arrow::array::{
    AsArray, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array,
};
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::{
    DataType, Field, Int64Type, Schema, SchemaRef, TimeUnit, TimestampMicrosecondType, UInt8Type,
    UInt64Type,
};
use datafusion::arrow::ipc::{reader::FileReader, writer::StreamWriter};
use datafusion::arrow::record_batch::RecordBatch;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    BASE_TS, ROWS, SECOND, feed, job, make_batch, new_operator, unique_keys, watermark_ctx,
};

const RESIDENT_ROWS: usize = 65_536;
const GROUP_ROWS: usize = 64;
const CUT: usize = 49_152;
const BELOW_THRESHOLD_SHIFT: usize = 4096;
const FIRST_TIME: i64 = -32_768;

struct Position {
    admitted: usize,
    expired: usize,
    reclaimed: usize,
    watermark: Option<i64>,
}

impl Position {
    fn retained(&self) -> usize {
        self.admitted - self.expired
    }

    fn head(&self) -> usize {
        self.expired - self.reclaimed
    }
}

enum Handler {
    Progress(i64),
    Admit(Batch),
}

struct Fixture {
    operator: fn() -> StreamJoinOperator,
    resident: Batch,
    handler: Handler,
    probe: Batch,
    expected: RecordBatch,
    before: Position,
    after: Position,
}

fn table(record: RecordBatch) -> Batch {
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

fn first_record(batch: &Batch) -> &RecordBatch {
    &batch.table_payload().unwrap().batches()[0]
}

fn quote_schema() -> SchemaRef {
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

fn quote_operator() -> StreamJoinOperator {
    let spec = StreamJoinSpec::inner(
        ["symbol"],
        ["symbol"],
        "event_time",
        "event_time",
        JoinTimeBounds::new(Duration::ZERO, Duration::ZERO).unwrap(),
        JoinStateLimits::new(
            4 * RESIDENT_ROWS as u64,
            256 << 20,
            2 * RESIDENT_ROWS as u64,
        )
        .unwrap(),
    )
    .unwrap()
    .with_prefixes("left", "right")
    .unwrap();
    StreamJoinOperator::new("match", quote_schema(), quote_schema(), spec).unwrap()
}

fn time(offset: usize) -> i64 {
    FIRST_TIME + i64::try_from(offset).unwrap()
}

#[derive(Clone, Copy)]
struct Quote {
    id: usize,
    time: i64,
}

fn quotes(rows: &[Quote], probe: bool) -> RecordBatch {
    let sequence_offset = if probe { 1_000_000 } else { 0 };
    let price_offset = if probe { 100.0 } else { 10.0 };
    RecordBatch::try_new(
        quote_schema(),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from_iter_values(rows.iter().map(|row| row.time))
                    .with_timezone("UTC"),
            ),
            Arc::new(UInt64Array::from_iter_values(
                rows.iter().map(|row| (row.id + sequence_offset) as u64),
            )),
            Arc::new(StringArray::from_iter_values(
                rows.iter()
                    .map(|row| format!("S{:04}", row.id / GROUP_ROWS)),
            )),
            Arc::new(Float64Array::from_iter_values(rows.iter().map(|row| {
                f64::from(u32::try_from(row.id % 1000).unwrap()) + price_offset
            }))),
        ],
    )
    .unwrap()
}

fn expected_matches(left: &RecordBatch, right: &RecordBatch) -> RecordBatch {
    let fields = [("left", left), ("right", right)]
        .into_iter()
        .flat_map(|(prefix, record)| {
            record.schema_ref().fields().iter().map(move |field| {
                field
                    .as_ref()
                    .clone()
                    .with_name(format!("{prefix}__{}", field.name()))
            })
        })
        .collect::<Vec<_>>();
    RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        left.columns()
            .iter()
            .chain(right.columns())
            .cloned()
            .collect(),
    )
    .unwrap()
}

fn threshold(shift: usize) -> Fixture {
    let rows = (0..RESIDENT_ROWS)
        .map(|id| Quote {
            id,
            time: time(id + shift),
        })
        .collect::<Vec<_>>();
    let probe = quotes(&rows, true);
    let resident = quotes(&rows, false);
    let expired = CUT - shift;
    let live = RESIDENT_ROWS - expired;
    Fixture {
        operator: quote_operator,
        expected: expected_matches(&resident.slice(expired, live), &probe.slice(expired, live)),
        resident: table(resident),
        handler: Handler::Progress(time(CUT)),
        probe: table(probe),
        before: Position {
            admitted: RESIDENT_ROWS,
            expired: expired - 1,
            reclaimed: 0,
            watermark: Some(time(CUT - 1)),
        },
        after: Position {
            admitted: RESIDENT_ROWS,
            expired,
            reclaimed: if shift == 0 { expired } else { 0 },
            watermark: Some(time(CUT)),
        },
    }
}

fn whole_side() -> Fixture {
    let keys = unique_keys("L", ROWS);
    let watermark = BASE_TS + 61 * SECOND;
    let input = make_batch(&keys, BASE_TS);
    let empty = first_record(&input).slice(0, 0);
    Fixture {
        operator: new_operator,
        resident: input.clone(),
        handler: Handler::Progress(watermark),
        probe: input,
        expected: expected_matches(&empty, &empty),
        before: Position {
            admitted: ROWS,
            expired: 0,
            reclaimed: 0,
            watermark: None,
        },
        after: Position {
            admitted: ROWS,
            expired: ROWS,
            reclaimed: ROWS,
            watermark: Some(watermark),
        },
    }
}

fn admission(unordered: bool) -> Fixture {
    let mut resident = (0..RESIDENT_ROWS)
        .map(|id| Quote {
            id,
            time: time(2 * id),
        })
        .collect::<Vec<_>>();
    let mut incoming = (0..RESIDENT_ROWS)
        .map(|index| {
            let id = RESIDENT_ROWS + index;
            Quote {
                id,
                time: time(if unordered { 2 * index + 1 } else { 2 * id }),
            }
        })
        .collect::<Vec<_>>();
    if unordered {
        incoming.reverse();
    }
    let input = quotes(&resident, false);
    let measured = quotes(&incoming, false);
    resident.extend(incoming);
    resident.sort_unstable_by_key(|row| row.time);
    let probe = quotes(&resident, true);
    Fixture {
        operator: quote_operator,
        expected: expected_matches(&quotes(&resident, false), &probe),
        resident: table(input),
        handler: Handler::Admit(table(measured)),
        probe: table(probe),
        before: Position {
            admitted: RESIDENT_ROWS,
            expired: 0,
            reclaimed: 0,
            watermark: Some(time(0)),
        },
        after: Position {
            admitted: 2 * RESIDENT_ROWS,
            expired: 0,
            reclaimed: 0,
            watermark: Some(time(0)),
        },
    }
}

fn check_status(status: &StreamJoinStatus, expected: &Position) {
    assert_eq!(status.left.retained_rows, expected.retained() as u64);
    assert_eq!(status.left.evicted_rows, expected.expired as u64);
    assert_eq!(status.left.retained_bytes == 0, expected.retained() == 0);
    assert_eq!(status.right.retained_rows, 0);
    assert_eq!(status.right.retained_bytes, 0);
    assert_eq!(status.right.evicted_rows, 0);
    assert_eq!(
        status.right.watermark_micros,
        expected.watermark.map(EventTime::from_micros)
    );
    assert_eq!(status.emitted_match_rows, 0);
    assert_eq!(status.state_limit_failures, 0);
    assert_eq!(status.match_limit_failures, 0);
    for side in [&status.left, &status.right] {
        assert_eq!(side.late_rows, 0);
        assert_eq!(side.null_event_time_rows, 0);
        assert_eq!(side.null_key_rows, 0);
    }
}

fn ordered_matches(collector: &mut EdgeCollector, expected: &RecordBatch) -> RecordBatch {
    let messages = collector.drain("output");
    let batches = messages
        .iter()
        .flat_map(|message| {
            message
                .as_data()
                .unwrap()
                .table_payload()
                .unwrap()
                .batches()
        })
        .inspect(|record| assert_eq!(record.schema_ref(), expected.schema_ref()));
    let actual = concat_batches(expected.schema_ref(), batches).unwrap();
    assert_eq!(&actual, expected);
    actual
}

fn arrow_sha256(records: &[&RecordBatch]) -> String {
    let mut digest = Sha256::new();
    let mut buffer = Vec::new();
    for record in records {
        buffer.clear();
        let mut writer = StreamWriter::try_new(&mut buffer, record.schema_ref()).unwrap();
        writer.write(record).unwrap();
        digest.update(writer.into_inner().unwrap().as_slice());
    }
    hex::encode(digest.finalize())
}

fn times(record: &RecordBatch) -> impl Iterator<Item = i64> + '_ {
    let name = if record.schema_ref().field(0).name() == "event_time" {
        "event_time"
    } else {
        "ts"
    };
    record
        .column_by_name(name)
        .unwrap()
        .as_primitive::<TimestampMicrosecondType>()
        .values()
        .iter()
        .copied()
}

fn checkpoint_positions(
    operator: &mut StreamJoinOperator,
    epoch: Epoch,
    status: &StreamJoinStatus,
    expected: &Position,
    inputs: &[&Batch],
) -> Value {
    let snapshot = operator.checkpoint(epoch).unwrap();
    assert_eq!(snapshot.inline_metadata["layout_version"], 12);
    let control: Value = serde_json::from_slice(snapshot.segments["control"].bytes()).unwrap();
    let left = &control["sides"][0];
    assert_eq!(left["next_row_id"], expected.admitted);
    assert_eq!(left["expiration_head"], expected.head());
    assert_eq!(left["rows"], expected.retained());
    assert_eq!(left["bytes"], status.left.retained_bytes);

    let mut ordered = inputs
        .iter()
        .flat_map(|batch| times(first_record(batch)))
        .enumerate()
        .map(|(id, time)| (time, id as u64))
        .collect::<Vec<_>>();
    ordered.sort_unstable();
    let expected_rows = &ordered[expected.reclaimed..];
    let mut reader = FileReader::try_new(
        Cursor::new(snapshot.segments["left/expiration"].bytes()),
        None,
    )
    .unwrap();
    let index = reader.next().unwrap().unwrap();
    assert!(reader.next().is_none());
    let capacity = verify_index(&index, expected_rows, expected.head());
    if expected.reclaimed > 0 {
        assert_eq!(capacity, expected_rows.len());
    }
    json!({
        "logical_head": expected.head(),
        "physical_rows": index.num_rows(),
        "capacity": capacity,
        "first": expected_rows.first(),
        "last": expected_rows.last(),
        "sha256": arrow_sha256(&[&index]),
    })
}

fn verify_index(index: &RecordBatch, expected: &[(i64, u64)], head: usize) -> usize {
    let kinds = index.column(0).as_primitive::<UInt8Type>();
    let times = index.column(2).as_primitive::<Int64Type>();
    let ids = index.column(3).as_primitive::<UInt64Type>();
    let heads = index.column(6).as_primitive::<UInt64Type>();
    let capacities = index.column(7).as_primitive::<UInt64Type>();
    assert_eq!(index.num_rows(), expected.len());
    assert!(kinds.values().iter().all(|kind| *kind == 1));
    assert!(
        times
            .values()
            .iter()
            .copied()
            .zip(ids.values().iter().copied())
            .eq(expected.iter().copied())
    );
    assert!(heads.values().iter().all(|value| *value == head as u64));
    let capacity = capacities.values().first().copied().unwrap_or(0);
    assert!(capacity >= expected.len() as u64);
    assert!(capacities.values().iter().all(|value| *value == capacity));
    usize::try_from(capacity).unwrap()
}

async fn sample(fixture: &Fixture, check: bool) -> Value {
    let wall = Instant::now();
    let mut operator = (fixture.operator)();
    let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
    let job = job();
    feed(
        &mut operator,
        &job,
        &mut collector,
        "left",
        &fixture.resident,
    )
    .await;
    if let Some(watermark) = fixture.before.watermark {
        operator
            .on_ingress_progress("right", &watermark_ctx(&job, watermark))
            .await
            .unwrap();
    }
    let before = operator.status();
    check_status(&before, &fixture.before);
    assert!(collector.drain("output").is_empty());
    let witness_before = check.then(|| {
        checkpoint_positions(
            &mut operator,
            Epoch::INITIAL,
            &before,
            &fixture.before,
            &[&fixture.resident],
        )
    });

    let (seconds, inputs) = match &fixture.handler {
        Handler::Progress(watermark) => {
            let context = watermark_ctx(&job, *watermark);
            let start = Instant::now();
            let result = operator.on_ingress_progress("right", &context).await;
            let seconds = start.elapsed().as_secs_f64();
            result.unwrap();
            (seconds, vec![&fixture.resident])
        }
        Handler::Admit(batch) => {
            let context = watermark_ctx(&job, fixture.before.watermark.unwrap());
            let input = batch.clone();
            let start = Instant::now();
            let result = operator
                .process_data("left", input, &context, &mut collector)
                .await;
            let seconds = start.elapsed().as_secs_f64();
            result.unwrap();
            (seconds, vec![&fixture.resident, batch])
        }
    };
    let after = operator.status();
    check_status(&after, &fixture.after);
    assert_eq!(
        after.left.retained_bytes.cmp(&before.left.retained_bytes),
        fixture.after.retained().cmp(&fixture.before.retained())
    );
    assert!(collector.drain("output").is_empty());
    let witness_after = check.then(|| {
        checkpoint_positions(
            &mut operator,
            Epoch::INITIAL.next().unwrap(),
            &after,
            &fixture.after,
            &inputs,
        )
    });

    feed(&mut operator, &job, &mut collector, "right", &fixture.probe).await;
    let matched = ordered_matches(&mut collector, &fixture.expected);
    assert_eq!(
        operator.status().emitted_match_rows,
        matched.num_rows() as u64
    );
    let digest = arrow_sha256(&[&matched]);
    json!({
        "seconds": (!check).then_some(seconds),
        "wall_seconds": wall.elapsed().as_secs_f64(),
        "state_before": before,
        "state_after": after,
        "ordered_arrow_rows": matched.num_rows(),
        "ordered_arrow_sha256": digest,
        "index_before": witness_before,
        "index_after": witness_after,
    })
}

fn sample_options(options: &[String]) -> (usize, bool) {
    let (samples, check) = match options {
        [] => (1, false),
        [flag] if flag == "--check" => (1, true),
        [flag, count] if flag == "--samples" => (count.parse::<usize>().unwrap(), false),
        _ => panic!("usage: --locator-expiration CASE [--samples N | --check]"),
    };
    assert!((1..=20).contains(&samples));
    (samples, check)
}

fn fixture_for(name: &str) -> Fixture {
    match name {
        "threshold" => threshold(0),
        "below-threshold" => threshold(BELOW_THRESHOLD_SHIFT),
        "whole-side" => whole_side(),
        "admit-ordered" => admission(false),
        "admit-unordered" => admission(true),
        _ => panic!("unknown locator expiration case {name:?}"),
    }
}

pub(super) fn run(arguments: &[String]) {
    let wall = Instant::now();
    let [name, options @ ..] = arguments else {
        panic!("usage: --locator-expiration CASE [--samples N | --check]");
    };
    let (samples, check) = sample_options(options);
    let fixture = fixture_for(name);
    let mut records = vec![
        first_record(&fixture.resident),
        first_record(&fixture.probe),
    ];
    if let Handler::Admit(batch) = &fixture.handler {
        records.push(first_record(batch));
    }
    let fingerprint = arrow_sha256(&records);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let observations = (0..samples)
        .map(|_| runtime.block_on(sample(&fixture, check)))
        .collect::<Vec<_>>();
    println!(
        "{}",
        json!({
            "fixture": "join-locator-expiration-v1",
            "case": name,
            "threads": 1,
            "check_only": check,
            "workload_sha256": fingerprint,
            "wall_seconds": wall.elapsed().as_secs_f64(),
            "samples": observations,
        })
    );
}
