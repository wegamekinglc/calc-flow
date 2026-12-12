use std::time::{Duration, Instant};

use futures_util::StreamExt;
use mysql_async::{
    BinlogStream, BinlogStreamRequest, Conn, Opts, Row,
    binlog::{
        events::{Event, EventData, RowsEventData},
        row::BinlogRow,
    },
    prelude::Queryable,
};
use serde_json::{Value, json};
use tokio::time::timeout;

mod bounded;
mod measure;
mod verify;

type Outcome<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
type Position = (String, u64);
type Image = (u64, String);
type Change = (Option<Image>, Option<Image>);

const TABLE: &[u8] = b"calc_flow_binlog_driver_probe";
const IDLE_CHECK: Duration = Duration::from_millis(400);
const OPERATION_LIMIT: Duration = Duration::from_secs(4);

fn require(condition: bool, message: &'static str) -> Outcome<()> {
    condition.then_some(()).ok_or_else(|| message.into())
}

async fn cut(conn: &mut Conn) -> Outcome<Position> {
    let row: Row = conn
        .query_first("SHOW BINARY LOG STATUS")
        .await?
        .ok_or("binary log is inactive")?;
    let file = row
        .get_opt("File")
        .ok_or("binary log file name missing")??;
    let position = row
        .get_opt("Position")
        .ok_or("binary log position missing")??;
    Ok((file, position))
}

fn cut_advances_in_same_file(previous: &Position, next: &Position) -> bool {
    previous.0 == next.0 && previous.1 < next.1
}

async fn stream(opts: &Opts, (filename, position): &Position) -> Outcome<BinlogStream> {
    // The disposable server has no other replicas. Each replay owns one connection.
    let request = BinlogStreamRequest::new(62337)
        .with_filename(filename.as_bytes())
        .with_pos(*position);
    Ok(Conn::new(opts.clone())
        .await?
        .get_binlog_stream(request)
        .await?)
}

async fn next_event(stream: &mut BinlogStream) -> Outcome<Event> {
    Ok(stream
        .next()
        .await
        .ok_or("binlog ended before the expected event")??)
}

fn decode_image(image: BinlogRow) -> Outcome<Image> {
    Ok(mysql_async::from_row_opt(Row::try_from(image)?)?)
}

fn changes(stream: &BinlogStream, rows: &RowsEventData<'_>, name: &[u8]) -> Outcome<Vec<Change>> {
    let table = stream.get_tme(rows.table_id()).ok_or("missing table map")?;
    require(
        table.table_name_raw() == name,
        "unexpected table in isolated fixture",
    )?;
    let complete_images = [rows.columns_before_image(), rows.columns_after_image()]
        .into_iter()
        .flatten()
        .all(|columns| columns.all());
    require(complete_images, "incomplete row image")?;
    rows.rows(table)
        .map(|row| {
            let (before, after) = row?;
            Ok((
                before.map(decode_image).transpose()?,
                after.map(decode_image).transpose()?,
            ))
        })
        .collect()
}

#[derive(Default)]
struct Commit {
    end: u64,
    rows: Vec<Change>,
    compression: Option<Compression>,
}

#[derive(PartialEq, Eq, Debug)]
struct Compression {
    end: u64,
    frame_bytes: u32,
    decoded_bytes: u64,
}

async fn collect_commit(stream: &mut BinlogStream, name: &[u8]) -> Outcome<Commit> {
    let mut commit = Commit::default();
    loop {
        let event = next_event(stream).await?;
        match event.read_data()? {
            Some(EventData::RowsEvent(rows)) => commit.rows.extend(changes(stream, &rows, name)?),
            Some(EventData::TransactionPayloadEvent(payload)) => {
                commit.compression = Some(Compression {
                    end: u64::from(event.header().log_pos()),
                    frame_bytes: event.header().event_size(),
                    decoded_bytes: payload.uncompressed_size(),
                });
            }
            Some(EventData::XidEvent(_)) => {
                commit.end = commit
                    .compression
                    .as_ref()
                    .map_or(u64::from(event.header().log_pos()), |payload| payload.end);
                return Ok(commit);
            }
            _ => {}
        }
    }
}

async fn read_commit(opts: &Opts, from: &Position) -> Outcome<(Commit, u128)> {
    read_commit_for_table(opts, from, TABLE).await
}

async fn read_commit_for_table(
    opts: &Opts,
    from: &Position,
    name: &[u8],
) -> Outcome<(Commit, u128)> {
    let start = Instant::now();
    let mut reader = stream(opts, from).await?;
    let commit = collect_commit(&mut reader, name).await?;
    let elapsed_ns = start.elapsed().as_nanos();
    reader.close().await?;
    Ok((commit, elapsed_ns))
}

async fn preflight(writer: &mut Conn) -> Outcome<String> {
    let server = writer
        .query_first("SELECT VERSION()")
        .await?
        .ok_or("missing server version")?;
    let settings = writer.query_first::<(u8, String, String, String, u8), _>(
        "SELECT @@log_bin, @@binlog_format, @@binlog_row_image, @@binlog_row_metadata, @@GLOBAL.binlog_transaction_compression",
    ).await?;
    require(
        settings == Some((1, "ROW".into(), "FULL".into(), "FULL".into(), 0)),
        "fixture server requires log_bin, ROW, FULL row images and metadata, compression globally OFF",
    )?;
    writer
        .query_drop("SET SESSION binlog_transaction_compression = OFF")
        .await?;
    Ok(server)
}

async fn run(opts: &Opts, writer: &mut Conn) -> Outcome<Value> {
    let server = preflight(writer).await?;
    // Refuse a collision. Cleanup owns only tables successfully created here.
    writer.query_drop(
        "CREATE TABLE calc_flow_binlog_driver_probe (id BIGINT UNSIGNED PRIMARY KEY, payload TEXT NOT NULL) ENGINE=InnoDB",
    ).await?;
    let result: Outcome<Value> = async {
        let proof = verify::run(opts, writer).await?;
        let performance = measure::run(opts, writer).await?;
        Ok(json!({"server": server, "driver_checks": proof, "profiles": performance}))
    }
    .await;
    let cleanup = writer
        .query_drop("DROP TABLE calc_flow_binlog_driver_probe")
        .await;
    let result = result?;
    cleanup?;
    Ok(result)
}

fn disposable_options() -> Outcome<Opts> {
    let url = std::env::var("CALC_FLOW_MYSQL_BINLOG_TEST_URL")?;
    let opts = Opts::from_url(&url)?;
    require(
        opts.ip_or_hostname() == "127.0.0.1"
            && opts.db_name() == Some("calcflow")
            && !opts.prefer_socket()
            && opts.socket().is_none(),
        "use a disposable calcflow database over IPv4 loopback TCP (prefer_socket=false)",
    )?;
    Ok(opts)
}

async fn execute(opts: &Opts) -> Outcome<Value> {
    let mut writer = timeout(OPERATION_LIMIT, Conn::new(opts.clone())).await??;
    let result = timeout(Duration::from_secs(90), run(opts, &mut writer)).await??;
    writer.disconnect().await?;
    Ok(result)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Outcome<()> {
    let options = disposable_options()?;
    // The benchmark flag selects a fixed diagnostic. Settings use explicit environment variables.
    let mode = std::env::args().nth(1); // nosemgrep: args
    let result = if let Some(measurement) = bounded_mode(mode.as_deref()) {
        let ca = std::env::var_os("CALC_FLOW_MYSQL_BINLOG_CA")
            .ok_or("set CALC_FLOW_MYSQL_BINLOG_CA to the fixture CA")?;
        bounded::execute(&options, std::path::Path::new(&ca), measurement).await?
    } else {
        execute(&options).await?
    };
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}

fn bounded_mode(mode: Option<&str>) -> Option<bounded::Measurement> {
    match mode {
        Some("--bounded") => Some(bounded::Measurement::Raw),
        Some("--bounded-zstd") => Some(bounded::Measurement::Zstd),
        Some("--bounded-changes") => Some(bounded::Measurement::Changes),
        _ => None,
    }
}
