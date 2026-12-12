//! Runs matched row-group replay and sequential-scan controls for external verification.

use std::io::Write;
use std::path::{Path, PathBuf};

use calc_flow::{Batch, Cursor, JsonMap, SourceEvent, StreamSource};
use calc_flow_connectors::FileSource;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use serde_json::json;

type BenchResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn load_cut(path: &Path) -> BenchResult<Cursor> {
    let cut: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let order = serde_json::from_value(cut["order"].clone())?;
    let payload = serde_json::from_value(cut["payload"].clone())?;
    Ok(Cursor::unbound(order, payload)?)
}

fn source(input: &Path) -> BenchResult<FileSource> {
    let options = JsonMap::from([
        ("path".into(), json!(input)),
        ("format".into(), json!("parquet")),
        ("parquet_row_group_replay".into(), json!(true)),
        ("max_batch_rows".into(), json!(1024)),
        ("max_batch_bytes".into(), json!(8 * 1024 * 1024)),
    ]);
    Ok(FileSource::from_options(&options)?)
}

async fn save_cut(input: &Path, path: &Path) -> BenchResult<()> {
    let mut source = source(input)?;
    source.open(None).await?;
    let cursor = (advance(&mut source, CUT_ROWS).await?).ok_or("missing source cursor")?;
    source.close().await?;
    let bytes = serde_json::to_vec(&json!({
        "order": cursor.order(),
        "payload": cursor.payload(),
    }))?;
    std::fs::write(path, bytes)?;
    Ok(())
}

const CUT_ROWS: u64 = 57_344 + 1024;

async fn advance(source: &mut FileSource, rows: u64) -> BenchResult<Option<Cursor>> {
    while let Some(event) = source.next().await? {
        let SourceEvent::Data { cursor, .. } = event else {
            return Err("benchmark received a non-data event".into());
        };
        let current = cursor.payload()["row"].as_u64().ok_or("cursor row")?;
        if rows == current {
            return Ok(Some(cursor));
        }
        if current > rows {
            return Err("fixture cut must land on an emitted batch boundary".into());
        }
    }
    Ok(None)
}

async fn open(source: &mut FileSource, arm: &str, cut: Cursor) -> BenchResult<()> {
    match arm {
        "seek" => source.open(Some(cut)).await?,
        "linear" => {
            source.open(None).await?;
            let restored = advance(source, CUT_ROWS).await?;
            if restored.as_ref() != Some(&cut) {
                return Err("sequential scan reached a different checkpoint".into());
            }
        }
        _ => return Err("expected linear, seek, or prepare".into()),
    }
    Ok(())
}

struct Run {
    arm: String,
    input: PathBuf,
    cut: PathBuf,
    destination: PathBuf,
    first: PathBuf,
}

impl Run {
    fn parse(arguments: &[String]) -> BenchResult<Self> {
        let [arm, input, cut, destination, first] = arguments else {
            return Err("usage: stream_parquet_replay_benchmark <prepare|linear|seek> <input> <cut> <destination> <first>".into());
        };
        Ok(Self {
            arm: arm.clone(),
            input: input.into(),
            cut: cut.into(),
            destination: destination.into(),
            first: first.into(),
        })
    }

    async fn execute(&self) -> BenchResult<()> {
        if self.arm == "prepare" {
            return save_cut(&self.input, &self.cut).await;
        }
        let initial_reads = read_chars()?;
        let events = self.replay().await?;
        let summary = json!({
            "batches": events,
            "read_chars": read_chars()?.saturating_sub(initial_reads),
        });
        std::io::stdout().write_all(summary.to_string().as_bytes())?;
        Ok(())
    }

    async fn replay(&self) -> BenchResult<u64> {
        let mut source = source(&self.input)?;
        open(&mut source, &self.arm, load_cut(&self.cut)?).await?;
        let events = self.drain(&mut source).await?;
        source.close().await?;
        Ok(events)
    }

    async fn drain(&self, source: &mut FileSource) -> BenchResult<u64> {
        let mut writer = self.start_output(source).await?;
        let mut events = 1;
        while let Some(batch) = next_batch(source).await? {
            write_batch(&mut writer, &batch)?;
            events += 1;
        }
        writer.close()?;
        Ok(events)
    }

    async fn start_output(
        &self,
        source: &mut FileSource,
    ) -> BenchResult<ArrowWriter<std::fs::File>> {
        let first = next_batch(source)
            .await?
            .ok_or("fixture produced no suffix records")?;
        let mut writer = output_writer(&self.destination, &first)?;
        std::fs::write(&self.first, first.num_rows().to_string())?;
        write_batch(&mut writer, &first)?;
        Ok(writer)
    }
}

async fn next_batch(source: &mut FileSource) -> BenchResult<Option<Batch>> {
    match source.next().await? {
        Some(SourceEvent::Data { batch, .. }) => Ok(Some(batch)),
        Some(_) => Err("unexpected non-data event during replay".into()),
        None => Ok(None),
    }
}

fn output_writer(path: &Path, first: &Batch) -> BenchResult<ArrowWriter<std::fs::File>> {
    let properties = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::None)
        .build();
    Ok(ArrowWriter::try_new(
        std::fs::File::create(path)?,
        first.table_payload()?.schema().clone(),
        Some(properties),
    )?)
}

fn write_batch(writer: &mut ArrowWriter<std::fs::File>, batch: &Batch) -> BenchResult<()> {
    for record in batch.table_payload()?.batches() {
        writer.write(record)?;
    }
    Ok(())
}

fn read_chars() -> BenchResult<u64> {
    let counters = std::fs::read_to_string("/proc/self/io")?;
    Ok(counters
        .lines()
        .find_map(|line| line.strip_prefix("rchar: "))
        .ok_or("missing Linux process read counter")?
        .parse()?)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> BenchResult<()> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>(); // nosemgrep
    Run::parse(&arguments)?.execute().await
}
