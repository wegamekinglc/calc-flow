//! Benchmark worker for the native `ClickHouse` snapshot response formats.

use std::fs::File;
use std::path::Path;

use arrow::ipc::writer::FileWriter;
use calc_flow::{Result, SecretHandle, SecretReference, SecretResolver, SourceEvent, StreamSource};
use calc_flow_connectors::clickhouse::ClickHouseSource;
use serde_json::{Value, json};

type WorkerResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct LoopbackEndpoint(String);

impl SecretResolver for LoopbackEndpoint {
    fn resolve(&self, _reference: &SecretReference) -> Result<SecretHandle> {
        Ok(SecretHandle::from_bytes(self.0.as_bytes()))
    }
}

fn source_options(format: &str, table: &str, with_decimal: bool) -> Value {
    let mut columns = vec![
        json!({"name":"seq","data_type":"uint64","nullable":false}),
        json!({"name":"id","data_type":"uint64","nullable":false}),
        json!({"name":"quantity","data_type":"int32","nullable":true}),
        json!({"name":"price","data_type":"float64","nullable":false}),
        json!({"name":"payload","data_type":"string","nullable":false}),
    ];
    if with_decimal {
        columns.push(json!({"name":"amount","data_type":"decimal128(38, 6)","nullable":true}));
    }
    json!({
        "mode": "snapshot",
        "read_format": format,
        "table": table,
        "cursor_column": "seq",
        "tie_breaker_column": "id",
        "tie_breaker_unique": true,
        "max_batch_rows": 4096,
        "max_batch_bytes": 16_777_216,
        "columns": columns
    })
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> WorkerResult<()> {
    // These arguments select a benchmark format, fixture table, and output path.
    let args = std::env::args().skip(1).collect::<Vec<_>>(); // nosemgrep: args
    let [format, table, output, profile] = args.as_slice() else {
        return Err("expected <read-format> <table> <output-directory> <scalar|decimal>".into());
    };
    let with_decimal = match profile.as_str() {
        "scalar" => false,
        "decimal" => true,
        _ => return Err("expected scalar or decimal profile".into()),
    };
    run(format, table, Path::new(output), with_decimal).await
}

async fn run(format: &str, table: &str, output: &Path, with_decimal: bool) -> WorkerResult<()> {
    let config = serde_json::from_value(source_options(format, table, with_decimal))?;
    let mut source = ClickHouseSource::from_options(&config)?;
    let endpoint = LoopbackEndpoint(std::env::var("CALC_FLOW_CLICKHOUSE_ARROW_BENCH_URL")?);
    source.open_with_secrets(None, &endpoint).await?;
    let (rows, pages) = drain(&mut source, &endpoint, output).await?;
    source.close().await?;
    println!("{}", json!({"rows":rows, "pages":pages}));
    Ok(())
}

async fn drain(
    source: &mut ClickHouseSource,
    endpoint: &LoopbackEndpoint,
    output: &Path,
) -> WorkerResult<(usize, usize)> {
    let first = next_page(source, endpoint)
        .await?
        .ok_or("snapshot was empty")?;
    let mut writer = first_page(&first, output)?;
    let counts = append_pages(source, endpoint, &mut writer, first.num_rows()).await?;
    writer.finish()?;
    Ok(counts)
}

fn first_page(batch: &calc_flow::Batch, output: &Path) -> WorkerResult<FileWriter<File>> {
    let mut writer = FileWriter::try_new(
        File::create(output.join("rows.arrow"))?,
        batch.table_payload()?.schema(),
    )?;
    write_page(&mut writer, batch)?;
    writer.get_mut().sync_data()?;
    std::fs::write(output.join("first-page"), b"ready\n")?;
    Ok(writer)
}

async fn next_page(
    source: &mut ClickHouseSource,
    endpoint: &LoopbackEndpoint,
) -> WorkerResult<Option<calc_flow::Batch>> {
    match source.next_with_secrets(endpoint).await? {
        Some(SourceEvent::Data { batch, .. }) => Ok(Some(batch)),
        Some(_) => Err("snapshot emitted an unexpected non-data event".into()),
        None => Ok(None),
    }
}

async fn append_pages(
    source: &mut ClickHouseSource,
    endpoint: &LoopbackEndpoint,
    writer: &mut FileWriter<File>,
    mut rows: usize,
) -> WorkerResult<(usize, usize)> {
    let mut pages = 1;
    while let Some(batch) = next_page(source, endpoint).await? {
        write_page(writer, &batch)?;
        rows += batch.num_rows();
        pages += 1;
    }
    Ok((rows, pages))
}

fn write_page(writer: &mut FileWriter<File>, batch: &calc_flow::Batch) -> WorkerResult<()> {
    for record in batch.table_payload()?.batches() {
        writer.write(record)?;
    }
    Ok(())
}
