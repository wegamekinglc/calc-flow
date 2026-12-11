//! Measures one native `PostgreSQL` append sink over a bounded input.

use std::{collections::BTreeMap, sync::Arc, time::Instant};

use arrow::{
    array::{Int64Array, StringArray},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use calc_flow::{
    Batch, BatchMetadata, ConnectorSinkFactory, SecretHandle, SecretReference, StreamSink,
};
use calc_flow_connectors::postgresql::PostgresSinkFactory;
use serde_json::json;

const URL_ENV: &str = "CALC_FLOW_PG_BENCH_URL";

type BenchResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct BenchmarkEndpoint(String);

impl calc_flow::SecretResolver for BenchmarkEndpoint {
    fn resolve(&self, _reference: &SecretReference) -> calc_flow::Result<SecretHandle> {
        Ok(SecretHandle::from_bytes(self.0.as_bytes()))
    }
}

fn fixture(start: i64, end: i64) -> BenchResult<Batch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("label", DataType::Utf8, false),
        Field::new("quantity", DataType::Int64, true),
    ]));
    let ids = Int64Array::from_iter_values(start..end);
    let labels = StringArray::from_iter_values((start..end).map(|id| format!("row-{id:06}")));
    let quantities = (start..end)
        .map(|id| (id % 5 != 0).then_some(id % 13))
        .collect::<Int64Array>();
    let record = RecordBatch::try_new(
        schema,
        vec![Arc::new(ids), Arc::new(labels), Arc::new(quantities)],
    )?;
    Ok(Batch::table(
        vec![record],
        BatchMetadata::new("postgres-append-benchmark", 0, BTreeMap::new())?,
    )?)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> BenchResult<()> {
    let (table, rows, batch_rows, statement_rows) = arguments()?;
    let options = sink_options(&table, statement_rows);
    let endpoint = BenchmarkEndpoint(std::env::var(URL_ENV)?);
    let batch_span = i64::try_from(batch_rows)?;
    let batches = (0..rows)
        .step_by(batch_rows)
        .map(|start| fixture(start, start.saturating_add(batch_span).min(rows)))
        .collect::<BenchResult<Vec<_>>>()?;
    let mut sink = PostgresSinkFactory::new().open(&options, &endpoint).await?;
    let (first_commit, commits_seconds) = measure(sink.as_mut(), &batches).await?;
    let metrics = json!({
        "rows": rows,
        "committed_writes": batches.len(),
        "first_commit_seconds": first_commit,
        "commits_seconds": commits_seconds,
        "statement_rows": statement_rows,
    });
    println!("{metrics}");
    Ok(())
}

fn arguments() -> BenchResult<(String, i64, usize, usize)> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>(); // nosemgrep
    let [table, rows, batch_rows, statement_rows] = arguments.as_slice() else {
        return Err("usage: postgres_append_benchmark TABLE ROWS BATCH_ROWS STATEMENT_ROWS".into());
    };
    let rows: i64 = rows.parse()?;
    let batch_rows: usize = batch_rows.parse()?;
    let statement_rows: usize = statement_rows.parse()?;
    if rows <= 0 || batch_rows == 0 || statement_rows == 0 {
        return Err("row counts must be positive".into());
    }
    Ok((table.clone(), rows, batch_rows, statement_rows))
}

fn sink_options(table: &str, statement_rows: usize) -> calc_flow::JsonMap {
    let mut options = BTreeMap::from([
        ("table".into(), json!(table)),
        ("mode".into(), json!("append")),
        ("output".into(), json!("postgres-append-benchmark")),
        ("pipeline".into(), json!("postgres-append-benchmark")),
    ]);
    if statement_rows > 1 {
        options.insert("append_statement_rows".into(), json!(statement_rows));
    }
    options
}

async fn measure(sink: &mut dyn StreamSink, batches: &[Batch]) -> BenchResult<(Option<f64>, f64)> {
    sink.open().await?;
    let started = Instant::now();
    let mut first_commit = None;
    for batch in batches {
        sink.write(batch).await?;
        first_commit.get_or_insert_with(|| started.elapsed().as_secs_f64());
    }
    let commits_seconds = started.elapsed().as_secs_f64();
    sink.close().await?;
    Ok((first_commit, commits_seconds))
}
