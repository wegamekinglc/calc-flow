//! Measures finite `ClickHouse` collection and writes results for independent verification.

use std::fs::File;
use std::path::Path;
use std::time::Instant;

use arrow::ipc::writer::FileWriter;
use calc_flow::{
    Batch, ConnectorRegistry, ExecutionOptions, ProjectSpec, ProviderRegistry, UdfRegistry,
    compile_batch_connector_project,
};
use calc_flow_connectors::register_clickhouse_connectors;
use serde_json::json;

type BenchResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn project(table: &str) -> serde_json::Result<ProjectSpec> {
    serde_json::from_value(json!({
        "format_version": 3,
        "id": "clickhouse-finite-benchmark",
        "name": "clickhouse-finite-benchmark",
        "runtime": {"mode": "batch", "options": {"max_rows": 16384}},
        "graph": {
            "name": "clickhouse-finite-benchmark",
            "nodes": [{
                "id": "selected",
                "operator": {
                    "kind": "expression",
                    "select": ["id", "price"],
                    "filter": "id >= 8192 AND id < 12288 AND quantity > 2"
                },
            }],
        },
        "sources": [{
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "clickhouse", "version": "2.0.0"},
            "secrets": {"url": {"resolver": "environment", "key": "CALC_FLOW_CH_BATCH_BENCH_URL"}},
            "options": {
                "table": table,
                "append_only": true,
                "cursor_column": "seq",
                "tie_breaker_column": "id",
                "tie_breaker_unique": true,
                "max_batch_rows": 1024
            },
            "schema": [
                {"name": "seq", "data_type": "uint64", "nullable": false},
                {"name": "id", "data_type": "uint64", "nullable": false},
                {"name": "quantity", "data_type": "int32", "nullable": true},
                {"name": "price", "data_type": "float64", "nullable": false},
                {"name": "payload", "data_type": "string", "nullable": false},
            ],
        }],
    }))
}

async fn collect(table: &str) -> BenchResult<Batch> {
    let mut registry = ConnectorRegistry::new();
    register_clickhouse_connectors(&mut registry)?;
    let plan = compile_batch_connector_project(
        &project(table)?,
        &ProviderRegistry::default(),
        &UdfRegistry::default().snapshot(),
        &registry.snapshot(),
    )?;
    Ok(plan.collect(ExecutionOptions::default()).await?)
}

fn write_arrow(batch: &Batch, output: &Path) -> BenchResult<()> {
    let payload = batch.table_payload()?;
    let mut writer = FileWriter::try_new(File::create_new(output)?, payload.schema())?;
    for record in payload.batches() {
        writer.write(record)?;
    }
    writer.finish()?;
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> BenchResult<()> {
    // Both arguments select local benchmark inputs and outputs.
    let args = std::env::args().skip(1).collect::<Vec<_>>(); // nosemgrep: args
    let [table, output] = args.as_slice() else {
        return Err("expected <fixture-table> <output-file>".into());
    };
    let started = Instant::now();
    let result = collect(table).await?;
    let collect_seconds = started.elapsed().as_secs_f64();
    write_arrow(&result, Path::new(output))?;
    println!(
        "{}",
        json!({"collect_seconds": collect_seconds, "rows": result.num_rows()})
    );
    Ok(())
}
