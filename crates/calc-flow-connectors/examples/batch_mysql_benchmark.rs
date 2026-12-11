//! Measures finite `MySQL` collection and emits Arrow IPC for external verification.

use std::fs::File;
use std::path::PathBuf;
use std::time::Instant;

use arrow::ipc::writer::FileWriter;
use calc_flow::{
    Batch, ConnectorRegistry, ExecutionOptions, ProjectSpec, ProviderRegistry, UdfRegistry,
    compile_batch_connector_project,
};
use calc_flow_connectors::register_mysql_connectors;
use serde_json::json;

fn project() -> serde_json::Result<ProjectSpec> {
    serde_json::from_value(json!({
        "format_version": 3,
        "id": "mysql-finite-benchmark",
        "name": "mysql-finite-benchmark",
        "runtime": {"mode": "batch", "options": {"max_rows": 16384}},
        "graph": {
            "name": "mysql-finite-benchmark",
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
            "connector": {"provider": "calc-flow-connectors", "name": "mysql", "version": "1.0.0"},
            "secrets": {"url": {"resolver": "environment", "key": "CALC_FLOW_MYSQL_BENCH_URL"}},
            "options": {"table": "calc_flow_mysql_finite_benchmark", "max_batch_rows": 1024, "tls": false},
            "schema": [
                {"name": "id", "data_type": "uint64", "nullable": false},
                {"name": "quantity", "data_type": "int64", "nullable": true},
                {"name": "price", "data_type": "float64", "nullable": false},
                {"name": "payload", "data_type": "string", "nullable": false},
            ],
        }],
    }))
}

async fn collect() -> calc_flow::Result<Batch> {
    let mut registry = ConnectorRegistry::new();
    register_mysql_connectors(&mut registry)?;
    let project = project().expect("fixed benchmark project");
    let plan = compile_batch_connector_project(
        &project,
        &ProviderRegistry::default(),
        &UdfRegistry::default().snapshot(),
        &registry.snapshot(),
    )?;
    plan.collect(ExecutionOptions::default()).await
}

fn write_arrow(
    batch: &Batch,
    output: PathBuf,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let payload = batch.table_payload()?;
    let mut writer = FileWriter::try_new(File::create_new(output)?, payload.schema().as_ref())?;
    for record in payload.batches() {
        writer.write(record)?;
    }
    writer.finish()?;
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    // The only argument is a fresh result file in the observer's output directory.
    let output = std::env::args_os() // nosemgrep
        .nth(1)
        .map(PathBuf::from)
        .ok_or("missing result path")?;
    let started = Instant::now();
    let batch = collect().await?;
    let elapsed = started.elapsed().as_secs_f64();
    write_arrow(&batch, output)?;
    println!("{}", json!({"collect_seconds": elapsed}));
    Ok(())
}
