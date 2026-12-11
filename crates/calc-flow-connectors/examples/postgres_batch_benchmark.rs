//! Measures a native `PostgreSQL` snapshot through the batch runtime.

use std::{io::Write, path::Path, sync::Arc, time::Instant};

use arrow::array::Int64Array;
use calc_flow::{
    Batch, ConnectorRegistry, EnvironmentSecretResolver, ExecutionOptions, ProjectSpec,
    ProviderRegistry, UdfRegistry, compile_batch_connector_project,
};
use calc_flow_connectors::postgresql::register_postgresql_connectors;
use serde_json::json;

type BenchResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn project(table: &str) -> BenchResult<ProjectSpec> {
    let fields = json!([
        {"name": "id", "data_type": "int64", "nullable": false},
        {"name": "quantity", "data_type": "int64", "nullable": true},
        {"name": "unused", "data_type": "string", "nullable": false}
    ]);
    Ok(serde_json::from_value(json!({
        "format_version": 3,
        "id": "postgres-batch-benchmark",
        "name": "postgres-batch-benchmark",
        "runtime": {"mode": "batch", "options": {}},
        "graph": {
            "name": "postgres-batch-benchmark",
            "nodes": [{
                "id": "selected",
                "operator": {"kind": "expression", "select": ["id", "quantity"], "filter": "id % 2 = 0"},
                "input_ports": [{"name": "input", "kind": "table", "schema": fields}]
            }]
        },
        "sources": [{
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "postgresql", "version": "2.0.0"},
            "options": {"table": table, "max_batch_rows": 128},
            "schema": fields,
            "secrets": {"url": {"resolver": "environment", "key": "CALC_FLOW_PG_BENCH_URL"}}
        }]
    }))?)
}

fn write_rows(
    file: &mut impl Write,
    records: &[arrow::record_batch::RecordBatch],
) -> BenchResult<()> {
    for record in records {
        let ids = record
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or("expected Int64 id")?;
        let quantities = record
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or("expected Int64 quantity")?;
        for (id, quantity) in ids.iter().zip(quantities.iter()) {
            let id = id.ok_or("id was null")?;
            let quantity = quantity.map_or_else(String::new, |value| value.to_string());
            writeln!(file, "{id},{quantity}")?;
        }
    }
    Ok(())
}

fn publish(batch: &Batch, path: &Path) -> BenchResult<usize> {
    let pending = path.with_extension("pending");
    let mut file = std::io::BufWriter::new(std::fs::File::create(&pending)?);
    let records = batch.table_payload()?.batches();
    write_rows(&mut file, records)?;
    file.flush()?;
    drop(file);
    std::fs::rename(pending, path)?;
    Ok(records.len())
}

async fn run(table: &str, destination: &Path) -> BenchResult<()> {
    let mut registry = ConnectorRegistry::new();
    register_postgresql_connectors(&mut registry)?;
    registry.register_secret_resolver(Arc::new(EnvironmentSecretResolver))?;
    let document = project(table)?;
    let started = Instant::now();
    let plan = compile_batch_connector_project(
        &document,
        &ProviderRegistry::default(),
        &UdfRegistry::default().snapshot(),
        &registry.snapshot(),
    )?;
    let result = plan.collect(ExecutionOptions::default()).await?;
    let collected = started.elapsed();
    let batches = publish(&result, destination)?;
    println!(
        "{}",
        json!({
            "rows": result.num_rows(),
            "batches": batches,
            "collect_seconds": collected.as_secs_f64(),
        })
    );
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> BenchResult<()> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>(); // nosemgrep
    let [table, output] = arguments.as_slice() else {
        return Err("usage: postgres_batch_benchmark TABLE RESULT_CSV".into());
    };
    run(table, Path::new(output)).await
}
