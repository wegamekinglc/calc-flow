//! Collect a finite public Kafka project and export projected values for verification.

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use arrow::array::Int64Array;
use calc_flow::{
    Batch, ConnectorRegistry, ExecutionOptions, ProjectSpec, ProviderRegistry, UdfRegistry,
    compile_batch_connector_project,
};
use calc_flow_connectors::{register_format_codecs, register_kafka_connectors};
use clap::{Arg, Command};
use serde_json::{Value, json};

type MeasureResult<T> = Result<T, Box<dyn Error>>;

fn project(bootstrap: &str, topic: &str, starts: &Value) -> MeasureResult<ProjectSpec> {
    let schema = json!([
        {"name": "record_id", "data_type": "int64", "nullable": false},
        {"name": "partition_id", "data_type": "int64", "nullable": false},
        {"name": "label", "data_type": "string", "nullable": false}
    ]);
    Ok(serde_json::from_value(json!({
        "format_version": 3,
        "id": "history-benchmark",
        "name": "history-benchmark",
        "runtime": {"mode": "batch", "options": {}},
        "graph": {
            "name": "history-benchmark",
            "nodes": [{
                "id": "project",
                "operator": {"kind": "expression", "select": ["partition_id", "record_id"]},
                "input_ports": [{"name": "input", "kind": "table", "schema": schema}],
                "output_ports": [{"name": "output", "kind": "table", "schema": [
                    {"name": "partition_id", "data_type": "int64", "nullable": false},
                    {"name": "record_id", "data_type": "int64", "nullable": false}
                ]}],
            }],
        },
        "sources": [{
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "kafka", "version": "2.0.0"},
            "format": {"name": "json", "version": "1"},
            "schema": schema,
            "options": {"bootstrap_servers": bootstrap, "topic": topic, "start_offsets": starts}
        }]
    }))?)
}

fn cli() -> clap::ArgMatches {
    Command::new("kafka_history_benchmark")
        .arg(Arg::new("bootstrap").required(true))
        .arg(Arg::new("topic").required(true))
        .arg(Arg::new("starts").required(true))
        .arg(Arg::new("output").required(true))
        .get_matches()
}

async fn collect(project: &ProjectSpec) -> MeasureResult<(Batch, f64)> {
    let mut registry = ConnectorRegistry::new();
    register_format_codecs(&mut registry)?;
    register_kafka_connectors(&mut registry)?;
    let plan = compile_batch_connector_project(
        project,
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
        &registry.snapshot(),
    )?;
    let started = Instant::now();
    let result = plan.collect(ExecutionOptions::default()).await?;
    Ok((result, started.elapsed().as_secs_f64()))
}

fn column(record: &arrow::record_batch::RecordBatch, index: usize) -> MeasureResult<&Int64Array> {
    record
        .column(index)
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| "benchmark projection must contain int64 columns".into())
}

fn write_result(batch: &Batch, path: &str) -> MeasureResult<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    for record in batch.table_payload()?.batches() {
        write_rows(&mut writer, column(record, 0)?, column(record, 1)?)?;
    }
    Ok(writer.flush()?)
}

fn write_rows(
    writer: &mut impl Write,
    partitions: &Int64Array,
    ids: &Int64Array,
) -> MeasureResult<()> {
    for (partition, id) in partitions.iter().zip(ids.iter()) {
        writeln!(
            writer,
            "{},{}",
            partition.ok_or("null partition")?,
            id.ok_or("null id")?
        )?;
    }
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> MeasureResult<()> {
    let args = cli();
    let value = |key: &str| {
        args.get_one::<String>(key)
            .map(String::as_str)
            .expect("required benchmark argument")
    };
    let project = project(
        value("bootstrap"),
        value("topic"),
        &serde_json::from_str(value("starts"))?,
    )?;
    let (batch, collect_seconds) = collect(&project).await?;
    write_result(&batch, value("output"))?;
    println!("{}", json!({"collect_seconds": collect_seconds}));
    Ok(())
}
