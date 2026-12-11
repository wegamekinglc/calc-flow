use std::{collections::BTreeMap, path::Path, time::Duration};

use calc_flow::{
    ConnectorRegistry, JobState, ManagedCheckpointRuntime, ProjectSpec, ProviderRegistry,
    StreamExecutionPlan, StreamRequirements, StreamRuntimeConfig, StreamingJob, StreamingRunner,
    UdfRegistry, compile_stream_project,
};
use calc_flow_connectors::kafka::register_kafka_connectors;
use serde_json::{Value, json};

mod producer;
mod verifier;

const PARTITIONS: usize = 24;
const WORKERS: usize = 4;

fn bootstrap() -> String {
    std::env::var("CALC_FLOW_KAFKA_BOOTSTRAP").expect("benchmark broker")
}

fn env_num(name: &str) -> usize {
    std::env::var(name).unwrap().parse().unwrap()
}

fn main() {
    // Arguments select benchmark modes and fixture endpoints, without an auth check.
    // nosemgrep: args
    let args: Vec<_> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("produce") => producer::run(),
        Some("verify") if args.len() == 6 => verifier::run(&args[1..]),
        Some("run") => tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .worker_threads(WORKERS)
            .build()
            .unwrap()
            .block_on(compare_calcflow()),
        _ => {
            panic!("usage: connector_benchmark produce | run | verify BROKER TOPIC ROWS STOP_FILE")
        }
    }
}

fn sink_options() -> BTreeMap<String, Value> {
    BTreeMap::from([
        ("bootstrap_servers".to_string(), json!("localhost:9092")),
        ("topic".to_string(), json!("totals")),
        ("ledger_topic".to_string(), json!("calc-flow-test-ledger")),
        ("pipeline".to_string(), json!("orders")),
        ("output".to_string(), json!("totals")),
        ("format".to_string(), json!("json")),
    ])
}

fn ready_batch_project() -> Value {
    let schema = json!([{"name": "a", "data_type": "int64", "nullable": false}]);
    json!({
        "format_version": 3,
        "id": "kafka-ready",
        "name": "kafka-ready",
        "runtime": {"mode": "stream", "options": {}},
        "graph": {
            "name": "kafka-ready",
            "nodes": [{
                "id": "calc",
                "operator": {"kind": "expression", "select": ["a"]},
                "input_ports": [{"name": "input", "kind": "table", "schema": schema}],
            }]
        },
        "sources": [{
            "binding": "input",
            "connector": {"provider": "calc-flow-connectors", "name": "kafka", "version": "2.0.0"},
            "schema": schema,
            "watermark": {"policy": "disabled"},
            "options": {
                "bootstrap_servers": "localhost:1",
                "topic": "orders",
                "partitions": [0],
                "format": "json",
                "schema": schema,
                "max_messages_per_batch": 4,
            }
        }],
        "sinks": [{
            "binding": "output",
            "connector": {"provider": "calc-flow-connectors", "name": "kafka", "version": "2.0.0"},
            "delivery": "at_least_once",
            "options": sink_options()
        }]
    })
}

fn compile_ready_batch_project(
    project: Value,
    registry: &ConnectorRegistry,
) -> calc_flow::Result<StreamExecutionPlan> {
    let project: ProjectSpec = serde_json::from_value(project).unwrap();
    compile_stream_project(
        &project,
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
        &registry.snapshot(),
        &StreamRequirements::default(),
    )
}

async fn start_shard(worker: usize, topic: &str, root: &Path, output_topic: &str) -> StreamingJob {
    let mut project = ready_batch_project();
    let schema = json!([
        {"name": "id", "data_type": "int64", "nullable": false},
        {"name": "ts", "data_type": "int64", "nullable": false},
        {"name": "price", "data_type": "float64", "nullable": false},
        {"name": "symbol", "data_type": "string", "nullable": false},
        {"name": "pad", "data_type": "string", "nullable": false}
    ]);
    let options = &mut project["sources"][0]["options"];
    options["bootstrap_servers"] = json!(bootstrap());
    options["topic"] = json!(topic);
    options["fixed_json_schema"] = json!(true);
    options["schema"] = schema.clone();
    options["partitions"] = json!((worker..PARTITIONS).step_by(WORKERS).collect::<Vec<_>>());
    options["max_messages_per_batch"] = json!(1024);
    options["fetch.queue.backoff.ms"] = json!(50);
    options["queued.max.messages.kbytes"] = json!(65536);
    options["max_batch_rows"] = json!(2048);
    options["max_batch_bytes"] = json!(8 << 20);
    project["sources"][0]["schema"] = schema.clone();
    project["graph"]["nodes"][0]["input_ports"][0]["schema"] = schema;
    project["graph"]["nodes"][0]["operator"]["select"] = json!(["id"]);
    project["sinks"][0]["delivery"] = json!("at_least_once");
    project["runtime"]["options"]["max_batch_rows"] = json!(2048);
    project["sinks"][0]["options"]["bootstrap_servers"] = json!(bootstrap());
    project["sinks"][0]["options"]["topic"] = json!(output_topic);
    project["sinks"][0]["options"]["ledger_topic"] = json!(format!("{output_topic}-ledger"));
    project["sinks"][0]["options"]["pipeline"] = json!(format!("{output_topic}-shard-{worker}"));
    if let Ok(limit) = std::env::var("EPOCH_ROWS") {
        project["sinks"][0]["options"]["max_epoch_rows"] = json!(limit.parse::<u64>().unwrap());
    }
    let mut registry = ConnectorRegistry::new();
    register_kafka_connectors(&mut registry).unwrap();
    let plan = compile_ready_batch_project(project, &registry).unwrap();
    StreamingRunner::new(
        plan,
        BTreeMap::new(),
        BTreeMap::new(),
        ManagedCheckpointRuntime::new(root).unwrap(),
    )
    .unwrap()
    .with_runtime_config(StreamRuntimeConfig {
        checkpoint_interval: Duration::from_secs(5),
        ..StreamRuntimeConfig::default()
    })
    .unwrap()
    .start()
    .await
    .unwrap()
}

async fn compare_calcflow() {
    let topic = std::env::var("PROBE_TOPIC").unwrap();
    let output = std::env::var("PROBE_OUTPUT").unwrap();
    let root = std::path::PathBuf::from(std::env::var("CHECKPOINT_ROOT").unwrap());
    let stop = std::path::PathBuf::from(std::env::var("STOP_FILE").unwrap());
    let mut jobs = Vec::new();
    for worker in 0..WORKERS {
        jobs.push(start_shard(worker, &topic, &root.join(worker.to_string()), &output).await);
    }
    loop {
        let statuses: Vec<_> = jobs.iter().map(StreamingJob::status).collect();
        let epochs: Vec<_> = statuses
            .iter()
            .map(|status| {
                status
                    .checkpoint
                    .last_completed_epoch
                    .map(calc_flow::Epoch::as_u64)
            })
            .collect();
        let rows: Vec<_> = statuses
            .iter()
            .map(|status| {
                status
                    .sources
                    .values()
                    .map(|source| source.data_rows)
                    .sum::<u64>()
            })
            .collect();
        let states: Vec<_> = statuses.iter().map(|status| status.state).collect();
        let sink_write_seconds: Vec<_> = statuses
            .iter()
            .map(|status| {
                status
                    .sinks
                    .values()
                    .map(|sink| sink.write_duration.as_secs_f64())
                    .sum::<f64>()
            })
            .collect();
        let checkpoint_phase: Vec<_> = statuses
            .iter()
            .map(|status| {
                (
                    status.checkpoint.current_epoch,
                    status.checkpoint.phase,
                    status.checkpoint.elapsed,
                )
            })
            .collect();
        println!(
            "steady_status,{}",
            json!({"epochs": epochs, "rows": rows, "states": states, "sink_write_seconds": sink_write_seconds,
                   "checkpoint_phase": checkpoint_phase})
        );
        if stop.exists() || states.contains(&JobState::Failed) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    let mut failed = false;
    for job in &jobs {
        let outcome = job.cancel().await;
        println!(
            "steady_outcome,{}",
            serde_json::to_string(&outcome).unwrap()
        );
        failed |= !outcome.errors.is_empty();
    }
    assert!(!failed);
}
