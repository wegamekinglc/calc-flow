//! Measures a managed `JetStream` source and exports its delivered Arrow values.

use std::{
    collections::BTreeMap,
    error::Error,
    fs::File,
    io::{BufWriter, Write},
    time::{Duration, Instant},
};

use arrow::array::Int64Array;
use async_trait::async_trait;
use calc_flow::{
    Batch, CalcFlowError, EnvironmentSecretResolver, ManagedCheckpointRuntime, ProjectSpec,
    ProviderRegistry, SinkBinding, SourceBinding, StreamRequirements, StreamRuntimeConfig,
    StreamSink, StreamingJob, StreamingRunner, UdfRegistry, WatermarkPolicy,
    compile_stream_project_graph,
};
use calc_flow_connectors::jetstream_source;
use clap::{Arg, Command, value_parser};
use serde_json::json;
use tokio::sync::mpsc;

type MeasureResult<T> = Result<T, Box<dyn Error>>;

struct Rows(mpsc::Sender<Vec<i64>>);

#[async_trait]
impl StreamSink for Rows {
    async fn open(&mut self) -> calc_flow::Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> calc_flow::Result<()> {
        let payload = batch.table_payload()?;
        let mut ids = Vec::with_capacity(batch.num_rows());
        for record in payload.batches() {
            let values = record
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| benchmark_failure("expected int64 IDs"))?;
            ids.extend_from_slice(values.values());
        }
        self.0
            .send(ids)
            .await
            .map_err(|_| benchmark_failure("observer closed"))
    }

    async fn close(&mut self) -> calc_flow::Result<()> {
        Ok(())
    }
}

fn benchmark_failure(message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: "benchmark".into(),
        message: message.into(),
    }
}

fn plan() -> MeasureResult<calc_flow::StreamExecutionPlan> {
    let fields = json!([{"name":"id","data_type":"int64","nullable":false}]);
    let graph: ProjectSpec = serde_json::from_value(json!({
        "format_version":3,"id":"jetstream-bench","name":"jetstream-bench",
        "runtime":{"mode":"stream","options":{}},
        "graph":{"name":"jetstream-bench","nodes":[{
            "id":"project","operator":{"kind":"expression","select":["id"]},
            "input_ports":[{"name":"input","kind":"table","schema":fields}],
            "output_ports":[{"name":"output","kind":"table","schema":fields}]
        }]}
    }))?;
    Ok(compile_stream_project_graph(
        &graph,
        &ProviderRegistry::default(),
        &UdfRegistry::new().snapshot(),
        &StreamRequirements::default(),
    )?)
}

fn cli() -> clap::ArgMatches {
    Command::new("jetstream_source_benchmark")
        .arg(Arg::new("server").required(true))
        .arg(Arg::new("stream").required(true))
        .arg(Arg::new("consumer").required(true))
        .arg(Arg::new("checkpoint_dir").required(true))
        .arg(
            Arg::new("messages")
                .required(true)
                .value_parser(value_parser!(usize)),
        )
        .arg(Arg::new("output").required(true))
        .arg(
            Arg::new("periodic-seconds")
                .long("periodic-seconds")
                .value_parser(value_parser!(u64).range(1..=60)),
        )
        .get_matches()
}

fn runner(args: &clap::ArgMatches, tx: mpsc::Sender<Vec<i64>>) -> MeasureResult<StreamingRunner> {
    let source = jetstream_source(
        &BTreeMap::from([
            ("server".into(), json!(argument(args, "server"))),
            ("stream".into(), json!(argument(args, "stream"))),
            ("consumer".into(), json!(argument(args, "consumer"))),
            (
                "schema".into(),
                json!([{"name":"id","data_type":"int64","nullable":false}]),
            ),
        ]),
        &EnvironmentSecretResolver,
    )?;
    Ok(StreamingRunner::new(
        plan()?,
        BTreeMap::from([(
            "input".into(),
            SourceBinding::new(source)
                .with_watermark_policy(WatermarkPolicy::Disabled { idle_timeout: None }),
        )]),
        BTreeMap::from([(
            "output".into(),
            vec![SinkBinding::ordinary("rows", Rows(tx))?],
        )]),
        ManagedCheckpointRuntime::new(argument(args, "checkpoint_dir"))?,
    )?)
}

fn argument<'a>(args: &'a clap::ArgMatches, name: &str) -> &'a str {
    args.get_one::<String>(name)
        .expect("required benchmark argument")
}

async fn acknowledge_batches(
    job: &StreamingJob,
    rx: &mut mpsc::Receiver<Vec<i64>>,
    messages: usize,
    interval: Option<Duration>,
) -> MeasureResult<Vec<i64>> {
    let mut ids = Vec::new();
    for _ in 0..messages {
        let batch = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await?
            .ok_or("source ended before delivering all messages")?;
        ids.extend(batch);
        if let Some(period) = interval {
            tokio::time::timeout(period * 2, async {
                while job.status().checkpoint.last_completed_epoch.is_none() {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await?;
        } else {
            tokio::time::timeout(Duration::from_secs(5), job.trigger_checkpoint()).await??;
        }
    }
    Ok(ids)
}

fn write_result(path: &str, ids: Vec<i64>) -> MeasureResult<()> {
    let mut output = BufWriter::new(File::create(path)?);
    for id in ids {
        writeln!(output, "{id}")?;
    }
    Ok(output.flush()?)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> MeasureResult<()> {
    let args = cli();
    let (tx, mut rx) = mpsc::channel(1);
    let messages = *args
        .get_one::<usize>("messages")
        .expect("required message count");
    let interval = args
        .get_one::<u64>("periodic-seconds")
        .copied()
        .map(Duration::from_secs);
    let mut runner = runner(&args, tx)?;
    if let Some(checkpoint_interval) = interval {
        if messages != 1 {
            return Err("periodic profile expects one broker message".into());
        }
        runner = runner.with_runtime_config(StreamRuntimeConfig {
            checkpoint_interval,
            ..StreamRuntimeConfig::default()
        })?;
    }
    let started = Instant::now();
    let job = runner.start().await?;
    let run = acknowledge_batches(&job, &mut rx, messages, interval).await;
    let collect_seconds = started.elapsed().as_secs_f64();
    let _outcome = job.cancel().await;
    write_result(argument(&args, "output"), run?)?;
    println!(
        "{}",
        json!({"collect_seconds": collect_seconds, "checkpoints": messages})
    );
    Ok(())
}
