//! Drives the file connector through the managed stream runner.

mod support;

use std::{collections::BTreeMap, path::Path, time::Instant};

use calc_flow::{
    DeliveryGuarantee, JobState, ManagedCheckpointRuntime, ProviderRegistry, StreamRequirements,
    StreamingRunner, UdfRegistry, compile_stream_project,
};
use serde_json::json;

#[tokio::main(flavor = "current_thread")]
async fn main() -> support::ExampleResult {
    let arguments = support::arguments()?;
    let [arm, input, output] = arguments.as_slice() else {
        return Err("expected baseline|candidate INPUT OUTPUT".into());
    };
    let root = Path::new(output);
    let document = project(arm, input, root)?;
    measure(&document, root).await
}

fn project(arm: &str, input: &str, root: &Path) -> support::ExampleResult<calc_flow::ProjectSpec> {
    let mut source = support::file_source(root, "json");
    source["options"]["path"] = json!(input);
    source["options"]["max_batch_rows"] = json!(1);
    let mut sink = support::file_sink(root, "exactly_once");
    match arm {
        "baseline" => (),
        "candidate" => {
            sink["options"]["target_part_rows"] = json!(256);
        }
        _ => return Err("expected baseline or candidate".into()),
    }
    let mut project = support::project(root, source, sink)?;
    if let calc_flow::RuntimeSpec::Stream(options) = &mut project.runtime {
        options.checkpoint_interval_ms = 60_000;
    }
    Ok(project)
}

async fn measure(project: &calc_flow::ProjectSpec, root: &Path) -> support::ExampleResult {
    let started = Instant::now();
    let plan = compile_stream_project(
        project,
        &ProviderRegistry::default(),
        &UdfRegistry::default().snapshot(),
        &support::registry()?.snapshot(),
        &StreamRequirements::default(),
    )?;
    let job = StreamingRunner::new(
        plan,
        BTreeMap::new(),
        BTreeMap::new(),
        ManagedCheckpointRuntime::new(root.join("state"))?,
    )?
    .start()
    .await?;
    verify(job, started).await
}

async fn verify(job: calc_flow::StreamingJob, started: Instant) -> support::ExampleResult {
    let outcome = job.wait().await;
    let status = job.status();
    if outcome.state != JobState::Completed
        || status.delivery["output"].effective != DeliveryGuarantee::ExactlyOnce
    {
        return Err(format!("expected exactly-once completion, got {outcome:?}").into());
    }
    println!(
        "{}",
        json!({
            "seconds": started.elapsed().as_secs_f64(),
            "rows": status.sinks.values().map(|sink| sink.delivered_rows).sum::<u64>(),
            "delivery": "exactly_once",
        })
    );
    Ok(())
}
