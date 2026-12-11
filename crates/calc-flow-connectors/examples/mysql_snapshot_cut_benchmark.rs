//! Proves the native `MySQL` snapshot cut with an independently controlled writer.

use std::{
    fs::File,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use arrow::ipc::writer::FileWriter;
use calc_flow::{
    EnvironmentSecretResolver, ProjectSourceBinding, SecretHandle, SecretReference, SecretResolver,
};
use calc_flow_connectors::mysql::snapshot_cut::MySqlSnapshotCut;
use serde_json::json;

type BenchmarkResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct Secrets;

impl SecretResolver for Secrets {
    fn resolve(&self, reference: &SecretReference) -> calc_flow::Result<SecretHandle> {
        if reference.key != "url" {
            return Err(calc_flow::CalcFlowError::InvalidArgument {
                field: "secret".into(),
                message: "expected the MySQL URL slot".into(),
            });
        }
        EnvironmentSecretResolver.resolve(&SecretReference::new(
            calc_flow::SecretResolverKind::Environment,
            "CALC_FLOW_MYSQL_SNAPSHOT_URL",
        )?)
    }
}

fn binding() -> serde_json::Result<ProjectSourceBinding> {
    serde_json::from_value(json!({
        "binding": "input",
        "connector": {"provider": "calc-flow-connectors", "name": "mysql", "version": "1.0.0"},
        "options": {"table": "calc_flow_mysql_snapshot_cut", "tls": false, "max_batch_rows": 128, "max_batch_bytes": 16384},
        "schema": [
            {"name": "id", "data_type": "int64", "nullable": false},
            {"name": "amount", "data_type": "int64", "nullable": false}
        ]
    }))
}

async fn wait_to_scan(directory: &Path) -> BenchmarkResult<()> {
    let go = directory.join("scan");
    tokio::time::timeout(Duration::from_secs(15), async {
        while !go.exists() {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await?;
    Ok(())
}

fn send_cut(directory: &Path, cut: &MySqlSnapshotCut, cut_seconds: f64) -> BenchmarkResult<()> {
    let ready = File::create_new(directory.join("cut.tmp"))?;
    serde_json::to_writer(
        ready,
        &json!({
            "server_uuid": cut.position().server_uuid(),
            "file": cut.position().file(),
            "offset": cut.position().offset(),
            "primary_key": cut.primary_key(),
            "cut_seconds": cut_seconds,
        }),
    )?;
    std::fs::rename(directory.join("cut.tmp"), directory.join("cut.json"))?;
    Ok(())
}

async fn run(directory: &Path) -> BenchmarkResult<()> {
    let started = Instant::now();
    let cut = MySqlSnapshotCut::open(&binding()?, &Secrets).await?;
    send_cut(directory, &cut, started.elapsed().as_secs_f64())?;
    wait_to_scan(directory).await?;
    scan(directory, cut).await
}

async fn scan(directory: &Path, cut: MySqlSnapshotCut) -> BenchmarkResult<()> {
    let schema = cut.schema().clone();
    let mut writer =
        FileWriter::try_new(File::create_new(directory.join("result.arrow"))?, &schema)?;
    let started = Instant::now();
    let mut scan = cut.into_scan();
    let mut rows = 0;
    while let Some(batch) = scan.next_batch().await? {
        rows += batch.num_rows();
        writer.write(&batch)?;
    }
    writer.finish()?;
    println!(
        "{}",
        json!({"rows": rows, "scan_seconds": started.elapsed().as_secs_f64()})
    );
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> BenchmarkResult<()> {
    // The observer supplies a fresh directory for protocol evidence.
    let directory = std::env::args_os() // nosemgrep: args
        .nth(1)
        .map(PathBuf::from)
        .ok_or("missing snapshot evidence directory")?;
    run(&directory).await
}
