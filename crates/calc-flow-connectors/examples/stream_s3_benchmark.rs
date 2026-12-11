//! Measures linear replay against a row-group seek on the same pinned S3 version.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use calc_flow::{
    Batch, ConnectorIdentity, ConnectorRegistry, Cursor, EnvironmentSecretResolver,
    ProjectSourceBinding, SecretHandle, SecretReference, SecretResolver, SourceEvent, StreamSource,
};
use calc_flow_connectors::register_file_connectors;
use parquet::arrow::ArrowWriter;
use serde_json::{Value, json};

type BenchResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const CUT_ROWS: usize = 7 * 8192 + 1024;

struct Secrets(ProjectSourceBinding);

impl SecretResolver for Secrets {
    fn resolve(&self, slot: &SecretReference) -> calc_flow::Result<SecretHandle> {
        let reference =
            self.0
                .secrets
                .get(&slot.key)
                .ok_or_else(|| calc_flow::CalcFlowError::NotFound {
                    resource: "benchmark credential slot".into(),
                    key: slot.key.clone(),
                })?;
        EnvironmentSecretResolver.resolve(reference)
    }
}

async fn source(project: &Path) -> BenchResult<Box<dyn StreamSource>> {
    let document: Value = serde_json::from_slice(&std::fs::read(project)?)?;
    let binding: ProjectSourceBinding = serde_json::from_value(document["sources"][0].clone())?;
    let mut registry = ConnectorRegistry::new();
    register_file_connectors(&mut registry)?;
    let identity = ConnectorIdentity::new("calc-flow-connectors", "s3", "1.0.0")?;
    let factory = registry.snapshot().resolve_source(&identity)?;
    Ok(factory
        .open_project_source(&binding, &Secrets(binding.clone()))
        .await?)
}

async fn next(source: &mut dyn StreamSource) -> BenchResult<Option<(Batch, Cursor)>> {
    match source.next().await? {
        Some(SourceEvent::Data { batch, cursor }) => Ok(Some((batch, cursor))),
        Some(_) => Err("expected a data batch from the S3 fixture".into()),
        None => Ok(None),
    }
}

async fn cut(source: &mut dyn StreamSource) -> BenchResult<Cursor> {
    let mut rows = 0;
    while let Some((batch, cursor)) = next(source).await? {
        rows += batch.num_rows();
        if rows == CUT_ROWS {
            return Ok(cursor);
        }
        if rows > CUT_ROWS {
            return Err("the fixture checkpoint must land on a batch boundary".into());
        }
    }
    Err("the fixture ended before its checkpoint".into())
}

fn load_cut(path: &Path) -> BenchResult<Cursor> {
    let document: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let order = serde_json::from_value(document["order"].clone())?;
    let payload = serde_json::from_value(document["payload"].clone())?;
    Ok(Cursor::unbound(order, payload)?)
}

async fn restore(source: &mut dyn StreamSource, arm: &str, saved: Cursor) -> BenchResult<()> {
    match arm {
        "seek" => source.open(Some(saved)).await?,
        "linear" => {
            source.open(None).await?;
            if cut(source).await? != saved {
                return Err("linear replay did not reproduce the checkpoint".into());
            }
        }
        _ => return Err("expected seek or linear replay".into()),
    }
    Ok(())
}

fn write_batch(writer: &mut ArrowWriter<std::fs::File>, batch: &Batch) -> BenchResult<()> {
    for record in batch.table_payload()?.batches() {
        writer.write(record)?;
    }
    Ok(())
}

async fn drain(source: &mut dyn StreamSource, destination: &Path) -> BenchResult<()> {
    let (first, _) = next(source).await?.ok_or("fixture has no suffix")?;
    let writer = start_output(destination, &first)?;
    write_suffix(source, writer).await
}

fn start_output(destination: &Path, first: &Batch) -> BenchResult<ArrowWriter<std::fs::File>> {
    let schema = Arc::clone(first.table_payload()?.schema());
    let mut writer = ArrowWriter::try_new(std::fs::File::create(destination)?, schema, None)?;
    write_batch(&mut writer, first)?;
    std::fs::write(
        destination.with_extension("ready"),
        first.num_rows().to_string(),
    )?;
    Ok(writer)
}

async fn write_suffix(
    source: &mut dyn StreamSource,
    mut writer: ArrowWriter<std::fs::File>,
) -> BenchResult<()> {
    while let Some((batch, _)) = next(source).await? {
        write_batch(&mut writer, &batch)?;
    }
    writer.close()?;
    Ok(())
}

async fn save_cut(source: &mut dyn StreamSource, output: &Path) -> BenchResult<()> {
    source.open(None).await?;
    let cursor = cut(source).await?;
    let bytes = serde_json::to_vec(&json!({
        "order": cursor.order(), "payload": cursor.payload(),
    }))?;
    std::fs::write(output, bytes)?;
    Ok(())
}

async fn run(arm: &str, project: PathBuf, output: PathBuf) -> BenchResult<()> {
    let mut source = source(&project).await?;
    if arm == "prepare" {
        save_cut(source.as_mut(), &output).await?;
    } else {
        let checkpoint = load_cut(&project.with_file_name("checkpoint.json"))?;
        restore(source.as_mut(), arm, checkpoint).await?;
        drain(source.as_mut(), &output).await?;
    }
    source.close().await.map_err(Into::into)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> BenchResult<()> {
    // These arguments select the benchmark arm, fixture, and evidence paths.
    let arguments = std::env::args().skip(1).collect::<Vec<_>>(); // nosemgrep: args
    let [arm, project, output] = arguments.as_slice() else {
        return Err("usage: stream_s3_benchmark <prepare|linear|seek> <project> <output>".into());
    };
    run(arm, project.into(), output.into()).await
}
