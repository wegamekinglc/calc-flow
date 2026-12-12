//! Measures native finite file reads and Parquet publication with shared fixtures.

use std::{path::Path, sync::Arc, time::Instant};

use arrow::datatypes::SchemaRef;
use async_trait::async_trait;
use calc_flow::{
    ConnectorDescriptor, ConnectorIdentity, ConnectorRegistry, ConnectorRegistrySnapshot,
    ExecutionOptions, FiniteSourceFactory, FormatIdentity, OpenedFiniteSource,
    ProjectSourceBinding, ProviderRegistry, Result, SecretResolver, UdfRegistry,
    compile_batch_connector_project,
};
use calc_flow_connectors::{FILE_CONNECTOR_VERSION, register_file_connectors};
use datafusion::{
    catalog::{Session, TableProvider},
    logical_expr::{Expr, TableType},
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{ExecutionPlan, projection::ProjectionExec},
};
use serde_json::{Value, json};

type BenchResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct UnprunedFactory(Arc<dyn FiniteSourceFactory>);

#[async_trait]
impl FiniteSourceFactory for UnprunedFactory {
    fn provides_local_snapshot(&self) -> bool {
        self.0.provides_local_snapshot()
    }

    fn descriptor(&self) -> &ConnectorDescriptor {
        self.0.descriptor()
    }

    fn validate(&self, binding: &ProjectSourceBinding) -> Result<()> {
        self.0.validate(binding)
    }

    async fn open(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<OpenedFiniteSource> {
        let opened = self.0.open(binding, secrets).await?;
        Ok(OpenedFiniteSource {
            provider: Arc::new(UnprunedProvider(opened.provider)),
            snapshot: opened.snapshot,
        })
    }
}

#[derive(Debug)]
struct UnprunedProvider(Arc<dyn TableProvider>);

#[async_trait]
impl TableProvider for UnprunedProvider {
    fn schema(&self) -> SchemaRef {
        self.0.schema()
    }

    fn table_type(&self) -> TableType {
        self.0.table_type()
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        let scan = self.0.scan(state, None, &[], None).await?;
        let Some(projection) = projection else {
            return Ok(scan);
        };
        let schema = scan.schema();
        let expressions = projection.iter().map(|index| {
            let name = schema.field(*index).name();
            let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(name, *index));
            (column, name.clone())
        });
        Ok(Arc::new(ProjectionExec::try_new(expressions, scan)?))
    }
}

fn project(input: &Path, target: &Path, start: i64, stop: i64, input_format: &str) -> Value {
    let connector = json!({
        "provider": "calc-flow-connectors",
        "name": "file",
        "version": FILE_CONNECTOR_VERSION,
    });
    let input_format = json!({"name": input_format, "version":"1"});
    let output_format = json!({"name":"parquet","version":"1"});
    let schema = json!([
        {"name":"id","data_type":"int64","nullable":false},
        {"name":"quantity","data_type":"int64","nullable":true},
        {"name":"price","data_type":"float64","nullable":false},
        {"name":"payload","data_type":"string","nullable":false}
    ]);
    json!({
        "format_version": 3,
        "id": "batch-parquet-benchmark",
        "name": "batch-parquet-benchmark",
        "runtime": {"mode": "batch", "options": {}},
        "graph": {
            "name": "batch-parquet-benchmark",
            "nodes": [{
                "id": "selected",
                "operator": {
                    "kind": "expression",
                    "select": ["id", "price"],
                    "filter": format!("id >= {start} AND id < {stop} AND quantity > 2"),
                },
                "input_ports": [{"name": "input", "kind": "table", "schema": schema}],
            }],
        },
        "sources": [{
            "binding": "input",
            "connector": connector,
            "format": input_format,
            "schema": schema,
            "options": {"path": input, "max_batch_rows": 2048, "max_batch_bytes": 16_777_216},
        }],
        "sinks": [{
            "binding": "output",
            "connector": connector,
            "format": output_format,
            "options": {"path": target},
            "delivery": "best_effort",
        }],
    })
}

fn connectors(arm: &str, input_format: &str) -> BenchResult<ConnectorRegistrySnapshot> {
    let mut registry = ConnectorRegistry::new();
    register_file_connectors(&mut registry)?;
    let native = registry.snapshot();
    match arm {
        "candidate" | "exit-after-publication" | "verify" => Ok(native),
        "baseline" => without_pushdown(&native, input_format),
        _ => Err("expected baseline, candidate, exit-after-publication, or verify".into()),
    }
}

fn test_connector_identity() -> Result<ConnectorIdentity> {
    ConnectorIdentity::new("calc-flow-connectors", "file", FILE_CONNECTOR_VERSION)
}

fn without_pushdown(
    native: &ConnectorRegistrySnapshot,
    input_format: &str,
) -> BenchResult<ConnectorRegistrySnapshot> {
    let identity = test_connector_identity()?;
    let mut control = ConnectorRegistry::new();
    add_formats(&mut control, native, input_format)?;
    let source = native.resolve_finite_source(&identity)?;
    control.register_finite_source(Arc::new(UnprunedFactory(source)))?;
    control.register_finite_sink(native.resolve_finite_sink(&identity)?)?;
    Ok(control.snapshot())
}

fn add_formats(
    control: &mut ConnectorRegistry,
    native: &ConnectorRegistrySnapshot,
    input_format: &str,
) -> Result<()> {
    add_format(control, native, "parquet")?;
    if input_format != "parquet" {
        add_format(control, native, input_format)?;
    }
    Ok(())
}

fn add_format(
    control: &mut ConnectorRegistry,
    native: &ConnectorRegistrySnapshot,
    name: &str,
) -> Result<()> {
    control.register_format(native.resolve_format(&FormatIdentity::new(name, "1")?)?)
}

fn read_chars() -> BenchResult<u64> {
    let contents = std::fs::read_to_string("/proc/self/io")?;
    Ok(contents
        .lines()
        .find_map(|line| line.strip_prefix("rchar: "))
        .ok_or("missing Linux process read counter")?
        .parse()?)
}

fn input_format(input: &Path) -> BenchResult<&'static str> {
    match input.extension().and_then(std::ffi::OsStr::to_str) {
        Some("csv") => Ok("csv"),
        Some("ipc") => Ok("arrow_ipc"),
        Some("ndjson") => Ok("json"),
        Some("parquet") => Ok("parquet"),
        _ => Err("expected a .csv, .ipc, .ndjson, or .parquet fixture".into()),
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> BenchResult<()> {
    // These arguments select the benchmark arm, fixture, and result paths.
    let arguments = std::env::args().skip(1).collect::<Vec<_>>(); // nosemgrep
    let [arm, input, target, low, high] = arguments.as_slice() else {
        return Err("usage: batch_parquet_benchmark <arm> <input> <target> <low> <high>".into());
    };
    let input = Path::new(input);
    let input_format = input_format(input)?;
    let document = project(
        input,
        Path::new(target),
        low.parse()?,
        high.parse()?,
        input_format,
    );
    execute(arm, serde_json::from_value(document)?, input_format).await
}

async fn execute(
    arm: &str,
    project: calc_flow::ProjectSpec,
    input_format: &str,
) -> BenchResult<()> {
    let registry = connectors(arm, input_format)?;
    let initial_reads = read_chars()?;
    let started = Instant::now();
    let plan = compile_batch_connector_project(
        &project,
        &ProviderRegistry::default(),
        &UdfRegistry::default().snapshot(),
        &registry,
    )?;
    let compiled = started.elapsed();
    let receipt = run_arm(arm, &plan).await?;
    let elapsed = started.elapsed();
    let report = json!({
        "rows": receipt.rows,
        "bytes": receipt.bytes,
        "binding": receipt.binding,
        "target": receipt.target,
        "operation_id": receipt.operation_id,
        "content_digest": receipt.content_digest,
        "compile_seconds": compiled.as_secs_f64(),
        "write_seconds": elapsed.saturating_sub(compiled).as_secs_f64(),
        "read_chars": read_chars()?.saturating_sub(initial_reads),
    });
    println!("{report}");
    Ok(())
}

async fn run_arm(
    arm: &str,
    plan: &calc_flow::BatchConnectorPlan,
) -> BenchResult<calc_flow::FiniteWriteReceipt> {
    let operation_id = "batch-parquet-benchmark";
    if arm == "verify" {
        return Ok(plan.verify(operation_id).await?);
    }
    let receipt = plan
        .write(operation_id, ExecutionOptions::default())
        .await?;
    if arm == "exit-after-publication" {
        // Simulate losing the process before the caller receives its receipt.
        std::process::exit(73);
    }
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_scan_control_compiles_with_the_snapshot_sink() -> BenchResult<()> {
        for path in ["input.parquet", "input.csv", "input.ndjson", "input.ipc"] {
            let input = Path::new(path);
            let format = input_format(input)?;
            let spec = project(input, Path::new("output.parquet"), 1, 3, format);
            compile_batch_connector_project(
                &serde_json::from_value(spec)?,
                &ProviderRegistry::default(),
                &UdfRegistry::default().snapshot(),
                &connectors("baseline", format)?,
            )?;
        }
        Ok(())
    }
}
