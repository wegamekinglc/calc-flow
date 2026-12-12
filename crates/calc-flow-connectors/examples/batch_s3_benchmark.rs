//! Measures projected ranges against a full scan of the same versioned S3 object.

use std::{path::Path, sync::Arc};

use arrow::datatypes::SchemaRef;
use async_trait::async_trait;
use calc_flow::{
    ConnectorDescriptor, ConnectorIdentity, ConnectorRegistry, ConnectorRegistrySnapshot,
    ExecutionOptions, FiniteSourceFactory, FormatIdentity, OpenedFiniteSource,
    ProjectSourceBinding, ProjectSpec, ProviderRegistry, Result, SecretResolver, UdfRegistry,
    compile_batch_connector_project,
};
use calc_flow_connectors::register_file_connectors;
use datafusion::{
    catalog::{Session, TableProvider},
    logical_expr::{Expr, TableType},
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{ExecutionPlan, projection::ProjectionExec},
};
use parquet::arrow::ArrowWriter;
use serde_json::json;

type BenchResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct UnprunedFactory(Arc<dyn FiniteSourceFactory>);

#[async_trait]
impl FiniteSourceFactory for UnprunedFactory {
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

fn registry(arm: &str) -> BenchResult<ConnectorRegistrySnapshot> {
    let mut native = ConnectorRegistry::new();
    register_file_connectors(&mut native)?;
    let native = native.snapshot();
    match arm {
        "full" => unprojected(&native),
        "projected" => Ok(native),
        _ => Err("expected full or projected benchmark arm".into()),
    }
}

fn unprojected(native: &ConnectorRegistrySnapshot) -> BenchResult<ConnectorRegistrySnapshot> {
    let identity = ConnectorIdentity::new("calc-flow-connectors", "s3", "1.0.0")?;
    let mut control = ConnectorRegistry::new();
    control.register_format(native.resolve_format(&FormatIdentity::new("parquet", "1")?)?)?;
    let source = native.resolve_finite_source(&identity)?;
    control.register_finite_source(Arc::new(UnprunedFactory(source)))?;
    Ok(control.snapshot())
}

fn publish(batch: &calc_flow::Batch, output: &Path) -> BenchResult<()> {
    let table = batch.table_payload()?;
    let temporary = output.with_extension("pending");
    let file = std::fs::File::create(&temporary)?;
    let mut writer = ArrowWriter::try_new(file, Arc::clone(table.schema()), None)?;
    for record in table.batches() {
        writer.write(record)?;
    }
    writer.close()?;
    std::fs::rename(temporary, output)?;
    Ok(())
}

async fn run(arm: &str, path: &Path, output: &Path) -> BenchResult<()> {
    let project: ProjectSpec = serde_json::from_slice(&std::fs::read(path)?)?;
    let plan = compile_batch_connector_project(
        &project,
        &ProviderRegistry::default(),
        &UdfRegistry::default().snapshot(),
        &registry(arm)?,
    )?;
    let batch = plan.collect(ExecutionOptions::default()).await?;
    publish(&batch, output)?;
    println!("{}", json!({"rows": batch.num_rows()}));
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> BenchResult<()> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>(); // nosemgrep: args
    let [arm, project, output] = arguments.as_slice() else {
        return Err(
            "usage: batch_s3_benchmark <full|projected> <project.json> <output.parquet>".into(),
        );
    };
    run(arm, Path::new(project), Path::new(output)).await
}
