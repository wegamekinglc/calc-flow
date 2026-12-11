//! Projects IDs from a native connector into the benchmark observer.
use std::io::{BufWriter, Write};

use calc_flow::arrow::array::Int64Array;
use calc_flow::{
    Batch, BatchMetadata, ConnectorSinkFactory, ConnectorSourceFactory, ProjectSourceBinding,
    SecretHandle, SecretReference, SecretResolver, SourceEvent,
};
use calc_flow_connectors::{
    FileSinkFactory, FileSourceFactory, clickhouse::ClickHouseSinkFactory, http::HttpSourceFactory,
    websocket::WebSocketSourceFactory,
};
use serde_json::json;

struct Endpoint(String);

impl SecretResolver for Endpoint {
    fn has_reference(&self, reference: &SecretReference) -> Option<bool> {
        Some(reference.key == "url")
    }

    fn resolve(&self, _: &SecretReference) -> calc_flow::Result<SecretHandle> {
        Ok(SecretHandle::from_bytes(self.0.as_bytes()))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = std::env::args().skip(1);
    let scenario = arguments.next().ok_or("missing scenario")?;
    let endpoint = Endpoint(arguments.next().ok_or("missing endpoint or file path")?);
    let expected: usize = arguments.next().ok_or("missing row count")?.parse()?;
    let (factory, options): (Box<dyn ConnectorSourceFactory>, _) = match scenario.as_str() {
        "http-poll" => (
            Box::new(HttpSourceFactory::new()),
            json!({"poll_interval_ms": 50, "fixed_json_schema": true}),
        ),
        "websocket" => (
            Box::new(WebSocketSourceFactory::new()),
            json!({"backpressure": "block"}),
        ),
        "file-source" | "file-sink" | "clickhouse-sink" => (
            Box::new(FileSourceFactory::new()),
            json!({"path": endpoint.0, "format": "parquet"}),
        ),
        _ => return Err(format!("unknown scenario {scenario}").into()),
    };
    let schema = json!([
        {"name":"id","data_type":"int64","nullable":false},
        {"name":"ts","data_type":"int64","nullable":false},
        {"name":"price","data_type":"float64","nullable":false},
        {"name":"symbol","data_type":"string","nullable":false},
        {"name":"pad","data_type":"string","nullable":false}
    ]);
    let identity = &factory.descriptor().identity;
    let binding: ProjectSourceBinding = serde_json::from_value(json!({
        "binding": "input",
        "connector": {
            "provider": identity.provider.as_ref(),
            "name": identity.name.as_ref(),
            "version": identity.version.as_ref(),
        },
        "options": options,
        "schema": schema,
    }))?;
    let mut source = factory.open_project_source(&binding, &endpoint).await?;
    source.open(None).await?;
    if matches!(scenario.as_str(), "file-sink" | "clickhouse-sink") {
        let mut sink = if scenario == "file-sink" {
            let options = serde_json::from_value(json!({"path": ".", "output": "committed"}))?;
            FileSinkFactory::new().open(&options, &endpoint).await?
        } else {
            let options = serde_json::from_value(json!({
                "table": "observed", "pipeline": "connector_benchmark", "output": "observed"
            }))?;
            let destination = Endpoint(std::env::var("CONNECTOR_CLICKHOUSE_URL")?);
            ClickHouseSinkFactory::new()
                .open(&options, &destination)
                .await?
        };
        sink.open().await?;
        while let Some(event) = source.next().await? {
            if let SourceEvent::Data { batch, .. } = event {
                let records = batch
                    .table_payload()?
                    .batches()
                    .iter()
                    .map(|record| record.project(&[0]))
                    .collect::<Result<Vec<_>, _>>()?;
                sink.write(&Batch::table(records, BatchMetadata::default())?)
                    .await?;
            }
        }
        sink.close().await?;
        return Ok(());
    }
    let mut output = BufWriter::new(std::io::stdout().lock());
    let mut count = 0;
    while let Some(event) = source.next().await? {
        if let SourceEvent::Data { batch, .. } = event {
            for record in batch.table_payload()?.batches() {
                let ids = record
                    .column_by_name("id")
                    .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
                    .ok_or("missing int64 id")?;
                for id in ids {
                    writeln!(output, "{{\"id\":{}}}", id.ok_or("null id")?)?;
                    count += 1;
                }
            }
            output.flush()?;
            if scenario != "file-source" && count >= expected {
                break;
            }
        }
    }
    Ok(())
}
