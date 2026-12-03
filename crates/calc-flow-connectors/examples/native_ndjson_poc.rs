//! Loopback, fixed-schema WebSocket-to-NDJSON worker for the DAL-591 comparison.

use std::{collections::BTreeMap, io::Write, sync::Arc};

use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow_json::ReaderBuilder;
use async_trait::async_trait;
use calc_flow::{
    Batch, BatchKind, BatchMetadata, CalcFlowError, Cursor, ExpressionOperator, FormatEncoder,
    JobState, JsonMap, NativeWatermarkCapability, PipelineBuilder, Port, ReplayPositioning, Result,
    SinkBinding, SourceBinding, SourceCapabilities, SourceDeliveryCapability, SourceEvent,
    SourceSchema, StreamRequirements, StreamSink, StreamSource, StreamingRunner, UdfRegistry,
    WatermarkPolicy,
};
use calc_flow_connectors::json_lines::JsonLinesCodec;
use futures_util::StreamExt;
use tokio::net::TcpStream;
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, connect_async_with_config,
    tungstenite::{Message, protocol::WebSocketConfig},
};

const MAX_ROWS: usize = 512;
const MAX_BYTES: usize = 64 * 1024;
type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

fn input_error(message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: "websocket_ndjson".to_owned(),
        message: message.to_owned(),
    }
}

struct WebSocketInput {
    endpoint: String,
    schema: SchemaRef,
    socket: Option<Socket>,
    sequence: u64,
}

async fn read_batch(socket: &mut Socket, schema: &SchemaRef) -> Result<Option<Batch>> {
    while let Some(message) = socket.next().await {
        let payload = match message.map_err(|_| input_error("frame receive failed"))? {
            Message::Binary(payload) => payload,
            Message::Text(payload) => payload.into(),
            Message::Close(_) => return Ok(None),
            _ => continue,
        };
        return decode_batch(&payload, schema).map(Some);
    }
    Ok(None)
}

fn decode_batch(payload: &[u8], schema: &SchemaRef) -> Result<Batch> {
    let mut reader = ReaderBuilder::new(schema.clone())
        .with_batch_size(MAX_ROWS + 1)
        .build(std::io::Cursor::new(payload))
        .map_err(|_| input_error("cannot start NDJSON decode"))?;
    let record = reader
        .next()
        .ok_or_else(|| input_error("expected a nonempty NDJSON frame"))?
        .map_err(|_| input_error("invalid NDJSON for the fixed schema"))?;
    if record.num_rows() > MAX_ROWS {
        return Err(input_error("NDJSON frame exceeds the row limit"));
    }
    Batch::table(vec![record], BatchMetadata::default())
}

#[async_trait]
impl StreamSource for WebSocketInput {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::Unsupported,
            delivery: SourceDeliveryCapability::Lossy,
            max_batch_rows: MAX_ROWS,
            max_batch_bytes: MAX_BYTES,
            schema: SourceSchema::Exact(self.schema.clone()),
            native_watermarks: NativeWatermarkCapability::NeverEmits,
        }
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        if cursor.is_some() {
            return Err(input_error("the loopback source has no replay"));
        }
        let config = WebSocketConfig::default()
            .max_message_size(Some(MAX_BYTES))
            .max_frame_size(Some(MAX_BYTES));
        let (socket, _) = connect_async_with_config(&self.endpoint, Some(config), true)
            .await
            .map_err(|_| input_error("connection failed"))?;
        self.socket = Some(socket);
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        let socket = self
            .socket
            .as_mut()
            .ok_or_else(|| input_error("the source is closed"))?;
        let Some(batch) = read_batch(socket, &self.schema).await? else {
            return Ok(None);
        };
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| input_error("frame sequence exhausted"))?;
        let cursor = Cursor::unbound(self.sequence.to_be_bytes().to_vec(), JsonMap::new())?;
        Ok(Some(SourceEvent::Data { batch, cursor }))
    }

    async fn close(&mut self) -> Result<()> {
        self.socket = None;
        Ok(())
    }
}

struct NdjsonOutput(JsonLinesCodec);

#[async_trait]
impl StreamSink for NdjsonOutput {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        let body = self.0.encode(batch)?;
        // Pipe writes can block under backpressure. Await completion before the next batch.
        tokio::task::spawn_blocking(move || {
            let mut stdout = std::io::stdout().lock();
            stdout.write_all(&body).and_then(|()| stdout.flush())
        })
        .await
        .map_err(|error| CalcFlowError::Internal {
            message: error.to_string(),
        })?
        .map_err(|source| CalcFlowError::Io {
            path: "stdout".to_owned(),
            source,
        })
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

fn projection(fields: &[Field]) -> Result<ExpressionOperator> {
    let input = Port::new("input", BatchKind::Table, true, Some(fields.to_vec()))?;
    let output = Port::new(
        "output",
        BatchKind::Table,
        true,
        Some(vec![
            fields[0].clone(),
            Field::new("y", DataType::Int64, true),
        ]),
    )?;
    ExpressionOperator::new(
        "projection",
        "",
        vec!["id".to_owned(), "x * 2 + 1 AS y".to_owned()],
        Some("k < 8".to_owned()),
        vec![],
    )?
    .with_ports(input, output)
}

fn runner(endpoint: String) -> Result<StreamingRunner> {
    let fields: Vec<_> = ["id", "k", "x"]
        .into_iter()
        .map(|name| Field::new(name, DataType::Int64, true))
        .collect();
    let operator = projection(&fields)?;
    let plan = PipelineBuilder::new("native-ndjson-poc")?
        .add_node("projection", Box::new(operator))?
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
        )?;
    let source = SourceBinding::new(WebSocketInput {
        endpoint,
        schema: Arc::new(Schema::new(fields)),
        socket: None,
        sequence: 0,
    })
    .with_watermark_policy(WatermarkPolicy::Disabled { idle_timeout: None });
    let sink = SinkBinding::ordinary("ndjson", NdjsonOutput(JsonLinesCodec::new("1")?))?;
    let sources = BTreeMap::from([(plan.source_binding_ids()[0].to_owned(), source)]);
    let sinks = BTreeMap::from([(plan.sink_binding_ids()[0].to_owned(), vec![sink])]);
    StreamingRunner::without_checkpoints(plan, sources, sinks)
}

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let endpoint = std::env::var("DAL_591_WS_URL")?;
    if !endpoint.starts_with("ws://127.0.0.1:") {
        return Err(input_error("expected the benchmark loopback endpoint").into());
    }
    let job = runner(endpoint)?.start().await?;
    let outcome = job.wait().await;
    if outcome.state != JobState::Completed {
        return Err(format!("{outcome:?}").into());
    }
    Ok(())
}
