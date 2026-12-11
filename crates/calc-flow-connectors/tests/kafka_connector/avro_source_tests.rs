use rdkafka::config::ClientConfig;
use rdkafka::mocking::MockCluster;
use rdkafka::producer::{FutureProducer, FutureRecord};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

use super::{
    Duration, Value, capture_compiled_kafka_source, fixed_ready_batch_project, json,
    next_kafka_data,
};

fn avro_project(topic: &str, broker: &str, registry: &TcpListener) -> Value {
    let mut project = fixed_ready_batch_project(broker, topic);
    let options = project["sources"][0]["options"].as_object_mut().unwrap();
    options.remove("fixed_json_schema");
    options.remove("max_messages_per_batch");
    options.insert("format".into(), json!("avro"));
    options.insert(
        "schema_registry".into(),
        json!({
            "url": format!("http://{}", registry.local_addr().unwrap()),
            "record_name": "orders.Event",
            "defaults": {"flag": null},
        }),
    );
    project
}

async fn produce(client: &FutureProducer, topic: &str, schema_id: u32, body: &[u8]) {
    let mut wire = vec![0];
    wire.extend(schema_id.to_be_bytes());
    wire.extend_from_slice(body);
    client
        .send(
            FutureRecord::<(), _>::to(topic).payload(&wire).partition(0),
            Duration::from_secs(5),
        )
        .await
        .unwrap();
}

async fn request(listener: &TcpListener, id: u32) -> TcpStream {
    let (socket, _) = listener.accept().await.unwrap();
    let mut socket = BufReader::new(socket);
    let mut first = String::new();
    socket.read_line(&mut first).await.unwrap();
    assert_eq!(first, format!("GET /schemas/ids/{id} HTTP/1.1\r\n"));
    loop {
        let mut line = String::new();
        assert_ne!(socket.read_line(&mut line).await.unwrap(), 0);
        if line == "\r\n" {
            return socket.into_inner();
        }
    }
}

async fn reply(mut socket: TcpStream, status: &str, response: &Value) {
    let body = response.to_string();
    socket
        .write_all(
            format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .await
        .unwrap();
}

fn schema(extra: bool) -> Value {
    let mut fields = vec![json!({"name":"a","type":"long"})];
    if extra {
        fields.insert(
            0,
            json!({"name":"extra","type":{"type":"string"},"default":""}),
        );
    }
    json!({"schema": json!({"type":"record","name":"orders.Event","fields":fields}).to_string()})
}

#[tokio::test]
async fn kafka_avro_cancelled_poll_retains_request_and_poison_stops_cursor() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let broker = MockCluster::new(1).unwrap();
    let topic = "avro-record-cursors";
    broker.create_topic(topic, 1, 1).unwrap();
    let bootstrap = broker.bootstrap_servers();
    let producer: FutureProducer = ClientConfig::new()
        .set("bootstrap.servers", &bootstrap)
        .create()
        .unwrap();
    let project = avro_project(topic, &bootstrap, &listener);
    let mut source = capture_compiled_kafka_source(project).await;
    source.open(None).await.unwrap();

    produce(&producer, topic, 1, &[20]).await;
    produce(&producer, topic, 2, &[2, b'X', 40]).await;
    produce(&producer, topic, 1, &[60]).await;
    produce(&producer, topic, 3, b"untrusted payload").await;
    produce(&producer, topic, 1, &[80]).await;

    let (accepted, wait_accepted) = oneshot::channel();
    let (release, wait_release) = oneshot::channel();
    let server = tokio::spawn(async move {
        let first = request(&listener, 1).await;
        accepted.send(()).unwrap();
        wait_release.await.unwrap();
        reply(first, "200 OK", &schema(false)).await;
        reply(request(&listener, 2).await, "200 OK", &schema(true)).await;
        for _ in 0..2 {
            reply(
                request(&listener, 3).await,
                "404 Not Found",
                &json!({"message":"untrusted schema response"}),
            )
            .await;
        }
    });

    tokio::select! {
        got = next_kafka_data(source.as_mut()) => panic!("held schema lookup returned {got:?}"),
        accepted = wait_accepted => accepted.unwrap(),
    }
    release.send(()).unwrap();
    let latest = assert_admitted_records(source.as_mut()).await;
    assert_poison(source.as_mut()).await;
    assert_poison(source.as_mut()).await;
    source.close().await.unwrap();
    source.open(Some(latest)).await.unwrap();
    assert_poison(source.as_mut()).await;
    server.await.unwrap();
    source.close().await.unwrap();
}

async fn assert_admitted_records(source: &mut dyn calc_flow::StreamSource) -> calc_flow::Cursor {
    let mut latest = None;
    for (index, value) in [10, 20, 30].into_iter().enumerate() {
        let (batch, cursor) = next_kafka_data(source).await.unwrap();
        let table = batch.table_payload().unwrap();
        let values = table.batches()[0]
            .column(0)
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap();
        assert_eq!(values.values().as_ref(), &[value]);
        assert!(table.batches()[0].column(1).is_null(0));
        assert_eq!(cursor.payload()["offsets"], json!({"0": index + 1}));
        latest = Some(cursor);
    }
    latest.unwrap()
}

async fn assert_poison(source: &mut dyn calc_flow::StreamSource) {
    let error = next_kafka_data(source).await.unwrap_err().to_string();
    assert!(error.contains("partition 0 offset 3"), "{error}");
    assert!(error.contains("unknown schema registry ID"), "{error}");
    assert!(!error.contains("untrusted"), "{error}");
}

#[tokio::test]
async fn kafka_avro_close_cancels_an_unanswered_registry_lookup() {
    use tokio::io::AsyncReadExt as _;

    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let broker = MockCluster::new(1).unwrap();
    let topic = "avro-close";
    broker.create_topic(topic, 1, 1).unwrap();
    let bootstrap = broker.bootstrap_servers();
    let producer: FutureProducer = ClientConfig::new()
        .set("bootstrap.servers", &bootstrap)
        .create()
        .unwrap();
    let mut source =
        capture_compiled_kafka_source(avro_project(topic, &bootstrap, &listener)).await;
    source.open(None).await.unwrap();
    produce(&producer, topic, 1, &[20]).await;

    let (accepted, wait_accepted) = oneshot::channel();
    let server = tokio::spawn(async move {
        let mut socket = request(&listener, 1).await;
        accepted.send(()).unwrap();
        let read = tokio::time::timeout(Duration::from_secs(2), socket.read_u8()).await;
        assert!(
            matches!(read, Ok(Err(error)) if error.kind() == std::io::ErrorKind::UnexpectedEof)
        );
    });
    tokio::select! {
        got = next_kafka_data(source.as_mut()) => panic!("unanswered lookup returned {got:?}"),
        accepted = wait_accepted => accepted.unwrap(),
    }
    source.close().await.unwrap();
    server.await.unwrap();
}
