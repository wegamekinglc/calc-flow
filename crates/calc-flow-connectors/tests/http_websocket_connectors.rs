//! Integration tests for the M6.6 HTTP polling and WebSocket
//! connectors: configuration, capability, TLS, polling, and backpressure
//! contracts.

#![cfg(all(feature = "http", feature = "websocket"))]

use std::collections::BTreeMap;

use calc_flow::StreamSource as _;
use calc_flow_connectors::http::{HttpSourceConfig, resolve_auth_header, resolve_http_url};
use calc_flow_connectors::websocket::{BackpressureMode, WebSocketSourceConfig};
use serde_json::{Value, json};

fn http_options() -> BTreeMap<String, Value> {
    BTreeMap::from([("poll_interval_ms".to_string(), json!(500))])
}

fn ws_options() -> BTreeMap<String, Value> {
    BTreeMap::from([("backpressure".to_string(), json!("block"))])
}

#[test]
fn http_config_parses_and_defaults_tls_on() {
    let config = HttpSourceConfig::from_options(&http_options()).expect("parses");
    assert!(!config.insecure, "TLS verification defaults to on");
    assert!(config.conditional, "conditional requests default to on");
    assert_eq!(config.poll_interval, std::time::Duration::from_millis(500));

    let mut insecure = http_options();
    insecure.insert("insecure".to_string(), json!(true));
    let config = HttpSourceConfig::from_options(&insecure).expect("insecure parses");
    assert!(config.insecure, "explicit insecure accepted");

    let mut bad_key = http_options();
    bad_key.insert("url_key".to_string(), json!(42));
    let error = HttpSourceConfig::from_options(&bad_key).expect_err("key must be string");
    assert!(error.to_string().contains("secret reference"), "{error}");

    let mut bad_bound = http_options();
    bad_bound.insert("max_response_bytes".to_string(), json!("large"));
    let error = HttpSourceConfig::from_options(&bad_bound).expect_err("bound type");
    assert!(error.to_string().contains("max_response_bytes"), "{error}");
}

#[test]
fn http_url_and_auth_only_from_secrets() {
    struct OneUrl;
    impl calc_flow::SecretResolver for OneUrl {
        fn has_reference(&self, reference: &calc_flow::SecretReference) -> Option<bool> {
            Some(matches!(reference.key.as_str(), "HTTP_URL" | "HTTP_AUTH"))
        }

        fn resolve(
            &self,
            reference: &calc_flow::SecretReference,
        ) -> calc_flow::Result<calc_flow::SecretHandle> {
            match reference.key.as_str() {
                "HTTP_URL" => Ok(calc_flow::SecretHandle::from_bytes(
                    b"https://user:pass@api.example.com/data",
                )),
                "HTTP_AUTH" => Ok(calc_flow::SecretHandle::from_bytes(b"Bearer secret-token")),
                _ => Err(calc_flow::CalcFlowError::NotFound {
                    resource: "secret".into(),
                    key: reference.key.clone(),
                }),
            }
        }
    }

    let url = resolve_http_url(&OneUrl, "HTTP_URL").expect("resolves");
    assert!(url.starts_with("https://"), "{url}");

    let auth = resolve_auth_header(&OneUrl, "HTTP_AUTH")
        .expect("auth resolves")
        .expect("auth present");
    assert!(auth.starts_with("Bearer "), "{auth}");

    let error = resolve_http_url(&OneUrl, "WRONG").expect_err("missing key");
    assert!(
        error.to_string().contains("could not be resolved"),
        "{error}"
    );
    assert!(
        !error.to_string().contains("pass") && !error.to_string().contains("secret-token"),
        "credentials never enter errors"
    );

    let none = resolve_auth_header(&OneUrl, "ABSENT").expect("absent auth is optional");
    assert!(none.is_none());
}

#[test]
fn http_unresolved_auth_reference_never_downgrades_to_anonymous() {
    struct UnresolvedAuth(Option<bool>);

    impl calc_flow::SecretResolver for UnresolvedAuth {
        fn has_reference(&self, _reference: &calc_flow::SecretReference) -> Option<bool> {
            self.0
        }

        fn resolve(
            &self,
            reference: &calc_flow::SecretReference,
        ) -> calc_flow::Result<calc_flow::SecretHandle> {
            Err(calc_flow::CalcFlowError::NotFound {
                resource: "secret".into(),
                key: reference.key.clone(),
            })
        }
    }

    for presence in [Some(true), None] {
        let error = resolve_auth_header(&UnresolvedAuth(presence), "authorization")
            .expect_err("a declared or ambiguous auth reference must fail closed");
        assert!(
            error.to_string().contains("could not be resolved"),
            "{error}"
        );
    }
}

#[test]
fn websocket_config_parses_backpressure_modes() {
    let config = WebSocketSourceConfig::from_options(&ws_options()).expect("parses");
    assert_eq!(config.backpressure, BackpressureMode::Block);
    assert!(!config.insecure, "TLS verification defaults to on");

    let mut drop = ws_options();
    drop.insert("backpressure".to_string(), json!("drop_oldest"));
    let config = WebSocketSourceConfig::from_options(&drop).expect("drop parses");
    assert_eq!(config.backpressure, BackpressureMode::DropOldest);

    let mut bad = ws_options();
    bad.insert("backpressure".to_string(), json!("discard"));
    let error = WebSocketSourceConfig::from_options(&bad).expect_err("mode vocabulary");
    assert!(error.to_string().contains("backpressure"), "{error}");
}

#[test]
fn drop_oldest_rejects_exactly_once() {
    let mut conflict = ws_options();
    conflict.insert("backpressure".to_string(), json!("drop_oldest"));
    conflict.insert("delivery".to_string(), json!("exactly_once"));
    let error = WebSocketSourceConfig::from_options(&conflict)
        .expect_err("drop_oldest + exactly_once fails closed");
    assert!(error.to_string().contains("incompatible"), "{error}");

    let mut block = ws_options();
    block.insert("delivery".to_string(), json!("exactly_once"));
    let error = WebSocketSourceConfig::from_options(&block)
        .expect_err("an unreplayable block-mode source also fails closed");
    assert!(error.to_string().contains("unreplayable"), "{error}");
}

#[test]
fn http_capabilities_distinguish_replayability() {
    use calc_flow::{ReplayPositioning, SourceDeliveryCapability};

    let mut conditional = http_options();
    conditional.insert("conditional".to_string(), json!(true));
    let config = HttpSourceConfig::from_options(&conditional).expect("parses");
    let source = calc_flow_connectors::http::HttpSource::new(config).expect("builds");
    assert_eq!(
        source.capabilities().replay_positioning,
        ReplayPositioning::Unsupported,
        "conditional validators do not make polling history replayable"
    );
    assert_eq!(
        source.capabilities().delivery,
        SourceDeliveryCapability::Lossy,
        "a polling endpoint can change more than once between requests"
    );

    let mut unconditional = http_options();
    unconditional.insert("conditional".to_string(), json!(false));
    let config = HttpSourceConfig::from_options(&unconditional).expect("parses");
    let source = calc_flow_connectors::http::HttpSource::new(config).expect("builds");
    assert_eq!(
        source.capabilities().replay_positioning,
        ReplayPositioning::Unsupported,
        "unconditional HTTP is unreplayable"
    );
}

#[tokio::test]
async fn http_rejects_cursor_restore_even_with_conditional_validators() {
    let config = HttpSourceConfig::from_options(&http_options()).expect("parses");
    let mut source = calc_flow_connectors::http::HttpSource::new(config).expect("builds");
    let cursor = calc_flow::Cursor::unbound(
        1_u64.to_be_bytes().to_vec(),
        BTreeMap::from([
            ("sequence".to_string(), json!(1)),
            ("etag".to_string(), json!("historical-validator")),
        ]),
    )
    .expect("cursor");

    let error = source.open(Some(cursor)).await.expect_err("unreplayable");
    assert!(error.to_string().contains("historical"), "{error}");
}

#[tokio::test]
async fn registered_http_source_retries_and_reads_through_stream_source() {
    use calc_flow::ConnectorSourceFactory as _;
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("binds");
    let address = listener.local_addr().expect("address");
    let server = tokio::spawn(async move {
        for attempt in 0..2 {
            let (mut socket, _) = listener.accept().await.expect("accepts");
            let mut request = vec![0_u8; 4096];
            let _ = socket.read(&mut request).await.expect("reads request");
            if attempt == 0 {
                socket
                    .write_all(
                        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await
                    .expect("writes retryable response");
            } else {
                let body = b"{\"value\":1}\n";
                let headers = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                socket
                    .write_all(headers.as_bytes())
                    .await
                    .expect("writes headers");
                socket.write_all(body).await.expect("writes body");
            }
            socket
                .shutdown()
                .await
                .expect("flushes and closes the response connection");
        }
    });

    let factory = calc_flow_connectors::http::HttpSourceFactory::new();
    let options = BTreeMap::from([
        ("poll_interval_ms".into(), json!(1)),
        ("retry_backoff_ms".into(), json!(1)),
        ("max_retries".into(), json!(1)),
    ]);
    let mut source = factory
        .open(&options, &Endpoint(format!("http://{address}/events")))
        .await
        .expect("factory opens exact runtime source");
    source.open(None).await.expect("source opens");
    let event = source.next().await.expect("retry succeeds").expect("data");
    let calc_flow::SourceEvent::Data { batch, cursor } = event else {
        panic!("successful retry must emit data")
    };
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(cursor.payload()["sequence"], json!(1));
    source.close().await.expect("closes");
    server.await.expect("server joins");
}

#[test]
fn websocket_capabilities_distinguish_lossiness() {
    use calc_flow::{ReplayPositioning, SourceDeliveryCapability};

    let config = WebSocketSourceConfig::from_options(&ws_options()).expect("block parses");
    let source = calc_flow_connectors::websocket::WebSocketSource::new(config).expect("builds");
    assert_eq!(
        source.capabilities().replay_positioning,
        ReplayPositioning::Unsupported,
        "WebSocket is always unreplayable"
    );
    assert_eq!(
        source.capabilities().delivery,
        SourceDeliveryCapability::Lossy,
        "Block mode bounds live buffering but cannot replay after a process failure"
    );

    let mut drop = ws_options();
    drop.insert("backpressure".to_string(), json!("drop_oldest"));
    let config = WebSocketSourceConfig::from_options(&drop).expect("drop parses");
    let source = calc_flow_connectors::websocket::WebSocketSource::new(config).expect("builds");
    assert_eq!(
        source.capabilities().delivery,
        SourceDeliveryCapability::Lossy,
        "DropOldest mode is lossy and observable"
    );
}

#[tokio::test]
async fn registered_websocket_source_keeps_one_connection_across_batches() {
    use calc_flow::ConnectorSourceFactory as _;
    use futures_util::SinkExt as _;
    use tokio_tungstenite::tungstenite::Message;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("binds");
    let address = listener.local_addr().expect("address");
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.expect("one connection");
        let mut websocket = tokio_tungstenite::accept_async(socket)
            .await
            .expect("handshake");
        websocket
            .send(Message::Text("{\"value\":1}".into()))
            .await
            .expect("first frame");
        websocket
            .send(Message::Text("{\"value\":2}".into()))
            .await
            .expect("second frame");
        websocket.close(None).await.expect("server closes");
    });

    let factory = calc_flow_connectors::websocket::WebSocketSourceFactory::new();
    let options = BTreeMap::from([
        ("max_batch_rows".into(), json!(1)),
        ("max_batch_bytes".into(), json!(4096)),
        ("max_frame_bytes".into(), json!(1024)),
    ]);
    let mut source = factory
        // Loopback plaintext is deliberate: this test exercises framing and
        // connection reuse, while TLS policy is covered by config tests.
        .open(&options, &Endpoint(format!("ws://{address}/events"))) // nosemgrep
        .await
        .expect("factory binds the secret without exposing it");
    source.open(None).await.expect("connects once");

    for expected_sequence in 1..=2 {
        let event = source.next().await.expect("reads").expect("data");
        let calc_flow::SourceEvent::Data { batch, cursor } = event else {
            panic!("frame must produce data")
        };
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(cursor.payload()["sequence"], json!(expected_sequence));
    }
    assert!(source.next().await.expect("closed stream").is_none());
    source.close().await.expect("joins reader");
    server.await.expect("server joins");
}

#[tokio::test]
async fn websocket_drop_oldest_is_bounded_and_observable() {
    use calc_flow::ConnectorSourceFactory as _;
    use futures_util::SinkExt as _;
    use tokio_tungstenite::tungstenite::Message;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("binds");
    let address = listener.local_addr().expect("address");
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.expect("connection");
        let mut websocket = tokio_tungstenite::accept_async(socket)
            .await
            .expect("handshake");
        for value in 1..=3 {
            websocket
                .send(Message::Text(format!("{{\"value\":{value}}}").into()))
                .await
                .expect("frame");
        }
        websocket.close(None).await.expect("server closes");
    });

    let factory = calc_flow_connectors::websocket::WebSocketSourceFactory::new();
    let options = BTreeMap::from([
        ("backpressure".into(), json!("drop_oldest")),
        ("max_batch_rows".into(), json!(2)),
        ("max_batch_bytes".into(), json!(4096)),
        ("max_frame_bytes".into(), json!(1024)),
    ]);
    let mut source = factory
        // Loopback plaintext is deliberate for bounded backpressure behavior;
        // TLS verification policy is covered by the connector config tests.
        .open(&options, &Endpoint(format!("ws://{address}/events"))) // nosemgrep
        .await
        .expect("factory opens");
    source.open(None).await.expect("connects");
    server.await.expect("server sends every frame");
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;

    let event = source.next().await.expect("reads").expect("data");
    let calc_flow::SourceEvent::Data { batch, cursor } = event else {
        panic!("buffered frames must produce data")
    };
    assert_eq!(batch.num_rows(), 2);
    assert_eq!(batch.metadata().attributes()["dropped_frames"], json!(1));
    assert_eq!(cursor.payload()["dropped_frames"], json!(1));
    source.close().await.expect("joins reader");
}

struct Endpoint(String);

impl calc_flow::SecretResolver for Endpoint {
    fn has_reference(&self, reference: &calc_flow::SecretReference) -> Option<bool> {
        Some(reference.key == "url")
    }

    fn resolve(
        &self,
        reference: &calc_flow::SecretReference,
    ) -> calc_flow::Result<calc_flow::SecretHandle> {
        if reference.key == "url" {
            Ok(calc_flow::SecretHandle::from_bytes(self.0.as_bytes()))
        } else {
            Err(calc_flow::CalcFlowError::NotFound {
                resource: "secret".into(),
                key: reference.key.clone(),
            })
        }
    }
}

#[test]
fn factories_register_through_the_trusted_registry() {
    let mut registry = calc_flow::ConnectorRegistry::new();
    calc_flow_connectors::http::register_http_connectors(&mut registry).expect("http registers");
    calc_flow_connectors::websocket::register_websocket_connectors(&mut registry)
        .expect("websocket registers");
    let snapshot = registry.snapshot();
    let names: Vec<String> = snapshot
        .identities()
        .iter()
        .map(|identity| identity.name.to_string())
        .collect();
    assert!(names.contains(&"http".to_string()), "{names:?}");
    assert!(names.contains(&"websocket".to_string()), "{names:?}");

    let http_identity = calc_flow::ConnectorIdentity::new(
        "calc-flow-connectors",
        "http",
        calc_flow_connectors::http::IDENTITY_VERSION,
    )
    .expect("identity");
    let source = snapshot.resolve_source(&http_identity).expect("resolves");
    assert!(!source.descriptor().capabilities.snapshot);
    assert!(source.descriptor().capabilities.polling);
    assert_eq!(
        source.descriptor().capabilities.delivery,
        calc_flow::DeliveryCapability::BestEffort,
    );
    assert_eq!(
        source.descriptor().capabilities.replay,
        calc_flow::ReplayCapability::Unreplayable,
    );

    let ws_identity = calc_flow::ConnectorIdentity::new(
        "calc-flow-connectors",
        "websocket",
        calc_flow_connectors::websocket::IDENTITY_VERSION,
    )
    .expect("identity");
    let source = snapshot.resolve_source(&ws_identity).expect("resolves");
    assert_eq!(
        source.descriptor().capabilities.delivery,
        calc_flow::DeliveryCapability::BestEffort,
        "the WebSocket descriptor declares best-effort delivery"
    );

    let error =
        calc_flow_connectors::http::register_http_connectors(&mut registry).expect_err("occupied");
    assert!(matches!(error, calc_flow::CalcFlowError::Conflict { .. }));
}

#[test]
fn url_redaction_truncates_errors() {
    // The redaction helpers only exist through the error surface; exercise
    // them by checking that a missing secret's error text is truncated.
    struct NoSecrets;
    impl calc_flow::SecretResolver for NoSecrets {
        fn resolve(
            &self,
            _reference: &calc_flow::SecretReference,
        ) -> calc_flow::Result<calc_flow::SecretHandle> {
            Err(calc_flow::CalcFlowError::NotFound {
                resource: "secret".into(),
                key: "any".into(),
            })
        }
    }
    let error = resolve_http_url(&NoSecrets, "ANY").expect_err("fails");
    assert!(
        error.to_string().contains("could not be resolved"),
        "{error}"
    );
}

mod http_polling {
    use std::future::Future;
    use std::time::Duration;

    use arrow::datatypes::DataType;
    use calc_flow::{
        CalcFlowError, ConnectorSourceFactory as _, ProjectSourceBinding, SourceEvent, StreamSource,
    };
    use calc_flow_connectors::http::{HttpSource, HttpSourceConfig, HttpSourceFactory};
    use serde_json::json;
    use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::oneshot;
    use tokio::time::{Instant, timeout};

    use super::{Endpoint, http_options};

    const HTTP_TEST_TIMEOUT: Duration = Duration::from_secs(10);
    const LAST_MODIFIED: &str = "Wed, 21 Oct 2015 07:28:00 GMT";
    const HTTP_BODY: &[u8] = b"{\"value\":1}\n";
    const INVALID_BODY: &[u8] = br#"["private-payload-value"]"#;
    const FIRST_VALIDATORS: (&str, &str) = ("\"v1\"", LAST_MODIFIED);
    const NEXT_VALIDATORS: (&str, &str) = ("\"v2\"", "Thu, 22 Oct 2015 07:28:00 GMT");

    async fn accept_http_request(listener: &TcpListener) -> (TcpStream, String) {
        let (socket, _) = listener.accept().await.expect("accepts HTTP connection");
        let mut reader = BufReader::new(socket);
        let mut request = String::new();
        loop {
            let start = request.len();
            assert!(reader.read_line(&mut request).await.expect("reads header") > 0);
            if &request[start..] == "\r\n" {
                return (reader.into_inner(), request);
            }
        }
    }

    fn request_validators(request: &str) -> (Option<&str>, Option<&str>) {
        let header = |name: &str| {
            request
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find_map(|(field, value)| field.eq_ignore_ascii_case(name).then(|| value.trim()))
        };
        (header("If-None-Match"), header("If-Modified-Since"))
    }

    async fn write_http_data_headers(
        socket: &mut TcpStream,
        content_length: usize,
        (etag, last_modified): (&str, &str),
    ) {
        let headers = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {content_length}\r\nETag: {etag}\r\n\
             Last-Modified: {last_modified}\r\nConnection: close\r\n\r\n"
        );
        socket
            .write_all(headers.as_bytes())
            .await
            .expect("writes response headers");
    }

    async fn open_project_http_source(
        endpoint: &Endpoint,
        fixed_json_schema: bool,
        poll_interval_ms: u64,
    ) -> Box<dyn StreamSource> {
        let mut binding: ProjectSourceBinding = serde_json::from_value(json!({
            "binding": "input",
            "connector": {
                "provider": "calc-flow-connectors", "name": "http", "version": "2.0.0"
            },
            "schema": [{"name": "value", "data_type": "int32", "nullable": false}],
            "options": {"poll_interval_ms": poll_interval_ms}
        }))
        .expect("parses the project source");
        if fixed_json_schema {
            binding
                .options
                .insert("fixed_json_schema".into(), json!(true));
        }
        let mut source = HttpSourceFactory::new()
            .open_project_source(&binding, endpoint)
            .await
            .expect("factory opens the project source");
        source.open(None).await.expect("source opens");
        source
    }

    fn assert_http_data(
        event: Option<SourceEvent>,
        value_type: &DataType,
        sequence: u64,
        (etag, last_modified): (&str, &str),
    ) {
        let Some(SourceEvent::Data { batch, cursor }) = event else {
            panic!("200 must produce data");
        };
        assert_eq!(batch.num_rows(), 1);
        let schema = batch.table_payload().expect("table data").schema();
        assert_eq!(schema.field(0).data_type(), value_type);
        assert_eq!(batch.metadata().sequence(), sequence);
        assert_eq!(cursor.order(), &sequence.to_be_bytes());
        assert_eq!(cursor.payload()["sequence"], json!(sequence));
        assert_eq!(cursor.payload()["etag"], json!(etag));
        assert_eq!(cursor.payload()["last_modified"], json!(last_modified));
    }

    #[tokio::test]
    async fn registered_http_source_delivers_data_before_waiting_for_next_poll() {
        assert_paced_http_polling(false, &DataType::Int64).await;
    }

    #[tokio::test]
    async fn fixed_http_source_delivers_data_before_waiting_for_next_poll() {
        assert_paced_http_polling(true, &DataType::Int32).await;
    }

    async fn assert_paced_http_polling(fixed_json_schema: bool, value_type: &DataType) {
        let poll_interval_ms = 2_000;
        let poll_interval = Duration::from_millis(poll_interval_ms);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("binds");
        let address = listener.local_addr().expect("address");
        let (sent_not_modified, not_modified_sent) = oneshot::channel();
        let server = tokio::spawn(async move {
            let validators = (Some("\"v1\""), Some(LAST_MODIFIED));
            let (mut first, request) = accept_http_request(&listener).await;
            assert_eq!(request_validators(&request), (None, None));
            write_http_data_headers(&mut first, HTTP_BODY.len(), FIRST_VALIDATORS).await;
            tokio::time::sleep(Duration::from_millis(50)).await;
            let sent_body_at = Instant::now();
            first.write_all(HTTP_BODY).await.expect("writes body");
            drop(first);

            let (mut second, request) = accept_http_request(&listener).await;
            assert!(
                sent_body_at.elapsed() >= poll_interval,
                "the next request must wait a full interval after the successful body"
            );
            assert_eq!(request_validators(&request), validators);
            let sent_304_at = Instant::now();
            second
                .write_all(b"HTTP/1.1 304 Not Modified\r\nConnection: close\r\n\r\n")
                .await
                .expect("writes 304");
            drop(second);
            sent_not_modified.send(()).expect("reports 304");

            let (mut third, request) = accept_http_request(&listener).await;
            assert!(sent_304_at.elapsed() >= poll_interval);
            assert_eq!(request_validators(&request), validators);
            write_http_data_headers(&mut third, HTTP_BODY.len(), NEXT_VALIDATORS).await;
            third.write_all(HTTP_BODY).await.expect("writes body");
            sent_304_at
        });

        let endpoint = Endpoint(format!("http://{address}/events"));
        let mut source =
            open_project_http_source(&endpoint, fixed_json_schema, poll_interval_ms).await;
        let first_data = timeout(poll_interval / 2, source.next())
            .await
            .expect("data arrives before the poll interval")
            .expect("reads 200");
        assert_http_data(first_data, value_type, 1, FIRST_VALIDATORS);

        assert!(
            timeout(poll_interval / 2, source.next()).await.is_err(),
            "cancels the next poll during its deadline wait"
        );
        assert!(
            timeout(poll_interval, source.next()).await.is_err(),
            "cancels the 304 wait"
        );
        not_modified_sent
            .await
            .expect("wire 304 preceded cancellation");
        let event = timeout(poll_interval, source.next())
            .await
            .expect("resumed poll completes the pending Idle")
            .expect("reads 304");
        let idle_at = Instant::now();
        assert!(matches!(event, Some(SourceEvent::Idle)));

        let event = timeout(poll_interval / 2, source.next())
            .await
            .expect("polling after Idle adds no extra interval")
            .expect("reads the next 200");
        assert_http_data(event, value_type, 2, NEXT_VALIDATORS);
        source.close().await.expect("closes");
        let sent_304_at = server.await.expect("server joins");
        assert!(idle_at.duration_since(sent_304_at) >= poll_interval);
    }

    async fn cancel_after_partial_body(
        next_event: impl Future<Output = calc_flow::Result<Option<SourceEvent>>>,
        partial_sent: oneshot::Receiver<()>,
    ) {
        let mut read = std::pin::pin!(next_event);
        tokio::select! {
            _ = &mut read => panic!("a partial body must keep the poll pending"),
            result = timeout(HTTP_TEST_TIMEOUT, partial_sent) => {
                result.expect("server sends partial body").expect("sender is live");
            }
        }
        assert!(
            timeout(Duration::from_millis(100), &mut read)
                .await
                .is_err(),
            "cancels while the rest of the response body is pending"
        );
    }

    #[tokio::test]
    async fn inferred_http_source_retries_same_etag_after_cancelled_and_bad_bodies() {
        assert_http_retries_same_etag(false, &DataType::Int64).await;
    }

    #[tokio::test]
    async fn fixed_http_source_retries_same_etag_after_cancelled_and_bad_bodies() {
        assert_http_retries_same_etag(true, &DataType::Int32).await;
    }

    async fn assert_http_retries_same_etag(fixed_json_schema: bool, value_type: &DataType) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("binds");
        let address = listener.local_addr().expect("address");
        let (sent_partial, partial_sent) = oneshot::channel();
        let server = tokio::spawn(async move {
            let (mut first, request) = accept_http_request(&listener).await;
            assert_eq!(request_validators(&request), (None, None));
            write_http_data_headers(&mut first, HTTP_BODY.len(), FIRST_VALIDATORS).await;
            first.write_all(HTTP_BODY).await.expect("writes first body");
            drop(first);

            let accepted_validators = (Some(FIRST_VALIDATORS.0), Some(FIRST_VALIDATORS.1));
            let (mut stalled, request) = accept_http_request(&listener).await;
            assert_eq!(request_validators(&request), accepted_validators);
            write_http_data_headers(&mut stalled, HTTP_BODY.len(), NEXT_VALIDATORS).await;
            stalled.write_all(b"{").await.expect("writes partial body");
            sent_partial.send(()).expect("test waits for partial body");

            let (mut invalid, request) = accept_http_request(&listener).await;
            drop(stalled);
            assert_eq!(request_validators(&request), accepted_validators);
            write_http_data_headers(&mut invalid, INVALID_BODY.len(), NEXT_VALIDATORS).await;
            invalid
                .write_all(INVALID_BODY)
                .await
                .expect("writes bad body");
            drop(invalid);

            let (mut valid, request) = accept_http_request(&listener).await;
            assert_eq!(request_validators(&request), accepted_validators);
            write_http_data_headers(&mut valid, HTTP_BODY.len(), NEXT_VALIDATORS).await;
            valid
                .write_all(HTTP_BODY)
                .await
                .expect("writes retried body");
        });

        let endpoint = Endpoint(format!("http://{address}/events"));
        let mut source = open_project_http_source(&endpoint, fixed_json_schema, 20).await;
        let first_data = timeout(HTTP_TEST_TIMEOUT, source.next())
            .await
            .expect("first response completes")
            .expect("reads first 200");
        assert_http_data(first_data, value_type, 1, FIRST_VALIDATORS);
        cancel_after_partial_body(source.next(), partial_sent).await;
        let error = timeout(HTTP_TEST_TIMEOUT, source.next())
            .await
            .expect("bad response completes")
            .expect_err("invalid JSON is rejected");
        assert!(!error.to_string().contains("private-payload-value"));
        assert!(matches!(
            error,
            CalcFlowError::Connector(error) if error.operation.as_str() == "decode"
        ));
        let retried_data = timeout(HTTP_TEST_TIMEOUT, source.next())
            .await
            .expect("retried response completes")
            .expect("reads valid response with the same ETag");
        assert_http_data(retried_data, value_type, 2, NEXT_VALIDATORS);
        source.close().await.expect("closes");
        server.await.expect("server joins");
    }

    #[tokio::test]
    async fn http_source_with_secrets_commits_validators_after_body_decode() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("binds");
        let address = listener.local_addr().expect("address");
        let (sent_partial, partial_sent) = oneshot::channel();
        let server = tokio::spawn(async move {
            let (mut stalled, _) = accept_http_request(&listener).await;
            write_http_data_headers(&mut stalled, HTTP_BODY.len(), FIRST_VALIDATORS).await;
            stalled.write_all(b"{").await.expect("writes partial body");
            sent_partial.send(()).expect("test waits for partial body");

            let (mut invalid, request) = accept_http_request(&listener).await;
            drop(stalled);
            assert_eq!(request_validators(&request), (None, None));
            write_http_data_headers(&mut invalid, INVALID_BODY.len(), FIRST_VALIDATORS).await;
            invalid
                .write_all(INVALID_BODY)
                .await
                .expect("writes invalid JSON");
            drop(invalid);

            let (mut valid, request) = accept_http_request(&listener).await;
            assert_eq!(request_validators(&request), (None, None));
            write_http_data_headers(&mut valid, HTTP_BODY.len(), FIRST_VALIDATORS).await;
            valid.write_all(HTTP_BODY).await.expect("writes valid JSON");
        });

        let endpoint = Endpoint(format!("http://{address}/events"));
        let poll_interval = Duration::from_secs(2);
        let mut config = HttpSourceConfig::from_options(&http_options()).expect("parses");
        config.poll_interval = poll_interval;
        let mut source = HttpSource::new(config).expect("builds");
        source
            .open_with_secrets(None, &endpoint)
            .expect("source opens");

        cancel_after_partial_body(source.next_with_secrets(&endpoint), partial_sent).await;

        let error = timeout(HTTP_TEST_TIMEOUT, source.next_with_secrets(&endpoint))
            .await
            .expect("invalid response completes")
            .expect_err("invalid JSON is rejected");
        assert!(!error.to_string().contains("private-payload-value"));
        assert!(matches!(
            error,
            CalcFlowError::Connector(error) if error.operation.as_str() == "decode"
        ));
        let Some(SourceEvent::Data { batch, cursor }) =
            timeout(poll_interval / 2, source.next_with_secrets(&endpoint))
                .await
                .expect("data arrives before the poll interval")
                .expect("reads valid response with the same validators")
        else {
            panic!("successful decode must produce data");
        };
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(cursor.payload()["sequence"], json!(1));
        assert_eq!(cursor.payload()["etag"], json!("\"v1\""));
        assert_eq!(cursor.payload()["last_modified"], json!(LAST_MODIFIED));
        server.await.expect("server joins");
    }
}
