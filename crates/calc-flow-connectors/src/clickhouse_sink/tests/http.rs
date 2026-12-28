use calc_flow::{CalcFlowError, RetentionClass, SinkDelivery};
use reqwest::Url;
use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use super::*;

fn ok(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

async fn serve(response: String) -> (String, JoinHandle<(Url, Vec<u8>)>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!(
        "http://{}/?database=warehouse&password=endpoint-secret",
        listener.local_addr().unwrap()
    );
    let request = tokio::spawn(async move {
        let (stream, _) = tokio::time::timeout(Duration::from_secs(5), listener.accept())
            .await
            .unwrap()
            .unwrap();
        let mut stream = BufReader::new(stream);
        let mut line = String::new();
        stream.read_line(&mut line).await.unwrap();
        let path = line.split_whitespace().nth(1).unwrap();
        let url = Url::parse(&format!("http://localhost{path}")).unwrap();
        let mut length = None;
        loop {
            line.clear();
            assert!(stream.read_line(&mut line).await.unwrap() > 0);
            if line == "\r\n" {
                break;
            }
            let (name, value) = line.split_once(':').unwrap();
            assert!(!name.eq_ignore_ascii_case("insert_deduplication_token"));
            if name.eq_ignore_ascii_case("content-length") {
                length = Some(value.trim().parse::<usize>().unwrap());
            }
        }
        let mut body = vec![0; length.unwrap_or_default()];
        stream.read_exact(&mut body).await.unwrap();
        stream
            .get_mut()
            .write_all(response.as_bytes())
            .await
            .unwrap();
        (url, body)
    });
    (endpoint, request)
}

fn local_client() -> reqwest::Client {
    sink_client_builder()
        .timeout(Duration::from_secs(5))
        .no_proxy()
        .build()
        .unwrap()
}

fn retry_sink(format: Option<ClickHouseInsertFormat>) -> ClickHouseSink {
    let mut config = ClickHouseSinkConfig::from_options(&options()).unwrap();
    config.retry_deduplicated = true;
    config.insert_format = format;
    let mut sink = ClickHouseSink::new(config).unwrap();
    sink.client = local_client();
    sink
}

async fn prepared(format: ClickHouseInsertFormat) -> (ClickHouseSink, SinkRecovery) {
    let mut sink = retry_sink(Some(format));
    let epoch = Epoch::INITIAL;
    sink.begin_epoch(epoch).await.unwrap();
    sink.write(&table_batch(&[42])).await.unwrap();
    let recovery = SinkRecovery::from_parts(
        epoch,
        false,
        SinkDelivery::EpochIdempotent {
            mechanism: "retry-deduplicated".into(),
            retention: RetentionClass::Bounded,
        },
        sink.pre_commit(epoch).await.unwrap(),
    )
    .with_segments(sink.pre_commit_segments(epoch).await.unwrap());
    (sink, recovery)
}

fn assert_redacted(error: CalcFlowError, operation: &str, detail: &str) {
    let CalcFlowError::Connector(error) = error else {
        panic!("expected a connector error");
    };
    assert_eq!(error.operation.as_str(), operation);
    assert!(error.detail.contains(detail), "{error}");
    assert!(!error.detail.contains("secret"), "{error}");
}

#[tokio::test]
async fn test_retry_preflight_accepts_boolean_and_numeric_enabled_settings() {
    let mut sink = retry_sink(None);
    for (setting, enabled) in [
        (Value::Bool(true), true),
        (Value::from(1), true),
        (Value::from("1"), true),
        (Value::Bool(false), false),
        (Value::from(0), false),
    ] {
        let metadata = serde_json::json!({
            "engine": "ReplicatedMergeTree",
            "insert_deduplicate": setting,
        });
        let (endpoint, request) = serve(ok(&metadata.to_string())).await;
        sink = sink.with_endpoint(endpoint);
        let result = sink.open().await;
        request.await.unwrap();
        assert_eq!(result.is_ok(), enabled, "{setting}: {result:?}");
    }
}

#[tokio::test]
async fn test_commit_and_recovery_send_the_same_insert_query_settings() {
    for format in [
        ClickHouseInsertFormat::JsonEachRow,
        ClickHouseInsertFormat::ArrowStream,
    ] {
        let (sink, recovery) = prepared(format).await;
        let (endpoint, request) = serve(ok("")).await;
        let mut sink = sink.with_endpoint(endpoint);
        sink.commit(recovery.epoch(), recovery.pre_commit())
            .await
            .unwrap();
        let (url, body) = request.await.unwrap();
        let settings: BTreeMap<_, _> = url.query_pairs().collect();
        assert_eq!(settings["database"], "warehouse");
        assert_eq!(
            settings["insert_deduplication_token"],
            dedup_token("pipeline", "output", recovery.epoch().as_u64())
        );
        match format {
            ClickHouseInsertFormat::ArrowStream => {
                assert_eq!(settings["query"], "INSERT INTO events FORMAT ArrowStream");
                assert_eq!(body, recovery.segments()[PREPARED_SEGMENT_ID]);
            }
            ClickHouseInsertFormat::JsonEachRow => {
                assert!(!settings.contains_key("query"));
                assert_eq!(
                    body,
                    br#"INSERT INTO events FORMAT JSONEachRow {"value":42}"#
                );
            }
        }
        let (endpoint, replay) = serve(ok("\n")).await;
        sink.with_endpoint(endpoint)
            .recover(&recovery)
            .await
            .unwrap();
        assert_eq!(replay.await.unwrap(), (url, body));
    }
}

#[tokio::test]
async fn test_late_insert_exception_preserves_the_prepared_epoch_and_fails_recovery() {
    let (sink, recovery) = prepared(ClickHouseInsertFormat::ArrowStream).await;
    let exception = "Code: 241. DB::Exception: payload-secret\n";
    let response = format!(
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1\r\n \r\n{:x}\r\n{exception}\r\n0\r\n\r\n",
        exception.len()
    );
    let (endpoint, request) = serve(response).await;
    let mut sink = sink.with_endpoint(endpoint);
    let epoch = recovery.epoch();
    let error = sink.commit(epoch, recovery.pre_commit()).await.unwrap_err();
    request.await.unwrap();
    assert_redacted(error, "commit", "241");
    assert_eq!(
        &sink.pre_commit(epoch).await.unwrap(),
        recovery.pre_commit()
    );
    assert_eq!(
        &sink.pre_commit_segments(epoch).await.unwrap(),
        recovery.segments()
    );

    let (endpoint, request) = serve(ok(exception)).await;
    let error = sink
        .with_endpoint(endpoint)
        .recover(&recovery)
        .await
        .unwrap_err();
    request.await.unwrap();
    assert_redacted(error, "recover", "241");
}

#[tokio::test]
async fn test_insert_rejects_redirects_before_following_them_to_an_empty_success() {
    for status in [301, 302, 303, 307, 308] {
        let (destination, landing) = serve(ok("")).await;
        let (endpoint, request) = serve(format!(
            "HTTP/1.1 {status} Redirect\r\nLocation: {destination}\r\nContent-Length: 0\r\n\r\n"
        ))
        .await;
        let (sink, recovery) = prepared(ClickHouseInsertFormat::JsonEachRow).await;
        let mut sink = sink.with_endpoint(endpoint);
        let result = sink.commit(recovery.epoch(), recovery.pre_commit()).await;
        request.await.unwrap();
        landing.abort();
        assert_redacted(result.unwrap_err(), "commit", &status.to_string());
        assert!(landing.await.unwrap_err().is_cancelled());
        assert_eq!(sink.active_epoch, Some(recovery.epoch()));
    }
}

#[tokio::test]
async fn test_ordinary_insert_requires_a_complete_bounded_acknowledgement() {
    for (response, detail) in [
        (ok("Code: 241. DB::Exception: payload-secret"), "241"),
        (ok("payload-secret"), "unexpected"),
        (ok(&" ".repeat(64 * 1024 + 1)), "64 KiB"),
        (
            "HTTP/1.1 200 OK\r\nContent-Length: 12\r\n\r\n ".into(),
            "response",
        ),
        (
            "HTTP/1.1 200 OK\r\nX-ClickHouse-Exception-Code: 60\r\nContent-Length: 0\r\n\r\n"
                .into(),
            "60",
        ),
        (
            "HTTP/1.1 200 OK\r\nX-ClickHouse-Exception-Code: header-secret\r\nContent-Length: 0\r\n\r\n"
                .into(),
            "invalid",
        ),
        (
            "HTTP/1.1 503 private-secret\r\nContent-Length: 0\r\n\r\n".into(),
            "503",
        ),
    ] {
        let (endpoint, request) = serve(response).await;
        let mut config = ClickHouseSinkConfig::from_options(&options()).unwrap();
        config.insert_format = Some(ClickHouseInsertFormat::JsonEachRow);
        let mut sink = OrdinaryClickHouseSink::new(config, endpoint).unwrap();
        sink.inner.client = local_client();
        let error = sink.write(&table_batch(&[42])).await.unwrap_err();
        assert_redacted(error, "commit", detail);
        assert_eq!(sink.next_epoch, Epoch::INITIAL);
        let (sent, _) = request.await.unwrap();
        assert!(
            !sent
                .query_pairs()
                .any(|(key, _)| key == "insert_deduplication_token")
        );
    }
}
