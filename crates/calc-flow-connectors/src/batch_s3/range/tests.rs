use std::{collections::BTreeMap, sync::Arc, time::Duration};

use calc_flow::{ProjectSourceBinding, Result, SecretHandle, SecretReference, SecretResolver};
use serde_json::json;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpStream},
};

use super::{Path, VersionedReader};
use crate::batch_s3::options::Options;

struct FixtureSecrets;

impl SecretResolver for FixtureSecrets {
    fn resolve(&self, _reference: &SecretReference) -> Result<SecretHandle> {
        Ok(SecretHandle::from_bytes(b"loopback-fixture"))
    }
}

fn client(endpoint: &str) -> object_store::aws::AmazonS3 {
    let binding: ProjectSourceBinding = serde_json::from_value(json!({
        "binding": "input",
        "connector": {"provider": "calc-flow-connectors", "name": "s3", "version": "1.0.0"},
        "format": {"name": "parquet", "version": "1"},
        "options": {
            "bucket": "fixture-bucket", "key": "data.parquet",
            "version_id": "fixture-v1", "endpoint": endpoint
        },
        "schema": [{"name": "id", "data_type": "int64", "nullable": false}]
    }))
    .unwrap();
    Options::parse(&binding)
        .unwrap()
        .object
        .client(&binding, &FixtureSecrets)
        .unwrap()
}

async fn read_request(
    listener: &TcpListener,
    method: &str,
    expected_range: Option<&str>,
) -> TcpStream {
    let (mut stream, _) = listener.accept().await.unwrap();
    let mut input = BufReader::new(&mut stream);
    let mut line = String::new();
    input.read_line(&mut line).await.unwrap();
    assert_eq!(
        line.trim(),
        format!("{method} /fixture-bucket/data.parquet?versionId=fixture-v1 HTTP/1.1")
    );
    let mut headers = BTreeMap::new();
    loop {
        line.clear();
        let read = input.read_line(&mut line).await.unwrap();
        if line == "\r\n" {
            break;
        }
        assert_ne!(read, 0, "request ended before its header");
        if let Some((field, value)) = line.split_once(':') {
            headers.insert(field.to_ascii_lowercase(), value.trim().to_owned());
        }
    }
    assert_eq!(headers.get("range").map(String::as_str), expected_range);
    assert_eq!(
        headers.get("if-match").map(String::as_str),
        expected_range.map(|_| "\"fixture\""),
    );
    stream
}

async fn reply(listener: &TcpListener, method: &str, status: &str, extra: &str, body: &[u8]) {
    let stream = read_request(listener, method, (method == "GET").then_some("bytes=0-7")).await;
    write_response(stream, status, "ETag: \"fixture\"\r\n", extra, body).await;
}

async fn write_response(mut stream: TcpStream, status: &str, etag: &str, extra: &str, body: &[u8]) {
    let response = format!(
        "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: 8\r\n\
         Last-Modified: Mon, 01 Dec 2025 00:00:00 GMT\r\n{etag}\
         x-amz-version-id: fixture-v1\r\n{extra}\r\n"
    );
    stream.write_all(response.as_bytes()).await.unwrap();
    stream.write_all(body).await.unwrap();
    stream.shutdown().await.unwrap();
}

async fn eventually_receives_continuation(listener: TcpListener, status: &str) {
    reply(&listener, "HEAD", "200 OK", "", &[]).await;
    reply(
        &listener,
        "GET",
        status,
        "Content-Range: bytes 0-7/8\r\n",
        b"ab",
    )
    .await;
    let _connection = listener.accept().await.unwrap();
}

#[tokio::test]
async fn test_truncated_versioned_range_fails_without_a_continuation_request() {
    assert_no_continuation("206 Partial Content").await;
}

#[tokio::test]
async fn test_truncated_error_body_fails_without_retrying_the_range() {
    assert_no_continuation("503 Service Unavailable").await;
}

async fn assert_no_continuation(status: &str) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let fetch = fetch_from(listener.local_addr().unwrap());
    tokio::select! {
        result = fetch => {
            let error = result.unwrap_err();
            assert!(error.to_string().contains("S3 request for the object version failed"), "{error}");
        }
        () = eventually_receives_continuation(listener, status) => {
            panic!("a truncated version-pinned range triggered a second GET");
        }
        () = tokio::time::sleep(Duration::from_secs(5)) => {
            panic!("truncated response was neither rejected nor retried");
        }
    }
}

async fn open_from(address: std::net::SocketAddr) -> Result<VersionedReader> {
    VersionedReader::open(
        Arc::new(client(&format!("http://localhost:{}", address.port()))),
        Path::from("data.parquet"),
        "fixture-v1".into(),
    )
    .await
}

async fn fetch_from(address: std::net::SocketAddr) -> Result<bytes::Bytes> {
    open_from(address).await.unwrap().fetch(0..8).await
}

#[tokio::test]
async fn test_transport_error_before_headers_retries_the_full_pinned_range() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        reply(&listener, "HEAD", "200 OK", "", &[]).await;
        drop(read_request(&listener, "GET", Some("bytes=0-7")).await);
        reply(
            &listener,
            "GET",
            "206 Partial Content",
            "Content-Range: bytes 0-7/8\r\n",
            b"abcdefgh",
        )
        .await;
    });
    let body = tokio::time::timeout(Duration::from_secs(5), fetch_from(address))
        .await
        .unwrap();
    assert_eq!(body.unwrap().as_ref(), b"abcdefgh");
    server.await.unwrap();
}

#[tokio::test]
async fn test_versioned_get_never_follows_a_redirect() {
    let origin = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let target = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let location = format!(
        "Location: http://localhost:{}/redirected?versionId=fixture-v1\r\n",
        target.local_addr().unwrap().port()
    );
    let fetch = fetch_from(origin.local_addr().unwrap());
    let serve = async {
        reply(&origin, "HEAD", "200 OK", "", &[]).await;
        reply(
            &origin,
            "GET",
            "307 Temporary Redirect",
            &location,
            b"redirect",
        )
        .await;
        let _connection = target.accept().await.unwrap();
    };
    tokio::select! {
        result = fetch => {
            let error = result.unwrap_err();
            assert!(error.to_string().contains("S3 request for the object version failed"), "{error}");
        }
        () = serve => panic!("the versioned GET reached a redirect target"),
        () = tokio::time::sleep(Duration::from_secs(5)) => panic!("redirect did not settle"),
    }
}

async fn open_with_head_etag(etag: &str) -> Result<VersionedReader> {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let serve = async {
        let stream = read_request(&listener, "HEAD", None).await;
        write_response(stream, "200 OK", etag, "", &[]).await;
    };
    let (result, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(open_from(address), serve)
    })
    .await
    .unwrap();
    result
}

#[tokio::test]
async fn test_missing_head_etag_fails_the_pinned_open() {
    let Err(error) = open_with_head_etag("").await else {
        panic!("a HEAD with no ETag opened the source");
    };
    assert!(
        error.to_string().contains("did not provide an ETag"),
        "{error}"
    );
}

#[tokio::test]
async fn test_invalid_head_etag_fails_the_pinned_open() {
    for etag in [
        "*",
        "raw-tag",
        "W/\"weak\"",
        "\"one\", \"two\"",
        "\"has space\"",
    ] {
        let header = format!("ETag: {etag}\r\n");
        let Err(error) = open_with_head_etag(&header).await else {
            panic!("an invalid HEAD ETag {etag} opened the source");
        };
        assert!(error.to_string().contains("strong ETag"), "{error}");
    }
}

#[tokio::test]
async fn test_error_status_does_not_wait_for_a_response_body() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let fetch = fetch_from(listener.local_addr().unwrap());
    let serve = async {
        reply(&listener, "HEAD", "200 OK", "", &[]).await;
        let mut stream = read_request(&listener, "GET", Some("bytes=0-7")).await;
        stream
            .write_all(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 100000\r\n\r\n")
            .await
            .unwrap();
        std::future::pending::<()>().await;
    };
    tokio::select! {
        result = fetch => {
            let error = result.unwrap_err();
            assert!(error.to_string().contains("access denied for the requested S3 object version"), "{error}");
        }
        () = serve => unreachable!("holds the connection open"),
        () = tokio::time::sleep(Duration::from_secs(5)) => panic!("an error status waited for its response body"),
    }
}
