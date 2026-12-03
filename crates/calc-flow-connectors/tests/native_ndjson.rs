#![cfg(feature = "websocket")]

use std::time::Duration;

use calc_flow::{
    ConnectorIdentity, ConnectorRegistry, DecodeBounds, FormatDecoder, ProjectSourceBinding,
    SecretHandle, SecretReference, SecretResolver, SourceEvent,
};
use calc_flow_connectors::{register_fixed_websocket_connector, register_websocket_connectors};
use futures_util::SinkExt;
use serde_json::json;
use tokio::net::TcpListener;
use tokio_tungstenite::{accept_async, tungstenite::Message};

fn binding(linger_ms: u64) -> ProjectSourceBinding {
    serde_json::from_value(json!({
        "binding": "input",
        "connector": {
            "provider": "calc-flow-connectors", "name": "websocket-fixed", "version": "1.0.0"
        },
        "schema": [{"name": "id", "data_type": "int64", "nullable": false}],
        "watermark": {"policy": "disabled"},
        "options": {"batch_linger_ms": linger_ms}
    }))
    .unwrap()
}

#[test]
fn fixed_websocket_is_an_opt_in_identity() {
    let mut registry = ConnectorRegistry::new();
    register_websocket_connectors(&mut registry).unwrap();
    register_fixed_websocket_connector(&mut registry).unwrap();
    for (name, version) in [("websocket", "2.0.0"), ("websocket-fixed", "1.0.0")] {
        let identity = ConnectorIdentity::new("calc-flow-connectors", name, version).unwrap();
        assert!(
            registry.snapshot().resolve_source(&identity).is_ok(),
            "{identity}"
        );
    }
}

#[test]
fn inferred_json_uses_documented_field_order() {
    let codec = calc_flow_connectors::json_lines::JsonLinesCodec::new("1").unwrap();
    let batch = codec
        .decode(
            br#"{"ts":1,"price":2,"id":3,"event":4,"quantity":5}"#,
            &DecodeBounds::new(1, 8192).unwrap(),
            &[],
        )
        .unwrap();
    let record = &batch.table_payload().unwrap().batches()[0];
    let schema = record.schema();
    let names = schema
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect::<Vec<_>>();
    assert_eq!(names, ["event", "id", "price", "quantity", "ts"]);
}

#[test]
fn fixed_source_preflight_requires_schema_and_valid_progress_policy() {
    let mut registry = ConnectorRegistry::new();
    register_fixed_websocket_connector(&mut registry).unwrap();
    let mut binding = binding(1);
    let identity =
        ConnectorIdentity::new("calc-flow-connectors", "websocket-fixed", "1.0.0").unwrap();
    let factory = registry.snapshot().resolve_source(&identity).unwrap();
    assert!(factory.validate_project_source(&binding, false).is_err());
    factory.validate_project_source(&binding, true).unwrap();
    binding.schema.clear();
    assert!(factory.validate_project_source(&binding, true).is_err());
    binding = self::binding(0);
    binding.watermark = None;
    assert!(factory.validate_project_source(&binding, true).is_err());
}

struct Endpoint(String);

impl SecretResolver for Endpoint {
    fn resolve(&self, _: &SecretReference) -> calc_flow::Result<SecretHandle> {
        Ok(SecretHandle::from_bytes(self.0.as_bytes()))
    }
}

#[tokio::test]
async fn timed_batch_flushes_while_the_connection_is_still_open() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = Endpoint(format!("ws://{}", listener.local_addr().unwrap()));
    let (close, hold) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.unwrap();
        let mut socket = accept_async(socket).await.unwrap();
        for row in [r#"{"id":1}"#, r#"{"id":2}"#] {
            socket.send(Message::Text(row.into())).await.unwrap();
        }
        hold.await.unwrap();
        socket.close(None).await.unwrap();
    });
    let mut registry = ConnectorRegistry::new();
    register_fixed_websocket_connector(&mut registry).unwrap();
    let identity =
        ConnectorIdentity::new("calc-flow-connectors", "websocket-fixed", "1.0.0").unwrap();
    let factory = registry.snapshot().resolve_source(&identity).unwrap();
    let mut source = factory
        .open_project_source(&binding(50), &endpoint)
        .await
        .unwrap();
    source.open(None).await.unwrap();
    let event = tokio::time::timeout(Duration::from_secs(2), source.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let SourceEvent::Data { batch, .. } = event else {
        panic!("expected data before EOF");
    };
    assert_eq!(batch.num_rows(), 2);
    close.send(()).unwrap();
    assert!(source.next().await.unwrap().is_none());
    source.close().await.unwrap();
    server.await.unwrap();
}
