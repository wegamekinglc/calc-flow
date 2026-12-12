//! Configuration and recovery contracts for the native `MySQL` CDC source.

#![cfg(feature = "mysql-cdc")]

use calc_flow::{ConnectorIdentity, ConnectorRegistry, JsonMap, ReplayCapability};
use calc_flow_connectors::register_mysql_cdc_connector;
use serde_json::json;

fn cdc_options() -> JsonMap {
    JsonMap::from([
        ("table".into(), json!("orders")),
        ("primary_key".into(), json!("id")),
        ("value_column".into(), json!("body")),
        ("replication_server_id".into(), json!(34001)),
        ("max_batch_rows".into(), json!(128)),
        ("max_batch_bytes".into(), json!(262_144)),
    ])
}

#[test]
fn mysql_cdc_registration_advertises_a_replayable_source() {
    let mut registry = ConnectorRegistry::new();
    register_mysql_cdc_connector(&mut registry).unwrap();
    let identity = ConnectorIdentity::new("calc-flow-connectors", "mysql-cdc", "1.0.0").unwrap();
    let registry = registry.snapshot();
    let source = registry.resolve_source(&identity).unwrap();
    assert!(registry.resolve_sink(&identity).is_err());
    let options = cdc_options();
    source.validate(&options).unwrap();
    let capabilities = source.capabilities(&options).unwrap();
    assert!(capabilities.snapshot && capabilities.cdc);
    assert_eq!(capabilities.replay, ReplayCapability::ReplayableExact);
    assert_eq!(
        source.descriptor().config_schema["follow_rotation"],
        "boolean"
    );
    for follow in [true, false] {
        let mut configured = options.clone();
        configured.insert("follow_rotation".into(), json!(follow));
        source.validate(&configured).unwrap();
    }
}

#[test]
fn mysql_cdc_rejects_invalid_options_before_opening() {
    let mut registry = ConnectorRegistry::new();
    register_mysql_cdc_connector(&mut registry).unwrap();
    let identity = ConnectorIdentity::new("calc-flow-connectors", "mysql-cdc", "1.0.0").unwrap();
    let registry = registry.snapshot();
    let source = registry.resolve_source(&identity).unwrap();
    for (field, value) in [
        ("table", json!("database.table")),
        ("primary_key", json!("body")),
        ("replication_server_id", json!(0)),
        ("follow_rotation", json!("true")),
        ("max_batch_rows", json!(0)),
        ("max_batch_bytes", json!(0)),
        ("tls", json!(false)),
    ] {
        let mut options = cdc_options();
        options.insert(field.into(), value);
        let error = source.validate(&options).unwrap_err();
        assert!(error.to_string().contains(field), "{error}");
    }
}

#[test]
fn mysql_cdc_validates_the_exact_project_source_schema_before_opening() {
    let mut registry = ConnectorRegistry::new();
    register_mysql_cdc_connector(&mut registry).unwrap();
    let identity = ConnectorIdentity::new("calc-flow-connectors", "mysql-cdc", "1.0.0").unwrap();
    let snapshot = registry.snapshot();
    let factory = snapshot.resolve_source(&identity).unwrap();
    let mut value = json!({
        "binding": "input",
        "connector": {
            "provider": "calc-flow-connectors",
            "name": "mysql-cdc",
            "version": "1.0.0",
        },
        "options": cdc_options(),
        "schema": [
            {"name": "op", "data_type": "string", "nullable": false},
            {"name": "before_id", "data_type": "uint64", "nullable": true},
            {"name": "before_value", "data_type": "string", "nullable": true},
            {"name": "after_id", "data_type": "uint64", "nullable": true},
            {"name": "after_value", "data_type": "string", "nullable": true},
        ],
    });
    let valid = serde_json::from_value(value.clone()).unwrap();
    factory.validate_project_source(&valid, false).unwrap();
    value["schema"][1]["data_type"] = json!("int64");
    let wrong = serde_json::from_value(value.clone()).unwrap();
    assert!(factory.validate_project_source(&wrong, false).is_err());
    value["schema"] = json!([]);
    let missing = serde_json::from_value(value).unwrap();
    assert!(factory.validate_project_source(&missing, false).is_err());
}
