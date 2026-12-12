//! Connector capability enumeration for the Python surface.
//!
//! Exposes the connectors compiled into this wheel as data-only
//! descriptors; the Python layer never constructs factory objects.

use std::collections::BTreeSet;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde_json::Value;

use crate::error::to_py_err;

/// Returns every connector registered in the built-in trusted registry
/// as a list of data-only dictionaries.
#[pyfunction]
fn registered_connectors(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    let mut registry = calc_flow::ConnectorRegistry::new();
    #[cfg(feature = "connector-kafka")]
    let kafka_decoders = calc_flow_connectors::KafkaDecoderRegistry::default();
    register_builtin_connectors(
        &mut registry,
        #[cfg(feature = "connector-kafka")]
        &kafka_decoders,
    )
    .map_err(to_py_err)?;
    let snapshot = registry.snapshot();
    let identities = snapshot
        .identities()
        .into_iter()
        .chain(snapshot.finite_identities())
        .collect::<BTreeSet<_>>();
    let mut result = Vec::with_capacity(identities.len());
    for identity in identities {
        let descriptor = connector_descriptor(&snapshot, &identity).map_err(to_py_err)?;
        let dict = connector_to_dict(py, &identity, &descriptor)?;
        let read = snapshot.resolve_finite_source(&identity).ok();
        let write = snapshot.resolve_finite_sink(&identity).ok();
        dict.set_item("finite_read", read.is_some())?;
        dict.set_item("finite_write", write.is_some())?;
        if let Some(factory) = read {
            set_payload_fields(&dict, "finite_read_", factory.descriptor())?;
        }
        if let Some(factory) = write {
            set_payload_fields(&dict, "finite_write_", factory.descriptor())?;
        }
        if let Ok(factory) = snapshot.resolve_source(&identity) {
            set_payload_fields(&dict, "stream_read_", &factory.read_descriptor())?;
        }
        if let Ok(factory) = snapshot.resolve_sink(&identity) {
            set_payload_fields(&dict, "stream_write_", &factory.write_descriptor())?;
        }
        result.push(dict);
    }
    Ok(result)
}

fn connector_descriptor(
    snapshot: &calc_flow::ConnectorRegistrySnapshot,
    identity: &calc_flow::ConnectorIdentity,
) -> calc_flow::Result<calc_flow::ConnectorDescriptor> {
    snapshot
        .resolve_source(identity)
        .map(|factory| factory.descriptor().clone())
        .or_else(|_| {
            snapshot
                .resolve_sink(identity)
                .map(|factory| factory.descriptor().clone())
        })
        .or_else(|_| {
            snapshot
                .resolve_finite_source(identity)
                .map(|factory| factory.descriptor().clone())
        })
        .or_else(|_| {
            snapshot
                .resolve_finite_sink(identity)
                .map(|factory| factory.descriptor().clone())
        })
}

fn connector_to_dict<'py>(
    py: Python<'py>,
    identity: &calc_flow::ConnectorIdentity,
    descriptor: &calc_flow::ConnectorDescriptor,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    set_identity_fields(&dict, identity)?;
    dict.set_item("kind", kind_str(descriptor.kind))?;
    dict.set_item(
        "capabilities",
        capabilities_to_dict(py, descriptor.capabilities)?,
    )?;
    set_payload_fields(&dict, "", descriptor)?;
    Ok(dict)
}

fn set_identity_fields(
    dict: &Bound<'_, PyDict>,
    identity: &calc_flow::ConnectorIdentity,
) -> PyResult<()> {
    dict.set_item("provider", identity.provider.to_string())?;
    dict.set_item("name", identity.name.to_string())?;
    dict.set_item("version", identity.version.to_string())
}

fn set_payload_fields(
    dict: &Bound<'_, PyDict>,
    prefix: &str,
    descriptor: &calc_flow::ConnectorDescriptor,
) -> PyResult<()> {
    let formats: Vec<String> = descriptor
        .formats
        .iter()
        .map(|f| f.name.to_string())
        .collect();
    dict.set_item(format!("{prefix}formats"), formats)?;
    let options: Value = serde_json::to_value(&descriptor.config_schema)
        .map_err(|e| calc_flow::CalcFlowError::Internal {
            message: e.to_string(),
        })
        .map_err(to_py_err)?;
    dict.set_item(format!("{prefix}options_schema"), options.to_string())
}

fn kind_str(kind: calc_flow::ConnectorKind) -> String {
    format!("{kind:?}").to_lowercase()
}

fn capabilities_to_dict(
    py: Python<'_>,
    caps: calc_flow::ConnectorCapabilities,
) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    set_axis_fields(&dict, caps)?;
    dict.set_item("snapshot", caps.snapshot)?;
    dict.set_item("polling", caps.polling)?;
    dict.set_item("cdc", caps.cdc)?;
    dict.set_item("lookup", caps.lookup)?;
    Ok(dict)
}

fn set_axis_fields(
    dict: &Bound<'_, PyDict>,
    caps: calc_flow::ConnectorCapabilities,
) -> PyResult<()> {
    dict.set_item("delivery", delivery_str(caps.delivery))?;
    dict.set_item("replay", replay_str(caps.replay))?;
    dict.set_item("watermark", watermark_str(caps.watermark))?;
    dict.set_item("transaction", transaction_str(caps.transaction))?;
    Ok(())
}

pub(crate) fn register_builtin_connectors(
    registry: &mut calc_flow::ConnectorRegistry,
    #[cfg(feature = "connector-kafka")] kafka_decoders: &calc_flow_connectors::KafkaDecoderRegistry,
) -> calc_flow::Result<()> {
    let _ = &registry;
    #[cfg(feature = "connector-file")]
    calc_flow_connectors::register_file_connectors(registry)?;
    #[cfg(all(
        not(feature = "connector-file"),
        any(
            feature = "connector-jetstream",
            feature = "connector-kafka",
            feature = "connector-postgresql",
            feature = "connector-mysql",
            feature = "connector-clickhouse",
            feature = "connector-http",
            feature = "connector-websocket"
        )
    ))]
    calc_flow_connectors::register_format_codecs(registry)?;

    #[cfg(feature = "connector-kafka")]
    calc_flow_connectors::register_kafka_connectors_with_decoders(
        registry,
        kafka_decoders.clone(),
    )?;
    #[cfg(feature = "connector-jetstream")]
    calc_flow_connectors::register_jetstream_connectors(registry)?;
    #[cfg(feature = "connector-clickhouse")]
    calc_flow_connectors::register_clickhouse_connectors(registry)?;
    #[cfg(feature = "connector-http")]
    calc_flow_connectors::register_http_connectors(registry)?;
    #[cfg(feature = "connector-websocket")]
    {
        calc_flow_connectors::register_websocket_connectors(registry)?;
        calc_flow_connectors::register_fixed_websocket_connector(registry)?;
        #[cfg(target_os = "linux")]
        calc_flow_connectors::register_ndjson_stdout_connector(registry)?;
    }
    #[cfg(feature = "connector-postgresql")]
    calc_flow_connectors::register_postgresql_connectors(registry)?;
    #[cfg(feature = "connector-mysql")]
    calc_flow_connectors::register_mysql_connectors(registry)?;
    #[cfg(feature = "connector-mysql-cdc")]
    calc_flow_connectors::register_mysql_cdc_connector(registry)?;

    Ok(())
}

fn delivery_str(value: calc_flow::DeliveryCapability) -> String {
    match value {
        calc_flow::DeliveryCapability::BestEffort => "best_effort".into(),
        calc_flow::DeliveryCapability::AtLeastOnce => "at_least_once".into(),
        calc_flow::DeliveryCapability::ExactlyOnce => "exactly_once".into(),
    }
}

fn replay_str(value: calc_flow::ReplayCapability) -> String {
    match value {
        calc_flow::ReplayCapability::ReplayableExact => "replayable_exact".into(),
        calc_flow::ReplayCapability::Unreplayable => "unreplayable".into(),
    }
}

fn watermark_str(value: calc_flow::WatermarkSupport) -> String {
    match value {
        calc_flow::WatermarkSupport::Native => "native".into(),
        calc_flow::WatermarkSupport::GeneratedOnly => "generated_only".into(),
    }
}

fn transaction_str(value: calc_flow::TransactionSupport) -> String {
    match value {
        calc_flow::TransactionSupport::None => "none".into(),
        calc_flow::TransactionSupport::PreCommitCommit => "pre_commit_commit".into(),
        calc_flow::TransactionSupport::LedgerIdempotent => "ledger_idempotent".into(),
        calc_flow::TransactionSupport::RetryDeduplicated => "retry_deduplicated".into(),
    }
}

#[cfg(all(test, feature = "connector-mysql"))]
mod mysql_tests {
    #[test]
    fn builtin_registry_resolves_mysql_and_shared_formats() {
        let mut registry = calc_flow::ConnectorRegistry::new();
        #[cfg(feature = "connector-kafka")]
        let kafka_decoders = calc_flow_connectors::KafkaDecoderRegistry::default();
        super::register_builtin_connectors(
            &mut registry,
            #[cfg(feature = "connector-kafka")]
            &kafka_decoders,
        )
        .unwrap();
        let snapshot = registry.snapshot();
        let identity =
            calc_flow::ConnectorIdentity::new("calc-flow-connectors", "mysql", "1.0.0").unwrap();
        let source = snapshot.resolve_source(&identity).unwrap();
        assert!(source.descriptor().capabilities.polling);
        assert!(!source.descriptor().capabilities.cdc);
        assert!(snapshot.resolve_sink(&identity).is_ok());
        assert!(
            snapshot
                .format_identities()
                .iter()
                .any(|format| format.name.to_string() == "json")
        );
    }
}

/// Registers the connector module members.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(registered_connectors, module)?)?;
    Ok(())
}
