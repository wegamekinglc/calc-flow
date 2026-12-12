//! Managed change reads from a bounded `MySQL` binary log.

mod batch;
mod config;
mod cursor;
mod decode;
mod source;
mod transport;

use std::sync::Arc;

use async_trait::async_trait;
use calc_flow::{
    CalcFlowError, ConnectorCapabilities, ConnectorDescriptor, ConnectorError, ConnectorFactories,
    ConnectorIdentity, ConnectorKind, ConnectorOperation, ConnectorRegistry,
    ConnectorSourceFactory, DeliveryCapability, JsonMap, ReplayCapability, Result, SecretReference,
    SecretResolver, SecretResolverKind, StreamSource, TransactionSupport, WatermarkSupport,
};
use config::{CdcConfig, Endpoint};

fn identity() -> ConnectorIdentity {
    ConnectorIdentity::new("calc-flow-connectors", "mysql-cdc", "1.0.0").expect("static identity")
}

fn fail(operation: &str, detail: &str) -> CalcFlowError {
    CalcFlowError::Connector(ConnectorError::new(
        identity(),
        ConnectorOperation::new(operation).expect("static operation"),
        detail,
    ))
}

/// Registers the trusted native `MySQL` CDC source.
///
/// The source captures a bounded initial snapshot and emits whole committed
/// transactions from one compatible table. Set `follow_rotation` to true
/// to follow consecutive binlog files between transactions. The `url` and `tls_ca` secret
/// slots provide the SQL endpoint and verified TLS root bundle.
///
/// # Errors
/// Returns a conflict when the connector identity is already registered.
pub fn register_mysql_cdc_connector(registry: &mut ConnectorRegistry) -> Result<()> {
    let factory = Arc::new(Factory(descriptor()));
    registry.register_connector(
        factory.descriptor().clone(),
        ConnectorFactories::source_only(factory),
    )
}

fn descriptor() -> ConnectorDescriptor {
    let secret_slots: std::collections::BTreeSet<String> =
        ["url".into(), "tls_ca".into()].into_iter().collect();
    ConnectorDescriptor {
        identity: identity(),
        kind: ConnectorKind::Source,
        capabilities: ConnectorCapabilities {
            delivery: DeliveryCapability::AtLeastOnce,
            replay: ReplayCapability::ReplayableExact,
            watermark: WatermarkSupport::GeneratedOnly,
            transaction: TransactionSupport::None,
            snapshot: true,
            polling: false,
            cdc: true,
            lookup: false,
        },
        formats: Vec::new(),
        config_schema: [
            ("table", "string"),
            ("primary_key", "string"),
            ("value_column", "string"),
            ("replication_server_id", "u64"),
            ("follow_rotation", "boolean"),
            ("max_batch_rows", "u64"),
            ("max_batch_bytes", "u64"),
            ("timeout_seconds", "u64"),
            ("tls", "boolean"),
        ]
        .into_iter()
        .map(|(key, kind)| (key.into(), serde_json::json!(kind)))
        .collect(),
        required_secret_slots: secret_slots.clone(),
        secret_slots,
    }
}

struct Factory(ConnectorDescriptor);

#[async_trait]
impl ConnectorSourceFactory for Factory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate(&self, options: &JsonMap) -> Result<()> {
        CdcConfig::parse(options).map(drop)
    }

    fn validate_project_source(
        &self,
        binding: &calc_flow::ProjectSourceBinding,
        _may_coalesce: bool,
    ) -> Result<()> {
        self.validate(&binding.options)?;
        let declared = crate::arrow_schema::schema_from_spec(&binding.schema)?;
        if declared != batch::schema() {
            return Err(super::config::invalid(
                "schema",
                "MySQL CDC requires the exact five-field change schema",
            ));
        }
        Ok(())
    }

    async fn open(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        let config = CdcConfig::parse(options)?;
        let reference = SecretReference::new(SecretResolverKind::Registered, "tls_ca")?;
        let ca = secrets
            .resolve(&reference)
            .map_err(|_| fail("open", "the tls_ca secret could not be resolved"))?;
        let endpoint = Endpoint::new(super::endpoint(secrets)?, ca.expose().to_vec())?;
        Ok(Box::new(source::Source::new(config, endpoint)))
    }
}
