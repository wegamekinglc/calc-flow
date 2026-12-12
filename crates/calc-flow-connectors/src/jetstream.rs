//! Source connector for existing `JetStream` durable pull consumers.

mod source;

use std::{collections::BTreeSet, path::PathBuf, sync::Arc, time::Duration};

use arrow::datatypes::SchemaRef;
use async_nats::{ConnectOptions, ServerAddr};
use async_trait::async_trait;
use calc_flow::{
    ArrowFieldSpec, CalcFlowError, CompiledProjectSource, ConnectorCapabilities,
    ConnectorDescriptor, ConnectorError, ConnectorFactories, ConnectorIdentity, ConnectorKind,
    ConnectorOperation, ConnectorRegistry, ConnectorSourceFactory, DeliveryCapability,
    FormatIdentity, JsonMap, ProjectSourceBinding, ReplayCapability, Result, SecretReference,
    SecretResolver, SecretResolverKind, SourceCapabilities, SourceSchema, StreamSource,
    TransactionSupport, WatermarkSupport,
};
use serde_json::Value;

use crate::{
    arrow_schema::schema_from_spec,
    json_lines,
    options::{required_string, u64_option},
};

const VERSION: &str = "1.0.0";
const TOKEN_SLOT: &str = "token";
const IO_TIMEOUT: Duration = Duration::from_secs(3);
const OPTIONS: &[(&str, &str)] = &[
    ("server", "string"),
    ("stream", "string"),
    ("consumer", "string"),
    ("tls_ca", "string"),
    ("schema", "array"),
    ("max_batch_rows", "u64"),
    ("max_batch_bytes", "u64"),
];

fn identity() -> ConnectorIdentity {
    ConnectorIdentity::new("calc-flow-connectors", "jetstream", VERSION)
        .expect("JetStream identity")
}

fn fail(operation: &str, detail: &str) -> CalcFlowError {
    ConnectorError::new(
        identity(),
        ConnectorOperation::new(operation).expect("JetStream operation"),
        detail,
    )
    .into()
}

fn invalid(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}

struct Settings {
    server: ServerAddr,
    tls: bool,
    tls_ca: Option<PathBuf>,
    stream: String,
    consumer: String,
    rows: usize,
    bytes: usize,
}

impl Settings {
    fn parse(options: &JsonMap) -> Result<Self> {
        reject_unknown(options)?;
        let (server, tls) = parse_server(&required_string(options, "server")?)?;
        let (rows, bytes) = batch_limits(options)?;
        Ok(Self {
            server,
            tls,
            tls_ca: parse_ca(options, tls)?,
            stream: named_resource(options, "stream")?,
            consumer: named_resource(options, "consumer")?,
            rows,
            bytes,
        })
    }

    fn bounded(mut self, capabilities: &SourceCapabilities) -> Self {
        self.rows = self.rows.min(capabilities.max_batch_rows);
        self.bytes = self.bytes.min(capabilities.max_batch_bytes);
        self
    }

    fn connection_options(&self, secrets: &dyn SecretResolver) -> Result<ConnectOptions> {
        let reference = SecretReference::new(SecretResolverKind::Registered, TOKEN_SLOT)?;
        let mut options = self.transport_options();
        if secrets.has_reference(&reference) == Some(true) {
            options = options.token(self.token(secrets, &reference)?);
        }
        Ok(options)
    }

    fn transport_options(&self) -> ConnectOptions {
        let options = ConnectOptions::new()
            .ignore_discovered_servers()
            .require_tls(self.tls)
            .connection_timeout(IO_TIMEOUT)
            .request_timeout(Some(IO_TIMEOUT))
            .subscription_capacity(2);
        match &self.tls_ca {
            Some(ca) => options.add_root_certificates(ca.clone()),
            None => options,
        }
    }

    fn token(&self, resolver: &dyn SecretResolver, reference: &SecretReference) -> Result<String> {
        if !self.tls {
            return Err(invalid(
                "server",
                "JetStream token authentication requires TLS",
            ));
        }
        let handle = resolver
            .resolve(reference)
            .map_err(|_| fail("open", "could not resolve JetStream token"))?;
        let token = std::str::from_utf8(handle.expose())
            .map_err(|_| fail("open", "invalid JetStream token"))?;
        if token.is_empty() {
            return Err(fail("open", "invalid JetStream token"));
        }
        Ok(token.into())
    }
}

fn reject_unknown(options: &JsonMap) -> Result<()> {
    if let Some(key) = options
        .keys()
        .find(|key| !OPTIONS.iter().any(|(name, _)| name == key))
    {
        return Err(invalid(key, "unsupported JetStream option"));
    }
    Ok(())
}

fn parse_server(value: &str) -> Result<(ServerAddr, bool)> {
    if value.contains(['@', '?', '#', ',']) {
        return Err(invalid(
            "server",
            "use a single NATS address without inline credentials",
        ));
    }
    let tls = value.starts_with("tls://");
    if !tls && !value.starts_with("nats://") {
        return Err(invalid("server", "expected a nats:// or tls:// address"));
    }
    let server = value
        .parse()
        .map_err(|_| invalid("server", "invalid NATS server address"))?;
    Ok((server, tls))
}

fn parse_ca(options: &JsonMap, tls: bool) -> Result<Option<PathBuf>> {
    if !options.contains_key("tls_ca") {
        return Ok(None);
    }
    if !tls {
        return Err(invalid(
            "tls_ca",
            "custom CA certificates require a tls:// address",
        ));
    }
    Ok(Some(required_string(options, "tls_ca")?.into()))
}

fn named_resource(options: &JsonMap, field: &str) -> Result<String> {
    let value = required_string(options, field)?;
    if value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Ok(value);
    }
    Err(invalid(
        field,
        "use at most 128 letters, digits, underscores, or hyphens",
    ))
}

fn batch_limits(options: &JsonMap) -> Result<(usize, usize)> {
    Ok((
        limit(options, "max_batch_rows", 1024, 65_536)?,
        limit(options, "max_batch_bytes", 256 * 1024, 8 * 1024 * 1024)?,
    ))
}

fn limit(options: &JsonMap, key: &str, default: usize, maximum: usize) -> Result<usize> {
    let Some(value) = u64_option(options, key)? else {
        return Ok(default);
    };
    usize::try_from(value)
        .ok()
        .filter(|value| (1..=maximum).contains(value))
        .ok_or_else(|| invalid(key, &format!("expected an integer from 1 to {maximum}")))
}

fn declared_schema(fields: &[ArrowFieldSpec]) -> Result<SchemaRef> {
    let names: BTreeSet<_> = fields.iter().map(|field| &field.name).collect();
    if names.is_empty() || names.len() != fields.len() {
        return Err(invalid(
            "schema",
            "expected a nonempty exact schema with unique field names",
        ));
    }
    schema_from_spec(fields)
}

fn optional_schema(options: &JsonMap) -> Result<Option<SchemaRef>> {
    options
        .get("schema")
        .map(|value| {
            let fields: Vec<ArrowFieldSpec> = serde_json::from_value(value.clone())
                .map_err(|_| invalid("schema", "expected an array of Arrow field declarations"))?;
            declared_schema(&fields)
        })
        .transpose()
}

fn project_schema(binding: &ProjectSourceBinding) -> Result<SchemaRef> {
    let schema = declared_schema(&binding.schema)?;
    if optional_schema(&binding.options)?.is_some_and(|option| *option != *schema) {
        return Err(invalid(
            "schema",
            "schema option differs from the project binding",
        ));
    }
    Ok(schema)
}

struct Factory(ConnectorDescriptor);

impl Factory {
    fn new() -> Self {
        Self(ConnectorDescriptor {
            identity: identity(),
            kind: ConnectorKind::Source,
            capabilities: ConnectorCapabilities {
                delivery: DeliveryCapability::AtLeastOnce,
                replay: ReplayCapability::ReplayableExact,
                watermark: WatermarkSupport::GeneratedOnly,
                transaction: TransactionSupport::None,
                snapshot: false,
                polling: false,
                cdc: false,
                lookup: false,
            },
            formats: vec![
                FormatIdentity::new(json_lines::IDENTITY, json_lines::IDENTITY_VERSION)
                    .expect("JSON Lines format identity"),
            ],
            config_schema: OPTIONS
                .iter()
                .map(|(key, kind)| ((*key).into(), Value::String((*kind).into())))
                .collect(),
            secret_slots: [TOKEN_SLOT.into()].into_iter().collect(),
            required_secret_slots: BTreeSet::new(),
        })
    }
}

#[async_trait]
impl ConnectorSourceFactory for Factory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn requires_managed_checkpoints(&self, _options: &JsonMap) -> bool {
        true
    }

    fn validate(&self, options: &JsonMap) -> Result<()> {
        Settings::parse(options)?;
        optional_schema(options).map(drop)
    }

    fn validate_project_source(
        &self,
        binding: &ProjectSourceBinding,
        _may_coalesce: bool,
    ) -> Result<()> {
        Settings::parse(&binding.options)?;
        project_schema(binding).map(drop)
    }

    async fn open(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        Ok(Box::new(jetstream_source(options, secrets)?))
    }

    async fn open_project_source(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        Ok(Box::new(build_source(
            Settings::parse(&binding.options)?,
            project_schema(binding)?,
            secrets,
        )?))
    }

    async fn open_compiled_project_source(
        &self,
        project: CompiledProjectSource<'_>,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        let binding = project.binding();
        let settings = Settings::parse(&binding.options)?.bounded(project.capabilities());
        let SourceSchema::Exact(schema) = &project.capabilities().schema else {
            return Err(invalid(
                "schema",
                "JetStream requires the compiled project schema",
            ));
        };
        Ok(Box::new(build_source(
            settings,
            Arc::clone(schema),
            secrets,
        )?))
    }
}

fn build_source(
    settings: Settings,
    schema: SchemaRef,
    secrets: &dyn SecretResolver,
) -> Result<source::Source> {
    let options = settings.connection_options(secrets)?;
    Ok(source::Source::new(settings, schema, options))
}

/// Configures a `JetStream` source for a Rust runner without opening the broker.
///
/// The options must declare the exact schema. The source requires managed
/// checkpoints and retrieves any configured token through `secrets`.
///
/// # Errors
/// Returns an error for invalid options, schema, or credentials.
pub fn jetstream_source(
    options: &JsonMap,
    secrets: &dyn SecretResolver,
) -> Result<impl StreamSource + use<>> {
    let settings = Settings::parse(options)?;
    let schema = optional_schema(options)?
        .ok_or_else(|| invalid("schema", "direct JetStream sources require an exact schema"))?;
    build_source(settings, schema, secrets)
}

/// Registers the `JetStream` streaming source (feature `jetstream`).
///
/// Call `register_format_codecs` when using a project JSON format reference.
///
/// # Errors
/// Returns a conflict if this connector slot is already occupied.
pub fn register_jetstream_connectors(registry: &mut ConnectorRegistry) -> Result<()> {
    let factory = Factory::new();
    registry.register_connector(
        factory.descriptor().clone(),
        ConnectorFactories::source_only(Arc::new(factory)),
    )
}
