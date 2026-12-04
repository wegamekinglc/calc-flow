//! The `HTTP` polling connector (feature `http`).
//!
//! Polls one `HTTP` endpoint with response size, timeout, and retry
//! limits. A decoded response is returned immediately and the next request
//! waits until the poll interval has elapsed. A 304 waits the poll interval
//! before returning Idle. Conditional requests use validators from the
//! last decoded response. TLS verification is on by default. Explicit
//! `insecure` mode emits a warning. Authorization headers and credentialed
//! URLs never enter errors, logs, or cursor payloads.
//! Project source bindings can opt into decoding NDJSON with their declared
//! Arrow schema by setting `fixed_json_schema` to `true`.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use async_trait::async_trait;
use calc_flow::{
    ArrowFieldSpec, Batch, BatchMetadata, CalcFlowError, ConnectorCapabilities,
    ConnectorDescriptor, ConnectorError, ConnectorFactories, ConnectorIdentity, ConnectorKind,
    ConnectorOperation, ConnectorRegistry, ConnectorSinkFactory, ConnectorSourceFactory, Cursor,
    DeliveryCapability, FormatDecoder, FormatIdentity, JsonMap, ProjectSourceBinding, Result,
    SecretHandle, SecretReference, SecretResolver, SecretResolverKind, SourceCapabilities,
    SourceEvent, SourceSchema, StreamSource, TransactionSupport, WatermarkSupport,
};
use serde_json::Value;
use tokio::time::{Instant, sleep, sleep_until};

use crate::json_lines::JsonLinesCodec;
use crate::options::{positive_option, u64_option};

/// The connector implementation version.
pub const IDENTITY_VERSION: &str = "2.0.0";

fn connector_identity() -> ConnectorIdentity {
    ConnectorIdentity::new("calc-flow-connectors", "http", IDENTITY_VERSION)
        .expect("the http connector identity is valid")
}

fn fail(operation: &str, detail: &str) -> CalcFlowError {
    CalcFlowError::Connector(ConnectorError::new(
        connector_identity(),
        ConnectorOperation::new(operation).expect("operation name is non-empty"),
        detail,
    ))
}

fn fixed_json_enabled(options: &JsonMap) -> Result<bool> {
    match options.get("fixed_json_schema") {
        None => Ok(false),
        Some(Value::Bool(enabled)) => Ok(*enabled),
        Some(_) => Err(CalcFlowError::InvalidArgument {
            field: "fixed_json_schema".into(),
            message: "option must be a boolean".into(),
        }),
    }
}

fn source_schema(options: &JsonMap, fields: &[ArrowFieldSpec]) -> Result<SourceSchema> {
    if !fixed_json_enabled(options)? {
        return Ok(SourceSchema::DynamicOrUnknown);
    }
    let names: BTreeSet<_> = fields.iter().map(|field| &field.name).collect();
    if names.is_empty() || names.len() != fields.len() {
        return Err(CalcFlowError::InvalidArgument {
            field: "sources[].schema".into(),
            message: "fixed_json_schema requires a nonempty schema with unique field names".into(),
        });
    }
    crate::arrow_schema::schema_from_spec(fields)
        .map(SourceSchema::Exact)
        .map_err(|_| CalcFlowError::InvalidArgument {
            field: "sources[].schema".into(),
            message: "schema fields must have nonempty names and supported Arrow types".into(),
        })
}

/// Resolves the `HTTP` endpoint URL from a secret reference.
///
/// # Errors
///
/// Returns the resolver error; the URL value never enters the error.
pub fn resolve_http_url(secrets: &dyn SecretResolver, slot: &str) -> Result<String> {
    let reference = SecretReference::new(SecretResolverKind::Registered, slot)
        .map_err(|error| fail("open", &error.to_string()))?;
    let handle: SecretHandle = secrets
        .resolve(&reference)
        .map_err(|_| fail("open", "the `HTTP` URL secret could not be resolved"))?;
    String::from_utf8(handle.expose().to_vec())
        .map_err(|_| fail("open", "the `HTTP` URL secret is not valid UTF-8"))
}

/// Resolves an optional authorization header value from a secret.
///
/// # Errors
///
/// Returns the resolver error when the reference cannot resolve.
pub fn resolve_auth_header(secrets: &dyn SecretResolver, slot: &str) -> Result<Option<String>> {
    let reference = SecretReference::new(SecretResolverKind::Registered, slot)
        .map_err(|error| fail("open", &error.to_string()))?;
    let handle = match secrets.has_reference(&reference) {
        Some(false) => return Ok(None),
        Some(true) => secrets
            .resolve(&reference)
            .map_err(|_| fail("open", "the auth header secret could not be resolved"))?,
        None => {
            return Err(fail(
                "open",
                "the auth header secret could not be resolved because its presence is unknown",
            ));
        }
    };
    String::from_utf8(handle.expose().to_vec())
        .map(Some)
        .map_err(|_| fail("open", "the auth header secret is not valid UTF-8"))
}

/// Data-only configuration for one `HTTP` polling source.
#[derive(Clone, Debug)]
pub struct HttpSourceConfig {
    /// Delay from a decoded response to the next request, or from a 304 to Idle.
    pub poll_interval: Duration,
    /// Per-request timeout.
    pub timeout: Duration,
    /// Maximum accepted response body size.
    pub max_response_bytes: u64,
    /// Whether to send If-None-Match / If-Modified-Since change validators.
    pub conditional: bool,
    /// Whether TLS certificate verification is disabled (warns).
    pub insecure: bool,
    /// Row bound of one decoded batch.
    pub max_batch_rows: u64,
    /// Maximum retry attempts after the initial request.
    pub max_retries: u64,
    /// Delay between retryable request attempts.
    pub retry_backoff: Duration,
}

impl HttpSourceConfig {
    /// Parses the source configuration from connector options.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] naming the offending
    /// option; `insecure` also emits a tracing warning.
    pub fn from_options(options: &JsonMap) -> Result<Self> {
        if options.contains_key("url_key") || options.contains_key("auth_key") {
            return Err(CalcFlowError::InvalidArgument {
                field: "options".into(),
                message: "URL and authorization credentials must use secret references".into(),
            });
        }
        let insecure = options
            .get("insecure")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if insecure {
            tracing::warn!(
                target: "calc_flow_connectors::http",
                "insecure mode: TLS certificate verification is disabled for this source"
            );
        }
        Ok(Self {
            poll_interval: Duration::from_millis(positive_option(
                options,
                "poll_interval_ms",
                1000,
            )?),
            timeout: Duration::from_secs(positive_option(options, "timeout_seconds", 30)?),
            max_response_bytes: positive_option(options, "max_response_bytes", 8 * 1024 * 1024)?,
            conditional: options
                .get("conditional")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            insecure,
            max_batch_rows: positive_option(options, "max_batch_rows", 8192)?,
            max_retries: u64_option(options, "max_retries")?.unwrap_or(3),
            retry_backoff: Duration::from_millis(positive_option(
                options,
                "retry_backoff_ms",
                100,
            )?),
        })
    }
}

/// The `HTTP` polling source.
pub struct HttpSource {
    capabilities: SourceCapabilities,
    config: HttpSourceConfig,
    client: reqwest::Client,
    etag: Option<String>,
    last_modified: Option<String>,
    sequence: u64,
    next_request_at: Option<Instant>,
    idle_pending: bool,
    endpoint_url: Option<String>,
    authorization: Option<String>,
}

impl HttpSource {
    /// Builds a source that infers its schema. TLS verification defaults to on.
    ///
    /// # Errors
    ///
    /// Returns the client construction error.
    pub fn new(config: HttpSourceConfig) -> Result<Self> {
        Self::new_with_schema(config, SourceSchema::DynamicOrUnknown)
    }

    fn new_with_schema(config: HttpSourceConfig, schema: SourceSchema) -> Result<Self> {
        let mut builder = reqwest::Client::builder().timeout(config.timeout);
        if config.insecure {
            builder = builder.danger_accept_invalid_certs(true);
        }
        let client = builder
            .build()
            .map_err(|error| fail("open", &error.to_string()))?;
        let capabilities = SourceCapabilities {
            replay_positioning: calc_flow::ReplayPositioning::Unsupported,
            delivery: calc_flow::SourceDeliveryCapability::Lossy,
            max_batch_rows: usize::try_from(config.max_batch_rows).unwrap_or(usize::MAX),
            max_batch_bytes: usize::try_from(config.max_response_bytes).unwrap_or(usize::MAX),
            schema,
            native_watermarks: calc_flow::NativeWatermarkCapability::NeverEmits,
        };
        Ok(Self {
            capabilities,
            config,
            client,
            etag: None,
            last_modified: None,
            sequence: 0,
            next_request_at: None,
            idle_pending: false,
            endpoint_url: None,
            authorization: None,
        })
    }

    fn with_credentials(mut self, endpoint_url: String, authorization: Option<String>) -> Self {
        self.endpoint_url = Some(endpoint_url);
        self.authorization = authorization;
        self
    }

    /// Opens without a replay cursor; validators do not provide historical seek.
    ///
    /// # Errors
    ///
    /// Returns the configuration error.
    pub fn open_with_secrets(
        &mut self,
        cursor: Option<&Cursor>,
        _secrets: &dyn SecretResolver,
    ) -> Result<()> {
        if cursor.is_some() {
            return Err(fail(
                "open",
                "HTTP polling cannot restore historical endpoint representations",
            ));
        }
        Ok(())
    }

    fn build_request(&self, url: &str, auth: Option<&str>) -> reqwest::RequestBuilder {
        let mut request = self.client.get(url);
        if let Some(auth_value) = auth {
            request = request.header("Authorization", auth_value);
        }
        if self.config.conditional {
            if let Some(etag) = &self.etag {
                request = request.header("If-None-Match", etag);
            }
            if let Some(last_modified) = &self.last_modified {
                request = request.header("If-Modified-Since", last_modified);
            }
        }
        request
    }

    /// Returns data once decoded, or Idle one poll interval after a 304.
    ///
    /// # Errors
    ///
    /// Returns the connector error on request failure or oversized
    /// responses.
    pub async fn next_with_secrets(
        &mut self,
        secrets: &dyn SecretResolver,
    ) -> Result<Option<SourceEvent>> {
        if self.wait_for_poll().await {
            return Ok(Some(SourceEvent::Idle));
        }
        let url = resolve_http_url(secrets, "url")?;
        let auth = resolve_auth_header(secrets, "authorization")?;
        let response = self.fetch(&url, auth.as_deref()).await?;
        self.read_event(response).await.map(Some)
    }

    async fn read_event(&mut self, mut response: reqwest::Response) -> Result<SourceEvent> {
        if response.status() == reqwest::StatusCode::NOT_MODIFIED {
            self.schedule_next_poll();
            self.idle_pending = true;
            self.wait_for_poll().await;
            return Ok(SourceEvent::Idle);
        }
        let body = self.read_body(&mut response).await?;
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| fail("poll", "HTTP cursor sequence exhausted u64"))?;
        let etag = response
            .headers()
            .get("etag")
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let last_modified = response
            .headers()
            .get("last-modified")
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let cursor = Self::response_cursor(sequence, etag.as_deref(), last_modified.as_deref())?;
        let batch = self.decode_body(&body, sequence)?;

        // Commit the response and pace the next request without another await.
        self.sequence = sequence;
        self.etag = etag;
        self.last_modified = last_modified;
        self.schedule_next_poll();
        Ok(SourceEvent::Data { batch, cursor })
    }

    fn schedule_next_poll(&mut self) {
        let interval = self.config.poll_interval;
        self.next_request_at = Some(
            Instant::now()
                .checked_add(interval)
                // Keep Tokio's fallback for durations outside the Instant range.
                .unwrap_or_else(|| sleep(interval).deadline()),
        );
    }

    async fn wait_for_poll(&mut self) -> bool {
        if let Some(deadline) = self.next_request_at
            && deadline > Instant::now()
        {
            sleep_until(deadline).await;
        }
        self.next_request_at = None;
        std::mem::take(&mut self.idle_pending)
    }

    async fn fetch(&self, url: &str, auth: Option<&str>) -> Result<reqwest::Response> {
        let mut attempt = 0_u64;
        loop {
            let result = self.build_request(url, auth).send().await;
            match result {
                Ok(response)
                    if response.status().is_success()
                        || response.status() == reqwest::StatusCode::NOT_MODIFIED =>
                {
                    return Ok(response);
                }
                Ok(response)
                    if response.status().is_server_error()
                        || response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS =>
                {
                    if attempt >= self.config.max_retries {
                        return Err(fail(
                            "poll",
                            &format!("endpoint returned status {}", response.status()),
                        ));
                    }
                }
                Ok(response) => {
                    return Err(fail(
                        "poll",
                        &format!("endpoint returned status {}", response.status()),
                    ));
                }
                Err(error) => {
                    if attempt >= self.config.max_retries {
                        return Err(fail("poll", &redact_url(&error.to_string())));
                    }
                }
            }
            attempt = attempt
                .checked_add(1)
                .ok_or_else(|| fail("poll", "HTTP retry counter exhausted"))?;
            sleep(self.config.retry_backoff).await;
        }
    }

    async fn read_body(&self, response: &mut reqwest::Response) -> Result<bytes::Bytes> {
        let content_length = response.content_length().unwrap_or(0);
        if content_length > self.config.max_response_bytes {
            return Err(fail(
                "poll",
                &format!(
                    "response body {} bytes exceeds the {} byte limit",
                    content_length, self.config.max_response_bytes
                ),
            ));
        }
        let capacity = usize::try_from(content_length.min(self.config.max_response_bytes))
            .unwrap_or(usize::MAX);
        let mut body = Vec::with_capacity(capacity);
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| fail("poll", &redact_url(&error.to_string())))?
        {
            let next_len = body
                .len()
                .checked_add(chunk.len())
                .ok_or_else(|| fail("poll", "response body length exhausted usize"))?;
            if u64::try_from(next_len).unwrap_or(u64::MAX) > self.config.max_response_bytes {
                return Err(fail(
                    "poll",
                    &format!(
                        "response body exceeds the {} byte limit",
                        self.config.max_response_bytes
                    ),
                ));
            }
            body.extend_from_slice(&chunk);
        }
        Ok(bytes::Bytes::from(body))
    }

    fn decode_body(&self, body: &[u8], sequence: u64) -> Result<Batch> {
        let batch = self.decode_document(body)?;
        let metadata = BatchMetadata::new("http", sequence, BTreeMap::new())
            .map_err(|error| fail("poll", &error.to_string()))?;
        Ok(batch.with_metadata(metadata))
    }

    fn decode_document(&self, body: &[u8]) -> Result<Batch> {
        if let SourceSchema::Exact(schema) = &self.capabilities.schema {
            let record = crate::fixed_json::decode(
                body,
                schema,
                self.capabilities.max_batch_rows,
                self.capabilities.max_batch_bytes,
            )
            .map_err(|detail| fail("decode", detail))?;
            return Batch::table(vec![record], BatchMetadata::default());
        }
        let codec = JsonLinesCodec::new(crate::json_lines::IDENTITY_VERSION)?;
        let bounds = calc_flow::DecodeBounds::new(
            self.config.max_batch_rows,
            self.config.max_response_bytes,
        )?;
        codec.decode(body, &bounds, &[]).map_err(|_| {
            fail(
                "decode",
                "HTTP response is invalid NDJSON or exceeds batch limits",
            )
        })
    }

    fn response_cursor(
        sequence: u64,
        etag: Option<&str>,
        last_modified: Option<&str>,
    ) -> Result<Cursor> {
        let mut payload = BTreeMap::new();
        if let Some(etag) = etag {
            payload.insert("etag".to_string(), Value::from(etag));
        }
        if let Some(last_modified) = last_modified {
            payload.insert("last_modified".to_string(), Value::from(last_modified));
        }
        payload.insert("sequence".to_string(), Value::from(sequence));
        Cursor::unbound(sequence.to_be_bytes().to_vec(), payload)
    }
}

fn redact_url(message: &str) -> String {
    message
        .split_whitespace()
        .take(4)
        .collect::<Vec<_>>()
        .join(" ")
}

#[async_trait]
impl StreamSource for HttpSource {
    fn capabilities(&self) -> SourceCapabilities {
        self.capabilities.clone()
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        if cursor.is_some() {
            return Err(fail(
                "open",
                "HTTP polling cannot restore historical endpoint representations",
            ));
        }
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if self.wait_for_poll().await {
            return Ok(Some(SourceEvent::Idle));
        }
        let url = self.endpoint_url.as_deref().ok_or_else(|| {
            fail(
                "read",
                "the `HTTP` source was not opened through its trusted factory",
            )
        })?;
        let response = self.fetch(url, self.authorization.as_deref()).await?;
        self.read_event(response).await.map(Some)
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Trusted source factory for the `HTTP` transport.
pub struct HttpSourceFactory {
    descriptor: ConnectorDescriptor,
}

impl HttpSourceFactory {
    /// Creates the factory.
    pub fn new() -> Self {
        Self {
            descriptor: http_connector_descriptor(),
        }
    }

    fn open_source(
        options: &JsonMap,
        schema: SourceSchema,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        let config = HttpSourceConfig::from_options(options)?;
        let endpoint_url = resolve_http_url(secrets, "url")?;
        let authorization = resolve_auth_header(secrets, "authorization")?;
        Ok(Box::new(
            HttpSource::new_with_schema(config, schema)?
                .with_credentials(endpoint_url, authorization),
        ))
    }
}

impl Default for HttpSourceFactory {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ConnectorSourceFactory for HttpSourceFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    fn validate(&self, options: &JsonMap) -> Result<()> {
        fixed_json_enabled(options)?;
        HttpSourceConfig::from_options(options).map(drop)
    }

    fn validate_project_source(
        &self,
        binding: &ProjectSourceBinding,
        _may_coalesce: bool,
    ) -> Result<()> {
        source_schema(&binding.options, &binding.schema)?;
        HttpSourceConfig::from_options(&binding.options).map(drop)
    }

    fn capabilities(&self, options: &JsonMap) -> Result<ConnectorCapabilities> {
        self.validate(options)?;
        Ok(self.descriptor.capabilities)
    }

    async fn open(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        Self::open_source(options, source_schema(options, &[])?, secrets)
    }

    async fn open_project_source(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        let schema = source_schema(&binding.options, &binding.schema)?;
        Self::open_source(&binding.options, schema, secrets)
    }
}

/// Trusted sink factory placeholder: HTTP is source-only in 3.0.
pub struct HttpSinkFactory {
    descriptor: ConnectorDescriptor,
}

impl HttpSinkFactory {
    /// Creates the factory.
    pub fn new() -> Self {
        Self {
            descriptor: http_connector_descriptor(),
        }
    }
}

impl Default for HttpSinkFactory {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ConnectorSinkFactory for HttpSinkFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    async fn open(
        &self,
        _options: &JsonMap,
        _secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn calc_flow::StreamSink>> {
        Err(fail("open", "the `HTTP` connector is source-only in 3.0"))
    }
}

fn http_connector_descriptor() -> ConnectorDescriptor {
    ConnectorDescriptor {
        identity: connector_identity(),
        kind: ConnectorKind::Source,
        capabilities: ConnectorCapabilities {
            delivery: DeliveryCapability::BestEffort,
            replay: calc_flow::ReplayCapability::Unreplayable,
            watermark: WatermarkSupport::GeneratedOnly,
            transaction: TransactionSupport::None,
            snapshot: false,
            polling: true,
            cdc: false,
            lookup: false,
        },
        formats: vec![
            FormatIdentity::new(
                crate::json_lines::IDENTITY,
                crate::json_lines::IDENTITY_VERSION,
            )
            .expect("json-lines identity"),
        ],
        config_schema: JsonMap::from([
            ("poll_interval_ms".to_string(), serde_json::json!("u64")),
            ("timeout_seconds".to_string(), serde_json::json!("u64")),
            ("max_response_bytes".to_string(), serde_json::json!("u64")),
            ("conditional".to_string(), serde_json::json!("boolean")),
            ("max_retries".to_string(), serde_json::json!("u64")),
            ("retry_backoff_ms".to_string(), serde_json::json!("u64")),
            ("insecure".to_string(), serde_json::json!("boolean")),
            ("max_batch_rows".to_string(), serde_json::json!("u64")),
            (
                "fixed_json_schema".to_string(),
                serde_json::json!("boolean"),
            ),
        ]),
        secret_slots: ["url".to_string(), "authorization".to_string()]
            .into_iter()
            .collect(),
        required_secret_slots: ["url".to_string()].into_iter().collect(),
    }
}

/// Registers the `HTTP` connectors into one trusted registry.
///
/// # Errors
///
/// Returns the registry conflict error when a connector slot is already
/// occupied.
pub fn register_http_connectors(registry: &mut ConnectorRegistry) -> Result<()> {
    registry.register_connector(
        http_connector_descriptor(),
        ConnectorFactories::source_only(std::sync::Arc::new(HttpSourceFactory::new())),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema};
    use serde_json::json;
    use tokio::{
        io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader},
        net::TcpListener,
        task::JoinHandle,
    };

    use super::*;

    fn binding() -> ProjectSourceBinding {
        serde_json::from_value(json!({
            "binding": "input",
            "connector": {
                "provider": "calc-flow-connectors", "name": "http", "version": "2.0.0"
            },
            "schema": [
                {"name": "label", "data_type": "string", "nullable": true},
                {"name": "id", "data_type": "int32", "nullable": false}
            ],
            "options": {
                "fixed_json_schema": true, "poll_interval_ms": 1, "timeout_seconds": 2,
                "retry_backoff_ms": 1, "max_retries": 1
            }
        }))
        .unwrap()
    }

    #[test]
    fn project_validation_requires_a_boolean_flag_and_unique_declared_fields() {
        let factory = HttpSourceFactory::new();
        let mut binding = binding();
        factory.validate_project_source(&binding, false).unwrap();
        for malformed in [json!("private-option-value"), Value::Null] {
            binding
                .options
                .insert("fixed_json_schema".into(), malformed);
            let error = factory
                .validate_project_source(&binding, false)
                .unwrap_err();
            assert!(error.to_string().contains("fixed_json_schema"));
            assert!(!error.to_string().contains("private-option-value"));
        }
        binding
            .options
            .insert("fixed_json_schema".into(), json!(true));
        binding.schema[1].name = binding.schema[0].name.clone();
        let error = factory
            .validate_project_source(&binding, false)
            .unwrap_err();
        assert!(error.to_string().contains("unique"));
        binding.schema.clear();
        let error = factory
            .validate_project_source(&binding, false)
            .unwrap_err();
        assert!(error.to_string().contains("sources[].schema"));
    }

    #[tokio::test]
    async fn invalid_fixed_bindings_fail_before_resolving_secrets() {
        struct UnreachableResolver;
        impl SecretResolver for UnreachableResolver {
            fn resolve(&self, _: &SecretReference) -> Result<SecretHandle> {
                panic!("invalid bindings must fail before resolving secrets");
            }
        }

        let factory = HttpSourceFactory::new();
        let mut binding = binding();
        assert!(
            factory
                .open(&binding.options, &UnreachableResolver)
                .await
                .is_err()
        );
        binding.schema.clear();
        assert!(
            factory
                .open_project_source(&binding, &UnreachableResolver)
                .await
                .is_err()
        );
    }

    struct Endpoint(String);

    impl SecretResolver for Endpoint {
        fn has_reference(&self, reference: &SecretReference) -> Option<bool> {
            Some(matches!(reference.key.as_str(), "url" | "authorization"))
        }

        fn resolve(&self, reference: &SecretReference) -> Result<SecretHandle> {
            match reference.key.as_str() {
                "url" => Ok(SecretHandle::from_bytes(self.0.as_bytes())),
                "authorization" => Ok(SecretHandle::from_bytes(b"Bearer private-test-token")),
                _ => panic!("unexpected secret slot"),
            }
        }
    }

    async fn serve(
        polls: Vec<(Option<&'static str>, &'static str, &'static str)>,
    ) -> (Endpoint, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = Endpoint(format!(
            "http://{}/private-path",
            listener.local_addr().unwrap()
        ));
        let server = tokio::spawn(async move {
            for (etag, status_and_headers, body) in polls {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut reader = BufReader::new(&mut socket);
                let mut request = String::new();
                while !request.ends_with("\r\n\r\n") {
                    assert_ne!(reader.read_line(&mut request).await.unwrap(), 0);
                }
                let request = request.to_ascii_lowercase();
                assert!(request.contains("\r\nauthorization: bearer private-test-token\r\n"));
                assert_eq!(
                    request
                        .lines()
                        .find_map(|line| line.strip_prefix("if-none-match: ")),
                    etag
                );
                let response = format!(
                    "HTTP/1.1 {status_and_headers}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(response.as_bytes()).await.unwrap();
                socket.shutdown().await.unwrap();
            }
        });
        (endpoint, server)
    }

    #[tokio::test]
    async fn fixed_project_polls_emit_the_declared_schema_with_conditional_retry() {
        let (endpoint, server) = serve(vec![
            (None, "503 Service Unavailable", ""),
            (None, "200 OK\r\nETag: \"v1\"", r#"{"id":1,"label":"one"}"#),
            (Some("\"v1\""), "304 Not Modified", ""),
            (Some("\"v1\""), "200 OK\r\nETag: \"v2\"", r#"{"id":2}"#),
            (
                Some("\"v2\""),
                "200 OK",
                r#"{"id":3,"private-payload-key":4}"#,
            ),
        ])
        .await;
        let mut source = HttpSourceFactory::new()
            .open_project_source(&binding(), &endpoint)
            .await
            .unwrap();
        let SourceSchema::Exact(schema) = source.capabilities().schema else {
            panic!("fixed HTTP must advertise an exact schema before polling");
        };
        assert_eq!(
            schema.as_ref(),
            &Schema::new(vec![
                Field::new("label", DataType::Utf8, true),
                Field::new("id", DataType::Int32, false),
            ])
        );
        source.open(None).await.unwrap();
        for (sequence, etag, null_count) in [(1, "\"v1\"", 0), (2, "\"v2\"", 1)] {
            if sequence == 2 {
                assert!(matches!(
                    source.next().await.unwrap(),
                    Some(SourceEvent::Idle)
                ));
            }
            let Some(SourceEvent::Data { batch, cursor }) = source.next().await.unwrap() else {
                panic!("expected one data event per changed response");
            };
            let record = &batch.table_payload().unwrap().batches()[0];
            assert_eq!(record.schema(), schema);
            assert_eq!(record.column(0).null_count(), null_count);
            assert_eq!(cursor.payload()["sequence"], json!(sequence));
            assert_eq!(cursor.payload()["etag"], json!(etag));
        }
        let error = source.next().await.unwrap_err().to_string();
        assert!(error.contains("does not conform to the declared schema"));
        for secret in ["private-payload-key", "private-test-token", "private-path"] {
            assert!(!error.contains(secret));
        }
        let SourceSchema::Exact(after_poll) = source.capabilities().schema else {
            panic!("fixed HTTP must retain its exact schema");
        };
        assert!(Arc::ptr_eq(&schema, &after_poll));
        source.close().await.unwrap();
        server.await.unwrap();
    }

    #[tokio::test]
    async fn http_infers_by_default_even_with_a_project_schema() {
        let (endpoint, server) = serve(vec![
            (None, "200 OK", r#"{"label":"one","id":1}"#),
            (None, "200 OK", r#"["private-payload-value"]"#),
            (None, "200 OK", r#"{"label":"two","id":2}"#),
            (None, "200 OK", r#"["private-payload-value"]"#),
        ])
        .await;
        let factory = HttpSourceFactory::new();
        let mut binding = binding();
        for setting in [None, Some(json!(false))] {
            binding.options.remove("fixed_json_schema");
            if let Some(setting) = setting {
                binding.options.insert("fixed_json_schema".into(), setting);
            }
            factory.validate_project_source(&binding, false).unwrap();
            let mut source = factory
                .open_project_source(&binding, &endpoint)
                .await
                .unwrap();
            assert!(matches!(
                source.capabilities().schema,
                SourceSchema::DynamicOrUnknown
            ));
            source.open(None).await.unwrap();
            let Some(SourceEvent::Data { batch, .. }) = source.next().await.unwrap() else {
                panic!("expected data");
            };
            let schema = batch.table_payload().unwrap().schema();
            assert_eq!(schema.field(0).name(), "id");
            assert_eq!(schema.field(0).data_type(), &DataType::Int64);
            assert_eq!(schema.field(1).name(), "label");
            let error = source.next().await.unwrap_err().to_string();
            assert!(error.contains("HTTP response is invalid NDJSON"));
            assert!(!error.contains("private-payload-value"));
            source.close().await.unwrap();
        }
        server.await.unwrap();
    }

    #[tokio::test]
    async fn fixed_http_enforces_transport_bytes_and_decoded_rows_and_bytes() {
        let mut binding = binding();
        let factory = HttpSourceFactory::new();
        for (rows, bytes, body, detail) in [
            (2, 4, r#"{"id":1}"#, "response body"),
            (1, 4096, "{\"id\":1}\n{\"id\":2}\n", "decoded frame exceeds"),
            (2, 32, r#"{"id":1}"#, "decoded frame exceeds"),
        ] {
            binding.options.insert("max_batch_rows".into(), json!(rows));
            binding
                .options
                .insert("max_response_bytes".into(), json!(bytes));
            let (endpoint, server) = serve(vec![(None, "200 OK", body)]).await;
            let mut source = factory
                .open_project_source(&binding, &endpoint)
                .await
                .unwrap();
            assert_eq!(source.capabilities().max_batch_rows, rows);
            assert_eq!(source.capabilities().max_batch_bytes, bytes);
            source.open(None).await.unwrap();
            let error = source.next().await.unwrap_err();
            assert!(error.to_string().contains(detail), "{error}");
            source.close().await.unwrap();
            server.await.unwrap();
        }
    }
}
