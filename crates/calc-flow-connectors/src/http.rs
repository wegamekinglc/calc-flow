//! The `HTTP` polling connector (feature `http`).
//!
//! Polls one `HTTP` endpoint with response size, timeout, and retry
//! limits. A decoded response is returned immediately and the next request
//! waits until the poll interval has elapsed. A 304 waits the poll interval
//! before returning Idle. Conditional requests use validators from the
//! last decoded response. TLS verification is on by default. Explicit
//! `insecure` mode emits a warning. Authorization headers and credentialed
//! URLs never enter errors, logs, or cursor payloads.

use std::collections::BTreeMap;
use std::time::Duration;

use async_trait::async_trait;
use calc_flow::{
    Batch, BatchMetadata, CalcFlowError, ConnectorCapabilities, ConnectorDescriptor,
    ConnectorError, ConnectorFactories, ConnectorIdentity, ConnectorKind, ConnectorOperation,
    ConnectorRegistry, ConnectorSinkFactory, ConnectorSourceFactory, Cursor, DeliveryCapability,
    FormatDecoder, FormatIdentity, JsonMap, Result, SecretHandle, SecretReference, SecretResolver,
    SecretResolverKind, SourceCapabilities, SourceEvent, SourceSchema, StreamSource,
    TransactionSupport, WatermarkSupport,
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
    match secrets.resolve(&reference) {
        Ok(handle) => String::from_utf8(handle.expose().to_vec())
            .map(Some)
            .map_err(|_| fail("open", "the auth header secret is not valid UTF-8")),
        Err(_) => Ok(None),
    }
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
    /// Builds the source; TLS verification defaults to on.
    ///
    /// # Errors
    ///
    /// Returns the client construction error.
    pub fn new(config: HttpSourceConfig) -> Result<Self> {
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
            schema: SourceSchema::DynamicOrUnknown,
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
        let batch = self.decode_body(&body)?;

        // Commit the response and pace the next request without another await.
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

    fn decode_body(&mut self, body: &[u8]) -> Result<Batch> {
        let codec = JsonLinesCodec::new(crate::json_lines::IDENTITY_VERSION)?;
        let bounds = calc_flow::DecodeBounds::new(
            self.config.max_batch_rows,
            self.config.max_response_bytes,
        )?;
        let batch = codec.decode(body, &bounds, &[]).map_err(|_| {
            fail(
                "decode",
                "HTTP response is invalid NDJSON or exceeds batch limits",
            )
        })?;
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| fail("poll", "HTTP cursor sequence exhausted u64"))?;
        let metadata = BatchMetadata::new("http", self.sequence, BTreeMap::new())
            .map_err(|error| fail("poll", &error.to_string()))?;
        Ok(batch.with_metadata(metadata))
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
        HttpSourceConfig::from_options(options).map(drop)
    }

    fn capabilities(&self, options: &JsonMap) -> Result<ConnectorCapabilities> {
        HttpSourceConfig::from_options(options)?;
        Ok(self.descriptor.capabilities)
    }

    async fn open(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        let config = HttpSourceConfig::from_options(options)?;
        let endpoint_url = resolve_http_url(secrets, "url")?;
        let authorization = resolve_auth_header(secrets, "authorization")?;
        Ok(Box::new(
            HttpSource::new(config)?.with_credentials(endpoint_url, authorization),
        ))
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
