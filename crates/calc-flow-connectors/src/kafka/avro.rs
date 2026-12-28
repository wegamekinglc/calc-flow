//! Confluent framing, bounded Schema Registry lookup, and source-local decoding.

use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use arrow::datatypes::SchemaRef;
use calc_flow::{
    Batch, BatchMetadata, CalcFlowError, ConnectorError, JsonMap, ProjectSourceBinding, Result,
    SecretReference, SecretResolver, SecretResolverKind,
};
use rdkafka::Message;
use rdkafka::message::BorrowedMessage;
use reqwest::header::{ACCEPT, AUTHORIZATION, HeaderMap, HeaderValue};
use reqwest::{Client, Url};
use serde::Deserialize;
use serde_json::Value;

use super::{KafkaSourceConfig, decode_failure, fail};
use crate::arrow_schema::schema_from_spec;

mod record;
pub(super) use record::{AvroGroupDecoder, Reader, Writer};
use record::{DecodeResult, valid_fullname};

pub(super) const FORMAT: &str = "avro";
pub(super) const OPTION: &str = "schema_registry";
pub(super) const SECRET_SLOT: &str = "schema_registry_bearer_token";
const MAX_WIRE_BYTES: usize = 8 * 1024 * 1024;
const MAX_TOKEN_BYTES: usize = 4096;
const MAX_RESPONSE_BYTES: usize = 64 * 1024;
const CACHE_CAPACITY: usize = 32;
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RegistryOptions {
    url: String,
    record_name: String,
    #[serde(default)]
    defaults: BTreeMap<String, Value>,
    #[serde(default)]
    authentication: RegistryAuth,
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RegistryAuth {
    #[default]
    None,
    Bearer,
}

pub(super) struct Settings {
    url: Url,
    record_name: String,
    reader: Arc<Reader>,
    authentication: RegistryAuth,
    limit: usize,
}

impl Settings {
    pub(super) fn parse(options: &JsonMap, config: &KafkaSourceConfig) -> Result<Self> {
        let options: RegistryOptions = serde_json::from_value(
            options
                .get(OPTION)
                .cloned()
                .ok_or_else(|| invalid("Avro requires this object"))?,
        )
        .map_err(|_| invalid("expected url, record_name, optional defaults and authentication"))?;
        let url = registry_url(&options.url, options.authentication).map_err(invalid)?;
        if !valid_fullname(&options.record_name) {
            return Err(invalid("record_name must be a valid Avro fullname"));
        }
        let reader = Arc::new(
            Reader::new(schema_from_spec(&config.schema)?, options.defaults).map_err(invalid)?,
        );
        Ok(Self {
            url,
            record_name: options.record_name,
            reader,
            authentication: options.authentication,
            limit: usize::try_from(config.max_batch_bytes)
                .unwrap_or(usize::MAX)
                .min(MAX_WIRE_BYTES),
        })
    }

    pub(super) fn schema(&self) -> &SchemaRef {
        self.reader.schema()
    }

    pub(super) fn validate_binding(&self, binding: &ProjectSourceBinding) -> Result<()> {
        if binding.format.is_some() {
            return Err(CalcFlowError::InvalidArgument {
                field: "format".into(),
                message: "Avro source must omit the binding format and select options.format"
                    .into(),
            });
        }
        if binding.schema.is_empty() || schema_from_spec(&binding.schema)? != *self.schema() {
            return Err(invalid(
                "Avro options.schema must match the source binding schema",
            ));
        }
        if matches!(self.authentication, RegistryAuth::Bearer)
            != binding.secrets.contains_key(SECRET_SLOT)
        {
            return Err(invalid(
                "bearer authentication requires exactly the schema_registry_bearer_token secret slot",
            ));
        }
        Ok(())
    }

    pub(super) fn set_ingress_byte_limit(&mut self, limit: usize) {
        self.limit = self.limit.min(limit);
    }
}

fn invalid(message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: OPTION.into(),
        message: message.into(),
    }
}

fn registry_url(value: &str, authentication: RegistryAuth) -> DecodeResult<Url> {
    if value.len() > 2048 {
        return Err("registry URL exceeds 2048 bytes");
    }
    let url = Url::parse(value).map_err(|_| "invalid registry URL")?;
    if has_unsupported_url_parts(&url) {
        return Err("registry URL must omit user information, query and fragment");
    }
    validate_transport(&url, authentication)?;
    Ok(url)
}

fn has_unsupported_url_parts(url: &Url) -> bool {
    !url.has_host()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
}

fn validate_transport(url: &Url, authentication: RegistryAuth) -> DecodeResult<()> {
    match (url.scheme(), authentication) {
        ("https", _) => Ok(()),
        ("http", RegistryAuth::None) if is_loopback(url) => Ok(()),
        _ => Err("registry requires HTTPS, except anonymous HTTP on literal loopback"),
    }
}

fn is_loopback(url: &Url) -> bool {
    let host = url.host_str().unwrap_or_default();
    host.trim_matches(['[', ']'])
        .parse::<std::net::IpAddr>()
        .is_ok_and(|address| address.is_loopback())
}

fn registry_headers(auth: RegistryAuth, secrets: &dyn SecretResolver) -> Result<HeaderMap> {
    let mut headers = HeaderMap::new();
    headers.insert(
        ACCEPT,
        HeaderValue::from_static("application/vnd.schemaregistry.v1+json"),
    );
    let reference = SecretReference::new(SecretResolverKind::Registered, SECRET_SLOT)?;
    match auth {
        RegistryAuth::None if secrets.has_reference(&reference) == Some(true) => {
            return Err(invalid(
                "bearer token supplied without bearer authentication",
            ));
        }
        RegistryAuth::None => {}
        RegistryAuth::Bearer => {
            headers.insert(AUTHORIZATION, bearer_header(secrets, &reference)?);
        }
    }
    Ok(headers)
}

pub(super) fn reject_secret(secrets: &dyn SecretResolver) -> Result<()> {
    let reference = SecretReference::new(SecretResolverKind::Registered, SECRET_SLOT)?;
    reject_non_avro_secret(secrets.has_reference(&reference) == Some(true))
}

pub(super) fn reject_non_avro_secret(present: bool) -> Result<()> {
    if present {
        return Err(invalid(
            "bearer token is only allowed on Avro sources with bearer authentication",
        ));
    }
    Ok(())
}

fn bearer_header(secrets: &dyn SecretResolver, reference: &SecretReference) -> Result<HeaderValue> {
    let handle = secrets.resolve(reference).map_err(|_| {
        fail(
            "open",
            "schema registry bearer secret could not be resolved",
        )
    })?;
    let token = handle.expose();
    if token.is_empty() || token.len() > MAX_TOKEN_BYTES || !token.iter().all(u8::is_ascii_graphic)
    {
        return Err(fail(
            "open",
            "schema registry bearer secret is not a valid token",
        ));
    }
    let mut value = b"Bearer ".to_vec();
    value.extend_from_slice(token);
    let mut header = HeaderValue::from_bytes(&value)
        .map_err(|_| fail("open", "schema registry bearer secret is not a valid token"))?;
    header.set_sensitive(true);
    Ok(header)
}

#[derive(Deserialize)]
struct RegisteredSchema {
    schema: String,
    #[serde(rename = "schemaType")]
    schema_type: Option<String>,
    #[serde(default)]
    references: Vec<serde::de::IgnoredAny>,
}

type FetchSchema = Pin<Box<dyn Future<Output = DecodeResult<String>> + Send>>;

struct Registry {
    client: Client,
    url: Url,
    cache: VecDeque<(u32, Arc<Writer>)>,
    in_flight: Option<FetchSchema>,
}

impl Registry {
    fn new(settings: &Settings, secrets: &dyn SecretResolver) -> Result<Self> {
        let headers = registry_headers(settings.authentication, secrets)?;
        let client = Client::builder()
            .default_headers(headers)
            .timeout(LOOKUP_TIMEOUT)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .map_err(|_| fail("open", "could not build schema registry HTTP client"))?;
        Ok(Self {
            client,
            url: settings.url.clone(),
            cache: VecDeque::new(),
            in_flight: None,
        })
    }

    fn cached_writer(&self, id: u32) -> Option<Arc<Writer>> {
        self.cache
            .iter()
            .find(|(current, _)| *current == id)
            .map(|(_, writer)| Arc::clone(writer))
    }

    async fn writer(&mut self, id: u32, settings: &Settings) -> DecodeResult<Arc<Writer>> {
        if let Some(writer) = self.cached_writer(id) {
            return Ok(writer);
        }
        // A dropped source poll leaves the same GET available to the next
        // poll. An explicit close or reopen drops it with the buffered record.
        let request = self.in_flight.get_or_insert_with(|| {
            Box::pin(fetch_schema(self.client.clone(), self.url.clone(), id))
        });
        let schema = request.await;
        self.in_flight = None;
        let schema = schema?;
        let writer = Arc::new(settings.reader.compile(&settings.record_name, &schema)?);
        if self.cache.len() == CACHE_CAPACITY {
            self.cache.pop_front();
        }
        self.cache.push_back((id, Arc::clone(&writer)));
        Ok(writer)
    }
}

async fn fetch_schema(client: Client, mut url: Url, schema_id: u32) -> DecodeResult<String> {
    url.path_segments_mut()
        .map_err(|()| "invalid schema registry URL path")?
        .pop_if_empty()
        .extend(["schemas", "ids", &schema_id.to_string()]);
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|_| "registry request failed")?;
    let bytes = bounded_response(response).await?;
    let schema: RegisteredSchema =
        serde_json::from_slice(&bytes).map_err(|_| "invalid registry response")?;
    if !matches!(schema.schema_type.as_deref(), Some("AVRO") | None)
        || !schema.references.is_empty()
    {
        return Err("registry ID must identify an Avro schema without references");
    }
    Ok(schema.schema)
}

async fn bounded_response(mut response: reqwest::Response) -> DecodeResult<Vec<u8>> {
    match response.status().as_u16() {
        200 => {}
        404 => return Err("unknown schema registry ID"),
        _ => return Err("schema registry returned a non-success status"),
    }
    if response
        .content_length()
        .is_some_and(|length| length > MAX_RESPONSE_BYTES as u64)
    {
        return Err("schema registry response exceeded 64 KiB");
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| "registry response read failed")?
    {
        if chunk.len() > MAX_RESPONSE_BYTES - bytes.len() {
            return Err("schema registry response exceeded 64 KiB");
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

struct PendingRecord {
    partition: i32,
    offset: i64,
    schema_id: u32,
    body: Vec<u8>,
}

fn parse_borrowed_message<'a>(
    message: &'a BorrowedMessage<'_>,
    limit: usize,
) -> DecodeResult<(u32, &'a [u8])> {
    let payload = message.payload().ok_or("Avro tombstones are unsupported")?;
    if payload.len() > limit {
        return Err("Avro wire value exceeds the source byte limit");
    }
    parse_wire(payload)
}

fn parse_wire(bytes: &[u8]) -> DecodeResult<(u32, &[u8])> {
    let ([magic, a, b, c, d], body) = bytes
        .split_first_chunk::<5>()
        .ok_or("truncated Confluent Avro envelope")?;
    let id = u32::from_be_bytes([*a, *b, *c, *d]);
    if *magic != 0 || !(1..=i32::MAX as u32).contains(&id) {
        return Err("unsupported Confluent Avro wire version or schema ID");
    }
    Ok((id, body))
}

pub(super) struct Source {
    settings: Settings,
    registry: Registry,
    pending: Option<PendingRecord>,
    failure: Option<ConnectorError>,
}

impl Source {
    pub(super) fn new(settings: Settings, secrets: &dyn SecretResolver) -> Result<Self> {
        let registry = Registry::new(&settings, secrets)?;
        Ok(Self {
            settings,
            registry,
            pending: None,
            failure: None,
        })
    }

    pub(super) fn schema(&self) -> &SchemaRef {
        self.settings.schema()
    }

    pub(super) fn reader(&self) -> &Arc<Reader> {
        &self.settings.reader
    }

    pub(super) fn cached_writer(&self, schema_id: u32) -> Option<Arc<Writer>> {
        self.registry.cached_writer(schema_id)
    }

    pub(super) fn parse_envelope<'a>(
        &self,
        payload: Option<&'a [u8]>,
    ) -> DecodeResult<(u32, &'a [u8])> {
        let payload = payload.ok_or("Avro tombstones are unsupported")?;
        if payload.len() > self.settings.limit {
            return Err("Avro wire value exceeds the source byte limit");
        }
        parse_wire(payload)
    }

    pub(super) fn latch_error(
        &mut self,
        topic: &str,
        partition: i32,
        offset: i64,
        detail: &'static str,
    ) -> CalcFlowError {
        self.latch(topic, partition, offset, detail)
    }

    pub(super) fn try_decode_raw(
        &mut self,
        partition: i32,
        offset: i64,
        payload: Option<&[u8]>,
        topic: &str,
    ) -> Result<Option<(Batch, i32, i64)>> {
        let (schema_id, body) = match self.parse_envelope(payload) {
            Ok(parsed) => parsed,
            Err(detail) => return Err(self.latch(topic, partition, offset, detail)),
        };
        if let Some(writer) = self.registry.cached_writer(schema_id) {
            return match self.decode_with_writer(&writer, body) {
                Ok(batch) => Ok(Some((batch, partition, offset))),
                Err(detail) => Err(self.latch(topic, partition, offset, detail)),
            };
        }
        self.pending = Some(PendingRecord {
            partition,
            offset,
            schema_id,
            body: body.to_vec(),
        });
        Ok(None)
    }

    #[cfg(test)]
    pub(super) fn insert_cached_writer_for_test(&mut self, id: u32, writer: Arc<Writer>) {
        self.registry.cache.push_back((id, writer));
    }

    pub(super) fn reset(&mut self) {
        self.pending = None;
        self.failure = None;
        self.registry.cache.clear();
        self.registry.in_flight = None;
    }

    pub(super) fn is_pending(&self) -> bool {
        self.pending.is_some()
    }

    pub(super) fn fail_if_poisoned(&self) -> Result<()> {
        self.failure
            .clone()
            .map_or(Ok(()), |error| Err(error.into()))
    }

    /// Decodes directly from the borrowed Kafka message when its schema ID is
    /// already cached, avoiding any `body.to_vec()` copy on the hot path.
    /// Returns `Ok(None)` after buffering the payload when a Schema Registry
    /// fetch is required.
    pub(super) fn try_decode_borrowed(
        &mut self,
        message: &BorrowedMessage<'_>,
        topic: &str,
    ) -> Result<Option<(Batch, i32, i64)>> {
        let partition = message.partition();
        let offset = message.offset();
        let (schema_id, body) = match parse_borrowed_message(message, self.settings.limit) {
            Ok(parsed) => parsed,
            Err(detail) => return Err(self.latch(topic, partition, offset, detail)),
        };
        if let Some(writer) = self.registry.cached_writer(schema_id) {
            return match self.decode_with_writer(&writer, body) {
                Ok(batch) => Ok(Some((batch, partition, offset))),
                Err(detail) => Err(self.latch(topic, partition, offset, detail)),
            };
        }
        self.pending = Some(PendingRecord {
            partition,
            offset,
            schema_id,
            body: body.to_vec(),
        });
        Ok(None)
    }

    fn decode_with_writer(&self, writer: &Writer, body: &[u8]) -> DecodeResult<Batch> {
        let batch = self
            .settings
            .reader
            .decode(writer, body, self.settings.limit)?;
        Batch::table(vec![batch], BatchMetadata::default()).map_err(|_| "invalid Avro table batch")
    }

    pub(super) async fn decode_pending(&mut self, topic: &str) -> Result<(Batch, i32, i64)> {
        let pending = self
            .pending
            .as_ref()
            .ok_or_else(|| fail("poll", "Avro record is absent"))?;
        let (partition, offset) = (pending.partition, pending.offset);
        match self.decode().await {
            Ok(batch) => {
                self.pending = None;
                Ok((batch, partition, offset))
            }
            Err(detail) => Err(self.latch(topic, partition, offset, detail)),
        }
    }

    fn latch(
        &mut self,
        topic: &str,
        partition: i32,
        offset: i64,
        detail: &'static str,
    ) -> CalcFlowError {
        // These details are static strings generated locally. Neither a registry
        // body, URL, secret, nor any Kafka payload enters the error.
        let mut error = decode_failure(topic, partition, offset, fail("decode", detail));
        error.detail = format!("{}: {detail}", error.detail);
        self.failure = Some(error.clone());
        error.into()
    }

    async fn decode(&mut self) -> DecodeResult<Batch> {
        let pending = self.pending.as_ref().ok_or("Avro record is absent")?;
        let writer = self
            .registry
            .writer(pending.schema_id, &self.settings)
            .await?;
        self.decode_with_writer(&writer, &pending.body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn registry_transport_rejects_plaintext_auth_redirect_inputs_and_userinfo() {
        for url in [
            "http://example.org",
            "https://name:password@example.org",
            "https://example.org?redirect=somewhere",
            "https://example.org#fragment",
        ] {
            assert!(registry_url(url, RegistryAuth::None).is_err());
        }
        assert!(registry_url("http://127.0.0.1:1234", RegistryAuth::None).is_ok());
        assert!(registry_url("http://[::1]:1234", RegistryAuth::None).is_ok());
        assert!(registry_url("http://127.0.0.1:1234", RegistryAuth::Bearer).is_err());
        assert!(registry_url("https://example.org/scope", RegistryAuth::Bearer).is_ok());
    }

    async fn registry_response(header: &'static [u8], body: Vec<u8>) -> DecodeResult<String> {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let url = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let serve = tokio::spawn(async move {
            let (mut conn, _) = listener.accept().await.unwrap();
            let mut input = [0; 4096];
            assert_ne!(conn.read(&mut input).await.unwrap(), 0);
            conn.write_all(header).await.unwrap();
            let _ = conn.write_all(&body).await;
        });
        let client = Client::builder()
            .timeout(LOOKUP_TIMEOUT)
            .no_proxy()
            .build()
            .unwrap();
        let schema = fetch_schema(client, url, 1).await;
        serve.await.unwrap();
        schema
    }

    #[tokio::test]
    async fn registry_reply_is_bounded_even_without_a_content_length() {
        let mut chunk = b"10001\r\n".to_vec();
        chunk.resize(chunk.len() + MAX_RESPONSE_BYTES + 1, b'x');
        chunk.extend(b"\r\n0\r\n\r\n");
        let header = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        assert_eq!(
            registry_response(header, chunk).await,
            Err("schema registry response exceeded 64 KiB")
        );
    }
}
