//! The `ClickHouse` connector (feature `clickhouse`).
//!
//! The source reads a bounded snapshot with a startup-fixed upper
//! cursor bound or polls an event-time/sequence cursor with a unique
//! tie-breaker; both use identifier-checked table/column names and
//! parameterized HTTP queries. Connection credentials arrive only
//! through the secret resolver.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

use crate::options::{positive_option, required_string, u64_option};
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use calc_flow::{
    ArrowFieldSpec, Batch, BatchMetadata, CalcFlowError, ConnectorCapabilities,
    ConnectorDescriptor, ConnectorError, ConnectorFactories, ConnectorIdentity, ConnectorKind,
    ConnectorOperation, ConnectorRegistry, ConnectorSinkFactory, ConnectorSourceFactory, Cursor,
    DecodeBounds, DeliveryCapability, JsonMap, Result, SecretHandle, SecretReference,
    SecretResolver, SecretResolverKind, SourceCapabilities, SourceEvent, SourceSchema, StreamSink,
    StreamSource, TransactionSupport, TransactionalStreamSink, WatermarkSupport,
};
use serde::Deserializer;
use serde::de::{DeserializeSeed, MapAccess, Visitor};
use serde_json::Value;
use serde_json::value::RawValue;
use tokio::task::{JoinError, JoinHandle};

pub(crate) mod arrow_stream;

mod finite;

/// The connector implementation version.
pub const IDENTITY_VERSION: &str = "2.0.0";

pub(crate) fn connector_identity() -> ConnectorIdentity {
    ConnectorIdentity::new("calc-flow-connectors", "clickhouse", IDENTITY_VERSION)
        .expect("the clickhouse connector identity is valid")
}

pub(crate) fn fail(operation: &str, detail: &str) -> CalcFlowError {
    CalcFlowError::Connector(ConnectorError::new(
        connector_identity(),
        ConnectorOperation::new(operation).expect("operation name is non-empty"),
        detail,
    ))
}

/// Validates a `ClickHouse` identifier against the lowercase vocabulary.
///
/// # Errors
///
/// Returns [`CalcFlowError::InvalidArgument`] for names that are not
/// plain lowercase identifiers.
/// Validates a `ClickHouse` identifier against the lowercase vocabulary.
///
/// # Errors
///
/// Returns [`CalcFlowError::InvalidArgument`] for names that are not
/// plain lowercase identifiers.
pub fn ch_identifier(name: &str) -> Result<String> {
    let valid = !name.is_empty()
        && name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c == '_')
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        && name.len() <= 63;
    if !valid {
        return Err(CalcFlowError::InvalidArgument {
            field: "identifier".into(),
            message: format!("{name:?} is not a lowercase `ClickHouse` identifier"),
        });
    }
    Ok(name.to_string())
}

/// Resolves the HTTP endpoint URL from a secret reference.
///
/// # Errors
///
/// Returns the resolver error; the URL value never enters the error.
pub fn resolve_clickhouse_url(secrets: &dyn SecretResolver, slot: &str) -> Result<String> {
    let reference = SecretReference::new(SecretResolverKind::Registered, slot)
        .map_err(|error| fail("open", &error.to_string()))?;
    let handle: SecretHandle = secrets
        .resolve(&reference)
        .map_err(|_| fail("open", "the `ClickHouse` URL secret could not be resolved"))?;
    String::from_utf8(handle.expose().to_vec())
        .map_err(|_| fail("open", "the `ClickHouse` URL secret is not valid UTF-8"))
}

/// Data-only configuration for one `ClickHouse` source.
#[derive(Clone, Debug)]
pub struct ClickHouseSourceConfig {
    /// Table to read.
    pub table: String,
    /// Source mode: bounded snapshot or tie-breaker polling.
    pub mode: ChSourceMode,
    /// Cursor column (event-time or sequence).
    pub cursor_column: String,
    /// Unique tie-breaker column for rows sharing a cursor value.
    pub tie_breaker_column: String,
    /// Explicit user assertion that the composite cursor is unique.
    pub tie_breaker_unique: bool,
    /// Optional explicit projection column list.
    pub columns: Vec<ArrowFieldSpec>,
    /// Row bound of one decoded batch.
    pub max_batch_rows: u64,
    /// Byte bound of one decoded response and decoded batch.
    pub max_batch_bytes: u64,
    /// Poll interval for incremental mode.
    pub poll_interval: Duration,
    /// HTTP query timeout.
    pub query_timeout: Duration,
}

/// The two `ClickHouse` source modes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChSourceMode {
    /// Bounded snapshot with a startup-fixed upper cursor bound.
    Snapshot,
    /// Event-time/sequence polling with a unique tie-breaker.
    IncrementalQuery,
}

/// `ClickHouse` data-page transport. Cursor metadata always uses `JSONEachRow`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum ChReadFormat {
    /// The default row-oriented JSON transport.
    #[default]
    JsonEachRow,
    /// Uncompressed Arrow IPC stream data pages for a bounded snapshot.
    ArrowStream,
}

impl ChReadFormat {
    fn from_options(options: &JsonMap) -> Result<Self> {
        match options.get("read_format").and_then(Value::as_str) {
            Some("json_each_row") => Ok(Self::JsonEachRow),
            Some("arrow_stream") => Ok(Self::ArrowStream),
            None if !options.contains_key("read_format") => Ok(Self::default()),
            _ => Err(CalcFlowError::InvalidArgument {
                field: "read_format".into(),
                message: "expected json_each_row or arrow_stream".into(),
            }),
        }
    }

    fn query_suffix(self, quote_decimals: bool) -> &'static str {
        match self {
            Self::JsonEachRow if quote_decimals => {
                "SETTINGS output_format_json_quote_decimals = 1 FORMAT JSONEachRow"
            }
            Self::JsonEachRow => "FORMAT JSONEachRow",
            Self::ArrowStream => {
                "SETTINGS output_format_arrow_compression_method = 'none', \
                output_format_arrow_string_as_string = 1, \
                output_format_arrow_low_cardinality_as_dictionary = 0 FORMAT ArrowStream"
            }
        }
    }
}

impl ClickHouseSourceConfig {
    /// Parses the source configuration from connector options.
    ///
    /// Use [`ClickHouseSource::from_options`] to select the data-page format.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] naming the offending
    /// option; polling without a unique tie-breaker fails closed.
    pub fn from_options(options: &JsonMap) -> Result<Self> {
        if options.contains_key("url_key") {
            return Err(CalcFlowError::InvalidArgument {
                field: "options".into(),
                message: "the endpoint URL must use a secret reference".into(),
            });
        }
        let table = ch_identifier(&required_string(options, "table")?)?;
        let (cursor_column, tie_breaker_column) = parse_source_cursor(options)?;
        let columns = source_columns(options, &cursor_column, &tie_breaker_column)?;
        let config =
            Self::transport_options(options, table, cursor_column, tie_breaker_column, columns)?;
        config.output_schema(ChReadFormat::JsonEachRow)?;
        Ok(config)
    }

    fn transport_options(
        options: &JsonMap,
        table: String,
        cursor_column: String,
        tie_breaker_column: String,
        columns: Vec<ArrowFieldSpec>,
    ) -> Result<Self> {
        Ok(Self {
            table,
            mode: parse_source_mode(options)?,
            cursor_column,
            tie_breaker_column,
            tie_breaker_unique: true,
            columns,
            max_batch_rows: positive_option(options, "max_batch_rows", 8192)?,
            max_batch_bytes: positive_option(options, "max_batch_bytes", 64 * 1024 * 1024)?,
            poll_interval: Duration::from_millis(
                u64_option(options, "poll_interval_ms")?.unwrap_or(500),
            ),
            query_timeout: Duration::from_secs(positive_option(
                options,
                "query_timeout_seconds",
                30,
            )?),
        })
    }

    fn output_schema(&self, read_format: ChReadFormat) -> Result<SchemaRef> {
        let schema = crate::arrow_schema::schema_from_spec(&self.columns)?;
        if read_format == ChReadFormat::ArrowStream {
            self.validate_arrow_schema(&schema)?;
        }
        Ok(schema)
    }

    fn validate_arrow_schema(&self, schema: &arrow::datatypes::Schema) -> Result<()> {
        for field in schema.fields() {
            arrow_stream::validate_column(field)?;
        }
        for name in [&self.cursor_column, &self.tie_breaker_column] {
            let valid = schema.field_with_name(name).is_ok_and(|field| {
                !field.is_nullable() && arrow_stream::is_integer(field.data_type())
            });
            if !valid {
                return Err(CalcFlowError::InvalidArgument {
                    field: format!("columns.{name}"),
                    message: "ArrowStream cursor fields require a non-null integer".into(),
                });
            }
        }
        Ok(())
    }
}

fn parse_source_cursor(options: &JsonMap) -> Result<(String, String)> {
    let cursor = ch_identifier(&required_string(options, "cursor_column")?)?;
    let tie = ch_identifier(&required_string(options, "tie_breaker_column")?)?;
    if cursor == tie {
        return Err(CalcFlowError::InvalidArgument {
            field: "tie_breaker_column".into(),
            message: "tie-breaker column must differ from cursor column".into(),
        });
    }
    require_unique_cursor(options)?;
    Ok((cursor, tie))
}

fn require_unique_cursor(options: &JsonMap) -> Result<()> {
    let detail = match options.get("tie_breaker_unique") {
        Some(Value::Bool(true)) => return Ok(()),
        Some(Value::Bool(false)) | None => "an explicit true uniqueness assertion is required",
        Some(_) => "option must be a boolean",
    };
    Err(CalcFlowError::InvalidArgument {
        field: "tie_breaker_unique".into(),
        message: detail.into(),
    })
}

fn source_columns(options: &JsonMap, cursor: &str, tie: &str) -> Result<Vec<ArrowFieldSpec>> {
    let columns = parse_column_list(options)?;
    if columns.is_empty() {
        return Err(CalcFlowError::InvalidArgument {
            field: "columns".into(),
            message: "ClickHouse sources require a frozen Arrow schema".into(),
        });
    }
    if ![cursor, tie]
        .into_iter()
        .all(|name| columns.iter().any(|field| field.name == name))
    {
        return Err(CalcFlowError::InvalidArgument {
            field: "columns".into(),
            message: "frozen schema must include cursor and tie-breaker columns".into(),
        });
    }
    Ok(columns)
}

fn parse_source_mode(options: &JsonMap) -> Result<ChSourceMode> {
    match required_string(options, "mode")?.as_str() {
        "snapshot" => Ok(ChSourceMode::Snapshot),
        "incremental_query" => Ok(ChSourceMode::IncrementalQuery),
        other => Err(CalcFlowError::InvalidArgument {
            field: "mode".into(),
            message: format!("unsupported source mode {other:?}"),
        }),
    }
}

fn parse_column_list(options: &JsonMap) -> Result<Vec<ArrowFieldSpec>> {
    let fields = match options.get("columns") {
        None => Vec::new(),
        Some(value) => {
            serde_json::from_value::<Vec<ArrowFieldSpec>>(value.clone()).map_err(|error| {
                CalcFlowError::InvalidArgument {
                    field: "columns".into(),
                    message: format!("columns must be a field list: {error}"),
                }
            })?
        }
    };
    for field in &fields {
        ch_identifier(&field.name)?;
    }
    Ok(fields)
}

type DecodeResult = Result<Vec<RecordBatch>>;

struct SourcePage {
    records: Vec<RecordBatch>,
    cursor: (String, String),
}

/// The `ClickHouse` source over the HTTP interface.
pub struct ClickHouseSource {
    capabilities: SourceCapabilities,
    config: ClickHouseSourceConfig,
    read_format: ChReadFormat,
    pending_decode: Option<JoinHandle<DecodeResult>>,
    client: reqwest::Client,
    /// Snapshot upper bound fixed at open; rows above it stay out.
    upper_bound: Option<(String, String)>,
    cursor_type: Option<String>,
    tie_breaker_type: Option<String>,
    has_cursor: bool,
    cursor_value: String,
    tie_breaker_value: String,
    page: u64,
    sequence: u64,
    exhausted: bool,
    endpoint_url: Option<String>,
}

impl ClickHouseSource {
    /// Builds a source that reads `JSONEachRow` data pages.
    ///
    /// # Errors
    ///
    /// Returns the configuration error.
    pub fn new(config: ClickHouseSourceConfig) -> Result<Self> {
        Self::build(config, ChReadFormat::JsonEachRow)
    }

    /// Builds the source from connector options, including an optional data-page format.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid configuration or an incompatible source schema.
    pub fn from_options(options: &JsonMap) -> Result<Self> {
        let config = ClickHouseSourceConfig::from_options(options)?;
        Self::build(config, ChReadFormat::from_options(options)?)
    }

    fn build(config: ClickHouseSourceConfig, read_format: ChReadFormat) -> Result<Self> {
        let schema = SourceSchema::Exact(config.output_schema(read_format)?);
        let capabilities = SourceCapabilities {
            replay_positioning: calc_flow::ReplayPositioning::ExactPauseReportAndSeek,
            delivery: calc_flow::SourceDeliveryCapability::Lossless,
            max_batch_rows: usize::try_from(config.max_batch_rows).unwrap_or(usize::MAX),
            max_batch_bytes: usize::try_from(config.max_batch_bytes).unwrap_or(usize::MAX),
            schema,
            native_watermarks: calc_flow::NativeWatermarkCapability::NeverEmits,
        };
        let client = reqwest::Client::builder()
            .timeout(config.query_timeout)
            .build()
            .map_err(|error| fail("open", &error.to_string()))?;
        Ok(Self {
            capabilities,
            config,
            read_format,
            pending_decode: None,
            client,
            upper_bound: None,
            cursor_type: None,
            tie_breaker_type: None,
            has_cursor: false,
            cursor_value: String::new(),
            tie_breaker_value: String::new(),
            page: 0,
            sequence: 0,
            exhausted: false,
            endpoint_url: None,
        })
    }

    fn with_endpoint(mut self, endpoint_url: String) -> Self {
        self.endpoint_url = Some(endpoint_url);
        self
    }

    /// Opens with a snapshot upper bound fixed at startup.
    ///
    /// # Errors
    ///
    /// Returns the connector error when the bound query fails.
    pub async fn open_with_secrets(
        &mut self,
        cursor: Option<Cursor>,
        secrets: &dyn SecretResolver,
    ) -> Result<()> {
        self.discard_decode().await;
        let url = resolve_clickhouse_url(secrets, "url")?;
        self.endpoint_url = Some(url.clone());
        self.initialize(cursor.as_ref(), &url).await
    }

    async fn initialize(&mut self, cursor: Option<&Cursor>, url: &str) -> Result<()> {
        if let Some(cursor) = cursor {
            self.restore_cursor(cursor)?;
        }
        self.load_cursor_types(url).await?;
        if self.config.mode == ChSourceMode::Snapshot
            && self.upper_bound.is_none()
            && !self.exhausted
        {
            self.open_snapshot(url).await?;
        }
        Ok(())
    }

    async fn open_snapshot(&mut self, url: &str) -> Result<()> {
        let bound = self.query_upper_bound(url).await?;
        if bound.is_none() && self.read_format == ChReadFormat::ArrowStream {
            let (sql, params) = self.build_query(0)?;
            if self.fetch_arrow_page(url, &sql, &params).await?.is_some() {
                return Err(fail(
                    "open",
                    "ArrowStream returned rows for an empty snapshot",
                ));
            }
        }
        self.exhausted = bound.is_none();
        self.upper_bound = bound;
        Ok(())
    }

    fn restore_cursor(&mut self, cursor: &Cursor) -> Result<()> {
        let required = |key: &str| {
            cursor
                .payload()
                .get(key)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| fail("cursor", &format!("cursor field {key:?} is missing")))
        };
        self.cursor_value = required("cursor")?;
        self.tie_breaker_value = required("tie_breaker")?;
        self.has_cursor = true;
        self.page = cursor
            .payload()
            .get("page")
            .and_then(Value::as_u64)
            .ok_or_else(|| fail("cursor", "cursor page is missing"))?;
        if self.config.mode == ChSourceMode::Snapshot {
            self.upper_bound = Some((required("upper_cursor")?, required("upper_tie_breaker")?));
        }
        if cursor.order() != self.page.to_be_bytes() {
            return Err(fail("cursor", "cursor order does not match its page"));
        }
        Ok(())
    }

    async fn load_cursor_types(&mut self, url: &str) -> Result<()> {
        let sql = "SELECT name, type FROM system.columns \
                   WHERE database = currentDatabase() AND table = {table:String} \
                     AND (name = {cursor_name:String} OR name = {tie_name:String}) \
                   FORMAT JSONEachRow";
        let rows = self
            .query_rows(
                url,
                sql,
                &[
                    ("param_table".into(), self.config.table.clone()),
                    (
                        "param_cursor_name".into(),
                        self.config.cursor_column.clone(),
                    ),
                    (
                        "param_tie_name".into(),
                        self.config.tie_breaker_column.clone(),
                    ),
                ],
            )
            .await?;
        let mut types = BTreeMap::new();
        for row in rows {
            let name = row.get("name").and_then(Value::as_str);
            let data_type = row.get("type").and_then(Value::as_str);
            if let (Some(name), Some(data_type)) = (name, data_type) {
                self.validate_server_cursor(data_type)?;
                types.insert(name.to_string(), data_type.to_string());
            }
        }
        self.cursor_type = types.get(&self.config.cursor_column).cloned();
        self.tie_breaker_type = types.get(&self.config.tie_breaker_column).cloned();
        if self.cursor_type.is_none() || self.tie_breaker_type.is_none() {
            return Err(fail(
                "open",
                "cursor or tie-breaker column is absent from the ClickHouse table",
            ));
        }
        Ok(())
    }

    fn validate_server_cursor(&self, data_type: &str) -> Result<()> {
        if self.read_format == ChReadFormat::ArrowStream
            && !matches!(
                data_type,
                "Int8" | "Int16" | "Int32" | "Int64" | "UInt8" | "UInt16" | "UInt32" | "UInt64"
            )
        {
            return Err(fail(
                "open",
                "ArrowStream cursor columns require ClickHouse integer types",
            ));
        }
        validate_cursor_type(data_type)
    }

    async fn query_upper_bound(&self, url: &str) -> Result<Option<(String, String)>> {
        let format = ChReadFormat::JsonEachRow.query_suffix(self.has_decimal_cursor());
        let sql = format!(
            "SELECT src.{} AS cursor, src.{} AS tie_breaker FROM {} AS src \
             ORDER BY src.{} DESC, src.{} DESC LIMIT 1 {format}",
            self.config.cursor_column,
            self.config.tie_breaker_column,
            self.config.table,
            self.config.cursor_column,
            self.config.tie_breaker_column,
        );
        self.query_rows(url, &sql, &[]).await?.first().map_or_else(
            || Ok(None),
            |row| {
                self.cursor_pair_from_json(row, "cursor", "tie_breaker")
                    .map(Some)
            },
        )
    }

    async fn query_rows(
        &self,
        url: &str,
        sql: &str,
        params: &[(String, String)],
    ) -> Result<Vec<Value>> {
        let bytes = self.query_body(url, sql, params).await?;
        std::str::from_utf8(&bytes)
            .map_err(|_| fail("read", "ClickHouse response is not UTF-8"))?
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| {
                serde_json::from_str(line)
                    .map_err(|error| fail("read", &format!("invalid JSONEachRow: {error}")))
            })
            .collect()
    }

    async fn query_body(
        &self,
        url: &str,
        sql: &str,
        params: &[(String, String)],
    ) -> Result<Vec<u8>> {
        let mut response = self
            .client
            .post(url)
            .query(params)
            .body(sql.to_string())
            .send()
            .await
            .map_err(|error| fail("read", &redact_url_error(&error.to_string())))?;
        let status = response.status();
        if response
            .content_length()
            .is_some_and(|bytes| bytes > self.config.max_batch_bytes)
        {
            return Err(fail("read", "ClickHouse response exceeds max_batch_bytes"));
        }
        if !status.is_success() {
            return Err(fail(
                "read",
                &format!("ClickHouse returned status {status}"),
            ));
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| fail("read", &redact_url_error(&error.to_string())))?
        {
            let next_len = bytes
                .len()
                .checked_add(chunk.len())
                .ok_or_else(|| fail("read", "ClickHouse response length exhausted usize"))?;
            if u64::try_from(next_len).unwrap_or(u64::MAX) > self.config.max_batch_bytes {
                return Err(fail("read", "ClickHouse response exceeds max_batch_bytes"));
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(bytes)
    }

    fn decimal_columns(&self) -> impl Iterator<Item = (&str, u8, i8)> {
        let fields = match &self.capabilities.schema {
            SourceSchema::Exact(schema) => schema.fields().as_ref(),
            SourceSchema::DynamicOrUnknown => &[],
        };
        fields.iter().filter_map(|field| {
            if let DataType::Decimal128(precision, scale) = *field.data_type() {
                Some((field.name().as_str(), precision, scale))
            } else {
                None
            }
        })
    }

    fn has_decimal_cursor(&self) -> bool {
        is_decimal_type(self.cursor_type.as_deref())
            || is_decimal_type(self.tie_breaker_type.as_deref())
    }

    fn build_query(&self, max_rows: u64) -> Result<(String, Vec<(String, String)>)> {
        let selection = self
            .config
            .columns
            .iter()
            .map(|field| field.name.clone())
            .collect::<Vec<_>>()
            .join(", ");
        let mut sql = format!("SELECT {selection} FROM {}", self.config.table);
        let mut conditions = Vec::new();
        let mut params = Vec::new();
        let cursor_type = self
            .cursor_type
            .as_deref()
            .ok_or_else(|| fail("read", "cursor type was not frozen during open"))?;
        let tie_type = self
            .tie_breaker_type
            .as_deref()
            .ok_or_else(|| fail("read", "tie-breaker type was not frozen during open"))?;
        if self.has_cursor {
            conditions.push(format!(
                "({}, {}) > ({{cursor:{cursor_type}}}, {{tie_breaker:{tie_type}}})",
                self.config.cursor_column, self.config.tie_breaker_column,
            ));
            params.extend([
                ("param_cursor".into(), self.cursor_value.clone()),
                ("param_tie_breaker".into(), self.tie_breaker_value.clone()),
            ]);
        }
        if let Some((upper_cursor, upper_tie_breaker)) = &self.upper_bound {
            conditions.push(format!(
                "({}, {}) <= ({{upper_cursor:{cursor_type}}}, {{upper_tie_breaker:{tie_type}}})",
                self.config.cursor_column, self.config.tie_breaker_column,
            ));
            params.extend([
                ("param_upper_cursor".into(), upper_cursor.clone()),
                ("param_upper_tie_breaker".into(), upper_tie_breaker.clone()),
            ]);
        }
        if !conditions.is_empty() {
            sql.push_str(" WHERE ");
            sql.push_str(&conditions.join(" AND "));
        }
        let _ = write!(
            sql,
            " ORDER BY {}, {} LIMIT {max_rows} {}",
            self.config.cursor_column,
            self.config.tie_breaker_column,
            self.read_format
                .query_suffix(self.has_decimal_cursor() || self.decimal_columns().next().is_some()),
        );
        Ok((sql, params))
    }

    async fn fetch_batch(&mut self, url: &str) -> Result<Option<SourceEvent>> {
        if self.exhausted {
            return Ok(None);
        }
        if let Some(page) = self.fetch_page(url).await? {
            return self.accept_page(page).map(Some);
        }
        if self.config.mode == ChSourceMode::Snapshot {
            self.exhausted = true;
            return Ok(None);
        }
        tokio::time::sleep(self.config.poll_interval).await;
        Ok(Some(SourceEvent::Idle))
    }

    async fn fetch_page(&mut self, url: &str) -> Result<Option<SourcePage>> {
        let (sql, params) = self.build_query(self.config.max_batch_rows)?;
        match self.read_format {
            ChReadFormat::JsonEachRow => {
                let bytes = self.query_body(url, &sql, &params).await?;
                if bytes.len() >= 16_384 {
                    let config = self.config.clone();
                    let schema = self.cached_arrow_schema()?;
                    return tokio::task::spawn_blocking(move || {
                        decode_raw_json_page_owned(&config, schema, &bytes)
                    })
                    .await
                    .map_err(|error| fail("read", &error.to_string()))?;
                }
                self.decode_raw_json_page(&bytes)
            }
            ChReadFormat::ArrowStream => self.fetch_arrow_page(url, &sql, &params).await,
        }
    }

    #[cfg(test)]
    fn decode_json_page(&self, rows: &[Value]) -> Result<Option<SourcePage>> {
        let json = rows
            .iter()
            .map(serde_json::to_string)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|error| fail("read", &format!("could not encode JSON rows: {error}")))?
            .join("\n");
        self.decode_raw_json_page(json.as_bytes())
    }

    fn decode_raw_json_page(&self, bytes: &[u8]) -> Result<Option<SourcePage>> {
        decode_raw_json_page_owned(&self.config, self.cached_arrow_schema()?, bytes)
    }

    fn cached_arrow_schema(&self) -> Result<SchemaRef> {
        match &self.capabilities.schema {
            SourceSchema::Exact(schema) => Ok(Arc::clone(schema)),
            SourceSchema::DynamicOrUnknown => {
                crate::arrow_schema::schema_from_spec(&self.config.columns)
            }
        }
    }

    async fn fetch_arrow_page(
        &mut self,
        url: &str,
        sql: &str,
        params: &[(String, String)],
    ) -> Result<Option<SourcePage>> {
        self.discard_decode().await;
        let raw = self.query_body(url, sql, params).await?;
        let SourceSchema::Exact(schema) = &self.capabilities.schema else {
            return Err(fail(
                "read",
                "ArrowStream requires an exact declared schema",
            ));
        };
        let schema = Arc::clone(schema);
        let max_rows = self.capabilities.max_batch_rows;
        let records = self
            .decode_response(move || arrow_stream::decode(raw, &schema, max_rows))
            .await?;
        let Some(last) = records.last() else {
            return Ok(None);
        };
        let cursor = arrow_stream::cursor_values(
            last,
            &self.config.cursor_column,
            &self.config.tie_breaker_column,
        )?;
        Ok(Some(SourcePage { records, cursor }))
    }

    async fn decode_response(
        &mut self,
        decode: impl FnOnce() -> DecodeResult + Send + 'static,
    ) -> DecodeResult {
        debug_assert!(self.pending_decode.is_none());
        self.pending_decode = Some(tokio::task::spawn_blocking(decode));
        self.wait_for_decode()
            .await
            .expect("decode task was registered")
            .map_err(|error| fail("read", &error.to_string()))?
    }

    async fn wait_for_decode(&mut self) -> Option<std::result::Result<DecodeResult, JoinError>> {
        // Keep the handle in the source while waiting so dropping this future
        // leaves the job available to the next lifecycle call.
        let result = self.pending_decode.as_mut()?.await;
        self.pending_decode = None;
        Some(result)
    }

    async fn discard_decode(&mut self) {
        let _ = self.wait_for_decode().await;
    }

    fn accept_page(&mut self, page: SourcePage) -> Result<SourceEvent> {
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| fail("read", "source sequence exhausted"))?;
        let page_number = self
            .page
            .checked_add(1)
            .ok_or_else(|| fail("cursor", "cursor page exhausted"))?;
        let cursor = self.make_cursor(&page.cursor, page_number)?;
        let batch = self.make_batch(page.records, sequence)?;
        self.sequence = sequence;
        self.page = page_number;
        (self.cursor_value, self.tie_breaker_value) = page.cursor;
        self.has_cursor = true;
        if self.config.mode == ChSourceMode::Snapshot
            && batch.num_rows() < self.capabilities.max_batch_rows
        {
            self.exhausted = true;
        }
        Ok(SourceEvent::Data { batch, cursor })
    }

    fn make_batch(&self, records: Vec<RecordBatch>, sequence: u64) -> Result<Batch> {
        let metadata = BatchMetadata::new(
            "clickhouse",
            sequence,
            BTreeMap::from([(
                "table".to_string(),
                Value::String(self.config.table.clone()),
            )]),
        )
        .map_err(|error| fail("read", &error.to_string()))?;
        let batch =
            Batch::table(records, metadata).map_err(|error| fail("read", &error.to_string()))?;
        if self.read_format == ChReadFormat::ArrowStream
            && batch.estimated_bytes()? > self.capabilities.max_batch_bytes
        {
            return Err(fail(
                "read",
                "ClickHouse ArrowStream batch exceeds max_batch_bytes",
            ));
        }
        Ok(batch)
    }

    fn cursor_pair_from_json(
        &self,
        row: &Value,
        cursor: &str,
        tie: &str,
    ) -> Result<(String, String)> {
        Ok((
            checked_json_cursor(row.get(cursor), cursor, self.cursor_type.as_deref())?,
            checked_json_cursor(row.get(tie), tie, self.tie_breaker_type.as_deref())?,
        ))
    }

    fn make_cursor(&self, (cursor, tie_breaker): &(String, String), page: u64) -> Result<Cursor> {
        let mut payload = BTreeMap::from([
            ("cursor".to_string(), Value::String(cursor.clone())),
            (
                "tie_breaker".to_string(),
                Value::String(tie_breaker.clone()),
            ),
            ("page".to_string(), Value::from(page)),
        ]);
        if let Some((upper_cursor, upper_tie_breaker)) = &self.upper_bound {
            payload.insert("upper_cursor".into(), Value::String(upper_cursor.clone()));
            payload.insert(
                "upper_tie_breaker".into(),
                Value::String(upper_tie_breaker.clone()),
            );
        }
        Cursor::unbound(page.to_be_bytes().to_vec(), payload)
    }
}

fn decode_raw_json_page_owned(
    config: &ClickHouseSourceConfig,
    arrow_schema: SchemaRef,
    bytes: &[u8],
) -> Result<Option<SourcePage>> {
    let text =
        std::str::from_utf8(bytes).map_err(|_| fail("read", "ClickHouse response is not UTF-8"))?;
    let spec: Vec<(&str, Option<(u8, i8)>)> = config
        .columns
        .iter()
        .enumerate()
        .map(|(index, column)| {
            let decimal =
                arrow_schema
                    .fields()
                    .get(index)
                    .and_then(|field| match *field.data_type() {
                        DataType::Decimal128(precision, scale) => Some((precision, scale)),
                        _ => None,
                    });
            (column.name.as_str(), decimal)
        })
        .collect();
    let mut seen = vec![false; spec.len()];
    let mut last_line = None;
    for line in text.lines().filter(|line| !line.is_empty()) {
        validate_raw_json_line(line, &spec, &mut seen)?;
        last_line = Some(line);
    }
    let Some(last_line) = last_line else {
        return Ok(None);
    };
    let last: Value = serde_json::from_str(last_line)
        .map_err(|error| fail("read", &format!("invalid JSONEachRow: {error}")))?;
    let cursor = (
        json_cursor_field(&last, &config.cursor_column)?,
        json_cursor_field(&last, &config.tie_breaker_column)?,
    );
    let bounds = DecodeBounds::new(config.max_batch_rows, config.max_batch_bytes)?;
    let codec = crate::json_lines::JsonLinesCodec::new(crate::json_lines::IDENTITY_VERSION)?;
    let decoded = codec.decode_with_cached_schema(bytes, &bounds, arrow_schema)?;
    let records = decoded.table_payload()?.batches().to_vec();
    Ok(Some(SourcePage { records, cursor }))
}

fn json_cursor_field(row: &Value, name: &str) -> Result<String> {
    match row.get(name) {
        Some(Value::String(value)) => Ok(value.clone()),
        Some(Value::Number(value)) => Ok(value.to_string()),
        Some(Value::Bool(value)) => Ok(value.to_string()),
        _ => Err(fail(
            "read",
            &format!("ClickHouse cursor column {name:?} is missing or unsupported"),
        )),
    }
}

fn validate_raw_json_line(
    line: &str,
    spec: &[(&str, Option<(u8, i8)>)],
    seen: &mut [bool],
) -> Result<()> {
    seen.fill(false);
    let mut de = serde_json::Deserializer::from_str(line);
    let mut bad_decimal: Option<&str> = None;
    let mut bad_schema = false;
    let mut not_object = false;
    let outcome = de.deserialize_any(ChRowVisitor {
        spec,
        seen,
        bad_decimal: &mut bad_decimal,
        bad_schema: &mut bad_schema,
        not_object: &mut not_object,
    });
    if let Err(error) = outcome.and_then(|()| de.end()) {
        return Err(fail("read", &format!("invalid JSONEachRow: {error}")));
    }
    if not_object {
        return Err(fail("read", "ClickHouse JSON rows must be objects"));
    }
    if let Some(name) = bad_decimal {
        return Err(fail(
            "read",
            &format!("ClickHouse column {name:?} is not an exact quoted decimal"),
        ));
    }
    if bad_schema || seen.iter().any(|found| !found) {
        return Err(fail(
            "read",
            "payload fields do not match the explicit schema",
        ));
    }
    Ok(())
}

struct ChRowVisitor<'a, 'b> {
    spec: &'a [(&'a str, Option<(u8, i8)>)],
    seen: &'b mut [bool],
    bad_decimal: &'b mut Option<&'a str>,
    bad_schema: &'b mut bool,
    not_object: &'b mut bool,
}

impl<'de> Visitor<'de> for ChRowVisitor<'_, '_> {
    type Value = ();

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a ClickHouse JSONEachRow object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<(), A::Error> {
        let mut cursor = 0usize;
        while let Some(key) = map.next_key_seed(ChKeySeed)? {
            let value = map.next_value::<&RawValue>()?;
            match find_ch_field(self.spec, &key, cursor) {
                Some(idx) => {
                    self.seen[idx] = true;
                    cursor = idx + 1;
                    check_ch_decimal(self.spec[idx], value.get(), self.bad_decimal);
                }
                None => *self.bad_schema = true,
            }
        }
        Ok(())
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<(), E> {
        *self.not_object = true;
        Ok(())
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<(), E> {
        *self.not_object = true;
        Ok(())
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<(), E> {
        *self.not_object = true;
        Ok(())
    }

    fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<(), E> {
        *self.not_object = true;
        Ok(())
    }

    fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<(), E> {
        *self.not_object = true;
        Ok(())
    }

    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<(), E> {
        *self.not_object = true;
        Ok(())
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<(), A::Error> {
        *self.not_object = true;
        while seq.next_element::<&RawValue>()?.is_some() {}
        Ok(())
    }
}

struct ChKeySeed;

impl<'de> DeserializeSeed<'de> for ChKeySeed {
    type Value = std::borrow::Cow<'de, str>;

    fn deserialize<D: Deserializer<'de>>(
        self,
        de: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        de.deserialize_identifier(self)
    }
}

impl<'de> Visitor<'de> for ChKeySeed {
    type Value = std::borrow::Cow<'de, str>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON field name")
    }

    fn visit_borrowed_str<E>(self, v: &'de str) -> std::result::Result<Self::Value, E> {
        Ok(std::borrow::Cow::Borrowed(v))
    }

    fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E> {
        Ok(std::borrow::Cow::Owned(v.to_owned()))
    }
}

fn find_ch_field(spec: &[(&str, Option<(u8, i8)>)], key: &str, hint: usize) -> Option<usize> {
    if let Some((name, _)) = spec.get(hint)
        && *name == key
    {
        return Some(hint);
    }
    spec.iter().position(|(name, _)| *name == key)
}

fn check_ch_decimal<'a>(
    field: (&'a str, Option<(u8, i8)>),
    raw: &str,
    bad_decimal: &mut Option<&'a str>,
) {
    let Some((precision, scale)) = field.1 else {
        return;
    };
    if raw == "null" {
        return;
    }
    let valid = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .is_some_and(|inner| !inner.contains('\\') && decimal_text_fits(inner, precision, scale));
    if !valid && bad_decimal.is_none() {
        *bad_decimal = Some(field.0);
    }
}

fn decimal_text_fits(value: &str, precision: u8, scale: i8) -> bool {
    let Ok(scale) = usize::try_from(scale) else {
        return false;
    };
    let text = value.strip_prefix('-').unwrap_or(value);
    let (integer, fraction) = match text.split_once('.') {
        Some((_, "")) => return false,
        Some(parts) => parts,
        None => (text, ""),
    };
    !integer.is_empty()
        && integer.bytes().all(|byte| byte.is_ascii_digit())
        && fraction.bytes().all(|byte| byte.is_ascii_digit())
        && integer.trim_start_matches('0').len() <= usize::from(precision) - scale
        && fraction.len() <= scale
}

fn is_decimal_type(data_type: Option<&str>) -> bool {
    data_type.is_some_and(|data_type| data_type.starts_with("Decimal"))
}

fn checked_json_cursor(
    value: Option<&Value>,
    field: &str,
    data_type: Option<&str>,
) -> Result<String> {
    if is_decimal_type(data_type) && !matches!(value, Some(Value::String(_))) {
        return Err(fail(
            "cursor",
            &format!("decimal cursor {field:?} is not quoted"),
        ));
    }
    required_json_cursor(value, field)
}

/// Extracts a plain string from a JSON value without JSON quoting.
fn required_json_cursor(value: Option<&Value>, field: &str) -> Result<String> {
    match value {
        Some(Value::String(value)) => Ok(value.clone()),
        Some(Value::Number(value)) => Ok(value.to_string()),
        Some(Value::Bool(value)) => Ok(value.to_string()),
        _ => Err(fail("cursor", &format!("{field} is null or non-scalar"))),
    }
}

fn validate_cursor_type(data_type: &str) -> Result<()> {
    let scalar = [
        "UInt8",
        "UInt16",
        "UInt32",
        "UInt64",
        "UInt128",
        "UInt256",
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "Int128",
        "Int256",
        "Date",
        "Date32",
        "DateTime",
        "DateTime64",
        "Decimal",
        "Decimal32",
        "Decimal64",
        "Decimal128",
        "Decimal256",
        "String",
        "FixedString",
        "UUID",
    ]
    .iter()
    .any(|prefix| {
        data_type == *prefix
            || data_type
                .strip_prefix(prefix)
                .is_some_and(|suffix| suffix.starts_with('(') && suffix.ends_with(')'))
    });
    let safe_vocabulary = !data_type.is_empty()
        && data_type.len() <= 128
        && data_type.chars().all(|character| {
            character.is_ascii_alphanumeric()
                || matches!(character, '_' | '(' | ')' | ',' | ' ' | '\'')
        });
    if scalar && safe_vocabulary {
        Ok(())
    } else {
        Err(fail(
            "open",
            &format!("unsupported cursor type {data_type:?}"),
        ))
    }
}

pub(crate) fn redact_url_error(message: &str) -> String {
    message
        .split_whitespace()
        .take(4)
        .collect::<Vec<_>>()
        .join(" ")
}

#[async_trait]
impl StreamSource for ClickHouseSource {
    fn capabilities(&self) -> SourceCapabilities {
        self.capabilities.clone()
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        self.discard_decode().await;
        let url = self.endpoint_url.clone().ok_or_else(|| {
            fail(
                "open",
                "the clickhouse source was not opened through its trusted factory",
            )
        })?;
        self.initialize(cursor.as_ref(), &url).await
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        let url = self.endpoint_url.clone().ok_or_else(|| {
            fail(
                "read",
                "the clickhouse source was not opened through its trusted factory",
            )
        })?;
        self.fetch_batch(&url).await
    }

    async fn close(&mut self) -> Result<()> {
        self.discard_decode().await;
        Ok(())
    }
}

impl ClickHouseSource {
    /// Produces the next event; credentials arrive per call.
    ///
    /// # Errors
    ///
    /// Returns the connector error on query failure.
    pub async fn next_with_secrets(
        &mut self,
        secrets: &dyn SecretResolver,
    ) -> Result<Option<SourceEvent>> {
        let url = resolve_clickhouse_url(secrets, "url")?;
        self.fetch_batch(&url).await
    }
}

/// Trusted source factory for the `ClickHouse` transport.
pub struct ClickHouseSourceFactory {
    descriptor: ConnectorDescriptor,
}

impl ClickHouseSourceFactory {
    /// Creates the factory.
    pub fn new() -> Self {
        Self {
            descriptor: clickhouse_connector_descriptor(),
        }
    }
}

impl Default for ClickHouseSourceFactory {
    fn default() -> Self {
        Self::new()
    }
}

const SINK_ONLY_OPTIONS: &[&str] = &[
    "pipeline",
    "output",
    "retry_deduplicated",
    "max_block_rows",
    "max_block_bytes",
    "insert_format",
];

#[async_trait]
impl ConnectorSourceFactory for ClickHouseSourceFactory {
    fn read_descriptor(&self) -> ConnectorDescriptor {
        let mut result = self.descriptor.clone();
        result
            .config_schema
            .retain(|key, _| !SINK_ONLY_OPTIONS.contains(&key.as_str()));
        result
    }

    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    fn validate(&self, options: &JsonMap) -> Result<()> {
        let config = ClickHouseSourceConfig::from_options(options)?;
        config
            .output_schema(ChReadFormat::from_options(options)?)
            .map(drop)
    }

    async fn open(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSource>> {
        let source = ClickHouseSource::from_options(options)?;
        let endpoint_url = resolve_clickhouse_url(secrets, "url")?;
        Ok(Box::new(source.with_endpoint(endpoint_url)))
    }
}

/// Trusted sink factory for the `ClickHouse` transport.
pub struct ClickHouseSinkFactory {
    descriptor: ConnectorDescriptor,
}

impl ClickHouseSinkFactory {
    /// Creates the factory.
    pub fn new() -> Self {
        Self {
            descriptor: clickhouse_connector_descriptor(),
        }
    }
}

impl Default for ClickHouseSinkFactory {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ConnectorSinkFactory for ClickHouseSinkFactory {
    fn write_descriptor(&self) -> ConnectorDescriptor {
        const SHARED: &[&str] = &["table"];
        let mut result = self.descriptor.clone();
        result.config_schema.retain(|key, _| {
            SHARED.contains(&key.as_str()) || SINK_ONLY_OPTIONS.contains(&key.as_str())
        });
        result
    }

    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.descriptor
    }

    fn validate(&self, options: &JsonMap) -> Result<()> {
        crate::clickhouse_sink::ClickHouseSinkConfig::from_options(options).map(drop)
    }

    fn capabilities(&self, options: &JsonMap) -> Result<ConnectorCapabilities> {
        let config = crate::clickhouse_sink::ClickHouseSinkConfig::from_options(options)?;
        let mut capabilities = self.descriptor.capabilities;
        if config.retry_deduplicated {
            capabilities.transaction = TransactionSupport::RetryDeduplicated;
        }
        Ok(capabilities)
    }

    async fn open(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSink>> {
        let config = crate::clickhouse_sink::ClickHouseSinkConfig::from_options(options)?;
        let endpoint_url = resolve_clickhouse_url(secrets, "url")?;
        Ok(Box::new(
            crate::clickhouse_sink::OrdinaryClickHouseSink::new(config, endpoint_url)?,
        ))
    }

    async fn open_transactional(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Option<Box<dyn TransactionalStreamSink>>> {
        let config = crate::clickhouse_sink::ClickHouseSinkConfig::from_options(options)?;
        let endpoint_url = resolve_clickhouse_url(secrets, "url")?;
        Ok(Some(Box::new(
            crate::clickhouse_sink::ClickHouseSink::new(config)?.with_endpoint(endpoint_url),
        )))
    }
}

fn clickhouse_connector_descriptor() -> ConnectorDescriptor {
    ConnectorDescriptor {
        identity: connector_identity(),
        kind: ConnectorKind::Both,
        capabilities: ConnectorCapabilities {
            delivery: DeliveryCapability::AtLeastOnce,
            replay: calc_flow::ReplayCapability::ReplayableExact,
            watermark: WatermarkSupport::GeneratedOnly,
            transaction: TransactionSupport::None,
            snapshot: true,
            polling: true,
            cdc: false,
            lookup: false,
        },
        formats: vec![],
        config_schema: JsonMap::from([
            ("table".to_string(), serde_json::json!("string")),
            ("mode".to_string(), serde_json::json!("string")),
            ("read_format".to_string(), serde_json::json!("string")),
            ("cursor_column".to_string(), serde_json::json!("string")),
            (
                "tie_breaker_column".to_string(),
                serde_json::json!("string"),
            ),
            ("tie_breaker_unique".to_string(), serde_json::json!("bool")),
            ("columns".to_string(), serde_json::json!("array")),
            ("max_batch_rows".to_string(), serde_json::json!("u64")),
            ("max_batch_bytes".to_string(), serde_json::json!("u64")),
            ("poll_interval_ms".to_string(), serde_json::json!("u64")),
            (
                "query_timeout_seconds".to_string(),
                serde_json::json!("u64"),
            ),
            ("pipeline".to_string(), serde_json::json!("string")),
            ("output".to_string(), serde_json::json!("string")),
            ("retry_deduplicated".to_string(), serde_json::json!("bool")),
            ("max_block_rows".to_string(), serde_json::json!("u64")),
            ("max_block_bytes".to_string(), serde_json::json!("u64")),
            ("insert_format".to_string(), serde_json::json!("string")),
        ]),
        secret_slots: ["url".to_string()].into_iter().collect(),
        required_secret_slots: ["url".to_string()].into_iter().collect(),
    }
}

/// Registers the `ClickHouse` connectors into one trusted registry.
///
/// # Errors
///
/// Returns the registry conflict error when a connector slot is already
/// occupied.
pub fn register_clickhouse_connectors(registry: &mut ConnectorRegistry) -> Result<()> {
    let finite = Arc::new(finite::SnapshotFactory::new());
    if registry
        .snapshot()
        .resolve_finite_source(&connector_identity())
        .is_ok()
    {
        // Report the occupied slot before changing either streaming direction.
        return registry.register_finite_source(finite);
    }
    registry.register_connector(
        clickhouse_connector_descriptor(),
        ConnectorFactories::both(
            Arc::new(ClickHouseSourceFactory::new()),
            Arc::new(ClickHouseSinkFactory::new()),
        ),
    )?;
    registry.register_finite_source(finite)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_options() -> JsonMap {
        BTreeMap::from([
            ("table".into(), serde_json::json!("events")),
            ("mode".into(), serde_json::json!("snapshot")),
            ("cursor_column".into(), serde_json::json!("updated_at")),
            ("tie_breaker_column".into(), serde_json::json!("id")),
            ("tie_breaker_unique".into(), serde_json::json!(true)),
            (
                "columns".into(),
                serde_json::json!([
                    {"name": "updated_at", "data_type": "string", "nullable": false},
                    {"name": "id", "data_type": "int64", "nullable": false},
                    {"name": "label", "data_type": "string", "nullable": false}
                ]),
            ),
        ])
    }

    fn config() -> ClickHouseSourceConfig {
        ClickHouseSourceConfig::from_options(&config_options()).unwrap()
    }

    #[test]
    fn snapshot_data_pages_opt_in_to_arrow_stream() {
        let mut options = config_options();
        options.insert("read_format".into(), serde_json::json!("arrow_stream"));
        options.insert(
            "columns".into(),
            serde_json::json!([
                {"name": "updated_at", "data_type": "int64", "nullable": false},
                {"name": "id", "data_type": "uint64", "nullable": false}
            ]),
        );
        let mut source = ClickHouseSource::from_options(&options).unwrap();
        source.cursor_type = Some("Int64".into());
        source.tie_breaker_type = Some("UInt64".into());
        let (sql, _) = source.build_query(source.config.max_batch_rows).unwrap();
        assert!(sql.ends_with("FORMAT ArrowStream"), "{sql}");
    }

    #[test]
    fn p9_s34_incremental_data_pages_support_arrow_stream() {
        let mut options = config_options();
        options.insert("mode".into(), serde_json::json!("incremental_query"));
        options.insert("read_format".into(), serde_json::json!("arrow_stream"));
        options.insert(
            "columns".into(),
            serde_json::json!([
                {"name": "updated_at", "data_type": "int64", "nullable": false},
                {"name": "id", "data_type": "uint64", "nullable": false}
            ]),
        );
        let mut source = ClickHouseSource::from_options(&options).unwrap();
        source.cursor_type = Some("Int64".into());
        source.tie_breaker_type = Some("UInt64".into());
        let (sql, _) = source.build_query(source.config.max_batch_rows).unwrap();
        assert!(sql.ends_with("FORMAT ArrowStream"), "{sql}");
    }

    #[tokio::test]
    async fn cancelled_arrow_decode_is_settled_by_close_and_reopen() {
        let mut source = ClickHouseSource::new(config()).unwrap();
        let (started, waiting) = tokio::sync::oneshot::channel();
        let (release, held) = tokio::sync::oneshot::channel();
        {
            let mut decode = Box::pin(source.decode_response(move || {
                started.send(()).unwrap();
                let _ = held.blocking_recv();
                Ok(Vec::new())
            }));
            tokio::select! {
                result = waiting => result.unwrap(),
                _ = &mut decode => panic!("decode finished before being released"),
            }
        }

        assert_waits_for_decode(source.close()).await;
        assert_waits_for_decode(source.open(None)).await;
        release.send(()).unwrap();
        source.close().await.unwrap();
        assert_eq!(source.page, 0);
        assert_eq!(source.sequence, 0);
        assert!(source.pending_decode.is_none());
    }

    async fn assert_waits_for_decode(future: impl Future<Output = Result<()>>) {
        let mut future = std::pin::pin!(future);
        let pending = std::future::poll_fn(|context| {
            std::task::Poll::Ready(future.as_mut().poll(context).is_pending())
        })
        .await;
        assert!(pending, "the lifecycle call must wait for the held decoder");
    }

    #[tokio::test]
    async fn cancelled_arrow_http_does_not_advance_the_source_cursor() {
        let mut options = config_options();
        options.insert("read_format".into(), serde_json::json!("arrow_stream"));
        options.insert(
            "columns".into(),
            serde_json::json!([
                {"name": "updated_at", "data_type": "int64", "nullable": false},
                {"name": "id", "data_type": "uint64", "nullable": false}
            ]),
        );
        let mut source = ClickHouseSource::from_options(&options).unwrap();
        source.cursor_type = Some("Int64".into());
        source.tie_breaker_type = Some("UInt64".into());
        source.upper_bound = Some(("3".into(), "5".into()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (connected, waiting) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (_stream, _) = listener.accept().await.unwrap();
            connected.send(()).unwrap();
            std::future::pending::<()>().await;
        });

        {
            let request = source.fetch_batch(&url);
            tokio::pin!(request);
            tokio::select! {
                _ = &mut request => panic!("request finished while the response was withheld"),
                result = tokio::time::timeout(Duration::from_secs(5), waiting) => {
                    result.unwrap().unwrap();
                }
            }
        }
        server.abort();
        assert!(server.await.unwrap_err().is_cancelled());
        assert_eq!(source.page, 0);
        assert_eq!(source.sequence, 0);
        assert!(source.cursor_value.is_empty());
        assert_eq!(source.upper_bound, Some(("3".into(), "5".into())));
    }

    #[test]
    fn cursor_values_are_query_parameters_and_snapshot_bound_is_composite() {
        let mut source = ClickHouseSource::new(config()).unwrap();
        source.cursor_type = Some("DateTime64(3, 'UTC')".into());
        source.tie_breaker_type = Some("Int64".into());
        source.cursor_value = "2026-01-01 00:00:00.000' OR 1".into();
        source.tie_breaker_value = "7".into();
        source.has_cursor = true;
        source.upper_bound = Some(("2026-01-02 00:00:00.000".into(), "99".into()));

        let (sql, params) = source.build_query(source.config.max_batch_rows).unwrap();
        assert!(!sql.contains("OR 1"));
        assert!(sql.contains("{cursor:DateTime64(3, 'UTC')}"));
        assert!(sql.contains("{upper_tie_breaker:Int64}"));
        assert_eq!(params[0].1, "2026-01-01 00:00:00.000' OR 1");
        assert_eq!(params.len(), 4);
    }

    #[test]
    fn snapshot_cursor_persists_bound_and_uses_monotonic_page_order() {
        let mut source = ClickHouseSource::new(config()).unwrap();
        source.upper_bound = Some(("2026-01-02".into(), "9".into()));
        let page = source
            .decode_json_page(&[serde_json::json!({
                "updated_at": "2026-01-01",
                "id": 7,
                "label": "event"
            })])
            .unwrap()
            .unwrap();
        let cursor = source.make_cursor(&page.cursor, 1).unwrap();
        assert_eq!(cursor.order(), 1_u64.to_be_bytes());
        assert_eq!(
            cursor.payload()["upper_tie_breaker"],
            serde_json::json!("9")
        );

        let mut restored = ClickHouseSource::new(config()).unwrap();
        restored.restore_cursor(&cursor).unwrap();
        assert_eq!(
            restored.upper_bound,
            Some(("2026-01-02".into(), "9".into()))
        );
        assert_eq!(restored.page, 1);
    }

    #[test]
    fn empty_string_cursor_retains_the_composite_lower_bound() {
        let mut source = ClickHouseSource::new(config()).unwrap();
        source.cursor_type = Some("String".into());
        source.tie_breaker_type = Some("Int64".into());
        source.upper_bound = Some(("z".into(), "9".into()));
        let page = source
            .decode_json_page(&[serde_json::json!({
                "updated_at": "",
                "id": 1,
                "label": "first"
            })])
            .unwrap()
            .unwrap();
        let SourceEvent::Data { cursor, .. } = source.accept_page(page).unwrap() else {
            panic!("expected data");
        };

        let (sql, params) = source.build_query(source.config.max_batch_rows).unwrap();
        assert!(sql.contains("{cursor:String}"), "{sql}");
        assert_eq!(params[0], ("param_cursor".into(), String::new()));
        assert_eq!(params[1], ("param_tie_breaker".into(), "1".into()));

        let mut restored = ClickHouseSource::new(config()).unwrap();
        restored.cursor_type = Some("String".into());
        restored.tie_breaker_type = Some("Int64".into());
        restored.restore_cursor(&cursor).unwrap();
        let (sql, params) = restored
            .build_query(restored.config.max_batch_rows)
            .unwrap();
        assert!(sql.contains("{cursor:String}"), "{sql}");
        assert_eq!(params[0], ("param_cursor".into(), String::new()));
    }

    #[test]
    fn cursor_type_vocabulary_fails_closed() {
        for supported in ["UInt64", "DateTime64(3, 'UTC')", "Decimal(18, 4)", "UUID"] {
            validate_cursor_type(supported).unwrap();
        }
        for rejected in ["Nullable(UInt64)", "Float64", "UInt64); DROP TABLE events"] {
            assert!(validate_cursor_type(rejected).is_err(), "{rejected}");
        }
    }

    #[test]
    fn explicit_schema_rejects_missing_json_fields_before_arrow_decode() {
        let source = ClickHouseSource::new(config()).unwrap();
        let Err(error) = source.decode_json_page(&[serde_json::json!({
            "updated_at": "2026-01-01",
            "id": 7
        })]) else {
            panic!("missing fields must fail");
        };
        assert!(
            error.to_string().contains("payload fields do not match"),
            "{error}"
        );
    }

    #[test]
    fn explicit_schema_decodes_numeric_json_without_nulling_values() {
        let source = ClickHouseSource::new(config()).unwrap();
        let page = source
            .decode_json_page(&[serde_json::json!({
                "updated_at": "2026-01-01",
                "id": 7,
                "label": "event"
            })])
            .unwrap()
            .unwrap();
        let batch = source.make_batch(page.records, 1).unwrap();
        let record = &batch.table_payload().unwrap().batches()[0];
        let ids = record
            .column(1)
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap();
        assert_eq!(ids.value(0), 7);
    }

    #[test]
    fn raw_json_page_validates_blank_lines_decimals_and_non_object_rows() {
        let mut cfg = config();
        cfg.columns.push(ArrowFieldSpec {
            name: "amount".into(),
            data_type: "decimal128(10, 2)".into(),
            nullable: true,
        });
        let source = ClickHouseSource::new(cfg).unwrap();
        let valid = b"\n{\"updated_at\":\"2026-01-01\",\"id\":1,\"label\":\"a\",\"amount\":\"12.34\"}\n{\"label\":\"b\",\"amount\":null,\"id\":2,\"updated_at\":\"2026-01-02\"}\n\n";
        let page = source.decode_raw_json_page(valid).unwrap().unwrap();
        assert_eq!(page.cursor, ("2026-01-02".into(), "2".into()));
        assert_eq!(page.records[0].num_rows(), 2);
        assert!(source.decode_raw_json_page(b"\n\n").unwrap().is_none());

        for non_object in [
            b"true".as_slice(),
            b"123",
            b"-5",
            b"1.5",
            b"\"text\"",
            b"null",
            b"[1,2]",
        ] {
            let err = source.decode_raw_json_page(non_object).err().unwrap();
            assert!(err.to_string().contains("must be objects"), "{err}");
        }
        let bad_dec = b"{\"updated_at\":\"2026-01-01\",\"id\":1,\"label\":\"a\",\"amount\":12.34}";
        let err = source.decode_raw_json_page(bad_dec).err().unwrap();
        assert!(err.to_string().contains("quoted decimal"), "{err}");
    }
}
