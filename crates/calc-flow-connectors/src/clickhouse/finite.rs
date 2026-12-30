//! Finite scans against a startup-bounded ordinary `ClickHouse` table.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use calc_flow::{
    ArrowFieldSpec, CalcFlowError, ConnectorDescriptor, ConnectorKind, FiniteSourceFactory,
    JsonMap, OpenedFiniteSource, ProjectSourceBinding, Result, SecretResolver, SourceEvent,
    StreamSource,
};
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::DataFusionError;
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, TableType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use futures_util::stream::try_unfold;
use serde_json::{Value, json};

use super::{
    ChReadFormat, ClickHouseSource, ClickHouseSourceConfig, clickhouse_connector_descriptor, fail,
    resolve_clickhouse_url,
};

const OPTIONS: &[&str] = &[
    "table",
    "append_only",
    "cursor_column",
    "tie_breaker_column",
    "tie_breaker_unique",
    "max_batch_rows",
    "max_batch_bytes",
    "query_timeout_seconds",
];
const MAX_PAGE_ROWS: u64 = 1_000_000;
const MAX_PAGE_BYTES: u64 = 1024 * 1024 * 1024;
const CATALOG_SQL: &str = "SELECT c.name AS name, c.type AS type, t.engine AS engine \
    FROM system.columns AS c INNER JOIN system.tables AS t \
    ON c.database = t.database AND c.table = t.name \
    WHERE c.database = currentDatabase() AND c.table = {table:String} \
      AND has({columns:Array(String)}, c.name) FORMAT JSONEachRow";
const TYPES: &[(&str, &str)] = &[
    ("Bool", "bool"),
    ("Int8", "int8"),
    ("Int16", "int16"),
    ("Int32", "int32"),
    ("Int64", "int64"),
    ("UInt8", "uint8"),
    ("UInt16", "uint16"),
    ("UInt32", "uint32"),
    ("UInt64", "uint64"),
    ("Float32", "float32"),
    ("Float64", "float64"),
    ("String", "string"),
    ("Date", "date32"),
    ("Date32", "date32"),
    ("DateTime64(3)", "timestamp[ms]"),
    ("DateTime64(6)", "timestamp[us]"),
    ("DateTime64(6, 'UTC')", "timestamp[us, UTC]"),
];

pub(super) struct SnapshotFactory(ConnectorDescriptor);

impl SnapshotFactory {
    pub(super) fn new() -> Self {
        let mut descriptor = clickhouse_connector_descriptor();
        descriptor.kind = ConnectorKind::Source;
        descriptor.capabilities.delivery = calc_flow::DeliveryCapability::BestEffort;
        descriptor.capabilities.replay = calc_flow::ReplayCapability::Unreplayable;
        descriptor.capabilities.polling = false;
        descriptor.capabilities.transaction = calc_flow::TransactionSupport::None;
        descriptor
            .config_schema
            .retain(|key, _| OPTIONS.contains(&key.as_str()));
        descriptor
            .config_schema
            .insert("append_only".into(), json!("bool"));
        Self(descriptor)
    }
}

#[async_trait]
impl FiniteSourceFactory for SnapshotFactory {
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate(&self, binding: &ProjectSourceBinding) -> Result<()> {
        config(binding).map(drop)
    }

    async fn open(
        &self,
        binding: &ProjectSourceBinding,
        secrets: &dyn SecretResolver,
    ) -> Result<OpenedFiniteSource> {
        let config = config(binding)?;
        let endpoint = finite_endpoint(&resolve_clickhouse_url(secrets, "url")?)?;
        let table = SnapshotTable::capture(config, endpoint).await?;
        Ok(OpenedFiniteSource {
            provider: Arc::new(table),
            snapshot: None,
        })
    }
}

fn argument(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}

fn config(binding: &ProjectSourceBinding) -> Result<ClickHouseSourceConfig> {
    if binding.format.is_some() {
        return Err(argument(
            "format",
            "the finite ClickHouse source owns its wire format",
        ));
    }
    let mut options = binding.options.clone();
    validate_options(&options)?;
    options.insert("mode".into(), json!("snapshot"));
    options.insert("columns".into(), json!(binding.schema));
    let result = ClickHouseSourceConfig::from_options(&options)?;
    validate_schema(&result)?;
    Ok(result)
}

fn validate_options(options: &JsonMap) -> Result<()> {
    if let Some(key) = options.keys().find(|key| !OPTIONS.contains(&key.as_str())) {
        return Err(argument(key, "unsupported finite ClickHouse source option"));
    }
    if options.get("append_only") != Some(&Value::Bool(true)) {
        return Err(argument(
            "append_only",
            "an explicit true append-only assertion is required",
        ));
    }
    Ok(())
}

fn validate_schema(config: &ClickHouseSourceConfig) -> Result<()> {
    validate_limits(config)?;
    let mut names = BTreeSet::new();
    for field in &config.columns {
        if !names.insert(&field.name) {
            return Err(argument(
                "schema",
                "finite ClickHouse columns must be unique",
            ));
        }
        if !TYPES.iter().any(|(_, arrow)| *arrow == field.data_type) {
            return Err(argument(
                &format!("schema.{}", field.name),
                "unsupported finite ClickHouse field type",
            ));
        }
        if is_cursor(config, &field.name) && (field.nullable || !is_integer(&field.data_type)) {
            return Err(argument(
                &format!("schema.{}", field.name),
                "finite ClickHouse cursor fields require non-null integers",
            ));
        }
    }
    Ok(())
}

fn validate_limits(config: &ClickHouseSourceConfig) -> Result<()> {
    if config.max_batch_rows > MAX_PAGE_ROWS {
        return Err(argument(
            "max_batch_rows",
            "finite ClickHouse pages admit at most 1,000,000 rows",
        ));
    }
    if config.max_batch_bytes > MAX_PAGE_BYTES {
        return Err(argument(
            "max_batch_bytes",
            "finite ClickHouse pages admit at most 1 GiB",
        ));
    }
    Ok(())
}

fn is_integer(data_type: &str) -> bool {
    matches!(
        data_type,
        "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16" | "uint32" | "uint64"
    )
}

fn is_cursor(config: &ClickHouseSourceConfig, name: &str) -> bool {
    name == config.cursor_column || name == config.tie_breaker_column
}

fn finite_endpoint(endpoint: &str) -> Result<String> {
    const FINITE_SETTINGS: [(&str, &str); 9] = [
        // Preserve exact scalar values and fail on server-side truncation.
        ("output_format_json_quote_denormals", "1"),
        ("date_time_output_format", "simple"),
        ("read_overflow_mode", "throw"),
        ("result_overflow_mode", "throw"),
        ("sort_overflow_mode", "throw"),
        ("timeout_overflow_mode", "throw"),
        ("use_query_cache", "0"),
        ("limit", "0"),
        ("offset", "0"),
    ];
    let mut url =
        reqwest::Url::parse(endpoint).map_err(|_| fail("open", "invalid ClickHouse HTTP URL"))?;
    let other: Vec<_> = url
        .query_pairs()
        .filter(|(name, _)| !FINITE_SETTINGS.iter().any(|(key, _)| *key == name))
        .map(|(name, value)| (name.into_owned(), value.into_owned()))
        .collect();
    url.query_pairs_mut()
        .clear()
        .extend_pairs(other)
        .extend_pairs(FINITE_SETTINGS);
    Ok(url.into())
}

async fn catalog(source: &ClickHouseSource, url: &str) -> Result<BTreeMap<String, String>> {
    // The shared ClickHouse config validates each name as a plain identifier.
    let fields = source
        .config
        .columns
        .iter()
        .map(|field| format!("'{}'", field.name))
        .collect::<Vec<_>>()
        .join(",");
    let params = [
        ("param_table".into(), source.config.table.clone()),
        ("param_columns".into(), format!("[{fields}]")),
    ];
    source
        .query_rows(url, CATALOG_SQL, &params)
        .await?
        .iter()
        .map(catalog_field)
        .collect()
}

fn catalog_field(row: &Value) -> Result<(String, String)> {
    let get = |field| {
        row.get(field)
            .and_then(Value::as_str)
            .ok_or_else(|| fail("schema", "invalid ClickHouse catalog field"))
    };
    if !matches!(get("engine")?, "Memory" | "MergeTree") {
        return Err(fail(
            "schema",
            "finite ClickHouse requires an ordinary Memory or MergeTree table",
        ));
    }
    Ok((get("name")?.into(), get("type")?.into()))
}

fn column_type<'a>(
    declared: &ArrowFieldSpec,
    catalog: &'a BTreeMap<String, String>,
) -> Result<&'a str> {
    let server = catalog.get(&declared.name).ok_or_else(|| {
        fail(
            "schema",
            &format!("ClickHouse column {} is absent", declared.name),
        )
    })?;
    let nullable = server
        .strip_prefix("Nullable(")
        .and_then(|value| value.strip_suffix(')'));
    let base = nullable.unwrap_or(server);
    if nullable.is_some() != declared.nullable
        || !TYPES
            .iter()
            .any(|(clickhouse, arrow)| *clickhouse == base && *arrow == declared.data_type)
    {
        return Err(fail(
            "schema",
            &format!(
                "ClickHouse column {} differs from its exact declared schema",
                declared.name
            ),
        ));
    }
    Ok(server)
}

#[derive(Clone)]
struct SnapshotTable {
    source: Arc<ClickHouseSource>,
    schema: SchemaRef,
}

impl fmt::Debug for SnapshotTable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClickHouseSnapshotTable")
            .finish_non_exhaustive()
    }
}

impl SnapshotTable {
    async fn capture(config: ClickHouseSourceConfig, url: String) -> Result<Self> {
        let mut source = ClickHouseSource::new(config)?;
        let server = catalog(&source, &url).await?;
        source.bind_finite_columns(&server)?;
        source.upper_bound = source.query_upper_bound(&url).await?;
        source.exhausted = source.upper_bound.is_none();
        source.endpoint_url = Some(url);
        let calc_flow::SourceSchema::Exact(schema) = &source.capabilities.schema else {
            return Err(fail(
                "open",
                "finite ClickHouse requires an exact source schema",
            ));
        };
        let schema = Arc::clone(schema);
        if source.config.validate_arrow_schema(&schema).is_ok()
            && source.cursor_type.as_deref().is_some_and(is_ch_integer)
            && source
                .tie_breaker_type
                .as_deref()
                .is_some_and(is_ch_integer)
        {
            source.read_format = ChReadFormat::ArrowStream;
        }
        Ok(Self {
            schema,
            source: Arc::new(source),
        })
    }
}

fn is_ch_integer(data_type: &str) -> bool {
    matches!(
        data_type,
        "Int8" | "Int16" | "Int32" | "Int64" | "UInt8" | "UInt16" | "UInt32" | "UInt64"
    )
}

impl ClickHouseSource {
    fn bind_finite_columns(&mut self, server: &BTreeMap<String, String>) -> Result<()> {
        for field in &self.config.columns {
            let server_type = column_type(field, server)?;
            if field.name == self.config.cursor_column {
                self.cursor_type = Some(server_type.into());
            } else if field.name == self.config.tie_breaker_column {
                self.tie_breaker_type = Some(server_type.into());
            }
        }
        Ok(())
    }

    fn check_finite_terminal(&mut self) -> Result<()> {
        let Some((cursor, tie_breaker)) = &self.upper_bound else {
            return Ok(());
        };
        if self.cursor_value == *cursor && self.tie_breaker_value == *tie_breaker {
            self.exhausted = true;
        } else if self.exhausted {
            return Err(fail(
                "read",
                "finite ClickHouse scan ended before the captured upper cursor",
            ));
        }
        Ok(())
    }

    fn repeat_finite_scan(&self) -> Self {
        Self {
            capabilities: self.capabilities.clone(),
            config: self.config.clone(),
            read_format: self.read_format,
            pending_decode: None,
            client: self.client.clone(),
            upper_bound: self.upper_bound.clone(),
            cursor_type: self.cursor_type.clone(),
            tie_breaker_type: self.tie_breaker_type.clone(),
            has_cursor: false,
            cursor_value: String::new(),
            tie_breaker_value: String::new(),
            page: 0,
            sequence: 0,
            exhausted: self.exhausted,
            endpoint_url: self.endpoint_url.clone(),
        }
    }
}

#[async_trait]
impl TableProvider for SnapshotTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> datafusion::common::Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(StreamingTableExec::try_new(
            Arc::clone(&self.schema),
            vec![Arc::new(self.clone())],
            projection,
            [],
            false,
            None,
        )?))
    }
}

impl PartitionStream for SnapshotTable {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let scan = Scan {
            source: self.source.repeat_finite_scan(),
            pending: VecDeque::new(),
        };
        let stream = try_unfold(scan, |mut scan| async move {
            let next = scan.next_record().await.map_err(external)?;
            Ok(next.map(|record| (record, scan)))
        });
        Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            stream,
        ))
    }
}

struct Scan {
    source: ClickHouseSource,
    pending: VecDeque<RecordBatch>,
}

impl Scan {
    async fn next_record(&mut self) -> Result<Option<RecordBatch>> {
        if let Some(record) = self.pending.pop_front() {
            return Ok(Some(record));
        }
        let event = self.source.next().await?;
        self.source.check_finite_terminal()?;
        match event {
            None => Ok(None),
            Some(SourceEvent::Data { batch, .. }) => {
                self.pending
                    .extend(batch.table_payload()?.batches().iter().cloned());
                Ok(self.pending.pop_front())
            }
            Some(_) => Err(fail(
                "read",
                "unexpected control event in a finite ClickHouse snapshot",
            )),
        }
    }
}

fn external(error: CalcFlowError) -> DataFusionError {
    DataFusionError::External(Box::new(error))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_endpoint_pins_completeness_settings_and_retains_quotas() {
        let endpoint = finite_endpoint(concat!(
            "http://127.0.0.1:8123/?database=default&max_result_rows=20&",
            "read_overflow_mode=break&result_overflow_mode=break&sort_overflow_mode=break&",
            "timeout_overflow_mode=break&use_query_cache=1&limit=3&offset=2",
        ))
        .unwrap();
        let url = reqwest::Url::parse(&endpoint).unwrap();
        let settings: BTreeMap<_, _> = url.query_pairs().into_owned().collect();
        for (key, expected) in [
            ("read_overflow_mode", "throw"),
            ("result_overflow_mode", "throw"),
            ("sort_overflow_mode", "throw"),
            ("timeout_overflow_mode", "throw"),
            ("use_query_cache", "0"),
            ("limit", "0"),
            ("offset", "0"),
            ("database", "default"),
            ("max_result_rows", "20"),
        ] {
            assert_eq!(
                settings.get(key).map(String::as_str),
                Some(expected),
                "{key}"
            );
            assert_eq!(
                url.query_pairs().filter(|(name, _)| name == key).count(),
                1,
                "{key}"
            );
        }
    }
}
