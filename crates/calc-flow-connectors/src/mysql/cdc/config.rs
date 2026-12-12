use std::time::Duration;

use calc_flow::{ArrowFieldSpec, JsonMap, Result};
use mysql_async::{Opts, SslOpts};

use crate::options::{bool_option, positive_option, required_string};

use super::{
    super::config::{BatchConfig, ConnectionConfig, identifier, invalid},
    cursor::BindingIdentity,
    fail,
};

pub(super) const MAX_EVENT_BYTES: usize = 256 * 1024;
const MAX_CA_BYTES: usize = 64 * 1024;
const OPTIONS: &[&str] = &[
    "table",
    "primary_key",
    "value_column",
    "replication_server_id",
    "follow_rotation",
    "max_batch_rows",
    "max_batch_bytes",
    "timeout_seconds",
    "tls",
];

pub(super) struct CdcConfig {
    pub(super) table: String,
    pub(super) primary_key: String,
    pub(super) value_column: String,
    pub(super) server_id: u32,
    pub(super) follow_rotation: bool,
    pub(super) max_batch_rows: usize,
    pub(super) max_batch_bytes: usize,
    pub(super) timeout: Duration,
}

fn field(options: &JsonMap, key: &str) -> Result<String> {
    let value = required_string(options, key)?;
    identifier(&value).map_err(|_| invalid(key, "expected an ASCII SQL identifier"))?;
    Ok(value)
}

fn bounded(options: &JsonMap, key: &str, default: u64, maximum: u64) -> Result<u64> {
    let value = positive_option(options, key, default)?;
    if value > maximum {
        return Err(invalid(key, &format!("must not exceed {maximum}")));
    }
    Ok(value)
}

fn safe_sizes(options: &JsonMap) -> Result<(usize, usize)> {
    let rows = bounded(options, "max_batch_rows", 4096, 1_000_000)?;
    let bytes = bounded(
        options,
        "max_batch_bytes",
        4 * 1024 * 1024,
        64 * 1024 * 1024,
    )?;
    Ok((
        usize::try_from(rows).map_err(|_| invalid("max_batch_rows", "out of range"))?,
        usize::try_from(bytes).map_err(|_| invalid("max_batch_bytes", "out of range"))?,
    ))
}

fn validate_keys(options: &JsonMap) -> Result<()> {
    if let Some(key) = options.keys().find(|key| !OPTIONS.contains(&key.as_str())) {
        return Err(invalid(key, "unknown MySQL CDC option"));
    }
    if bool_option(options, "tls")? == Some(false) {
        return Err(invalid("tls", "MySQL CDC requires verified TLS"));
    }
    Ok(())
}

fn server_id(options: &JsonMap) -> Result<u32> {
    options
        .get("replication_server_id")
        .and_then(serde_json::Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .filter(|id| *id != 0)
        .ok_or_else(|| invalid("replication_server_id", "must be a positive u32"))
}

fn columns(options: &JsonMap) -> Result<(String, String)> {
    let primary_key = field(options, "primary_key")?;
    let value_column = field(options, "value_column")?;
    if primary_key.eq_ignore_ascii_case(&value_column) {
        return Err(invalid("primary_key", "must differ from value_column"));
    }
    Ok((primary_key, value_column))
}

impl CdcConfig {
    pub(super) fn parse(options: &JsonMap) -> Result<Self> {
        validate_keys(options)?;
        let (primary_key, value_column) = columns(options)?;
        let server_id = server_id(options)?;
        let (max_batch_rows, max_batch_bytes) = safe_sizes(options)?;
        Ok(Self {
            table: field(options, "table")?,
            primary_key,
            value_column,
            server_id,
            follow_rotation: bool_option(options, "follow_rotation")?.unwrap_or(false),
            max_batch_rows,
            max_batch_bytes,
            timeout: Duration::from_secs(bounded(options, "timeout_seconds", 15, 120)?),
        })
    }

    pub(super) fn snapshot_config(&self) -> BatchConfig {
        BatchConfig {
            connection: ConnectionConfig {
                table: self.table.clone(),
                tls: true,
                timeout: self.timeout,
            },
            columns: vec![
                ArrowFieldSpec {
                    name: self.primary_key.clone(),
                    data_type: "uint64".into(),
                    nullable: false,
                },
                ArrowFieldSpec {
                    name: self.value_column.clone(),
                    data_type: "string".into(),
                    nullable: false,
                },
            ],
            rows: self.max_batch_rows.min(1024),
            bytes: u64::try_from(self.max_batch_bytes.max(MAX_EVENT_BYTES)).unwrap_or(u64::MAX),
        }
    }

    pub(super) fn identity<'a>(&'a self, endpoint: &'a Endpoint) -> BindingIdentity<'a> {
        BindingIdentity {
            database: endpoint.database(),
            table: &self.table,
            primary_key: &self.primary_key,
            value_column: &self.value_column,
        }
    }
}

pub(super) struct Endpoint {
    pub(super) url: String,
    pub(super) opts: Opts,
    pub(super) ca: Vec<u8>,
}

impl Endpoint {
    pub(super) fn new(url: String, ca: Vec<u8>) -> Result<Self> {
        if ca.is_empty() || ca.len() > MAX_CA_BYTES {
            return Err(fail(
                "open",
                "the tls_ca secret must contain a bounded PEM bundle",
            ));
        }
        let opts = Opts::from_url(&url).map_err(|_| fail("open", "invalid MySQL URL"))?;
        let database = opts
            .db_name()
            .ok_or_else(|| fail("open", "the MySQL URL must select a database"))?;
        identifier(database).map_err(|_| fail("open", "invalid MySQL database name"))?;
        if opts.user().is_none_or(str::is_empty) {
            return Err(fail("open", "the MySQL URL must select a user"));
        }
        Ok(Self { url, opts, ca })
    }

    pub(super) fn database(&self) -> &str {
        self.opts.db_name().expect("validated database")
    }

    pub(super) fn snapshot_tls(&self) -> SslOpts {
        SslOpts::default()
            .with_root_certs(vec![self.ca.clone().into()])
            .with_disable_built_in_roots(true)
    }
}
