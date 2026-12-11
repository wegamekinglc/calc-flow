//! Finite local Parquet scanning and publication.

mod read;
mod write;

use std::path::{Component, PathBuf};

use calc_flow::{
    CalcFlowError, ConnectorDescriptor, ConnectorError, ConnectorKind, ConnectorOperation,
    FormatIdentity, FormatRef, JsonMap, Result,
};

use crate::{file_connector_descriptor, file_connector_identity, options};

pub(crate) const DEFAULT_BATCH_ROWS: usize = 8192;
pub(crate) const DEFAULT_BATCH_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_ROW_LIMIT: usize = 1_000_000;
pub(crate) const MAX_BYTE_LIMIT: usize = 1024 * 1024 * 1024;

pub(crate) use read::ParquetSourceFactory;
pub(crate) use write::ParquetSinkFactory;

fn invalid(field: &str, message: &str) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: field.into(),
        message: message.into(),
    }
}

fn failure(operation: &str, error: impl std::fmt::Display) -> CalcFlowError {
    CalcFlowError::Connector(ConnectorError::new(
        file_connector_identity(),
        ConnectorOperation::new(operation).expect("operation name is non-empty"),
        &error.to_string(),
    ))
}

pub(crate) fn bounded_option(
    options: &JsonMap,
    key: &str,
    default: usize,
    limit: usize,
) -> Result<usize> {
    match options::u64_option(options, key)? {
        Some(value) => usize::try_from(value)
            .ok()
            .filter(|number| (1..=limit).contains(number))
            .ok_or_else(|| invalid(key, &format!("expected 1 through {limit}"))),
        None => Ok(default),
    }
}

fn parquet_path(
    format: Option<&FormatRef>,
    options: &JsonMap,
    allowed: &[&str],
) -> Result<PathBuf> {
    if !format.is_some_and(|format| format.name == "parquet" && format.version == "1") {
        return Err(invalid("format", "finite file bindings require parquet/1"));
    }
    if let Some(name) = options
        .keys()
        .find(|name| !allowed.contains(&name.as_str()))
    {
        return Err(invalid(name, "unsupported finite Parquet option"));
    }
    let path = PathBuf::from(options::required_str(options, "path")?);
    if path.as_os_str().is_empty()
        || path
            .components()
            .any(|component| component == Component::ParentDir)
    {
        return Err(invalid(
            "path",
            "expected a local path without parent traversal",
        ));
    }
    Ok(path)
}

fn descriptor(kind: ConnectorKind, options: &[(&str, &str)]) -> ConnectorDescriptor {
    let mut descriptor = file_connector_descriptor();
    descriptor.kind = kind;
    descriptor.formats =
        vec![FormatIdentity::new("parquet", "1").expect("Parquet format identity")];
    descriptor.config_schema = options
        .iter()
        .map(|(name, value)| {
            (
                (*name).to_string(),
                serde_json::Value::String((*value).to_string()),
            )
        })
        .collect();
    descriptor
}
