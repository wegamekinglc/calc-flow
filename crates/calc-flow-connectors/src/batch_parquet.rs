//! Finite local Parquet scanning and publication.

mod read;
mod write;

use std::path::PathBuf;

use calc_flow::{ConnectorDescriptor, ConnectorKind, FormatIdentity, FormatRef, JsonMap, Result};

use crate::batch_file::{binding_path, check_options, invalid};
use crate::file_connector_descriptor;

#[cfg(feature = "s3")]
pub(crate) use crate::batch_file::{
    DEFAULT_BATCH_BYTES, DEFAULT_BATCH_ROWS, MAX_BYTE_LIMIT, MAX_ROW_LIMIT, bounded_option,
};

pub(crate) use read::{open, validate};
pub(crate) use write::ParquetSinkFactory;

fn parquet_path(
    format: Option<&FormatRef>,
    options: &JsonMap,
    allowed: &[&str],
) -> Result<PathBuf> {
    if !format.is_some_and(|format| format.name == "parquet" && format.version == "1") {
        return Err(invalid("format", "finite file bindings require parquet/1"));
    }
    check_options(options, allowed)?;
    binding_path(options)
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
