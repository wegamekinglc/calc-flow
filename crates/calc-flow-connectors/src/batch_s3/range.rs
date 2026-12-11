use std::{ops::Range, sync::Arc};

use bytes::{Bytes, BytesMut};
use calc_flow::Result;
use futures_util::{StreamExt, future::BoxFuture};
use object_store::{GetOptions, GetResult, ObjectStore, path::Path};
use parquet::{
    arrow::{
        arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions},
        async_reader::AsyncFileReader,
    },
    errors::{ParquetError, Result as ParquetResult},
    file::metadata::{ParquetMetaData, ParquetMetaDataReader},
};

use super::failure;

const MAX_FOOTER_BYTES: usize = 8 * 1024 * 1024;
const FOOTER_TAIL_BYTES: usize = 16 * 1024;

#[derive(Clone)]
pub(super) struct VersionedReader {
    store: Arc<dyn ObjectStore>,
    key: Path,
    version: String,
    length: u64,
    etag: String,
    byte_limit: usize,
}

impl VersionedReader {
    pub(super) async fn open(
        store: Arc<dyn ObjectStore>,
        key: Path,
        version: String,
    ) -> Result<Self> {
        let options = GetOptions::new()
            .with_version(Some(&version))
            .with_head(true);
        let result = store
            .get_opts(&key, options)
            .await
            .map_err(|error| store_error("open", &error))?;
        if result.meta.version.as_deref() != Some(version.as_str()) {
            return Err(failure(
                "open",
                "S3 response did not confirm the requested object version",
            ));
        }
        let etag = result
            .meta
            .e_tag
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| failure("open", "S3 response did not provide an ETag"))?;
        if !strong_etag(&etag) {
            return Err(failure("open", "S3 response did not provide a strong ETag"));
        }
        Ok(Self {
            store,
            key,
            version,
            length: result.meta.size,
            etag,
            byte_limit: MAX_FOOTER_BYTES,
        })
    }

    pub(super) fn stamp(&self) -> (u64, &str) {
        (self.length, &self.etag)
    }

    pub(super) async fn metadata(&mut self) -> Result<ArrowReaderMetadata> {
        let metadata = ArrowReaderMetadata::load_async(self, ArrowReaderOptions::default())
            .await
            .map_err(|error| failure("open", error.to_string()))?;
        if metadata.metadata().memory_size() > MAX_FOOTER_BYTES {
            return Err(failure(
                "open",
                "decoded Parquet footer exceeds the S3 metadata budget",
            ));
        }
        Ok(metadata)
    }

    pub(super) fn with_limit(self, byte_limit: usize) -> Self {
        Self { byte_limit, ..self }
    }

    async fn fetch(&self, range: Range<u64>) -> Result<Bytes> {
        let expected = bounded_length(&range, self.length, self.byte_limit)?;
        if expected == 0 {
            return Ok(Bytes::new());
        }
        let options = GetOptions::new()
            .with_version(Some(&self.version))
            .with_if_match(Some(self.etag.clone()))
            .with_range(Some(range.clone()));
        let result = self
            .store
            .get_opts(&self.key, options)
            .await
            .map_err(|error| store_error("read", &error))?;
        self.check_response(&result, &range)?;
        take_exact(result, expected).await
    }

    fn check_response(&self, response: &GetResult, range: &Range<u64>) -> Result<()> {
        if response.meta.version.as_deref() != Some(self.version.as_str())
            || response.meta.size != self.length
            || response.meta.e_tag.as_deref() != Some(self.etag.as_str())
            || response.range != *range
        {
            return Err(failure(
                "read",
                "S3 response differs from the requested version and byte range",
            ));
        }
        Ok(())
    }
}

pub(super) fn strong_etag(value: &str) -> bool {
    value
        .strip_prefix('"')
        .and_then(|inner| inner.strip_suffix('"'))
        .is_some_and(|inner| {
            inner
                .bytes()
                .all(|byte| matches!(byte, b'!' | b'#'..=b'~' | 0x80..=0xff))
        })
}

fn bounded_length(range: &Range<u64>, file_length: u64, byte_limit: usize) -> Result<usize> {
    let bytes = range
        .end
        .checked_sub(range.start)
        .and_then(|count| usize::try_from(count).ok());
    bytes
        .filter(|count| *count <= byte_limit && range.end <= file_length)
        .ok_or_else(|| {
            failure(
                "read",
                "Parquet range exceeds the S3 read budget or object length",
            )
        })
}

pub(super) async fn take_exact(result: GetResult, expected: usize) -> Result<Bytes> {
    let mut output = BytesMut::with_capacity(expected);
    let mut stream = result.into_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|error| store_error("read", &error))?;
        if chunk.len() > expected - output.len() {
            return Err(failure("read", "S3 body exceeds the requested byte range"));
        }
        output.extend_from_slice(&chunk);
    }
    if output.len() != expected {
        return Err(failure(
            "read",
            "S3 body ended before the requested byte range",
        ));
    }
    Ok(output.freeze())
}

pub(super) fn store_error(
    operation: &str,
    error: &object_store::Error,
) -> calc_flow::CalcFlowError {
    let detail = match error {
        object_store::Error::NotFound { .. } => "requested S3 object version does not exist",
        object_store::Error::PermissionDenied { .. }
        | object_store::Error::Unauthenticated { .. } => {
            "access denied for the requested S3 object version"
        }
        object_store::Error::Precondition { .. } => "S3 object version precondition failed",
        _ => "S3 request for the object version failed",
    };
    failure(operation, detail)
}

fn external(error: calc_flow::CalcFlowError) -> ParquetError {
    ParquetError::External(Box::new(error))
}

impl AsyncFileReader for VersionedReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, ParquetResult<Bytes>> {
        Box::pin(async move { self.fetch(range).await.map_err(external) })
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, ParquetResult<Vec<Bytes>>> {
        Box::pin(async move {
            let mut remaining = self.byte_limit;
            let mut output = Vec::with_capacity(ranges.len());
            for range in ranges {
                let bytes = bounded_length(&range, self.length, remaining).map_err(external)?;
                remaining -= bytes;
                output.push(self.get_bytes(range).await?);
            }
            Ok(output)
        })
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, ParquetResult<Arc<ParquetMetaData>>> {
        let length = self.length;
        Box::pin(async move {
            let metadata = ParquetMetaDataReader::new()
                .with_arrow_reader_options(options)
                .with_prefetch_hint(Some(FOOTER_TAIL_BYTES))
                .load_and_finish(self, length)
                .await?;
            Ok(Arc::new(metadata))
        })
    }
}

#[cfg(test)]
mod tests;
