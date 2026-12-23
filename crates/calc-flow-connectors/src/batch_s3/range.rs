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
const COALESCE_GAP_BYTES: u64 = 64 * 1024;
const MAX_CONCURRENT_RANGES: usize = 8;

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

struct CoalescedFetch {
    span: Range<u64>,
    slices: Vec<(usize, Range<u64>)>,
}

fn validate_ranges_budget(
    ranges: &[Range<u64>],
    file_length: u64,
    byte_limit: usize,
) -> Result<()> {
    let mut remaining = byte_limit;
    for range in ranges {
        let bytes = bounded_length(range, file_length, remaining)?;
        remaining -= bytes;
    }
    Ok(())
}

fn plan_coalesced_fetches(ranges: &[Range<u64>], byte_limit: usize) -> Vec<CoalescedFetch> {
    let mut indexed: Vec<(usize, Range<u64>)> = ranges.iter().cloned().enumerate().collect();
    indexed.sort_unstable_by_key(|(_, range)| (range.start, range.end));
    let mut fetches: Vec<CoalescedFetch> = Vec::with_capacity(indexed.len());
    let mut total_bytes: u64 = 0;
    let limit = byte_limit as u64;
    for (orig_idx, range) in indexed {
        if range.start == range.end {
            fetches.push(CoalescedFetch {
                span: range.clone(),
                slices: vec![(orig_idx, range)],
            });
            continue;
        }
        if let Some(last) = fetches.last_mut()
            && !last.span.is_empty()
            && can_merge_range(&last.span, &range, total_bytes, limit)
        {
            let added = range.end.saturating_sub(last.span.end);
            last.span.end = last.span.end.max(range.end);
            total_bytes = total_bytes.saturating_add(added);
            last.slices.push((orig_idx, range));
            continue;
        }
        total_bytes = total_bytes.saturating_add(range.end - range.start);
        fetches.push(CoalescedFetch {
            span: range.clone(),
            slices: vec![(orig_idx, range)],
        });
    }
    fetches
}

fn can_merge_range(current: &Range<u64>, next: &Range<u64>, total_bytes: u64, limit: u64) -> bool {
    if next.start > current.end.saturating_add(COALESCE_GAP_BYTES) {
        return false;
    }
    let added = next.end.saturating_sub(current.end);
    total_bytes.saturating_add(added) <= limit
}

impl VersionedReader {
    async fn fetch_ranges(&self, ranges: Vec<Range<u64>>) -> ParquetResult<Vec<Bytes>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        if ranges.len() == 1 {
            let single = ranges.into_iter().next().expect("single range");
            return Ok(vec![self.fetch(single).await.map_err(external)?]);
        }
        validate_ranges_budget(&ranges, self.length, self.byte_limit).map_err(external)?;
        let plan = plan_coalesced_fetches(&ranges, self.byte_limit);
        let results = self.run_coalesced_fetches(plan).await;
        reassemble_slices(ranges.len(), results)
    }

    async fn run_coalesced_fetches(
        &self,
        plan: Vec<CoalescedFetch>,
    ) -> Vec<ParquetResult<(CoalescedFetch, Bytes)>> {
        futures_util::stream::iter(plan)
            .map(|item| {
                let reader = self.clone();
                async move {
                    let bytes = reader.fetch(item.span.clone()).await.map_err(external)?;
                    Ok((item, bytes))
                }
            })
            .buffered(MAX_CONCURRENT_RANGES)
            .collect()
            .await
    }
}

fn reassemble_slices(
    count: usize,
    results: Vec<ParquetResult<(CoalescedFetch, Bytes)>>,
) -> ParquetResult<Vec<Bytes>> {
    let mut output = vec![Bytes::new(); count];
    for entry in results {
        let (fetch_item, buf) = entry?;
        let base = fetch_item.span.start;
        for (orig_idx, sub) in fetch_item.slices {
            let start = usize::try_from(sub.start - base).expect("range start");
            let end = usize::try_from(sub.end - base).expect("range end");
            output[orig_idx] = buf.slice(start..end);
        }
    }
    Ok(output)
}

impl AsyncFileReader for VersionedReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, ParquetResult<Bytes>> {
        Box::pin(async move { self.fetch(range).await.map_err(external) })
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, ParquetResult<Vec<Bytes>>> {
        Box::pin(async move { self.fetch_ranges(ranges).await })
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
