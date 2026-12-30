use bytes::Bytes;
use calc_flow::{CancellationToken, JsonMap, Result};
use futures_util::stream::{self, StreamExt as _};
use object_store::{
    ClientOptions, MultipartId, PutResult,
    aws::{AmazonS3, AmazonS3Builder},
    multipart::{MultipartStore, PartId},
    path::Path,
};
use reqwest::header::{HeaderMap, HeaderValue, IF_NONE_MATCH};
use tokio::task::JoinHandle;

use super::{
    super::{
        failure, invalid,
        range::store_error,
        transport::{CompletionScope, PinnedHttp},
    },
    storage::{Object, Storage},
};
use crate::batch_parquet::bounded_option;

const MIN_PART_BYTES: usize = 5 * 1024 * 1024;
const MAX_CONCURRENT_PARTS: usize = 4;

#[derive(Clone, Copy)]
pub(super) struct Config {
    threshold: usize,
    part_bytes: usize,
}

impl Config {
    pub(super) fn parse(options: &JsonMap, encoded_limit: usize) -> Result<Option<Self>> {
        if !options.contains_key("multipart_threshold_bytes") {
            if options.contains_key("multipart_part_bytes") {
                return Err(invalid(
                    "multipart_part_bytes",
                    "requires multipart_threshold_bytes to enable S3 multipart",
                ));
            }
            return Ok(None);
        }
        let part_bytes = bounded_option(
            options,
            "multipart_part_bytes",
            MIN_PART_BYTES,
            encoded_limit,
        )?;
        let threshold = bounded_option(
            options,
            "multipart_threshold_bytes",
            MIN_PART_BYTES + 1,
            encoded_limit,
        )?;
        if part_bytes < MIN_PART_BYTES || threshold <= part_bytes {
            return Err(invalid(
                "multipart_threshold_bytes",
                "must exceed multipart_part_bytes, which must be at least 5 MiB",
            ));
        }
        Ok(Some(Self {
            threshold,
            part_bytes,
        }))
    }

    pub(super) fn admits(self, payload: &Bytes) -> bool {
        payload.len() >= self.threshold
    }
}

#[derive(Clone)]
pub(super) struct CompletionClient {
    builder: AmazonS3Builder,
    transport: PinnedHttp,
    bucket: String,
}

impl CompletionClient {
    pub(super) fn new(builder: AmazonS3Builder, transport: PinnedHttp, bucket: &str) -> Self {
        Self {
            builder,
            transport,
            bucket: bucket.to_owned(),
        }
    }

    async fn complete(
        &self,
        upload: &OwnedUpload,
        parts: Vec<PartId>,
    ) -> object_store::Result<PutResult> {
        let scope = CompletionScope::new(&self.bucket, &upload.key, &upload.id);
        let headers = HeaderMap::from_iter([(IF_NONE_MATCH, HeaderValue::from_static("*"))]);
        let client = self
            .builder
            .clone()
            .with_client_options(ClientOptions::new().with_default_headers(headers))
            .with_http_connector(self.transport.clone().scoped_completion(scope))
            .build()?;
        client
            .complete_multipart(&upload.key, &upload.id, parts)
            .await
    }
}

struct OwnedUpload {
    key: Path,
    id: MultipartId,
}

impl OwnedUpload {
    async fn begin(client: &AmazonS3, key: Path) -> Result<Self> {
        let id = client
            .create_multipart(&key)
            .await
            .map_err(|error| store_error("begin_multipart", &error))?;
        if id.is_empty() || id.len() > 4096 || id.chars().any(char::is_control) {
            return Err(failure(
                "begin_multipart",
                "S3 did not return a usable upload ID",
            ));
        }
        Ok(Self { key, id })
    }

    async fn abort(&self, client: &AmazonS3) -> Result<()> {
        client
            .abort_multipart(&self.key, &self.id)
            .await
            .map_err(|error| store_error("abort_multipart", &error))
    }

    async fn transfer(
        &self,
        client: &AmazonS3,
        config: Config,
        bytes: &Bytes,
        cancelled: &CancellationToken,
    ) -> Result<Vec<PartId>> {
        let part_count = bytes.len().div_ceil(config.part_bytes);
        let mut parts = Vec::with_capacity(part_count);
        let key = &self.key;
        let id = &self.id;
        let mut uploads =
            stream::iter((0..bytes.len()).step_by(config.part_bytes).enumerate().map(
                |(index, start)| {
                    let end = (start + config.part_bytes).min(bytes.len());
                    let slice = bytes.slice(start..end);
                    async move {
                        if cancelled.is_cancelled() {
                            return Ok(None);
                        }
                        client
                            .put_part(key, id, index, slice.into())
                            .await
                            .map(Some)
                            .map_err(|error| store_error("upload_part", &error))
                    }
                },
            ))
            .buffered(MAX_CONCURRENT_PARTS);
        while let Some(result) = uploads.next().await {
            if cancelled.is_cancelled() {
                break;
            }
            if let Some(part) = result? {
                parts.push(part);
            }
        }
        Ok(parts)
    }
}

pub(super) struct Operation {
    pub(super) cancelled: CancellationToken,
    pub(super) task: JoinHandle<Result<Option<Object>>>,
}

impl Drop for Operation {
    fn drop(&mut self) {
        self.cancelled.cancel();
    }
}

pub(super) struct CancelOnDrop(CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

impl Operation {
    pub(super) fn cancel_on_drop(&self) -> CancelOnDrop {
        CancelOnDrop(self.cancelled.clone())
    }

    pub(super) fn start(
        store: Storage,
        completion: CompletionClient,
        config: Config,
        key: Path,
        bytes: Bytes,
    ) -> Self {
        let cancelled = CancellationToken::new();
        let task = tokio::spawn(stage(
            store,
            completion,
            config,
            key,
            bytes,
            cancelled.clone(),
        ));
        Self { cancelled, task }
    }
}

async fn stage(
    store: Storage,
    completion: CompletionClient,
    config: Config,
    key: Path,
    bytes: Bytes,
    cancelled: CancellationToken,
) -> Result<Option<Object>> {
    if cancelled.is_cancelled() {
        return Ok(None);
    }
    if let Some(object) = store.current(&key).await? {
        return store.verify_current(&key, &bytes, object).await.map(Some);
    }
    if cancelled.is_cancelled() {
        return Ok(None);
    }
    let upload = OwnedUpload::begin(&store.0, key).await?;
    let Some(parts) = transfer_or_abort(&store.0, &upload, config, &bytes, &cancelled).await?
    else {
        return Ok(None);
    };
    finish(&store, &completion, &upload, parts, &bytes)
        .await
        .map(Some)
}

async fn transfer_or_abort(
    client: &AmazonS3,
    upload: &OwnedUpload,
    config: Config,
    bytes: &Bytes,
    cancelled: &CancellationToken,
) -> Result<Option<Vec<PartId>>> {
    match upload.transfer(client, config, bytes, cancelled).await {
        Ok(parts) if !cancelled.is_cancelled() => Ok(Some(parts)),
        Ok(_) => {
            upload.abort(client).await?;
            Ok(None)
        }
        Err(error) => {
            upload.abort(client).await?;
            Err(error)
        }
    }
}

async fn finish(
    store: &Storage,
    completion: &CompletionClient,
    upload: &OwnedUpload,
    parts: Vec<PartId>,
    bytes: &Bytes,
) -> Result<Object> {
    match completion.complete(upload, parts).await {
        Ok(result) => Object::from_headers(result.version, result.e_tag, bytes.len()),
        Err(
            error @ (object_store::Error::Precondition { .. }
            | object_store::Error::AlreadyExists { .. }),
        ) => {
            upload.abort(&store.0).await?;
            store.reconcile(&upload.key, bytes, &error).await
        }
        Err(error) => {
            // Once completion starts a lost response does not establish that
            // the upload is incomplete. Only reconcile exact stored bytes.
            store.reconcile(&upload.key, bytes, &error).await
        }
    }
}

pub(super) fn join_error() -> calc_flow::CalcFlowError {
    failure("write", "owned S3 multipart operation did not finish")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_dropping_upload_signals_cancellation_without_aborting_cleanup() {
        let cancelled = CancellationToken::new();
        let worker_token = cancelled.clone();
        let (release, resume) = tokio::sync::oneshot::channel();
        let (report, observed) = tokio::sync::oneshot::channel();
        let task = tokio::spawn(async move {
            resume.await.unwrap();
            report.send(worker_token.is_cancelled()).unwrap();
            Ok(None)
        });
        drop(Operation { cancelled, task });
        release.send(()).unwrap();
        assert!(observed.await.unwrap(), "dropped upload was not cancelled");
    }
}
