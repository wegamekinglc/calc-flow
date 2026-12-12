use std::sync::Arc;

use bytes::Bytes;
use calc_flow::Result;
use object_store::{GetOptions, ObjectStore, PutMode, PutOptions, aws::AmazonS3, path::Path};
use serde::{Deserialize, Serialize};

use super::super::{
    failure,
    range::{store_error, strong_etag, take_exact},
};

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Object {
    pub(super) version_id: String,
    pub(super) etag: String,
    pub(super) bytes: usize,
}

impl Object {
    pub(super) fn from_headers(
        version: Option<String>,
        etag: Option<String>,
        bytes: usize,
    ) -> Result<Self> {
        let version_id = version
            .filter(|value| valid_version(value))
            .ok_or_else(|| {
                failure(
                    "publish",
                    "S3 bucket must return an immutable object version",
                )
            })?;
        let etag = etag
            .filter(|value| value.len() <= 512 && strong_etag(value))
            .ok_or_else(|| failure("publish", "S3 response must return a strong quoted ETag"))?;
        Ok(Self {
            version_id,
            etag,
            bytes,
        })
    }

    pub(super) fn valid(&self, limit: usize) -> bool {
        valid_version(&self.version_id)
            && self.etag.len() <= 512
            && strong_etag(&self.etag)
            && (1..=limit).contains(&self.bytes)
    }
}

fn valid_version(value: &str) -> bool {
    !value.is_empty()
        && value != "null"
        && value.len() <= 1024
        && !value.chars().any(char::is_whitespace)
}

#[derive(Clone)]
pub(super) struct Storage(pub(super) Arc<AmazonS3>);

impl Storage {
    pub(super) async fn create(&self, key: &Path, bytes: Bytes) -> Result<Object> {
        let options = PutOptions {
            mode: PutMode::Create,
            ..PutOptions::default()
        };
        match self.0.put_opts(key, bytes.clone().into(), options).await {
            Ok(result) => Object::from_headers(result.version, result.e_tag, bytes.len()),
            Err(error) => self.reconcile(key, &bytes, &error).await,
        }
    }

    pub(super) async fn reconcile(
        &self,
        key: &Path,
        bytes: &Bytes,
        error: &object_store::Error,
    ) -> Result<Object> {
        let Some(stored) = self.current(key).await? else {
            return Err(store_error("publish", error));
        };
        self.verify_current(key, bytes, stored).await
    }

    pub(super) async fn verify_current(
        &self,
        key: &Path,
        bytes: &Bytes,
        stored: Object,
    ) -> Result<Object> {
        if stored.bytes != bytes.len() || self.read(key, &stored, bytes.len()).await? != *bytes {
            return Err(failure(
                "publish",
                "existing S3 object differs from the prepared manifest or part",
            ));
        }
        Ok(stored)
    }

    pub(super) async fn current(&self, key: &Path) -> Result<Option<Object>> {
        let response = match self
            .0
            .get_opts(key, GetOptions::new().with_head(true))
            .await
        {
            Ok(result) => result,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(store_error("reconcile", &error)),
        };
        let bytes = usize::try_from(response.meta.size)
            .map_err(|_| failure("reconcile", "S3 object length exceeds the supported bound"))?;
        Object::from_headers(response.meta.version, response.meta.e_tag, bytes).map(Some)
    }

    pub(super) async fn read(&self, key: &Path, object: &Object, limit: usize) -> Result<Bytes> {
        if !object.valid(limit) {
            return Err(failure(
                "recover",
                "S3 version or object size is outside recovery bounds",
            ));
        }
        let range = 0..object.bytes as u64;
        let options = GetOptions::new()
            .with_version(Some(&object.version_id))
            .with_if_match(Some(&object.etag))
            .with_range(Some(range.clone()));
        let result = self
            .0
            .get_opts(key, options)
            .await
            .map_err(|error| store_error("recover", &error))?;
        if result.meta.version.as_deref() != Some(object.version_id.as_str())
            || result.meta.e_tag.as_deref() != Some(object.etag.as_str())
            || result.meta.size != range.end
            || result.range != range
        {
            return Err(failure(
                "recover",
                "S3 response differs from the manifested version, size, or ETag",
            ));
        }
        take_exact(result, object.bytes).await
    }
}
