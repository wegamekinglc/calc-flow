mod encode;
mod manifest;
mod multipart;
mod storage;

use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use async_trait::async_trait;
use bytes::Bytes;
use calc_flow::{
    Batch, ConnectorDescriptor, ConnectorSinkFactory, Epoch, JsonMap, Result, SecretReference,
    SecretResolver, SecretResolverKind, SinkDelivery, SinkRecovery, StreamSink,
    TransactionalStreamSink,
};
use object_store::path::Path;
use tokio::task::JoinHandle;

use super::{
    failure, invalid,
    options::{Origin, SESSION_TOKEN},
};
use crate::{batch_parquet::bounded_option, options::required_str};
use encode::Input;
use manifest::{Manifest, Part, digest, manifest_path, part_path};
use storage::Storage;

pub(super) const OPTIONS: [(&str, &str); 10] = [
    ("bucket", "string"),
    ("prefix", "string"),
    ("region", "string"),
    ("endpoint", "string"),
    ("lineage", "string"),
    ("max_part_rows", "u64"),
    ("max_part_bytes", "u64"),
    ("max_parts", "u64"),
    ("multipart_threshold_bytes", "u64"),
    ("multipart_part_bytes", "u64"),
];
const MAX_PART_BYTES: usize = 32 * 1024 * 1024;
const MAX_PARTS: usize = 64;
const MAX_EPOCH_BYTES: usize = 256 * 1024 * 1024;

struct Config {
    origin: Origin,
    prefix: Path,
    lineage: String,
    target: String,
    max_part_rows: usize,
    max_part_bytes: usize,
    max_parts: usize,
    multipart: Option<multipart::Config>,
}

impl Config {
    fn parse(options: &JsonMap) -> Result<Self> {
        if let Some(field) = options
            .keys()
            .find(|field| !OPTIONS.iter().any(|(name, _)| field == name))
        {
            return Err(invalid(field, "unsupported S3 manifest sink option"));
        }
        let origin = Origin::parse(options)?;
        let prefix = prefix(options)?;
        let lineage = lineage(options)?.to_owned();
        let target = serde_json::to_vec(&(origin.identity(), prefix.as_ref()))
            .map(|bytes| digest(&bytes))
            .map_err(|_| invalid("prefix", "invalid S3 sink target"))?;
        let (max_part_rows, max_part_bytes, max_parts) = part_limits(options)?;
        let multipart = multipart::Config::parse(options, max_part_bytes)?;
        Ok(Self {
            origin,
            prefix,
            lineage,
            target,
            max_part_rows,
            max_part_bytes,
            max_parts,
            multipart,
        })
    }

    fn check_epoch_budget(&self, parts: usize, bytes: usize) -> Result<()> {
        if parts > self.max_parts || bytes > MAX_EPOCH_BYTES {
            return Err(failure(
                "write",
                "S3 epoch exceeds its part count or encoded byte budget",
            ));
        }
        Ok(())
    }
}

fn part_limits(options: &JsonMap) -> Result<(usize, usize, usize)> {
    Ok((
        bounded_option(options, "max_part_rows", 8192, 65_536)?,
        bounded_option(options, "max_part_bytes", 16 * 1024 * 1024, MAX_PART_BYTES)?,
        bounded_option(options, "max_parts", MAX_PARTS, MAX_PARTS)?,
    ))
}

fn prefix(options: &JsonMap) -> Result<Path> {
    let value = required_str(options, "prefix")?;
    let malformed = || {
        invalid(
            "prefix",
            "expected an exact nonempty S3 prefix of at most 512 bytes",
        )
    };
    let path = Path::parse(value).map_err(|_| malformed())?;
    if value.is_empty() || value.len() > 512 || path.as_ref() != value {
        return Err(malformed());
    }
    Ok(path)
}

fn lineage(options: &JsonMap) -> Result<&str> {
    let value = required_str(options, "lineage")?;
    if value.is_empty()
        || value.len() > 128
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    {
        return Err(invalid(
            "lineage",
            "expected a stable alphanumeric sink lineage of at most 128 bytes",
        ));
    }
    Ok(value)
}

pub(super) struct Factory(pub(super) ConnectorDescriptor);

#[async_trait]
impl ConnectorSinkFactory for Factory {
    fn write_descriptor(&self) -> ConnectorDescriptor {
        let mut descriptor = self.0.clone();
        descriptor.config_schema = OPTIONS
            .into_iter()
            .map(|(name, kind)| (name.into(), kind.into()))
            .collect();
        descriptor
    }
    fn descriptor(&self) -> &ConnectorDescriptor {
        &self.0
    }

    fn validate(&self, options: &JsonMap) -> Result<()> {
        Config::parse(options).map(drop)
    }

    async fn open(
        &self,
        _options: &JsonMap,
        _secrets: &dyn SecretResolver,
    ) -> Result<Box<dyn StreamSink>> {
        Err(failure(
            "open",
            "S3 manifest publication requires the transactional sink lifecycle",
        ))
    }

    async fn open_transactional(
        &self,
        options: &JsonMap,
        secrets: &dyn SecretResolver,
    ) -> Result<Option<Box<dyn TransactionalStreamSink>>> {
        let config = Config::parse(options)?;
        let slot = SecretReference::new(SecretResolverKind::Registered, SESSION_TOKEN)?;
        let (builder, transport) = config
            .origin
            .builder(secrets, secrets.has_reference(&slot) == Some(true))?;
        let completion = config.multipart.map(|_| {
            multipart::CompletionClient::new(
                builder.clone(),
                transport.clone(),
                config.origin.identity().0,
            )
        });
        let client = builder
            .with_http_connector(transport)
            .build()
            .map_err(|_| failure("open", "could not configure the S3 sink client"))?;
        Ok(Some(Box::new(Sink {
            config,
            store: Storage(Arc::new(client)),
            active: None,
            encoding: None,
            completion,
            uploading: None,
        })))
    }
}

struct Active {
    epoch: Epoch,
    manifest: Manifest,
    schema: Option<SchemaRef>,
    sealed: bool,
}

type Encoding = JoinHandle<Result<(Bytes, usize, String)>>;

struct Sink {
    config: Config,
    store: Storage,
    active: Option<Active>,
    encoding: Option<Encoding>,
    completion: Option<multipart::CompletionClient>,
    uploading: Option<multipart::Operation>,
}

#[async_trait]
impl TransactionalStreamSink for Sink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }

    async fn begin_epoch(&mut self, epoch: Epoch) -> Result<()> {
        self.settle_pending().await?;
        if self.active.is_some() {
            return Err(failure(
                "begin_epoch",
                "S3 sink already has an active epoch",
            ));
        }
        self.active = Some(Active {
            epoch,
            manifest: Manifest::new(epoch, &self.config),
            schema: None,
            sealed: false,
        });
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.settle_pending().await?;
        let Some(input) = Input::from_batch(batch, &self.config)? else {
            return Ok(());
        };
        let schema = input.schema();
        let (epoch, index, bytes) = self.part_position(&schema)?;
        let (payload, rows, sha256) = self.encode(input).await?;
        self.config
            .check_epoch_budget(index + 1, bytes.saturating_add(payload.len()))?;
        let key = part_path(&self.config.prefix, epoch, index, &sha256);
        let object = self.upload(key.clone(), payload).await?;
        self.keep_part(
            Part {
                key: key.to_string(),
                object,
                sha256,
                rows,
            },
            schema,
        )
    }

    async fn pre_commit(&mut self, epoch: Epoch) -> Result<JsonMap> {
        self.settle_pending().await?;
        let active = self
            .active
            .as_mut()
            .filter(|active| active.epoch == epoch)
            .ok_or_else(|| failure("pre_commit", "S3 sink has no matching active epoch"))?;
        let evidence = active.manifest.evidence()?;
        active.sealed = true;
        Ok(evidence)
    }

    async fn commit(&mut self, epoch: Epoch, evidence: &JsonMap) -> Result<()> {
        let manifest = Manifest::decode(evidence, epoch, &self.config)?;
        if let Some(active) = &self.active {
            if !active.sealed || active.manifest != manifest {
                return Err(failure(
                    "commit",
                    "S3 checkpoint differs from the active prepared manifest",
                ));
            }
        } else {
            self.verify_parts(&manifest).await?;
        }
        self.publish(epoch, &manifest).await?;
        self.active = None;
        Ok(())
    }

    async fn abort(&mut self, epoch: Epoch, _evidence: Option<&JsonMap>) -> Result<()> {
        let pending = self.settle_pending().await;
        if self
            .active
            .as_ref()
            .is_some_and(|active| active.epoch == epoch)
        {
            self.active = None;
        }
        pending
    }

    async fn recover(&mut self, recovery: &SinkRecovery) -> Result<()> {
        if *recovery.delivery() != SinkDelivery::Transactional {
            return Err(failure(
                "recover",
                "S3 manifest requires transactional recovery evidence",
            ));
        }
        let epoch = recovery.epoch();
        let manifest = Manifest::decode(recovery.pre_commit(), epoch, &self.config)?;
        self.verify_parts(&manifest).await?;
        self.publish(epoch, &manifest).await
    }

    async fn close(&mut self) -> Result<()> {
        self.settle_pending().await
    }
}

impl Sink {
    fn part_position(&self, schema: &SchemaRef) -> Result<(Epoch, usize, usize)> {
        let active = self
            .active
            .as_ref()
            .filter(|active| !active.sealed)
            .ok_or_else(|| failure("write", "S3 sink has no writable epoch"))?;
        if active
            .schema
            .as_ref()
            .is_some_and(|expected| expected != schema)
        {
            return Err(failure(
                "write",
                "S3 epoch batches must have the same Arrow schema",
            ));
        }
        let index = active.manifest.parts.len();
        let bytes = active.manifest.bytes();
        self.config.check_epoch_budget(index + 1, bytes)?;
        Ok((active.epoch, index, bytes))
    }

    fn keep_part(&mut self, part: Part, schema: SchemaRef) -> Result<()> {
        let active = self.active.as_mut().expect("write has a live epoch");
        active.manifest.rows = active
            .manifest
            .rows
            .checked_add(part.rows)
            .ok_or_else(|| failure("write", "S3 epoch row count overflow"))?;
        active.manifest.parts.push(part);
        active.schema.get_or_insert(schema);
        Ok(())
    }

    async fn encode(&mut self, input: Input) -> Result<(Bytes, usize, String)> {
        let limit = self.config.max_part_bytes;
        self.encoding = Some(tokio::task::spawn_blocking(move || {
            let (bytes, rows) = input.encode(limit)?;
            let sha256 = digest(&bytes);
            Ok((bytes, rows, sha256))
        }));
        self.finish_encoding().await
    }

    async fn finish_encoding(&mut self) -> Result<(Bytes, usize, String)> {
        let result = self.encoding.as_mut().expect("S3 encoding is active").await;
        self.encoding = None;
        result.map_err(|_| failure("write", "native S3 Parquet encoding did not finish"))?
    }

    async fn settle_encoding(&mut self) -> Result<()> {
        if self.encoding.is_some() {
            self.finish_encoding().await?;
        }
        Ok(())
    }

    async fn upload(&mut self, key: Path, bytes: Bytes) -> Result<storage::Object> {
        if let Some(config) = self.config.multipart.filter(|config| config.admits(&bytes)) {
            let completion = self
                .completion
                .as_ref()
                .expect("opt-in completion client")
                .clone();
            let upload =
                multipart::Operation::start(self.store.clone(), completion, config, key, bytes);
            let _cancel_on_drop = upload.cancel_on_drop();
            self.uploading = Some(upload);
            return self
                .finish_upload()
                .await?
                .ok_or_else(|| failure("write", "owned S3 multipart operation was cancelled"));
        }
        self.store.create(&key, bytes).await
    }

    async fn finish_upload(&mut self) -> Result<Option<storage::Object>> {
        let operation = self
            .uploading
            .as_mut()
            .expect("S3 multipart operation started");
        let result = (&mut operation.task).await;
        self.uploading = None;
        result.map_err(|_| multipart::join_error())?
    }

    async fn settle_pending(&mut self) -> Result<()> {
        let encoding = self.settle_encoding().await;
        let uploading = if let Some(operation) = &self.uploading {
            operation.cancelled.cancel();
            self.finish_upload().await.map(drop)
        } else {
            Ok(())
        };
        encoding.and(uploading)
    }

    async fn publish(&self, epoch: Epoch, manifest: &Manifest) -> Result<()> {
        if manifest.parts.is_empty() {
            let proof = self
                .config
                .prefix
                .clone()
                .join("empty")
                .join(format!("{:020}", epoch.as_u64()));
            self.store.create(&proof, Bytes::from_static(b"1")).await?;
        }
        self.store
            .create(
                &manifest_path(&self.config.prefix, epoch),
                manifest.encode()?,
            )
            .await?;
        Ok(())
    }

    async fn verify_parts(&self, manifest: &Manifest) -> Result<()> {
        let mut schema = None;
        for part in &manifest.parts {
            let current = self.verify_part(part).await?;
            if schema.as_ref().is_some_and(|expected| expected != &current) {
                return Err(failure(
                    "recover",
                    "S3 manifest parts have inconsistent Arrow schemas",
                ));
            }
            schema.get_or_insert(current);
        }
        Ok(())
    }

    async fn verify_part(&self, part: &Part) -> Result<SchemaRef> {
        let key = Path::parse(&part.key)
            .map_err(|_| failure("recover", "invalid S3 manifest part key"))?;
        let bytes = self
            .store
            .read(&key, &part.object, self.config.max_part_bytes)
            .await?;
        if digest(&bytes) != part.sha256 {
            return Err(failure(
                "recover",
                "S3 Parquet part SHA-256 differs from the manifest",
            ));
        }
        encode::verify_metadata(bytes, part.rows)
    }
}
