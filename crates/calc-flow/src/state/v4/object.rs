#![allow(
    dead_code,
    reason = "P3.4 wires opaque v4 objects into the checkpoint coordinator"
)]
use std::{mem::size_of, path::Path, sync::Arc};

use datafusion::arrow::{
    array::ArrayRef,
    datatypes::{Field, Metadata, Schema},
    ipc::writer::FileWriter,
    record_batch::RecordBatch,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{Result, format_error, mismatch};
use crate::{canonical_json, json::validate_portable_identifier};

pub(crate) const V4_MAGIC: &[u8; 6] = b"CFST4\0";
pub(in crate::state) const HEADER_BYTES: usize = V4_MAGIC.len() + 1 + size_of::<u64>();

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ObjectKind {
    Page,
    PartitionIndex,
    SourceHistory,
    Sink,
}

impl ObjectKind {
    fn tag(self) -> u8 {
        match self {
            Self::Page => 1,
            Self::PartitionIndex => 2,
            Self::SourceHistory => 3,
            Self::Sink => 4,
        }
    }

    fn from_tag(tag: u8) -> Result<Self> {
        match tag {
            1 => Ok(Self::Page),
            2 => Ok(Self::PartitionIndex),
            3 => Ok(Self::SourceHistory),
            4 => Ok(Self::Sink),
            _ => Err(format_error("unknown checkpoint-v4 object kind".into())),
        }
    }

    pub(crate) fn directory(self) -> &'static str {
        match self {
            Self::Page => "pages",
            Self::PartitionIndex => "partitions",
            Self::SourceHistory => "source-history",
            Self::Sink => "sinks",
        }
    }
}

/// Immutable opaque segment reference used by native v4 source history.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V4Handle {
    pub(crate) owner: String,
    pub(crate) epoch: u64,
    pub(crate) object_id: String,
    pub(crate) relative_path: String,
    pub(crate) byte_len: u64,
    pub(crate) sha256: String,
}

impl V4Handle {
    /// Returns the connector-defined stable segment identifier.
    pub fn segment_id(&self) -> &str {
        &self.object_id
    }

    /// Returns the exact raw segment byte length used by history budgets.
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// Returns the lowercase SHA-256 of the verified stored object.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    pub(crate) fn validate(&self, manifest_epoch: u64) -> Result<()> {
        validate_portable_identifier("checkpoint-v4 handle owner", &self.owner)?;
        validate_object_id(&self.object_id)?;
        validate_relative_path(&self.relative_path)?;
        validate_sha256(&self.sha256)?;
        if self.epoch == 0 || self.epoch > manifest_epoch {
            return Err(mismatch(
                "checkpoint-v4 handle epoch is newer than the manifest".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ArrowPayload {
    pub(crate) fields: Vec<Field>,
    pub(crate) columns: Vec<ArrayRef>,
    pub(crate) metadata: Metadata,
}

#[derive(Clone, Debug)]
pub(crate) enum ObjectPayload {
    Bytes(Vec<u8>),
    Json(serde_json::Value),
    Arrow(ArrowPayload),
    ArrowRecord(Arc<RecordBatch>),
}

#[derive(Clone, Debug)]
pub(crate) struct NewObject {
    pub(crate) kind: ObjectKind,
    pub(crate) owner: String,
    pub(crate) object_id: String,
    pub(crate) generation: u64,
    pub(crate) payload: ObjectPayload,
}

#[derive(Clone, Debug)]
pub(crate) struct OpaqueObject {
    pub(crate) owner: String,
    pub(crate) object_id: String,
    pub(crate) generation: u64,
    pub(crate) bytes: Arc<Vec<u8>>,
    pub(crate) sha256: String,
}

pub(crate) fn escape_object_id(object_id: &str) -> String {
    object_id.replace('_', "_u").replace('/', "_s")
}

pub(crate) fn matches_typed_object_path(
    lineage: &str,
    handle: &V4Handle,
    kind: ObjectKind,
    generation: u64,
) -> bool {
    let flat = format!(
        "{lineage}/epochs/{}/{}/{}__id__{}__{generation}__{}.cfst4",
        handle.epoch,
        handle.owner,
        kind.directory(),
        escape_object_id(&handle.object_id),
        handle.sha256,
    );
    if handle.relative_path == flat {
        return true;
    }
    let legacy = format!(
        "{lineage}/epochs/{}/{}/{}/{}/{generation}/{}.cfst4",
        handle.epoch,
        handle.owner,
        kind.directory(),
        handle.object_id,
        handle.sha256,
    );
    handle.relative_path == legacy
}

pub(crate) fn encode_opaque(
    object: &OpaqueObject,
    root: &Path,
    epoch: u64,
) -> Result<EncodedObject> {
    validate_sha256(&object.sha256)?;
    validate_object_id(&object.object_id)?;
    let lineage = root
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format_error("checkpoint-v4 lineage name is absent".into()))?;
    validate_portable_identifier("checkpoint-v4 lineage", lineage)?;
    let relative_path = format!(
        "{lineage}/epochs/{epoch}/{}/opaque__id__{}__{}__{}.cfst4",
        object.owner,
        escape_object_id(&object.object_id),
        object.generation,
        object.sha256
    );
    let handle = V4Handle {
        owner: object.owner.clone(),
        epoch,
        object_id: object.object_id.clone(),
        relative_path,
        byte_len: object.bytes.len() as u64,
        sha256: object.sha256.clone(),
    };
    handle.validate(epoch)?;
    Ok(EncodedObject {
        bytes: Arc::clone(&object.bytes),
        handle,
    })
}

pub(crate) fn decode_opaque(handle: &V4Handle, bytes: &[u8]) -> Result<Vec<u8>> {
    validate_opaque_bytes(handle, bytes)?;
    Ok(bytes.to_vec())
}

pub(crate) fn decode_opaque_owned(handle: &V4Handle, bytes: Vec<u8>) -> Result<Vec<u8>> {
    validate_opaque_bytes(handle, &bytes)?;
    Ok(bytes)
}

fn validate_opaque_bytes(handle: &V4Handle, bytes: &[u8]) -> Result<()> {
    handle.validate(u64::MAX)?;
    if bytes.len() as u64 != handle.byte_len || hex::encode(Sha256::digest(bytes)) != handle.sha256
    {
        return Err(mismatch(
            "checkpoint-v4 opaque block checksum mismatch".into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(crate) struct EncodedObject {
    pub(crate) bytes: Arc<Vec<u8>>,
    pub(crate) handle: V4Handle,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct DecodedObject {
    pub(crate) kind: ObjectKind,
    pub(crate) body: Vec<u8>,
}

pub(crate) fn encode_object(object: &NewObject, root: &Path, epoch: u64) -> Result<EncodedObject> {
    let mut bytes = Vec::with_capacity(HEADER_BYTES + payload_size_hint(&object.payload));
    bytes.extend_from_slice(V4_MAGIC);
    bytes.push(object.kind.tag());
    bytes.extend_from_slice(&0_u64.to_le_bytes());
    write_payload(&object.payload, &mut bytes)?;
    let body_len = (bytes.len() - HEADER_BYTES) as u64;
    bytes[V4_MAGIC.len() + 1..HEADER_BYTES].copy_from_slice(&body_len.to_le_bytes());
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let handle = V4Handle {
        owner: object.owner.clone(),
        epoch,
        object_id: object.object_id.clone(),
        relative_path: object_path(root, object, epoch, &sha256)?,
        byte_len: bytes.len() as u64,
        sha256,
    };
    handle.validate(epoch)?;
    Ok(EncodedObject {
        bytes: Arc::new(bytes),
        handle,
    })
}

pub(crate) fn decode_object(handle: &V4Handle, bytes: &[u8]) -> Result<DecodedObject> {
    let kind = validate_object_bytes(handle, bytes)?;
    Ok(DecodedObject {
        kind,
        body: bytes[HEADER_BYTES..].to_vec(),
    })
}

pub(crate) fn decode_object_owned(handle: &V4Handle, mut bytes: Vec<u8>) -> Result<DecodedObject> {
    let kind = validate_object_bytes(handle, &bytes)?;
    let body_len = bytes.len() - HEADER_BYTES;
    bytes.copy_within(HEADER_BYTES.., 0);
    bytes.truncate(body_len);
    Ok(DecodedObject { kind, body: bytes })
}

/// Validates envelope checksum and header while computing the body SHA-256 in
/// one L1-cache-resident pass, eliminating a second full-buffer SHA-256 scan
/// when constructing `StateSegment::from_validated`.
pub(crate) fn decode_object_owned_with_body_sha(
    handle: &V4Handle,
    mut bytes: Vec<u8>,
) -> Result<(ObjectKind, Vec<u8>, String)> {
    handle.validate(u64::MAX)?;
    if bytes.len() as u64 != handle.byte_len {
        return Err(mismatch(
            "checkpoint-v4 object length differs from its handle".into(),
        ));
    }
    let kind = decode_object_header(&bytes, handle.byte_len)?;
    let mut envelope_hasher = Sha256::new();
    let mut body_hasher = Sha256::new();
    envelope_hasher.update(&bytes[..HEADER_BYTES]);
    for chunk in bytes[HEADER_BYTES..].chunks(64 << 10) {
        envelope_hasher.update(chunk);
        body_hasher.update(chunk);
    }
    if hex::encode(envelope_hasher.finalize()) != handle.sha256 {
        return Err(mismatch(
            "checkpoint-v4 object checksum differs from its handle".into(),
        ));
    }
    let body_sha = hex::encode(body_hasher.finalize());
    let body_len = bytes.len() - HEADER_BYTES;
    bytes.copy_within(HEADER_BYTES.., 0);
    bytes.truncate(body_len);
    Ok((kind, bytes, body_sha))
}

fn validate_object_bytes(handle: &V4Handle, bytes: &[u8]) -> Result<ObjectKind> {
    handle.validate(u64::MAX)?;
    if bytes.len() as u64 != handle.byte_len {
        return Err(mismatch(
            "checkpoint-v4 object length differs from its handle".into(),
        ));
    }
    if hex::encode(Sha256::digest(bytes)) != handle.sha256 {
        return Err(mismatch(
            "checkpoint-v4 object checksum differs from its handle".into(),
        ));
    }
    decode_object_header(bytes, handle.byte_len)
}

pub(in crate::state) fn decode_object_header(header: &[u8], byte_len: u64) -> Result<ObjectKind> {
    if header.len() < HEADER_BYTES || &header[..V4_MAGIC.len()] != V4_MAGIC {
        return Err(format_error(
            "checkpoint-v4 object envelope is invalid".into(),
        ));
    }
    let kind = ObjectKind::from_tag(header[V4_MAGIC.len()])?;
    let start = V4_MAGIC.len() + 1;
    let declared = u64::from_le_bytes(
        header[start..HEADER_BYTES]
            .try_into()
            .expect("header length checked"),
    );
    if declared.checked_add(HEADER_BYTES as u64) != Some(byte_len) {
        return Err(format_error(
            "checkpoint-v4 object payload length mismatch".into(),
        ));
    }
    Ok(kind)
}

pub(crate) fn payload_bytes(payload: &ObjectPayload) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(payload_size_hint(payload));
    write_payload(payload, &mut bytes)?;
    Ok(bytes)
}

fn payload_size_hint(payload: &ObjectPayload) -> usize {
    match payload {
        ObjectPayload::Bytes(bytes) => bytes.len(),
        ObjectPayload::Json(_) => 256,
        ObjectPayload::Arrow(payload) => payload
            .columns
            .iter()
            .map(|col| col.get_array_memory_size())
            .fold(512_usize, usize::saturating_add),
        ObjectPayload::ArrowRecord(record) => record.get_array_memory_size().saturating_add(512),
    }
}

fn write_payload(payload: &ObjectPayload, out: &mut Vec<u8>) -> Result<()> {
    match payload {
        ObjectPayload::Bytes(bytes) => {
            out.extend_from_slice(bytes);
            Ok(())
        }
        ObjectPayload::Json(value) => {
            let encoded = canonical_json(value)?;
            out.extend_from_slice(encoded.as_bytes());
            Ok(())
        }
        ObjectPayload::Arrow(payload) => {
            let schema =
                Schema::new(payload.fields.clone()).with_metadata(payload.metadata.clone());
            let record = RecordBatch::try_new(Arc::new(schema), payload.columns.clone()).map_err(
                |error| format_error(format!("checkpoint-v4 Arrow schema mismatch: {error}")),
            )?;
            write_arrow_record(&record, out)
        }
        ObjectPayload::ArrowRecord(record) => write_arrow_record(record, out),
    }
}

fn write_arrow_record(record: &RecordBatch, out: &mut Vec<u8>) -> Result<()> {
    let mut writer = FileWriter::try_new(out, record.schema_ref().as_ref())
        .map_err(|error| format_error(format!("checkpoint-v4 Arrow writer failed: {error}")))?;
    writer
        .write(record)
        .map_err(|error| format_error(format!("checkpoint-v4 Arrow write failed: {error}")))?;
    writer
        .finish()
        .map_err(|error| format_error(format!("checkpoint-v4 Arrow finish failed: {error}")))
}

fn object_path(root: &Path, object: &NewObject, epoch: u64, sha256: &str) -> Result<String> {
    validate_object_id(&object.object_id)?;
    let lineage = root
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format_error("checkpoint-v4 lineage name is absent".into()))?;
    validate_portable_identifier("checkpoint-v4 lineage", lineage)?;
    Ok(format!(
        "{lineage}/epochs/{epoch}/{}/{}__id__{}__{}__{sha256}.cfst4",
        object.owner,
        object.kind.directory(),
        escape_object_id(&object.object_id),
        object.generation,
    ))
}

fn validate_object_id(object_id: &str) -> Result<()> {
    if object_id.is_empty() || object_id.split('/').any(str::is_empty) {
        return Err(format_error("checkpoint-v4 object ID is empty".into()));
    }
    for component in object_id.split('/') {
        validate_portable_identifier("checkpoint-v4 object ID component", component)?;
    }
    Ok(())
}

fn validate_relative_path(path: &str) -> Result<()> {
    let path = Path::new(path);
    if path.is_absolute()
        || path.components().any(|component| {
            matches!(
                component,
                std::path::Component::ParentDir | std::path::Component::Prefix(_)
            )
        })
        || path.to_string_lossy().contains('\\')
    {
        return Err(format_error("checkpoint-v4 path is not portable".into()));
    }
    Ok(())
}

fn validate_sha256(sha256: &str) -> Result<()> {
    if sha256.len() != 64
        || !sha256
            .chars()
            .all(|character| character.is_ascii_hexdigit() && !character.is_ascii_uppercase())
    {
        return Err(format_error(
            "checkpoint-v4 SHA-256 must be lowercase hexadecimal".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{NewObject, ObjectKind, ObjectPayload, decode_object, encode_object};

    fn object() -> NewObject {
        NewObject {
            kind: ObjectKind::Page,
            owner: "rolling".into(),
            object_id: "0/0".into(),
            generation: 3,
            payload: ObjectPayload::Bytes(vec![1, 2, 3, 4]),
        }
    }

    #[test]
    fn object_envelope_roundtrip_and_checksum_rejection() {
        let encoded = encode_object(&object(), Path::new("lineage"), 7).unwrap();
        let decoded = decode_object(&encoded.handle, &encoded.bytes).unwrap();
        assert_eq!(decoded.kind, ObjectKind::Page);
        assert_eq!(decoded.body, vec![1, 2, 3, 4]);
        assert!(
            encoded
                .handle
                .relative_path
                .starts_with("lineage/epochs/7/rolling/pages__id__0_s0__3__")
        );
        assert!(super::matches_typed_object_path(
            "lineage",
            &encoded.handle,
            ObjectKind::Page,
            3
        ));
        let (kind, body, body_sha) =
            super::decode_object_owned_with_body_sha(&encoded.handle, encoded.bytes.to_vec())
                .unwrap();
        assert_eq!(kind, ObjectKind::Page);
        assert_eq!(body, vec![1, 2, 3, 4]);
        assert_eq!(
            body_sha,
            hex::encode(<sha2::Sha256 as sha2::Digest>::digest(&body))
        );
        let mut damaged = encoded.bytes.to_vec();
        *damaged.last_mut().unwrap() ^= 1;
        assert!(decode_object(&encoded.handle, &damaged).is_err());
        assert!(decode_object(&encoded.handle, &encoded.bytes[..10]).is_err());
    }

    #[test]
    fn object_envelope_rejects_unknown_kind_and_truncation() {
        let encoded = encode_object(&object(), Path::new("lineage"), 7).unwrap();
        let mut unknown = encoded.bytes.to_vec();
        unknown[6] = 99;
        assert!(decode_object(&encoded.handle, &unknown).is_err());
        assert!(decode_object(&encoded.handle, b"CFST4\0").is_err());
    }

    #[test]
    fn zero_copy_encode_object_matches_wire_format_across_payload_variants() {
        use std::collections::HashMap;
        use std::sync::Arc;

        use datafusion::arrow::array::Int64Array;
        use datafusion::arrow::datatypes::{DataType, Field, Schema};
        use datafusion::arrow::record_batch::RecordBatch;
        use sha2::{Digest, Sha256};

        use super::{
            ArrowPayload, HEADER_BYTES, OpaqueObject, V4_MAGIC, decode_object_owned,
            decode_opaque_owned, encode_opaque, payload_bytes,
        };

        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
        let col =
            Arc::new(Int64Array::from(vec![10, 20, 30])) as datafusion::arrow::array::ArrayRef;
        let record = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(&col)]).unwrap();

        let payloads = [
            ObjectPayload::Bytes(b"raw-bytes".to_vec()),
            ObjectPayload::Json(serde_json::json!({"b": 2, "a": 1})),
            ObjectPayload::Arrow(ArrowPayload {
                fields: vec![Field::new("x", DataType::Int64, false)],
                columns: vec![col],
                metadata: HashMap::new().into(),
            }),
            ObjectPayload::ArrowRecord(Arc::new(record)),
        ];

        for (idx, payload) in payloads.into_iter().enumerate() {
            let expected_body = payload_bytes(&payload).unwrap();
            let item = NewObject {
                kind: ObjectKind::Page,
                owner: "op".into(),
                object_id: format!("obj-{idx}"),
                generation: 2,
                payload,
            };
            let encoded = encode_object(&item, Path::new("lineage"), 5).unwrap();
            assert_eq!(&encoded.bytes[..6], V4_MAGIC);
            assert_eq!(encoded.bytes[6], ObjectKind::Page.tag());
            assert_eq!(
                u64::from_le_bytes(encoded.bytes[7..HEADER_BYTES].try_into().unwrap()),
                expected_body.len() as u64
            );
            assert_eq!(&encoded.bytes[HEADER_BYTES..], expected_body.as_slice());
            assert_eq!(
                encoded.handle.sha256,
                hex::encode(Sha256::digest(&*encoded.bytes))
            );
            let owned = decode_object_owned(&encoded.handle, encoded.bytes.to_vec()).unwrap();
            assert_eq!(owned.kind, ObjectKind::Page);
            assert_eq!(owned.body, expected_body);
        }

        let opaque_raw = b"opaque-zero-copy".to_vec();
        let opaque_sha = hex::encode(Sha256::digest(&opaque_raw));
        let opaque = encode_opaque(
            &OpaqueObject {
                owner: "op".into(),
                object_id: "seg".into(),
                generation: 1,
                bytes: Arc::new(opaque_raw.clone()),
                sha256: opaque_sha,
            },
            Path::new("lineage"),
            5,
        )
        .unwrap();
        assert_eq!(
            decode_opaque_owned(&opaque.handle, opaque.bytes.to_vec()).unwrap(),
            opaque_raw
        );
        let mut damaged = opaque.bytes.to_vec();
        damaged[0] ^= 0xff;
        assert!(decode_opaque_owned(&opaque.handle, damaged).is_err());
    }
}
