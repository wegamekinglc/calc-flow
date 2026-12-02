use std::{
    fs,
    path::{Path, PathBuf},
};

use calc_flow::canonical_json;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const GOLDEN: &str = include_str!("../fixtures/checkpoint-v4/manifest-v4.json");
pub const PRIVATE: &str = "private-test-payload";

pub fn versioned_manifest() -> Value {
    let mut manifest = serde_json::from_str::<Value>(GOLDEN).unwrap();
    manifest["pipeline_name"] = json!(PRIVATE);
    manifest["epoch"] = json!(10);
    manifest
}

pub fn write_manifest(root: &Path, mut value: Value) {
    value
        .as_object_mut()
        .unwrap()
        .remove("manifest_fingerprint");
    value["manifest_fingerprint"] =
        json!(hex::encode(Sha256::digest(canonical_json(&value).unwrap())));
    let epoch = value["epoch"].as_u64().unwrap();
    let directory = root.join("manifests/lineage/manifests");
    fs::create_dir_all(&directory).unwrap();
    fs::write(
        directory.join(format!("epoch-{epoch}.json")),
        canonical_json(&value).unwrap(),
    )
    .unwrap();
}

pub struct Object {
    pub path: PathBuf,
    pub bytes: u64,
    pub handle: Value,
}

pub fn write_object(root: &Path, owner: &str, epoch: u64, id: &str, bytes: &[u8]) -> Object {
    let sha256 = hex::encode(Sha256::digest(bytes));
    let relative = format!("lineage/epochs/{epoch}/{owner}/{id}/{sha256}.cfst4");
    let path = root.join("manifests").join(&relative);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, bytes).unwrap();
    Object {
        path,
        bytes: bytes.len() as u64,
        handle: json!({
            "owner": owner,
            "epoch": epoch,
            "object_id": id,
            "relative_path": relative,
            "byte_len": bytes.len(),
            "sha256": sha256,
        }),
    }
}

fn native_payload(kind: u8, body: &[u8]) -> Vec<u8> {
    let mut bytes = b"CFST4\0".to_vec();
    bytes.push(kind);
    bytes.extend_from_slice(&(body.len() as u64).to_le_bytes());
    bytes.extend_from_slice(body);
    bytes
}

pub fn write_native_fixture(root: &Path, root_group: u32, page_kind: u8) -> (Object, Object) {
    let page = write_object(
        root,
        "rolling",
        4,
        &format!("{root_group}/0/0"),
        &native_payload(page_kind, PRIVATE.as_bytes()),
    );
    let index = json!({
        "format_version": 4,
        "kind": "partition_index",
        "key_group": root_group,
        "pages": [{
            "column": PRIVATE,
            "page_id": {"key_group": root_group, "slot": 0, "generation": 0},
            "kind": "bytes",
            "logical_range": {"start": 0, "end": 1},
            "byte_len": page.bytes,
            "sha256": page.handle["sha256"],
            "handle": page.handle,
        }],
        "next_generations": {"0": 1},
        "free_slots": [],
    });
    let body = canonical_json(&index).unwrap();
    let index = write_object(root, "rolling", 9, "0", &native_payload(2, body.as_bytes()));
    let mut manifest = versioned_manifest();
    manifest["operators"]["rolling"]["partitions"] =
        json!([{"key_group": 0, "root": index.handle}]);
    write_manifest(root, manifest);
    (index, page)
}

pub fn read_manifest(root: &Path, epoch: u64) -> Value {
    let path = root.join(format!("manifests/lineage/manifests/epoch-{epoch}.json"));
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
