use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

use calc_flow::verify_checkpoint;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

mod checkpoint_fixture;

use checkpoint_fixture::{
    Object, PRIVATE, read_manifest, versioned_manifest, write_manifest, write_native_fixture,
    write_object,
};

const BINARY: &str = env!("CARGO_BIN_EXE_calc-flow-checkpoint");
fn opaque_operator(blocks: &[&Object]) -> Value {
    json!({
        "kind": "opaque",
        "progress": {"input": {"state": "active", "watermark": 127}},
        "output_frontier": null,
        "state_fingerprint": hex::encode(Sha256::digest("{}")),
        "inline_metadata": {},
        "blocks": blocks.iter().map(|object| &object.handle).collect::<Vec<_>>(),
    })
}

fn verify(root: &Path) -> Output {
    Command::new(BINARY)
        .arg("verify")
        .arg(root)
        .output()
        .unwrap()
}

fn assert_failure(root: &Path, category: &str) {
    let output = verify(root);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let rendered = String::from_utf8(output.stderr).unwrap();
    assert!(!rendered.contains(PRIVATE));
    assert!(!rendered.contains(root.to_str().unwrap()));
    assert_eq!(
        serde_json::from_str::<Value>(&rendered).unwrap()["error"],
        category
    );
}

#[test]
fn verify_help_describes_the_verify_command() {
    let output = Command::new(BINARY)
        .args(["verify", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("verify <ROOT>")
    );
    assert!(output.stderr.is_empty());
}

#[test]
fn verifies_all_opaque_block_categories_and_detects_same_length_corruption() {
    let root = tempfile::tempdir().unwrap();
    let source_data = vec![b'x'; 256 * 1024 + 17];
    let source = write_object(root.path(), "input", 6, PRIVATE, &source_data);
    let state = write_object(root.path(), "rolling", 10, PRIVATE, PRIVATE.as_bytes());
    let sink = write_object(root.path(), "output", 10, PRIVATE, PRIVATE.as_bytes());
    let mut manifest = versioned_manifest();
    manifest["sources"]["input"]["history"] = json!({
        "format_version": 1,
        "contract": PRIVATE,
        "inline_metadata": {"cursor_private": PRIVATE},
        "segments": [source.handle],
    });
    manifest["operators"]["rolling"] = opaque_operator(&[&state]);
    manifest["operators"]["input"] = opaque_operator(&[&source]);
    manifest["sinks"]["output"]["delivery"] = json!({"kind": "transactional"});
    manifest["sinks"]["output"]["pre_commit"] = json!({"transaction": PRIVATE});
    manifest["sinks"]["output"]["blocks"] = json!([sink.handle]);
    write_manifest(root.path(), manifest);

    let output = verify(root.path());
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let rendered = String::from_utf8(output.stdout).unwrap();
    assert!(!rendered.contains(PRIVATE));
    assert!(!rendered.contains(root.path().to_str().unwrap()));
    let actual = serde_json::from_str::<Value>(&rendered).unwrap();
    assert_eq!(actual, verify_checkpoint(root.path()).unwrap());
    assert_eq!(actual["epoch"], 10);
    assert_eq!(
        actual["direct_object_references"]["operator_blocks"]["count"],
        2
    );
    assert_eq!(
        actual["verification"],
        json!({
            "objects": 3, "bytes": source.bytes + state.bytes + sink.bytes,
            "partition_indexes": 0, "pages": 0,
        })
    );
    assert!(!root.path().join("state").exists());

    let mut corrupt = source_data;
    *corrupt.last_mut().unwrap() = b'y';
    fs::write(&source.path, corrupt).unwrap();
    assert_failure(root.path(), "corrupt_checkpoint_object");
}

#[test]
fn verifies_native_indexes_and_requires_their_earlier_epoch_pages() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let (index, page) = write_native_fixture(root, 0, 1);
    let report = verify_checkpoint(root).unwrap();
    assert_eq!(
        report["verification"],
        json!({
            "objects": 2, "bytes": index.bytes + page.bytes,
            "partition_indexes": 1, "pages": 1,
        })
    );
    assert!(
        !root
            .join("manifests/lineage/manifests/epoch-4.json")
            .exists()
    );

    fs::remove_file(page.path).unwrap();
    assert_failure(root, "missing_checkpoint_object");
}

#[test]
fn rejects_invalid_native_index_and_page_formats_with_matching_digests() {
    let index_root = tempfile::tempdir().unwrap();
    write_native_fixture(index_root.path(), 1, 1);
    assert_failure(index_root.path(), "corrupt_checkpoint_object");

    let page_root = tempfile::tempdir().unwrap();
    write_native_fixture(page_root.path(), 0, 2);
    assert_failure(page_root.path(), "corrupt_checkpoint_object");
}

#[test]
fn rejects_a_native_root_reused_for_a_different_key_group() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let (index, _) = write_native_fixture(root, 0, 1);
    let mut manifest = read_manifest(root, 10);
    manifest["operators"]["rolling"]["partitions"] = json!([
        {"key_group": 0, "root": index.handle},
        {"key_group": 1, "root": index.handle},
    ]);
    write_manifest(root, manifest);

    assert_failure(root, "corrupt_checkpoint_object");
}

#[test]
fn rejects_a_reference_outside_its_lineage() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let mut object = write_object(root, "rolling", 4, PRIVATE, PRIVATE.as_bytes());
    let external = root.join("manifests").join(PRIVATE);
    fs::rename(&object.path, &external).unwrap();
    object.handle["relative_path"] = json!(PRIVATE);
    let mut checkpoint = versioned_manifest();
    checkpoint["operators"]["rolling"] = opaque_operator(&[&object]);
    write_manifest(root, checkpoint);
    assert_failure(root, "corrupt_checkpoint_object");
}

#[cfg(unix)]
#[test]
fn rejects_symlinks_at_object_leaves_and_intermediate_directories() {
    use std::os::unix::fs::symlink;

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let object = write_object(root, "rolling", 4, PRIVATE, PRIVATE.as_bytes());
    let mut checkpoint = versioned_manifest();
    checkpoint["operators"]["rolling"] = opaque_operator(&[&object]);
    write_manifest(root, checkpoint);

    let external_file = root.join("external-file");
    fs::rename(&object.path, &external_file).unwrap();
    symlink(&external_file, &object.path).unwrap();
    assert_failure(root, "unsafe_artifact");
    fs::remove_file(&object.path).unwrap();
    fs::rename(external_file, &object.path).unwrap();

    let owner_dir = root.join("manifests/lineage/epochs/4/rolling");
    let external_dir = root.join("external-directory");
    fs::rename(&owner_dir, &external_dir).unwrap();
    symlink(external_dir, &owner_dir).unwrap();
    assert_failure(root, "unsafe_artifact");
}
