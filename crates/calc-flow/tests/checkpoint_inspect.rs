use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use calc_flow::{canonical_json, inspect_checkpoint};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const GOLDEN: &str = include_str!("fixtures/checkpoint-v4/manifest-v4.json");
const BINARY: &str = env!("CARGO_BIN_EXE_calc-flow-checkpoint");

fn manifest_directory(root: &Path) -> PathBuf {
    root.join("manifests/lineage/manifests")
}

fn write_manifest(root: &Path, epoch: u64, change: impl FnOnce(&mut Value)) -> PathBuf {
    let mut manifest = serde_json::from_str::<Value>(GOLDEN).unwrap();
    manifest["epoch"] = json!(epoch);
    change(&mut manifest);
    manifest
        .as_object_mut()
        .unwrap()
        .remove("manifest_fingerprint");
    let fingerprint = hex::encode(Sha256::digest(canonical_json(&manifest).unwrap()));
    manifest["manifest_fingerprint"] = json!(fingerprint);
    let directory = manifest_directory(root);
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join(format!("epoch-{epoch}.json"));
    fs::write(&path, canonical_json(&manifest).unwrap()).unwrap();
    path
}

fn object_reference(owner: &str, byte_len: u64) -> Value {
    json!({
        "owner": owner,
        "epoch": 7,
        "object_id": "private-test-payload",
        "relative_path": format!("lineage/epochs/7/{owner}/private-test-payload.cfst4"),
        "byte_len": byte_len,
        "sha256": "0".repeat(64),
    })
}

fn inspect(root: &Path) -> Output {
    Command::new(BINARY)
        .arg("inspect")
        .arg(root)
        .output()
        .unwrap()
}

fn assert_error(root: &Path, category: &str) {
    let output = inspect(root);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let error: Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(error["error"], category);
    let rendered = String::from_utf8(output.stderr).unwrap();
    assert!(!rendered.contains(root.to_str().unwrap()));
    assert!(!rendered.contains("private-test-payload"));
}

#[test]
fn help_describes_the_inspect_command() {
    let output = Command::new(BINARY).arg("--help").output().unwrap();
    assert!(output.status.success());
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("inspect <ROOT>")
    );
    assert!(output.stderr.is_empty());
}

#[test]
fn inspects_the_highest_epoch_and_only_prints_report_fields() {
    let root = tempfile::tempdir().unwrap();
    write_manifest(root.path(), 9, |_| {});
    let selected = write_manifest(root.path(), 10, |manifest| {
        manifest["pipeline_name"] = json!("private-test-payload");
        manifest["sources"]["input"]["cursor"]["payload"] =
            json!({"token": "private-test-payload"});
        manifest["sources"]["input"]["history"] = json!({
            "format_version": 1,
            "contract": "private-test-payload",
            "inline_metadata": {},
            "segments": [object_reference("input", 31)],
        });
        manifest["sinks"]["output"]["delivery"] = json!({"kind": "transactional"});
        manifest["sinks"]["output"]["pre_commit"] = json!({"transaction": "private-test-payload"});
        manifest["sinks"]["output"]["blocks"] = json!([object_reference("output", 14)]);
    });
    let temporary = manifest_directory(root.path()).join("epoch-11.tmp");
    fs::write(&temporary, b"interrupted write").unwrap();
    let before = fs::read(&selected).unwrap();

    let output = inspect(root.path());
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let value = serde_json::from_slice::<Value>(&output.stdout).unwrap();
    assert_eq!(
        value,
        json!({
            "report_version": 1,
            "manifest_version": 4,
            "job_kind": "runner",
            "epoch": 10,
            "created_at": "2026-11-16T00:00:00Z",
            "terminal": false,
            "participants": {
                "sources": 1,
                "ended_sources": 0,
                "operators": 1,
                "operator_ingresses": 1,
                "ended_operator_ingresses": 0,
                "sinks": 1,
                "static_inputs": 0,
            },
            "direct_object_references": {
                "source_history": {"count": 1, "declared_bytes": 31},
                "operator_blocks": {"count": 0, "declared_bytes": 0},
                "operator_partition_roots": {"count": 2, "declared_bytes": 654},
                "sink_blocks": {"count": 1, "declared_bytes": 14},
            },
        })
    );
    assert_eq!(value, inspect_checkpoint(root.path()).unwrap());
    assert_eq!(output.stdout, inspect(root.path()).stdout);
    assert_eq!(fs::read(selected).unwrap(), before);
    assert_eq!(fs::read(temporary).unwrap(), b"interrupted write");
    assert!(!root.path().join("state").exists());
}

#[test]
fn reports_terminal_runner_and_session_progress() {
    let runner = tempfile::tempdir().unwrap();
    write_manifest(runner.path(), 7, |manifest| {
        manifest["sources"]["input"]["ended"] = json!(true);
        manifest["operators"]["rolling"]["progress"]["input"]["state"] = json!("ended");
    });
    let value = inspect_checkpoint(runner.path()).unwrap();
    assert_eq!(value["terminal"], true);
    assert_eq!(value["participants"]["ended_sources"], 1);
    assert_eq!(value["participants"]["ended_operator_ingresses"], 1);

    let session = tempfile::tempdir().unwrap();
    write_manifest(session.path(), 7, |manifest| {
        manifest["job_kind"] = json!("session");
        manifest["sources"]["input"]["cursor"] = Value::Null;
        let metadata = json!({"raw": "private-test-payload"});
        let fingerprint = hex::encode(Sha256::digest(canonical_json(&metadata).unwrap()));
        manifest["operators"]["rolling"] = json!({
            "kind": "opaque",
            "progress": {},
            "output_frontier": null,
            "state_fingerprint": fingerprint,
            "inline_metadata": metadata,
            "blocks": [object_reference("rolling", 23)],
        });
        manifest["sinks"] = json!({});
    });
    let output = inspect(session.path());
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    assert!(!String::from_utf8_lossy(&output.stdout).contains("private-test-payload"));
    let value = serde_json::from_slice::<Value>(&output.stdout).unwrap();
    assert_eq!(value["job_kind"], "session");
    assert_eq!(value["terminal"], false);
    assert_eq!(value["participants"]["sinks"], 0);
    assert_eq!(
        value["direct_object_references"]["operator_blocks"],
        json!({"count": 1, "declared_bytes": 23})
    );
}

#[test]
fn distinguishes_missing_and_legacy_manifest_roots() {
    let root = tempfile::tempdir().unwrap();
    let missing = root.path().join("missing");
    assert_error(&missing, "missing_checkpoint");
    assert!(!missing.exists());
    assert_error(root.path(), "missing_checkpoint");

    let legacy_dir = root.path().join("manifests");
    fs::create_dir(&legacy_dir).unwrap();
    fs::write(
        legacy_dir.join("manifest-0001.JSON"),
        "private-test-payload",
    )
    .unwrap();
    assert_error(root.path(), "legacy_checkpoint");
}

#[test]
fn refuses_corrupt_higher_candidates_and_redacts_parser_details() {
    let root = tempfile::tempdir().unwrap();
    write_manifest(root.path(), 7, |_| {});
    let corrupt = manifest_directory(root.path()).join("epoch-10.json");
    fs::write(
        &corrupt,
        r#"{"format_version": 4, "private-test-payload": true}"#,
    )
    .unwrap();
    assert_error(root.path(), "corrupt_checkpoint");

    fs::write(corrupt, r#"{"format_version": 42}"#).unwrap();
    assert_error(root.path(), "unsupported_checkpoint_version");
}

#[test]
fn rejects_conflicting_epoch_filenames() {
    let root = tempfile::tempdir().unwrap();
    let path = write_manifest(root.path(), 7, |_| {});
    fs::copy(&path, path.with_file_name("epoch-07.json")).unwrap();
    assert_error(root.path(), "corrupt_checkpoint");
    fs::remove_file(path.with_file_name("epoch-07.json")).unwrap();
    fs::rename(&path, path.with_file_name("epoch-8.json")).unwrap();
    assert_error(root.path(), "corrupt_checkpoint");
}

#[test]
fn rejects_non_regular_and_oversized_candidates() {
    let root = tempfile::tempdir().unwrap();
    write_manifest(root.path(), 7, |_| {});
    let path = manifest_directory(root.path()).join("epoch-8.json");
    fs::create_dir(&path).unwrap();
    assert_error(root.path(), "unsafe_artifact");
    fs::remove_dir(&path).unwrap();
    fs::File::create(path)
        .unwrap()
        .set_len(calc_flow::MAX_MANIFEST_DOCUMENT_BYTES as u64 + 1)
        .unwrap();
    assert_error(root.path(), "corrupt_checkpoint");
}

#[cfg(unix)]
#[test]
fn accepts_a_non_utf8_checkpoint_root() {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

    let directory = tempfile::tempdir().unwrap();
    let root = directory
        .path()
        .join(OsStr::from_bytes(b"private-test-payload-\xff"));
    write_manifest(&root, 7, |_| {});

    let output = inspect(&root);
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let rendered = String::from_utf8(output.stdout).unwrap();
    assert!(!rendered.contains("private-test-payload"));
    assert_eq!(
        serde_json::from_str::<Value>(&rendered).unwrap()["epoch"],
        7
    );
}

#[cfg(unix)]
#[test]
fn rejects_linked_roots_directories_and_manifest_candidates() {
    use std::os::unix::fs::symlink;

    let storage = tempfile::tempdir().unwrap();
    let manifest = write_manifest(storage.path(), 7, |_| {});
    let root = tempfile::tempdir().unwrap();
    let link = root.path().join("checkpoint-link");
    symlink(storage.path(), &link).unwrap();
    assert_error(&link, "unsafe_artifact");
    assert_error(&link.join("."), "unsafe_artifact");

    symlink(
        storage.path().join("manifests"),
        root.path().join("manifests"),
    )
    .unwrap();
    assert_error(root.path(), "unsafe_artifact");

    let linked_manifest = manifest.with_file_name("epoch-8.json");
    symlink(manifest, linked_manifest).unwrap();
    assert_error(storage.path(), "unsafe_artifact");
}
