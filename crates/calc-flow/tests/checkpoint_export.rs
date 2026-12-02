use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::Arc,
};

use calc_flow::{
    Batch, BatchMetadata, EventTime, ManagedCheckpointRuntime, PipelineBuilder, RollingOperator,
    RollingSpec, StreamExecutionPlan, StreamRequirements, StreamRuntimeConfig, StreamSession,
    UdfRegistry,
    arrow::{
        array::{ArrayRef, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    },
    export_checkpoint, inspect_checkpoint, verify_checkpoint,
};
use serde_json::{Value, json};

mod checkpoint_fixture;

use checkpoint_fixture::{
    PRIVATE, read_manifest, write_manifest, write_native_fixture, write_object,
};

const BINARY: &str = env!("CARGO_BIN_EXE_calc-flow-checkpoint");
const SELECTED_MANIFEST: &str = "manifests/lineage/manifests/epoch-10.json";

fn export(source: &Path, destination: &Path) -> Output {
    Command::new(BINARY)
        .arg("export")
        .arg(source)
        .arg(destination)
        .output()
        .unwrap()
}

fn assert_failure(source: &Path, destination: &Path, category: &str) {
    let output = export(source, destination);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(!error.contains(source.to_str().unwrap()));
    assert!(!error.contains(destination.to_str().unwrap()));
    assert!(!error.contains(PRIVATE));
    assert_eq!(
        serde_json::from_str::<Value>(&error).unwrap()["error"],
        category
    );
}

fn contents(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn collect(root: &Path, directory: &Path, files: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                collect(root, &path, files);
            } else {
                files.insert(
                    path.strip_prefix(root).unwrap().to_path_buf(),
                    fs::read(&path).unwrap(),
                );
            }
        }
    }
    let mut files = BTreeMap::new();
    collect(root, root, &mut files);
    files
}

#[test]
fn export_help_describes_the_export_command() {
    let output = Command::new(BINARY)
        .args(["export", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("export <ROOT> <DEST>")
    );
    assert!(output.stderr.is_empty());
}

#[test]
fn exports_exactly_the_latest_manifest_and_reachable_objects() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join(PRIVATE);
    let destination = directory.path().join("backup");
    let (index, page) = write_native_fixture(&source, 0, 1);
    let history = write_object(&source, "input", 3, PRIVATE, &vec![b'x'; 256 * 1024 + 17]);
    let mut latest = read_manifest(&source, 10);
    latest["sources"]["input"]["history"] = json!({
        "format_version": 1,
        "contract": PRIVATE,
        "inline_metadata": {},
        "segments": [history.handle],
    });
    write_manifest(&source, latest.clone());
    latest["epoch"] = json!(9);
    write_manifest(&source, latest);
    write_object(&source, "rolling", 2, "unreferenced", b"orphan");
    fs::create_dir(source.join("state")).unwrap();
    fs::write(source.join("state/lineage.lock"), b"lock placeholder").unwrap();
    fs::write(
        source.join("manifests/lineage/manifests/epoch-11.tmp"),
        b"temporary",
    )
    .unwrap();
    let before = contents(&source);

    let output = export(&source, &destination);
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let report = String::from_utf8(output.stdout).unwrap();
    assert!(!report.contains(PRIVATE));
    assert!(!report.contains(destination.to_str().unwrap()));
    let report = serde_json::from_str::<Value>(&report).unwrap();
    assert_eq!(report["epoch"], 10);
    assert_eq!(
        report["export"],
        json!({
            "objects": 3, "bytes": index.bytes + page.bytes + history.bytes,
            "partition_indexes": 1, "pages": 1,
        })
    );
    assert_eq!(
        report["export"],
        verify_checkpoint(&destination).unwrap()["verification"]
    );

    let expected = [
        source.join(SELECTED_MANIFEST),
        index.path,
        page.path,
        history.path,
    ]
    .into_iter()
    .map(|path| {
        (
            path.strip_prefix(&source).unwrap().to_path_buf(),
            fs::read(&path).unwrap(),
        )
    })
    .collect::<BTreeMap<_, _>>();
    assert_eq!(contents(&destination), expected);
    assert_eq!(contents(&source), before);
}

#[test]
fn preserves_existing_destinations_and_rejects_destinations_within_the_source() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source");
    let destination = directory.path().join("existing");
    write_native_fixture(&source, 0, 1);
    fs::create_dir(&destination).unwrap();
    fs::write(destination.join("sentinel"), b"keep").unwrap();
    let before = contents(&destination);
    assert_failure(
        &source,
        &destination,
        "checkpoint_export_destination_exists",
    );
    assert_eq!(contents(&destination), before);

    let nested = source.join("nested");
    assert_failure(&source, &nested, "unsafe_artifact");
    assert!(!nested.exists());
}

#[cfg(unix)]
#[test]
fn rejects_a_destination_parent_symlink_that_resolves_inside_the_source() {
    use std::os::unix::fs::symlink;

    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source");
    let alias = directory.path().join("alias");
    write_native_fixture(&source, 0, 1);
    symlink(&source, &alias).unwrap();

    assert_failure(&source, &alias.join("nested"), "unsafe_artifact");
    assert!(!source.join("nested").exists());
}

#[test]
fn does_not_publish_a_manifest_for_corrupt_reachable_state() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source");
    let destination = directory.path().join("backup");
    let (_, page) = write_native_fixture(&source, 0, 1);
    let mut corrupt = fs::read(&page.path).unwrap();
    *corrupt.last_mut().unwrap() = 0;
    fs::write(&page.path, corrupt).unwrap();

    assert_failure(&source, &destination, "corrupt_checkpoint_object");
    assert!(!destination.join(SELECTED_MANIFEST).exists());
    assert!(inspect_checkpoint(&destination).is_err());
    assert_failure(
        &source,
        &destination,
        "checkpoint_export_destination_exists",
    );
}

fn price_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("seq", DataType::UInt64, false),
        Field::new("price", DataType::Float64, false),
    ]))
}

fn price_batch(times: &[i64], prices: &[f64]) -> Batch {
    let columns: Vec<ArrayRef> = vec![
        Arc::new(TimestampMicrosecondArray::from(times.to_vec()).with_timezone("UTC")),
        Arc::new(StringArray::from(vec!["A"; prices.len()])),
        Arc::new(UInt64Array::from_iter_values(
            times.iter().map(|time| u64::try_from(*time).unwrap()),
        )),
        Arc::new(Float64Array::from(prices.to_vec())),
    ];
    let record = RecordBatch::try_new(price_schema(), columns).unwrap();
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

fn rolling_plan() -> StreamExecutionPlan {
    let spec: RollingSpec = serde_json::from_value(json!({
        "configuration_version": 1, "state_layout_version": 1,
        "partition_by": ["symbol"], "event_time": "ts", "sequence_by": ["seq"],
        "outputs": [{"kind": "mean", "primitive_version": 1, "input": "price",
            "output": "mean_price", "frame": {"kind": "rows", "size": 2}, "min_periods": 1}],
        "allowed_lateness_micros": 0, "late_policy": {"kind": "error", "scope": "envelope"},
        "value_policy": "stateful_numeric_v1",
    }))
    .unwrap();
    PipelineBuilder::new("quotes")
        .unwrap()
        .add_node(
            "rolling",
            RollingOperator::new("rolling", price_schema(), spec).unwrap(),
        )
        .unwrap()
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
        )
        .unwrap()
}

#[test]
fn resumes_a_real_rolling_session_from_the_export() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source");
    let destination = directory.path().join("backup");
    let config = StreamRuntimeConfig {
        checkpointing: true,
        ..Default::default()
    };
    let mut session = StreamSession::new_with_checkpoints(
        rolling_plan(),
        &config,
        BTreeMap::new(),
        ManagedCheckpointRuntime::new(&source).unwrap(),
    )
    .unwrap();
    let input = session.input_ids()[0].to_owned();
    let output = session.output_ids()[0].to_owned();
    session
        .push(
            &input,
            price_batch(&[10, 11], &[10.0, 12.0]),
            Some(EventTime::from_micros(11)),
        )
        .unwrap();
    assert_eq!(session.checkpoint().unwrap().as_u64(), 1);
    drop(session);

    let report = export_checkpoint(&source, &destination).unwrap();
    assert_eq!(report["job_kind"], "session");
    assert!(report["export"]["objects"].as_u64().unwrap() > 0);
    assert_eq!(verify_checkpoint(&destination).unwrap()["epoch"], 1);

    let mut restored = StreamSession::restore(
        rolling_plan(),
        &config,
        BTreeMap::new(),
        ManagedCheckpointRuntime::new(&destination).unwrap(),
    )
    .unwrap();
    let result = restored
        .push(
            &input,
            price_batch(&[12], &[15.0]),
            Some(EventTime::from_micros(12)),
        )
        .unwrap();
    let record = &result.batches(&output)[0]
        .table_payload()
        .unwrap()
        .batches()[0];
    let values = record
        .column_by_name("mean_price")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(values.iter().collect::<Vec<_>>(), vec![Some(13.5)]);
    assert_eq!(restored.checkpoint().unwrap().as_u64(), 2);
    assert_eq!(inspect_checkpoint(&source).unwrap()["epoch"], 1);
}
