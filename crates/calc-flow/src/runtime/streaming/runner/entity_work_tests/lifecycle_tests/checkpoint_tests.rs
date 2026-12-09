use super::*;
use std::path::Path;

use crate::{
    Epoch, StreamRuntimeConfig,
    runtime::streaming::{
        checkpoint::ManagedCheckpointRuntime, checkpoint_runtime::CheckpointRuntimeSpec,
    },
};

fn checkpoint(root: &Path) -> CheckpointRuntimeSpec {
    CheckpointRuntimeSpec::managed(
        ManagedCheckpointRuntime::new(root).unwrap(),
        StreamRuntimeConfig {
            checkpoint_interval: Duration::from_hours(1),
            checkpoint_timeout: Duration::from_secs(10),
            ..StreamRuntimeConfig::default()
        },
    )
    .unwrap()
}

fn continuation_input() -> RecordBatch {
    let end = TOTAL + 2 * ROWS;
    let symbols = (0..ENTITIES)
        .map(|entity| format!("S{entity:03}"))
        .collect::<Vec<_>>();
    let columns: Vec<ArrayRef> = vec![
        Arc::new(
            TimestampMicrosecondArray::from_iter_values(
                (TOTAL..end).map(|row| i64::try_from(row / ENTITIES).unwrap()),
            )
            .with_timezone("UTC"),
        ),
        Arc::new(UInt64Array::from_iter_values(
            (TOTAL..end).map(|row| u64::try_from(row).unwrap()),
        )),
        Arc::new(StringArray::from_iter_values(
            (TOTAL..end).map(|row| symbols[row % ENTITIES].as_str()),
        )),
        Arc::new(Float64Array::from_iter_values((TOTAL..end).map(price))),
        Arc::new(Float64Array::from_iter_values((TOTAL..end).map(price))),
    ];
    RecordBatch::try_new(schema(), columns).unwrap()
}

struct ResumedSource {
    source: GatedSource,
    second_batch: Option<Arc<Notify>>,
    restored_cursor: Arc<Mutex<Option<Vec<u8>>>>,
}

#[async_trait]
impl StreamSource for ResumedSource {
    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        *self.restored_cursor.lock() = cursor.as_ref().map(|cursor| cursor.order().to_vec());
        self.source.open(cursor).await
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if self.source.source.0.front().is_some_and(
            |event| matches!(event, SourceEvent::Data { cursor, .. } if cursor.order() == [4]),
        ) && let Some(gate) = self.second_batch.take()
        {
            gate.notified().await;
        }
        self.source.next().await
    }

    async fn close(&mut self) -> Result<()> {
        self.source.close().await
    }

    fn capabilities(&self) -> SourceCapabilities {
        self.source.capabilities()
    }
}

fn resumed_fixture(
    input: &RecordBatch,
    second_batch: Arc<Notify>,
    restored_cursor: Arc<Mutex<Option<Vec<u8>>>>,
) -> Fixture {
    resumed_fixture_with_plan(input, second_batch, restored_cursor, plan())
}

fn resumed_fixture_with_plan(
    input: &RecordBatch,
    second_batch: Arc<Notify>,
    restored_cursor: Arc<Mutex<Option<Vec<u8>>>>,
    plan: StreamExecutionPlan,
) -> Fixture {
    let mut f = fixture_with_plan(false, plan);
    let events = (0..2)
        .flat_map(|index| {
            [
                SourceEvent::Data {
                    batch: Batch::table(
                        vec![input.slice(index * ROWS, ROWS)],
                        BatchMetadata::default(),
                    )
                    .unwrap(),
                    cursor: Cursor::unbound(vec![u8::try_from(index + 3).unwrap()], JsonMap::new())
                        .unwrap(),
                },
                SourceEvent::Watermark(EventTime::from_micros(
                    i64::try_from((TOTAL + (index + 1) * ROWS - 1) / ENTITIES).unwrap(),
                )),
            ]
        })
        .collect();
    f.spec.sources = vec![NamedSourceBinding {
        binding_id: "input".into(),
        binding: SourceBinding::new(
            Box::new(ResumedSource {
                source: GatedSource {
                    source: Source(events),
                    start: Some(f.start.clone()),
                    hold_open: false,
                },
                second_batch: Some(second_batch),
                restored_cursor,
            }),
            None,
            0,
        )
        .unwrap(),
    }];
    f
}

async fn checkpoint_a_real_pair(root: &Path) {
    let f = fixture(true);
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(f.spec, checkpoint(root))
        .await
        .unwrap();
    let weak = Arc::downgrade(&job.core);
    let gate = Arc::new(WorkerGate::default());
    let _release = Release(gate.clone());
    block_after_numeric(&job, &gate);
    job.core.morsels.set_worker_limit_for_test(2);
    f.start.notify_one();
    wait_until(|| gate.entered.load(Ordering::SeqCst) == 2).await;
    let epoch = {
        let cut = job.trigger_checkpoint();
        tokio::pin!(cut);
        assert!(futures::poll!(&mut cut).is_pending());
        assert_eq!(rows(&f.records), PRELOAD);
        assert!(job.core.morsels.active_bytes() > 0);
        gate.release();
        tokio::time::timeout(Duration::from_secs(10), &mut cut)
            .await
            .unwrap()
            .unwrap()
    };
    let manifest = root
        .join("manifests")
        .join(format!("lineage/manifests/epoch-{}.json", epoch.as_u64()));
    let manifest =
        crate::state::v4::V4Manifest::from_bytes(&tokio::fs::read(manifest).await.unwrap())
            .unwrap();
    assert_eq!(
        manifest.sources["input"].cursor.as_ref().unwrap().order,
        "02"
    );
    assert!(!manifest.operators["rolling"].opaque_metadata().unwrap().1);
    assert_eq!(rows(&f.records), TOTAL);
    assert_eq!(job.core.owned_lane_launches.load(Ordering::SeqCst), 2);
    assert_eq!(job.core.morsels.active_bytes(), 0);
    assert_eq!(job.cancel().await.state, ContinuousJobState::Cancelled);
    assert!(job.core.runtime_status.lock().tasks.snapshot().is_empty());
    drop(job);
    runner.shutdown().await.unwrap();
    assert!(
        weak.upgrade().is_none(),
        "checkpoint participant ownership must drain"
    );
}

fn assert_continuation(records: &Arc<Mutex<Vec<RecordBatch>>>, input: &RecordBatch) {
    let actual = {
        let records = records.lock();
        concat_batches(&records[0].schema(), records.iter()).unwrap()
    };
    assert_eq!(actual.num_rows(), 2 * ROWS);
    let input_width = input.num_columns();
    assert_eq!(&actual.columns()[..input_width], input.columns());
    let spread = actual
        .column(input_width)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(spread.null_count(), 0);
    for index in 0..actual.num_rows() {
        let row = TOTAL + index;
        let mean = |window| {
            (0..window)
                .map(|offset| price(row - offset * ENTITIES))
                .sum::<f64>()
                / f64::from(u32::try_from(window).unwrap())
        };
        assert!((spread.value(index) - (mean(5) - mean(20))).abs() < 1e-10);
    }
}

fn paged_mean_operator() -> RollingOperator {
    let mean = |size, output| {
        json!({
            "kind": "mean", "primitive_version": 1, "input": "price",
            "frame": {"kind": "rows", "size": size}, "min_periods": size,
            "output": output,
        })
    };
    let spec = serde_json::from_value(json!({
        "configuration_version": 1, "state_layout_version": 1,
        "partition_by": ["symbol"], "event_time": "event_time", "sequence_by": ["sequence"],
        "allowed_lateness_micros": 0, "late_policy": {"kind": "error", "scope": "envelope"},
        "value_policy": "stateful_numeric_v1",
        "outputs": [mean(5, "mean_short"), mean(20, "mean_long")],
    }))
    .unwrap();
    RollingOperator::new("rolling", schema(), spec).unwrap()
}

fn paged_mean_plan() -> StreamExecutionPlan {
    PipelineBuilder::new("state-table-means")
        .unwrap()
        .add_node("paged_means", paged_mean_operator())
        .unwrap()
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
        )
        .unwrap()
}

async fn assert_paged_native_checkpoint(
    root: &Path,
    job: &crate::runtime::streaming::runner::ContinuousJob,
    epoch: Epoch,
) {
    use crate::state::v4::{OperatorV4, V4Manifest, V4Store, native::native_partition_handles};

    let lineage = root.join("manifests/lineage");
    let path = lineage.join(format!("manifests/epoch-{}.json", epoch.as_u64()));
    let manifest = V4Manifest::from_bytes(&tokio::fs::read(path).await.unwrap()).unwrap();
    assert_eq!(manifest.epoch(), epoch);
    let source = &manifest.sources["input"];
    assert!(!source.ended);
    assert_eq!(source.cursor.as_ref().unwrap().order, "02");

    let OperatorV4::Table { partitions, .. } = &manifest.operators["paged_means"] else {
        panic!("expected a native Table checkpoint for paged_means, found Opaque");
    };
    assert_eq!(partitions.len(), 1);
    assert_eq!(partitions[0].key_group, 0);
    let mut store = V4Store::new(lineage);
    let handles = native_partition_handles(&mut store, &partitions[0], epoch.as_u64()).unwrap();
    assert!(
        handles.len() > ENTITIES,
        "populated rolling checkpoint must include entity rings and state-table metadata"
    );
    let physical = handles
        .iter()
        .map(|handle| &handle.relative_path)
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        physical.len(),
        2,
        "numeric pages should share one object beside metadata"
    );
    for handle in &handles {
        assert_eq!(handle.owner, "paged_means");
        store.read_object(handle).unwrap();
    }
    let mut forged = crate::state::load_rolling_pages(
        &mut store,
        &manifest,
        "paged_means",
        20,
        &crate::state::v4::V4InflightBudget::default(),
    )
    .unwrap();
    forged
        .inline_metadata
        .remove(crate::pipeline::OPERATOR_STATE_VERSION_KEY);
    assert!(
        crate::StreamOperator::restore(&mut paged_mean_operator(), &forged).is_err(),
        "a public snapshot's segment names must not select native Rolling recovery"
    );

    let unchanged_epoch = tokio::time::timeout(Duration::from_secs(10), job.trigger_checkpoint())
        .await
        .unwrap()
        .unwrap();
    assert!(unchanged_epoch > epoch);
    let unchanged = V4Store::read_epoch_manifest(&store, unchanged_epoch.as_u64())
        .unwrap()
        .unwrap();
    let repeated = &unchanged.operators["paged_means"].partitions().unwrap()[0];
    assert_eq!(
        native_partition_handles(&mut store, repeated, unchanged_epoch.as_u64()).unwrap(),
        handles
    );
}

#[tokio::test]
async fn populated_managed_shared_dual_sma_checkpoint_persists_native_pages() {
    let directory = tempfile::tempdir().unwrap();
    let f = fixture_with_plan(true, paged_mean_plan());
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(f.spec, checkpoint(directory.path()))
        .await
        .unwrap();
    f.start.notify_one();
    wait_until(|| rows(&f.records) == TOTAL).await;
    let epoch = tokio::time::timeout(Duration::from_secs(10), job.trigger_checkpoint())
        .await
        .unwrap()
        .unwrap();
    assert_paged_native_checkpoint(directory.path(), &job, epoch).await;
    assert_eq!(job.cancel().await.state, ContinuousJobState::Cancelled);
    drop(job);
    runner.shutdown().await.unwrap();

    let input = continuation_input();
    let second_batch = Arc::new(Notify::new());
    let restored_cursor = Arc::new(Mutex::new(None));
    let f = resumed_fixture_with_plan(
        &input,
        second_batch.clone(),
        restored_cursor.clone(),
        paged_mean_plan(),
    );
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(f.spec, checkpoint(directory.path()))
        .await
        .unwrap();
    assert_eq!(*restored_cursor.lock(), Some(vec![2]));
    f.start.notify_one();
    second_batch.notify_one();
    let outcome = tokio::time::timeout(Duration::from_secs(10), job.wait())
        .await
        .unwrap();
    assert_eq!(
        outcome.state,
        ContinuousJobState::Completed,
        "{:?}",
        outcome.errors
    );
    let records = f.records.lock().clone();
    assert_paged_means(&records, &input, TOTAL);
    drop(job);
    runner.shutdown().await.unwrap();
}

fn assert_paged_means(records: &[RecordBatch], input: &RecordBatch, first_row: usize) {
    let actual = concat_batches(&records[0].schema(), records.iter()).unwrap();
    assert_eq!(actual.num_rows(), input.num_rows());
    assert_eq!(&actual.columns()[..input.num_columns()], input.columns());
    for (column, window) in [("mean_short", 5), ("mean_long", 20)] {
        let values = actual
            .column_by_name(column)
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!(values.null_count(), 0);
        for (offset, value) in values.values().iter().enumerate() {
            let row = first_row + offset;
            let mean = (0..window)
                .map(|index| price(row - index * ENTITIES))
                .sum::<f64>()
                / f64::from(u32::try_from(window).unwrap());
            assert_eq!(value.to_bits(), mean.to_bits());
        }
    }
}

fn paged_source(source: impl StreamSource + 'static) -> Vec<NamedSourceBinding> {
    vec![NamedSourceBinding {
        binding_id: "input".into(),
        binding: SourceBinding::new(Box::new(source), None, 0).unwrap(),
    }]
}

fn paged_data(record: RecordBatch, cursor: u8) -> SourceEvent {
    SourceEvent::Data {
        batch: Batch::table(vec![record], BatchMetadata::default()).unwrap(),
        cursor: Cursor::unbound(vec![cursor], JsonMap::new()).unwrap(),
    }
}

#[tokio::test]
async fn native_rolling_checkpoint_restores_pending_rows_at_the_next_watermark() {
    let directory = tempfile::tempdir().unwrap();
    let initial = input();
    let mut first = fixture_with_plan(true, paged_mean_plan());
    first.spec.sources = paged_source(GatedSource {
        source: Source(VecDeque::from([
            paged_data(initial.slice(0, PRELOAD), 1),
            paged_data(initial.slice(PRELOAD, ROWS), 2),
            SourceEvent::Watermark(EventTime::from_micros(1018)),
        ])),
        start: Some(first.start.clone()),
        hold_open: true,
    });
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(first.spec, checkpoint(directory.path()))
        .await
        .unwrap();
    first.start.notify_one();
    wait_until(|| rows(&first.records) == TOTAL - ENTITIES).await;
    let cut = tokio::time::timeout(Duration::from_secs(10), job.trigger_checkpoint())
        .await
        .unwrap()
        .unwrap();
    let mut store = crate::state::v4::V4Store::new(directory.path().join("manifests/lineage"));
    let manifest = store.read_epoch_manifest(cut.as_u64()).unwrap().unwrap();
    let partition = &manifest.operators["paged_means"].partitions().unwrap()[0];
    let handles =
        crate::state::v4::native::native_partition_handles(&mut store, partition, cut.as_u64())
            .unwrap();
    assert_eq!(
        handles
            .iter()
            .filter(|handle| handle.object_id.starts_with("pending/"))
            .count(),
        1
    );
    let pending = handles
        .iter()
        .find(|handle| handle.object_id.starts_with("pending/"))
        .unwrap();
    assert_eq!(job.cancel().await.state, ContinuousJobState::Cancelled);
    drop(job);
    runner.shutdown().await.unwrap();

    let restored_cursor = Arc::new(Mutex::new(None));
    let mut resumed = fixture_with_plan(true, paged_mean_plan());
    resumed.spec.sources = paged_source(ResumedSource {
        source: GatedSource {
            source: Source(VecDeque::from([
                paged_data(continuation_input().slice(0, ENTITIES), 3),
                SourceEvent::Watermark(EventTime::from_micros(1019)),
            ])),
            start: Some(resumed.start.clone()),
            hold_open: true,
        },
        second_batch: None,
        restored_cursor: restored_cursor.clone(),
    });
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(resumed.spec, checkpoint(directory.path()))
        .await
        .unwrap();
    assert_eq!(*restored_cursor.lock(), Some(vec![2]));
    resumed.start.notify_one();
    wait_until(|| rows(&resumed.records) == ENTITIES).await;
    assert_paged_means(
        &resumed.records.lock(),
        &initial.slice(TOTAL - ENTITIES, ENTITIES),
        TOTAL - ENTITIES,
    );
    assert_eq!(job.cancel().await.state, ContinuousJobState::Cancelled);
    drop(job);
    runner.shutdown().await.unwrap();
    assert_pending_checkpoint_export(directory.path(), &pending.relative_path, cut);
}

fn assert_pending_checkpoint_export(root: &Path, relative_path: &str, epoch: Epoch) {
    assert_eq!(
        crate::verify_checkpoint(root).unwrap()["epoch"],
        epoch.as_u64()
    );
    let parent = tempfile::tempdir().unwrap();
    let destination = parent.path().join("export");
    crate::export_checkpoint(root, &destination).unwrap();
    let relative = Path::new("manifests").join(relative_path);
    let original_page = root.join(&relative);
    let copied_page = destination.join(&relative);
    let original = std::fs::read(&original_page).unwrap();
    let mut copy =
        std::fs::read(&copied_page).expect("export must copy the Rolling pending object");
    assert_eq!(copy, original);
    *copy.last_mut().unwrap() ^= 1;
    std::fs::write(&copied_page, copy).unwrap();
    assert!(crate::verify_checkpoint(&destination).is_err());

    std::fs::remove_file(&original_page).unwrap();
    let failed_destination = parent.path().join("missing-pending");
    assert!(crate::export_checkpoint(root, &failed_destination).is_err());
    assert!(crate::inspect_checkpoint(&failed_destination).is_err());
    assert!(
        !failed_destination
            .join(format!(
                "manifests/lineage/manifests/epoch-{}.json",
                epoch.as_u64()
            ))
            .exists()
    );
}

#[tokio::test]
async fn real_checkpoint_drains_lanes_and_restores_owned_lanes_for_both_continuation_batches() {
    let directory = tempfile::tempdir().unwrap();
    checkpoint_a_real_pair(directory.path()).await;
    let input = continuation_input();
    let second_batch = Arc::new(Notify::new());
    let restored_cursor = Arc::new(Mutex::new(None));
    let f = resumed_fixture(&input, second_batch.clone(), restored_cursor.clone());
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(f.spec, checkpoint(directory.path()))
        .await
        .unwrap();
    let weak = Arc::downgrade(&job.core);
    assert_eq!(*restored_cursor.lock(), Some(vec![2]));
    job.core.morsels.set_worker_limit_for_test(2);
    f.start.notify_one();
    wait_until(|| rows(&f.records) == ROWS).await;
    assert_eq!(job.core.owned_lane_launches.load(Ordering::SeqCst), 2);
    second_batch.notify_one();
    let outcome = tokio::time::timeout(Duration::from_secs(10), job.wait())
        .await
        .unwrap();
    assert_eq!(
        outcome.state,
        ContinuousJobState::Completed,
        "{:?}",
        outcome.errors
    );
    assert!(outcome.errors.is_empty());
    assert_eq!(job.core.owned_lane_launches.load(Ordering::SeqCst), 4);
    assert_continuation(&f.records, &input);
    assert!(job.core.runtime_status.lock().tasks.snapshot().is_empty());
    assert_eq!(job.core.morsels.active_bytes(), 0);
    drop(job);
    runner.shutdown().await.unwrap();
    assert!(weak.upgrade().is_none());
}

#[tokio::test]
async fn claimed_terminal_manifest_driver_abort_resolves_without_a_supervisor_or_fake_task() {
    let directory = tempfile::tempdir().unwrap();
    let f = fixture(false);
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(f.spec, checkpoint(directory.path()))
        .await
        .unwrap();
    job.core.morsels.set_worker_limit_for_test(2);
    f.start.notify_one();
    let outcome = tokio::time::timeout(Duration::from_secs(10), job.wait())
        .await
        .unwrap();
    assert_eq!(outcome.state, ContinuousJobState::Completed);
    assert_eq!(rows(&f.records), TOTAL);
    drop(job);
    runner.shutdown().await.unwrap();

    let f = fixture(false);
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(f.spec, checkpoint(directory.path()))
        .await
        .unwrap();
    job.core.abort_driver_for_test();
    let result = tokio::time::timeout(Duration::from_secs(2), job.wait()).await;
    assert!(
        result.is_ok(),
        "claimed terminal recovery must publish an outcome after driver abort"
    );
    let outcome = result.unwrap();
    assert_eq!(outcome.state, ContinuousJobState::Failed);
    assert_eq!(outcome.cause, TerminalCause::RunnerFailure);
    assert!(
        matches!(outcome.errors.as_slice(), [failure] if failure.origin == FailureOrigin::RunnerLifecycle)
    );
    assert_eq!(job.core.owned_lane_launches.load(Ordering::SeqCst), 0);
    assert!(job.core.runtime_status.lock().tasks.snapshot().is_empty());
    let weak = Arc::downgrade(&job.core);
    drop(job);
    runner.shutdown().await.unwrap();
    assert!(weak.upgrade().is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn classified_terminal_recovery_failure_closes_claim_before_report_publication() {
    use crate::runtime::streaming::failure::LaunchDeliveryState;

    struct ReleaseReport(Arc<super::super::super::DriverReportGate>);
    impl Drop for ReleaseReport {
        fn drop(&mut self) {
            self.0.release.notify_one();
        }
    }

    let directory = tempfile::tempdir().unwrap();
    let f = fixture(false);
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(f.spec, checkpoint(directory.path()))
        .await
        .unwrap();
    job.core.morsels.set_worker_limit_for_test(2);
    f.start.notify_one();
    assert_eq!(job.wait().await.state, ContinuousJobState::Completed);
    drop(job);
    runner.shutdown().await.unwrap();

    let f = fixture(false);
    let mut runner = ContinuousRunner::new();
    let mut start = Box::pin(runner.start_checkpointed(f.spec, checkpoint(directory.path())));
    let core = start.core.as_ref().unwrap().clone();
    let gate = core.pause_report_publication_for_test();
    let _release = ReleaseReport(gate.clone());
    wait_until(|| core.state.lock().launch_delivery == LaunchDeliveryState::ReadyUnclaimed).await;
    core.abort_driver_for_test();
    tokio::time::timeout(Duration::from_secs(5), gate.entered.notified())
        .await
        .unwrap();
    assert!(
        futures::poll!(&mut start).is_pending(),
        "an already classified undelivered failure must close the claim gate before publication"
    );
    gate.release.notify_one();
    let failure = tokio::time::timeout(Duration::from_secs(5), &mut start)
        .await
        .unwrap()
        .unwrap_err();
    assert_eq!(failure.primary.origin, FailureOrigin::Preflight);
    assert!(matches!(
        &failure.primary.error,
        crate::CalcFlowError::Internal { message } if message.starts_with("job driver join failed:")
    ));
    assert!(core.state.lock().outcome.is_none());
    assert!(core.state.lock().start_failure.is_some());
    assert!(core.runtime_status.lock().tasks.snapshot().is_empty());
    drop(start);
    let weak = Arc::downgrade(&core);
    drop(core);
    runner.shutdown().await.unwrap();
    assert!(weak.upgrade().is_none());
}
