use super::*;
use crate::runtime::streaming::{
    progress::NativeWatermarkCapability, runner::ContinuousJob,
    source_task::DurableCursorAcknowledger,
};
use crate::state::v4::{ObjectKind, ObjectPayload, OperatorV4, V4Handle, V4Manifest, V4Store};

fn paged_input_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("value", DataType::Int64, true),
    ]))
}

fn grouped_input(metadata: BatchMetadata) -> Result<Batch> {
    let record = RecordBatch::try_new(
        paged_input_schema(),
        vec![
            Arc::new(Int64Array::from(vec![7, 2, 7, 5, 3, 2])),
            Arc::new(Int64Array::from(vec![
                Some(4),
                None,
                Some(6),
                None,
                Some(-3),
                Some(9),
            ])),
        ],
    )
    .unwrap();
    Batch::table(vec![record], metadata)
}

struct PagedInput {
    replay: Source,
    updates: Option<mpsc::Receiver<Batch>>,
}

#[async_trait]
impl StreamSource for PagedInput {
    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        self.replay.open(cursor).await
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if self.replay.next > 0
            && let Some(updates) = &mut self.updates
        {
            self.replay.probe.tail.store(true, Ordering::SeqCst);
            let Some(batch) = updates.recv().await else {
                return std::future::pending().await;
            };
            self.replay.next += 1;
            let cursor = Cursor::unbound(self.replay.next.to_be_bytes().to_vec(), JsonMap::new())?;
            return Ok(Some(SourceEvent::Data { batch, cursor }));
        }
        match self.replay.next().await? {
            Some(SourceEvent::Data { batch, cursor }) => Ok(Some(SourceEvent::Data {
                batch: grouped_input(batch.metadata().clone())?,
                cursor,
            })),
            event => Ok(event),
        }
    }

    async fn close(&mut self) -> Result<()> {
        self.replay.close().await
    }

    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            max_batch_rows: 6,
            ..self.replay.capabilities()
        }
    }

    fn native_watermark_capability(&self) -> NativeWatermarkCapability {
        self.replay.native_watermark_capability()
    }

    fn durable_cursor_acknowledger(&self) -> Option<Arc<dyn DurableCursorAcknowledger>> {
        self.replay.durable_cursor_acknowledger()
    }
}

enum PagedSourceMode {
    HoldOpen(Option<mpsc::Receiver<Batch>>),
    EmptyEof,
    PopulatedEof,
}

async fn paged_sum_spec(probe: &Arc<Probe>, mode: PagedSourceMode) -> ContinuousJobSpec {
    let (next, terminal, updates) = match mode {
        PagedSourceMode::HoldOpen(updates) => (0, false, updates),
        PagedSourceMode::EmptyEof => (1, true, None),
        PagedSourceMode::PopulatedEof => (0, true, None),
    };
    let operator = SqlOperator::new(NODE, QUERY, vec!["events".into()], vec![]).unwrap();
    let schema = paged_input_schema();
    let output = operator
        .infer_schema(&BTreeMap::from([("events".into(), Arc::clone(&schema))]))
        .await
        .unwrap();
    let operator = operator
        .with_ports(
            vec![Port::with_schema_ref("events", BatchKind::Table, true, Some(schema)).unwrap()],
            Port::with_schema_ref("output", BatchKind::Table, true, Some(output)).unwrap(),
        )
        .unwrap();
    let plan = PipelineBuilder::new("sql-managed-paged-sum")
        .unwrap()
        .add_node(NODE, Box::new(operator))
        .unwrap()
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements {
                delivery: BTreeMap::from([(
                    "output".into(),
                    crate::DeliveryGuarantee::ExactlyOnce,
                )]),
            },
        )
        .unwrap();
    ContinuousJobSpec {
        context: StreamJobContext::new(
            710,
            plan.fingerprint(),
            JsonMap::new(),
            None,
            CancellationToken::new(),
        ),
        plan,
        sources: vec![NamedSourceBinding {
            binding_id: "events".into(),
            binding: SourceBinding::new(
                Box::new(PagedInput {
                    replay: Source {
                        binding: "paged-input".into(),
                        next,
                        terminal,
                        probe: Arc::clone(probe),
                    },
                    updates,
                }),
                None,
                0,
            )
            .unwrap()
            .with_watermark_policy(WatermarkPolicy::Disabled { idle_timeout: None }),
        }],
        sinks: vec![NamedSinkBinding {
            output_id: "output".into(),
            sink_id: "sink".into(),
            binding: OrdinarySinkBinding::new_transactional(Box::new(Sink(Arc::clone(probe)))),
        }],
        edge_budget: EdgeBudget::new(16, 1 << 20).unwrap(),
        delivery_mode: M2DeliveryMode::ProcessLocalOrdered,
        static_inputs: crate::static_input::PreparedStaticInputs::default(),
    }
}

fn grouped_totals(batch: &Batch) -> BTreeMap<i64, Option<i64>> {
    let payload = batch.table_payload().unwrap();
    let [record] = payload.batches() else {
        panic!("expected a single grouped SUM output record batch");
    };
    assert_eq!(record.num_rows(), 4);
    let keys = record
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    let totals = record
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    keys.values().iter().copied().zip(totals.iter()).collect()
}

fn assert_grouped_output(probe: &Probe) {
    let writes = probe.writes.lock();
    assert_eq!(writes.len(), 1);
    assert_eq!(
        BTreeMap::from([(2, Some(9)), (3, Some(-3)), (5, None), (7, Some(10))]),
        grouped_totals(&writes[0])
    );
}

#[tokio::test]
async fn managed_int64_grouped_sum_persists_first_checkpoint_as_native_table() {
    let directory = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(
            paged_sum_spec(&probe, PagedSourceMode::HoldOpen(None)).await,
            checkpoint(directory.path()),
        )
        .await
        .unwrap();
    let cut = tokio::time::timeout(DEADLINE, async {
        while !probe.tail.load(Ordering::SeqCst) || probe.writes.lock().is_empty() {
            tokio::task::yield_now().await;
        }
        job.trigger_checkpoint().await
    })
    .await;
    let outcome = job.cancel().await;
    drop(job);
    runner.shutdown().await.unwrap();
    assert_eq!(outcome.state, ContinuousJobState::Cancelled);
    assert_eq!(cut.unwrap().unwrap(), Epoch::INITIAL);
    assert_eq!(probe.sink_commits.load(Ordering::SeqCst), 1);
    assert_eq!(probe.source_acks.load(Ordering::SeqCst), 1);
    assert_grouped_output(&probe);

    let path = directory
        .path()
        .join("manifests/lineage/manifests/epoch-1.json");
    let bytes = tokio::fs::read(path).await.unwrap();
    let manifest = V4Manifest::from_bytes(&bytes).unwrap();
    assert_eq!(manifest.epoch(), Epoch::INITIAL);
    assert!(!manifest.sources["events"].ended);
    let OperatorV4::Table { partitions, .. } = &manifest.operators[NODE] else {
        panic!("expected a native Table checkpoint for managed SQL, found Opaque");
    };
    assert_eq!(partitions.len(), 1);
    assert_eq!(partitions[0].key_group, 0);
}

#[derive(serde::Deserialize)]
struct SumPartitionPages {
    pages: Vec<SumPageReference>,
}

#[derive(serde::Deserialize)]
struct SumPageReference {
    column: String,
    handle: V4Handle,
}

fn sum_pages(store: &mut V4Store, epoch: Epoch) -> BTreeMap<String, V4Handle> {
    let manifest = store.read_epoch_manifest(epoch.as_u64()).unwrap().unwrap();
    let [partition] = manifest.operators[NODE].partitions().unwrap() else {
        panic!("grouped SUM checkpoint must contain one native partition");
    };
    assert_eq!(partition.key_group, 0);
    let index = store
        .read_typed_object(
            &partition.root,
            ObjectKind::PartitionIndex,
            partition.root.epoch,
        )
        .unwrap();
    let listing: SumPartitionPages = serde_json::from_slice(&index).unwrap();
    listing
        .pages
        .into_iter()
        .map(|page| (page.column, page.handle))
        .collect()
}

fn page_bytes(store: &mut V4Store, handle: &V4Handle) -> Vec<u8> {
    let ObjectPayload::Bytes(payload) = store.read_object(handle).unwrap() else {
        panic!("checkpoint page must be readable as bytes");
    };
    payload
}

fn retain_one(root: &Path) -> CheckpointRuntimeSpec {
    let mut spec = checkpoint(root);
    spec.config.retained_epochs = 1;
    spec
}

async fn take_cut(job: &ContinuousJob) -> Epoch {
    tokio::time::timeout(DEADLINE, async {
        let epoch = job.trigger_checkpoint().await.unwrap();
        while !job.status().checkpoint.is_some_and(|status| {
            status.last_completed_epoch == Some(epoch) && status.current_epoch.is_none()
        }) {
            tokio::task::yield_now().await;
        }
        epoch
    })
    .await
    .unwrap()
}

async fn sum_output(probe: &Probe, count: usize) -> BTreeMap<i64, Option<i64>> {
    tokio::time::timeout(DEADLINE, async {
        while !probe.tail.load(Ordering::SeqCst) || probe.writes.lock().len() < count {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let writes = probe.writes.lock();
    assert_eq!(writes.len(), count);
    grouped_totals(&writes[count - 1])
}

fn sum_update(key: i64, value: i64) -> Batch {
    let record = RecordBatch::try_new(
        paged_input_schema(),
        vec![
            Arc::new(Int64Array::from(vec![key])),
            Arc::new(Int64Array::from(vec![Some(value)])),
        ],
    )
    .unwrap();
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

#[tokio::test]
async fn managed_int64_sum_reuses_pages_through_retention_and_cold_continuation() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let probe = Arc::new(Probe::default());
    let (updates, input) = mpsc::channel(1);
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(
            paged_sum_spec(&probe, PagedSourceMode::HoldOpen(Some(input))).await,
            retain_one(root),
        )
        .await
        .unwrap();
    let mut expected = sum_output(&probe, 1).await;
    assert_grouped_output(&probe);

    let mut store = V4Store::new(root.join("manifests/lineage"));
    let first = take_cut(&job).await;
    assert_eq!(first, Epoch::INITIAL);
    let initial = sum_pages(&mut store, first);
    let base = &initial["group-state"];
    assert_eq!(base.epoch, first.as_u64());
    assert!(
        !initial
            .keys()
            .any(|column| column.starts_with("group-delta-"))
    );
    let original_base = page_bytes(&mut store, base);

    let second = take_cut(&job).await;
    assert_eq!(second, first.next().unwrap());
    let unchanged = sum_pages(&mut store, second);
    assert_eq!(&unchanged["group-state"], base);
    assert!(
        !unchanged
            .keys()
            .any(|column| column.starts_with("group-delta-"))
    );

    updates.send(sum_update(7, 11)).await.unwrap();
    expected.insert(7, Some(21));
    assert_eq!(sum_output(&probe, 2).await, expected);
    let third = take_cut(&job).await;
    assert_eq!(third, second.next().unwrap());
    let changed = sum_pages(&mut store, third);
    assert_eq!(&changed["group-state"], base);
    let delta = changed
        .iter()
        .filter(|(column, _)| column.starts_with("group-delta-"))
        .map(|(_, page)| page)
        .collect::<Vec<_>>();
    let [delta] = delta.as_slice() else {
        panic!("one changed group must write exactly one delta page");
    };
    assert_eq!(delta.epoch, third.as_u64());
    assert!(store.read_epoch_manifest(first.as_u64()).unwrap().is_none());
    assert!(
        store
            .read_epoch_manifest(second.as_u64())
            .unwrap()
            .is_none()
    );
    assert_eq!(
        page_bytes(&mut store, &changed["group-state"]),
        original_base
    );
    assert!(!page_bytes(&mut store, delta).is_empty());

    let continuation = sum_update(5, 6);
    updates.send(continuation.clone()).await.unwrap();
    expected.insert(5, Some(6));
    assert_eq!(sum_output(&probe, 3).await, expected);
    assert_eq!(job.cancel().await.state, ContinuousJobState::Cancelled);
    drop(job);
    runner.shutdown().await.unwrap();

    let backup_parent = tempfile::tempdir().unwrap();
    let backup = backup_parent.path().join("exported-sum");
    crate::export_checkpoint(root, &backup).unwrap();
    assert_eq!(
        crate::verify_checkpoint(&backup).unwrap()["epoch"],
        third.as_u64()
    );
    let probe = Arc::new(Probe::default());
    let (updates, input) = mpsc::channel(1);
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(
            paged_sum_spec(&probe, PagedSourceMode::HoldOpen(Some(input))).await,
            retain_one(&backup),
        )
        .await
        .unwrap();
    updates.send(continuation).await.unwrap();
    assert_eq!(sum_output(&probe, 1).await, expected);
    assert_eq!(job.cancel().await.state, ContinuousJobState::Cancelled);
    drop(job);
    runner.shutdown().await.unwrap();
}

async fn complete_sum_at_eof(root: &Path, mode: PagedSourceMode) -> Arc<Probe> {
    let probe = Arc::new(Probe::default());
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(paged_sum_spec(&probe, mode).await, checkpoint(root))
        .await
        .unwrap();
    let finished = tokio::time::timeout(DEADLINE, job.wait()).await;
    drop(job);
    runner.shutdown().await.unwrap();

    let outcome = finished.unwrap();
    assert_eq!(outcome.state, ContinuousJobState::Completed, "{outcome:?}");
    assert_eq!(outcome.cause, TerminalCause::NaturalEnd);
    assert!(outcome.errors.is_empty(), "{outcome:?}");
    probe
}

fn saved_terminal_sum(store: &V4Store) -> V4Manifest {
    let manifest = store
        .read_epoch_manifest(Epoch::INITIAL.as_u64())
        .unwrap()
        .unwrap();
    assert_eq!(manifest.epoch(), Epoch::INITIAL);
    assert!(manifest.sources["events"].ended);
    let ingresses = manifest.operators[NODE].progress();
    assert_eq!(ingresses.len(), 1);
    assert!(
        ingresses
            .values()
            .all(|ingress| ingress.state == ManifestIngressState::Ended)
    );
    manifest
}

async fn assert_terminal_sum_recovery(root: &Path, manifest: &V4Manifest) {
    let probe = complete_sum_at_eof(root, PagedSourceMode::HoldOpen(None)).await;
    assert_eq!(probe.source_opens.load(Ordering::SeqCst), 0);
    assert_eq!(probe.source_reads.load(Ordering::SeqCst), 0);
    assert!(probe.writes.lock().is_empty());
    assert_eq!(probe.sink_recovers.load(Ordering::SeqCst), 1);
    assert_eq!(probe.sink_commits.load(Ordering::SeqCst), 1);

    let store = V4Store::new(root.join("manifests/lineage"));
    assert_eq!(
        saved_terminal_sum(&store).manifest_fingerprint,
        manifest.manifest_fingerprint,
    );
    assert!(
        store
            .read_epoch_manifest(Epoch::INITIAL.next().unwrap().as_u64())
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn empty_managed_int64_sum_eof_recovers_opaque_terminal_cut() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let probe = complete_sum_at_eof(root, PagedSourceMode::EmptyEof).await;
    assert!(probe.writes.lock().is_empty());

    let store = V4Store::new(root.join("manifests/lineage"));
    let terminal = saved_terminal_sum(&store);
    assert!(terminal.sources["events"].cursor.is_none());
    assert!(matches!(
        terminal.operators[NODE],
        OperatorV4::Opaque { .. }
    ));
    assert_terminal_sum_recovery(root, &terminal).await;
}

#[tokio::test]
async fn populated_managed_int64_sum_eof_recovers_native_table_without_redelivery() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let probe = complete_sum_at_eof(root, PagedSourceMode::PopulatedEof).await;
    assert_grouped_output(&probe);

    let mut store = V4Store::new(root.join("manifests/lineage"));
    let terminal = saved_terminal_sum(&store);
    assert_eq!(
        terminal.sources["events"].cursor.as_ref().unwrap().order,
        "0000000000000001",
    );
    let pages = sum_pages(&mut store, terminal.epoch());
    assert!(!page_bytes(&mut store, &pages["group-state"]).is_empty());
    assert_terminal_sum_recovery(root, &terminal).await;
}

async fn write_opaque_sum_cut(seed: &Path, legacy: &Path) -> Epoch {
    use crate::state::v4::{
        V4InflightBudget, V4OpaqueAdapter, compact_sql::load_compact_sql_pages,
        manifest_fingerprint,
    };

    let probe = Arc::new(Probe::default());
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(
            paged_sum_spec(&probe, PagedSourceMode::HoldOpen(None)).await,
            checkpoint(seed),
        )
        .await
        .unwrap();
    sum_output(&probe, 1).await;
    assert_grouped_output(&probe);
    let epoch = take_cut(&job).await;
    assert_eq!(epoch, Epoch::INITIAL);
    assert_eq!(job.cancel().await.state, ContinuousJobState::Cancelled);
    drop(job);
    runner.shutdown().await.unwrap();

    let mut seed_store = V4Store::new(seed.join("manifests/lineage"));
    let mut manifest = seed_store
        .read_epoch_manifest(epoch.as_u64())
        .unwrap()
        .unwrap();
    assert!(manifest.sources["events"].history.is_none());
    assert!(manifest.sinks["sink"].blocks.is_empty());
    let budget =
        V4InflightBudget::new(StreamRuntimeConfig::default().checkpoint_inflight_max_bytes);
    let (snapshot, layout) =
        load_compact_sql_pages(&mut seed_store, &manifest, NODE, &budget).unwrap();
    assert_eq!(layout.frame_count, 0);
    assert_eq!(
        snapshot.inline_metadata["state_layout"],
        serde_json::json!(3)
    );

    let mut legacy_store = V4Store::new(legacy.join("manifests/lineage"));
    let (mut opaque, _) = V4OpaqueAdapter::from_snapshot(NODE, &snapshot)
        .persist(&mut legacy_store, epoch.as_u64())
        .await
        .unwrap();
    let OperatorV4::Opaque {
        progress,
        output_frontier,
        ..
    } = &mut opaque
    else {
        panic!("legacy adapter must write an opaque operator entry");
    };
    let native = &manifest.operators[NODE];
    *progress = native.progress().clone();
    *output_frontier = native.output_frontier();
    manifest.operators.insert(NODE.into(), opaque);
    manifest.manifest_fingerprint = manifest_fingerprint(&manifest).unwrap();
    legacy_store.publish_manifest(&manifest).unwrap();
    epoch
}

#[tokio::test]
async fn managed_int64_sum_restores_opaque_cut_then_publishes_all_native_pages() {
    use crate::state::v4::{V4InflightBudget, compact_sql::load_compact_sql_pages};

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("legacy");
    let previous = write_opaque_sum_cut(&directory.path().join("seed"), &root).await;

    let probe = Arc::new(Probe::default());
    let (updates, input) = mpsc::channel(1);
    let mut runner = ContinuousRunner::new();
    let job = runner
        .start_checkpointed(
            paged_sum_spec(&probe, PagedSourceMode::HoldOpen(Some(input))).await,
            checkpoint(&root),
        )
        .await
        .unwrap();
    updates.send(sum_update(7, 11)).await.unwrap();
    assert_eq!(
        sum_output(&probe, 1).await,
        BTreeMap::from([(2, Some(9)), (3, Some(-3)), (5, None), (7, Some(21))]),
    );
    let epoch = take_cut(&job).await;
    assert_eq!(epoch, previous.next().unwrap());
    assert_eq!(job.cancel().await.state, ContinuousJobState::Cancelled);
    drop(job);
    runner.shutdown().await.unwrap();

    let mut store = V4Store::new(root.join("manifests/lineage"));
    let manifest = store.read_epoch_manifest(epoch.as_u64()).unwrap().unwrap();
    let source = &manifest.sources["events"];
    assert!(!source.ended);
    assert_eq!(source.cursor.as_ref().unwrap().order, "0000000000000002");
    let budget =
        V4InflightBudget::new(StreamRuntimeConfig::default().checkpoint_inflight_max_bytes);
    let (_, layout) = load_compact_sql_pages(&mut store, &manifest, NODE, &budget).unwrap();
    assert_eq!(layout.frame_count, 1);
    let pages = sum_pages(&mut store, epoch);
    assert!(pages.values().all(|page| page.epoch == epoch.as_u64()));
}
