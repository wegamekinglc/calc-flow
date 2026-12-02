use std::{collections::BTreeMap, path::Path, sync::Arc, time::Duration};

use async_trait::async_trait;
use datafusion::arrow::{
    array::{Array, Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
    datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit},
    record_batch::RecordBatch,
};
use serde_json::json;
use tokio::sync::mpsc;

use crate::{
    Batch, BatchMetadata, CancellationToken, Cursor, EdgeBudget, EdgeCollector, Epoch, EventTime,
    JsonMap, ManagedCheckpointRuntime, NativeWatermarkCapability, OperatorMetadata,
    OperatorStateSnapshot, PipelineBuilder, ReplayPositioning, Result, RollingOperator,
    SinkBinding, SourceBinding, SourceCapabilities, SourceDeliveryCapability, SourceEvent,
    SourceSchema, StreamExecutionPlan, StreamJobContext, StreamOperator, StreamOperatorContext,
    StreamRequirements, StreamSink, StreamSource, StreamingJob, StreamingRunner, UdfRegistry,
    state::v4::{
        OperatorV4, V4OpaqueAdapter, V4Store, manifest_fingerprint,
        native::native_partition_handles,
    },
};

const OPERATOR: &str = "paged_means";
const TEST_TIMEOUT: Duration = Duration::from_secs(5);

struct ScriptedSource {
    events: std::vec::IntoIter<SourceEvent>,
    opens: mpsc::UnboundedSender<Option<Cursor>>,
}

#[async_trait]
impl StreamSource for ScriptedSource {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            replay_positioning: ReplayPositioning::ExactPauseReportAndSeek,
            delivery: SourceDeliveryCapability::Lossless,
            max_batch_rows: 4,
            max_batch_bytes: 1 << 20,
            schema: SourceSchema::Exact(schema()),
            native_watermarks: NativeWatermarkCapability::EmitsNative,
        }
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        self.opens.send(cursor).unwrap();
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        match self.events.next() {
            Some(event) => Ok(Some(event)),
            None => std::future::pending().await,
        }
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

struct ObservedSink(mpsc::UnboundedSender<Batch>);

#[async_trait]
impl StreamSink for ObservedSink {
    async fn open(&mut self) -> Result<()> {
        Ok(())
    }

    async fn write(&mut self, batch: &Batch) -> Result<()> {
        self.0.send(batch.clone()).unwrap();
        Ok(())
    }

    async fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("price", DataType::Float64, false),
    ]))
}

fn rolling() -> RollingOperator {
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
        "outputs": [mean(2, "mean_short"), mean(3, "mean_long")],
    }))
    .unwrap();
    RollingOperator::new("rolling", schema(), spec).unwrap()
}

fn plan() -> StreamExecutionPlan {
    PipelineBuilder::new("rolling-opaque-upgrade")
        .unwrap()
        .add_node(OPERATOR, rolling())
        .unwrap()
        .compile_stream(
            &UdfRegistry::new().snapshot(),
            &StreamRequirements::default(),
        )
        .unwrap()
}

fn initial_batch() -> Batch {
    let record = RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(TimestampMicrosecondArray::from(vec![1, 2, 3, 4]).with_timezone("UTC")),
            Arc::new(StringArray::from(vec!["a"; 4])),
            Arc::new(UInt64Array::from(vec![1, 2, 3, 4])),
            Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0, 4.0])),
        ],
    )
    .unwrap();
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

async fn start(
    root: &Path,
    events: Vec<SourceEvent>,
) -> (
    StreamingJob,
    mpsc::UnboundedReceiver<Option<Cursor>>,
    mpsc::UnboundedReceiver<Batch>,
) {
    let (opened, opens) = mpsc::unbounded_channel();
    let (written, output) = mpsc::unbounded_channel();
    let runner = StreamingRunner::new(
        plan(),
        BTreeMap::from([(
            "input".into(),
            SourceBinding::new(ScriptedSource {
                events: events.into_iter(),
                opens: opened,
            }),
        )]),
        BTreeMap::from([(
            "output".into(),
            vec![SinkBinding::ordinary("sink", ObservedSink(written)).unwrap()],
        )]),
        ManagedCheckpointRuntime::new(root).unwrap(),
    )
    .unwrap();
    (runner.start().await.unwrap(), opens, output)
}

async fn receive<T>(receiver: &mut mpsc::UnboundedReceiver<T>) -> T {
    tokio::time::timeout(TEST_TIMEOUT, receiver.recv())
        .await
        .expect("Runner did not reach the expected observation")
        .expect("observation channel closed")
}

async fn checkpoint(job: &StreamingJob) -> Epoch {
    tokio::time::timeout(TEST_TIMEOUT, job.trigger_checkpoint())
        .await
        .unwrap()
        .unwrap()
}

fn store(root: &Path) -> V4Store {
    V4Store::new(root.join("manifests/lineage"))
}

async fn legacy_snapshot(epoch: Epoch) -> OperatorStateSnapshot {
    let plan = plan();
    let job = StreamJobContext::new(
        1,
        plan.fingerprint(),
        JsonMap::new(),
        None,
        CancellationToken::new(),
    );
    let context = StreamOperatorContext::new(&job, OPERATOR, None);
    let mut rolling = rolling();
    let mut output = EdgeCollector::new(rolling.output_ports().to_vec());
    rolling
        .process_data("input", initial_batch(), &context, &mut output)
        .await
        .unwrap();
    rolling
        .on_watermark(EventTime::from_micros(3), &context, &mut output)
        .await
        .unwrap();

    let snapshot = StreamOperator::checkpoint(&mut rolling, epoch).unwrap();
    assert!(
        snapshot
            .segments
            .keys()
            .any(|id| id.starts_with("pending-"))
    );
    plan.into_runtime_parts(EdgeBudget::default())
        .unwrap()
        .nodes[0]
        .checkpoint_capability
        .encode_snapshot(OPERATOR, snapshot)
        .unwrap()
}

async fn write_legacy_checkpoint(seed_root: &Path, legacy_root: &Path) -> Epoch {
    let (job, mut opens, mut output) = start(
        seed_root,
        vec![
            SourceEvent::Data {
                batch: initial_batch(),
                cursor: Cursor::unbound(vec![4], JsonMap::new()).unwrap(),
            },
            SourceEvent::Watermark(EventTime::from_micros(3)),
        ],
    )
    .await;
    assert!(receive(&mut opens).await.is_none());
    assert_eq!(receive(&mut output).await.num_rows(), 3);
    let epoch = checkpoint(&job).await;
    let outcome = job.cancel().await;
    assert!(outcome.errors.is_empty(), "{outcome:?}");

    // Keep the real Runner's participant identities and cut progress. The
    // Opaque operator entry comes from the direct legacy writer at the same cut.
    let mut manifest = store(seed_root)
        .read_epoch_manifest(epoch.as_u64())
        .unwrap()
        .unwrap();
    let mut store = store(legacy_root);
    let snapshot = legacy_snapshot(epoch).await;
    let (mut opaque, _) = V4OpaqueAdapter::from_snapshot(OPERATOR, &snapshot)
        .persist(&mut store, epoch.as_u64())
        .await
        .unwrap();
    let OperatorV4::Opaque {
        progress,
        output_frontier,
        ..
    } = &mut opaque
    else {
        panic!("the legacy writer must store Opaque operator state");
    };
    let current = &manifest.operators[OPERATOR];
    *progress = current.progress().clone();
    *output_frontier = current.output_frontier();
    manifest.operators.insert(OPERATOR.into(), opaque);
    manifest.manifest_fingerprint = manifest_fingerprint(&manifest).unwrap();
    store.publish_manifest(&manifest).unwrap();
    epoch
}

fn assert_pending_output(batch: &Batch) {
    let table = batch.table_payload().unwrap();
    let [record] = table.batches() else {
        panic!("expected a single output record");
    };
    assert_eq!(record.num_rows(), 1);
    assert_eq!(batch.metadata().sequence(), 1);
    for (name, expected) in [("price", 4.0_f64), ("mean_short", 3.5), ("mean_long", 3.0)] {
        let value = record
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert!(!value.is_null(0));
        assert_eq!(value.value(0).to_bits(), expected.to_bits());
    }
}

#[tokio::test]
async fn rolling_opaque_checkpoint_restores_then_publishes_a_full_native_cut() {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("legacy");
    let old_epoch = write_legacy_checkpoint(&directory.path().join("seed"), &root).await;

    let (job, mut opens, mut output) = start(
        &root,
        vec![SourceEvent::Watermark(EventTime::from_micros(4))],
    )
    .await;
    assert_eq!(receive(&mut opens).await.unwrap().order(), &[4]);
    assert_pending_output(&receive(&mut output).await);
    let epoch = checkpoint(&job).await;
    assert_eq!(epoch, old_epoch.next().unwrap());
    let outcome = job.cancel().await;
    assert!(outcome.errors.is_empty(), "{outcome:?}");

    let mut store = store(&root);
    let manifest = store.read_epoch_manifest(epoch.as_u64()).unwrap().unwrap();
    let [partition] = manifest.operators[OPERATOR].partitions().unwrap() else {
        panic!("expected the complete native group after restoring Opaque state");
    };
    assert_eq!(partition.key_group, 0);
    assert_eq!(partition.root.owner, OPERATOR);
    let handles = native_partition_handles(&mut store, partition, epoch.as_u64()).unwrap();
    assert_eq!(
        handles.len(),
        3,
        "entity metadata, transition counter, and ring"
    );
    assert!(handles.iter().all(|handle| handle.epoch == epoch.as_u64()));
}
