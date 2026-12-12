use std::{collections::BTreeMap, path::Path, time::Duration};

use async_trait::async_trait;
use calc_flow::{
    Batch, Cursor, JobState, ManagedCheckpointRuntime, ProjectSpec, ProviderRegistry, Result,
    SinkBinding, SourceBinding, SourceBoundedness, SourceCapabilities, SourceEvent,
    StreamRequirements, StreamSink, StreamSource, StreamingRunner, UdfRegistrySnapshot,
    WatermarkPolicy, compile_stream_project_graph,
};
use serde_json::json;
use tokio::sync::mpsc;

use super::{binding, fixture, ids, source};

struct GatedSource {
    inner: Box<dyn StreamSource>,
    hold_after: Option<usize>,
    emitted: usize,
}

#[async_trait]
impl StreamSource for GatedSource {
    fn boundedness(&self) -> SourceBoundedness {
        self.inner.boundedness()
    }

    fn capabilities(&self) -> SourceCapabilities {
        self.inner.capabilities()
    }

    async fn open(&mut self, cursor: Option<Cursor>) -> Result<()> {
        self.inner.open(cursor).await
    }

    async fn next(&mut self) -> Result<Option<SourceEvent>> {
        if self.hold_after == Some(self.emitted) {
            return std::future::pending().await;
        }
        let event = self.inner.next().await?;
        self.emitted += usize::from(event.is_some());
        Ok(event)
    }

    async fn close(&mut self) -> Result<()> {
        self.inner.close().await
    }
}

struct Collect(mpsc::UnboundedSender<Batch>);

#[async_trait]
impl StreamSink for Collect {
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

fn runner(
    root: &Path,
    source: Box<dyn StreamSource>,
    hold_after: Option<usize>,
) -> (StreamingRunner, mpsc::UnboundedReceiver<Batch>) {
    let project: ProjectSpec = serde_json::from_value(json!({
        "format_version": 3,
        "id": "s3-managed-cursor",
        "name": "s3-managed-cursor",
        "runtime": {"mode": "stream", "options": {}},
        "graph": {
            "name": "s3-managed-cursor",
            "nodes": [{
                "id": "ids",
                "operator": {"kind": "expression", "select": ["id"]},
            }],
        },
    }))
    .unwrap();
    let plan = compile_stream_project_graph(
        &project,
        &ProviderRegistry::default(),
        &UdfRegistrySnapshot::default(),
        &StreamRequirements::default(),
    )
    .unwrap();
    let (sender, receiver) = mpsc::unbounded_channel();
    let input = SourceBinding::new(GatedSource {
        inner: source,
        hold_after,
        emitted: 0,
    })
    .with_watermark_policy(WatermarkPolicy::Disabled { idle_timeout: None });
    let output = SinkBinding::ordinary("capture", Collect(sender)).unwrap();
    let runner = StreamingRunner::new(
        plan,
        BTreeMap::from([("input".into(), input)]),
        BTreeMap::from([("output".into(), vec![output])]),
        ManagedCheckpointRuntime::new(root).unwrap(),
    )
    .unwrap();
    (runner, receiver)
}

#[tokio::test]
async fn test_managed_checkpoint_restores_only_the_uncommitted_s3_suffix() {
    let Some(fixture) = fixture() else {
        return;
    };
    let binding = binding(&fixture, "version_id");
    tokio::time::timeout(Duration::from_secs(20), async {
        let root = tempfile::tempdir().unwrap();
        let (initial, mut prefix) = runner(root.path(), source(&binding).await, Some(1));
        let initial = initial.start().await.unwrap();
        assert_eq!(ids(&prefix.recv().await.unwrap()), [0, 1]);
        assert!(initial.trigger_checkpoint().await.is_ok());
        initial.cancel().await;

        let (resumed, mut suffix) = runner(root.path(), source(&binding).await, None);
        let resumed = resumed.start().await.unwrap();
        assert_eq!(resumed.wait().await.state, JobState::Completed);
        let mut rows = Vec::new();
        while let Ok(batch) = suffix.try_recv() {
            rows.extend(ids(&batch));
        }
        assert_eq!(rows, [2, 3, 4, 5, 6, 7]);
    })
    .await
    .unwrap();
}
