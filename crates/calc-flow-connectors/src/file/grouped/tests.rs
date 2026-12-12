use std::future::{Future, poll_fn};
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, mpsc};
use std::task::Poll;
use std::time::Duration;

use arrow::array::Int64Array;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use calc_flow::{JsonMap, StreamSource};
use parquet::arrow::ArrowWriter;
use serde_json::json;
use tokio::sync::oneshot;

use super::super::FileSource;

pub(super) type Gate = (oneshot::Sender<()>, mpsc::Receiver<()>);

pub(super) fn hold(gate: Option<Gate>) {
    if let Some((started, release)) = gate {
        let _ = started.send(());
        let _ = release.recv();
    }
}

fn gate() -> (Gate, oneshot::Receiver<()>, mpsc::Sender<()>) {
    let (started, observing) = oneshot::channel();
    let (release, blocked) = mpsc::channel();
    ((started, blocked), observing, release)
}

fn file_source(path: &Path) -> FileSource {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let rows =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(vec![1, 2]))]).unwrap();
    let file = std::fs::File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
    writer.write(&rows).unwrap();
    writer.close().unwrap();
    let options = JsonMap::from([
        ("path".into(), json!(path)),
        ("format".into(), json!("parquet")),
        ("parquet_row_group_replay".into(), json!(true)),
    ]);
    FileSource::from_options(&options).unwrap()
}

async fn abort_after_worker_starts<T>(
    future: impl Future<Output = calc_flow::Result<T>>,
    started: oneshot::Receiver<()>,
) {
    tokio::pin!(future);
    tokio::select! {
        result = started => result.unwrap(),
        _ = &mut future => panic!("source completed before its worker was released"),
        () = tokio::time::sleep(Duration::from_secs(5)) => panic!("Parquet worker never started"),
    }
}

async fn assert_close_waits(source: &mut FileSource, release: mpsc::Sender<()>) {
    let close = source.close();
    tokio::pin!(close);
    let blocked = poll_fn(|cx| Poll::Ready(Pin::as_mut(&mut close).poll(cx).is_pending())).await;
    release.send(()).unwrap();
    assert!(
        blocked,
        "close returned before the running Parquet worker settled"
    );
    close.await.unwrap();
}

#[tokio::test]
async fn test_close_settles_snapshot_after_open_is_cancelled() {
    let directory = tempfile::tempdir().unwrap();
    let mut source = file_source(&directory.path().join("input.parquet"));
    let (hold, started, release) = gate();
    source.scan.snapshot_gate = Some(hold);

    abort_after_worker_starts(source.open_parquet_groups(None), started).await;
    assert_close_waits(&mut source, release).await;
    source.open(None).await.unwrap();
    assert!(source.next().await.unwrap().is_some());
}

#[tokio::test]
async fn test_close_settles_metadata_read_after_next_is_cancelled() {
    let directory = tempfile::tempdir().unwrap();
    let mut source = file_source(&directory.path().join("input.parquet"));
    source.open(None).await.unwrap();
    let (hold, started, release) = gate();
    source.scan.reader_gate = Some(hold);

    abort_after_worker_starts(source.next(), started).await;
    assert_close_waits(&mut source, release).await;
    source.open(None).await.unwrap();
    assert!(source.next().await.unwrap().is_some());
}
