use std::sync::atomic::{AtomicU64, Ordering};

use datafusion::arrow::{
    array::{ArrayRef, Float64Array, UInt64Array},
    compute::concat_batches,
};

use super::*;
use crate::{
    BatchMetadata, CancellationToken, DataFusionConfig, DataFusionRuntime, JsonMap,
    StreamJobContext,
    expression::parse_select_query,
    runtime::streaming::{
        TaskId,
        morsel_pool::{JobMorselOwner, MorselTestHooks},
    },
};

fn input(rows: u32) -> Batch {
    let sequence = UInt64Array::from_iter_values((0..rows).map(u64::from));
    let price = Float64Array::from_iter_values((0..rows).map(|i| f64::from(i % 13)));
    let record = RecordBatch::try_from_iter([
        ("sequence", Arc::new(sequence) as ArrayRef),
        ("price", Arc::new(price) as ArrayRef),
    ])
    .unwrap();
    Batch::table(vec![record], BatchMetadata::default()).unwrap()
}

async fn compile(batch: &Batch, condition: &str) -> Arc<CompiledExpression> {
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let query = parse_select_query(&format!(
        "SELECT sequence, price AS value FROM input WHERE {condition}"
    ))
    .unwrap();
    runtime
        .compile_stream_expression(
            &query,
            batch.table_payload().unwrap().schema().clone(),
            "quotes",
        )
        .await
        .unwrap()
        .unwrap()
}

fn managed_job(owner: &JobMorselOwner) -> StreamJobContext {
    StreamJobContext::new(7, "filter", JsonMap::new(), None, CancellationToken::new())
        .with_morsel_owner(owner.clone())
}

fn table(batch: &Batch) -> RecordBatch {
    let table = batch.table_payload().unwrap();
    concat_batches(table.schema(), table.batches()).unwrap()
}

#[tokio::test]
async fn test_single_worker_masked_filter_bounds_columns_and_keeps_the_tail() {
    let owner = JobMorselOwner::new(7, 4, Arc::default());
    let job = managed_job(&owner);
    let managed =
        StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
    let serial = StreamOperatorContext::new(&job, "quotes", None);
    let batch = input(262_149);
    let program = compile(&batch, "sequence % 4 = 0").await;
    let expected = program.evaluate(&batch, "quotes", &serial).await.unwrap();
    let output = program.evaluate(&batch, "quotes", &managed).await.unwrap();
    assert_eq!(output.metadata(), batch.metadata());
    assert_eq!(table(&output), table(&expected));
    assert_eq!(output.num_rows(), 65_538);
    for record in output.table_payload().unwrap().batches() {
        assert!(record.num_rows() <= 8192);
    }
    assert_eq!(owner.started_workers(), 0);
    owner.close_and_drain().await.unwrap();
}

#[tokio::test]
async fn test_single_worker_filter_checks_irregular_rows_between_regular_ends() {
    let owner = JobMorselOwner::new(7, 4, Arc::default());
    let job = managed_job(&owner);
    let context =
        StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
    let rows = 262_147_u32;
    let values = UInt64Array::from_iter_values((0..rows).map(|i| match i {
        32_768..65_536 => 1,
        65_536..98_304 => 0,
        _ => u64::from(i),
    }));
    let prices = Float64Array::from_iter_values((0..rows).map(f64::from));
    let record = RecordBatch::try_from_iter([
        ("sequence", Arc::new(values) as ArrayRef),
        ("price", Arc::new(prices) as ArrayRef),
    ])
    .unwrap();
    let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();
    let program = compile(&batch, "sequence % 4 = 1").await;
    let expected = program
        .evaluate(
            &batch,
            "quotes",
            &StreamOperatorContext::new(&job, "quotes", None),
        )
        .await
        .unwrap();
    let output = program.evaluate(&batch, "quotes", &context).await.unwrap();
    assert_eq!(table(&output), table(&expected));
    owner.close_and_drain().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn large_managed_filter_uses_bounded_workers_and_returns_ordered_rows() {
    let launches = Arc::new(AtomicU64::default());
    let owner = JobMorselOwner::new(7, 8, Arc::clone(&launches));
    let job = managed_job(&owner);
    let serial = StreamOperatorContext::new(&job, "quotes", None);
    let managed =
        StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
    let batch = input(1_048_577);
    for condition in [
        "price < 3.0",
        "sequence % 4 = 0",
        "price > 15.0",
        "sequence % 65536 = 0",
    ] {
        let program = compile(&batch, condition).await;
        let before = launches.load(Ordering::SeqCst);
        let expected = program.evaluate(&batch, "quotes", &serial).await.unwrap();
        assert_eq!(launches.load(Ordering::SeqCst), before);
        let output = program.evaluate(&batch, "quotes", &managed).await.unwrap();
        assert_eq!(table(&output), table(&expected));
        assert_eq!(output.metadata(), batch.metadata());
        assert_eq!(launches.load(Ordering::SeqCst) - before, 8, "{condition}");
    }
    assert_eq!(owner.started_workers(), 4);
    let _client = owner.client().unwrap();
    assert_eq!(owner.started_workers(), 8);
    owner.close_and_drain().await.unwrap();
    assert_eq!(owner.active_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn matching_prefix_preserves_whole_batch_sharing_and_checks_the_tail() {
    let owner = JobMorselOwner::new(7, 4, Arc::default());
    let job = managed_job(&owner);
    let context =
        StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
    let batch = input(262_144);
    let source = &batch.table_payload().unwrap().batches()[0];
    let serial = StreamOperatorContext::new(&job, "quotes", None);
    for (condition, rows) in [("price < 15.0", 262_144), ("sequence < 1024", 1024)] {
        let program = compile(&batch, condition).await;
        let output = program.evaluate(&batch, "quotes", &context).await.unwrap();
        let expected = program.evaluate(&batch, "quotes", &serial).await.unwrap();
        assert_eq!(table(&output), table(&expected));
        assert_eq!(output.num_rows(), rows);
        if rows == batch.num_rows() {
            let records = output.table_payload().unwrap().batches();
            assert_eq!(records.len(), 1);
            for (out, input) in records[0].columns().iter().zip(source.columns()) {
                assert!(Arc::ptr_eq(out, input));
            }
        }
    }
    assert_eq!(owner.started_workers(), 0);
    owner.close_and_drain().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slow_first_block_bounds_submissions_and_reorders_completed_results() {
    use std::{
        sync::{Mutex, mpsc},
        time::Duration,
    };
    let launches = Arc::new(AtomicU64::default());
    let mut owner = JobMorselOwner::new(7, 4, Arc::clone(&launches));
    let budget = 4 * (65_536 * 32 + 8192 + 4096);
    owner.cap_bytes_before_start(budget);
    let (release, wait) = mpsc::channel();
    let wait = Mutex::new(wait);
    let (finished, mut completed) = tokio::sync::mpsc::unbounded_channel();
    owner.set_hooks(MorselTestHooks {
        before_run: Some(Arc::new(move |i| {
            if i == 0 {
                wait.lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap();
            }
        })),
        after_run: Some(Arc::new(move |i| {
            if (1..4).contains(&i) {
                finished.send(i).unwrap();
            }
        })),
        ..MorselTestHooks::default()
    });
    let job = managed_job(&owner);
    let context =
        StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
    let batch = input(524_289);
    let program = compile(&batch, "price < 3.0").await;
    let expected = program
        .evaluate(
            &batch,
            "quotes",
            &StreamOperatorContext::new(&job, "quotes", None),
        )
        .await
        .unwrap();
    let control = async {
        for _ in 0..3 {
            tokio::time::timeout(Duration::from_secs(5), completed.recv())
                .await
                .unwrap()
                .unwrap();
        }
        assert_eq!(launches.load(Ordering::SeqCst), 4);
        assert!((1..=budget).contains(&owner.active_bytes()));
        release.send(()).unwrap();
    };
    let (result, ()) = tokio::join!(program.evaluate(&batch, "quotes", &context), control);
    assert_eq!(table(&result.unwrap()), table(&expected));
    assert_eq!(launches.load(Ordering::SeqCst), 9);
    owner.close_and_drain().await.unwrap();
    assert_eq!(owner.active_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn later_worker_panic_is_reported_while_first_block_is_pending() {
    use std::{
        sync::{Mutex, mpsc},
        time::Duration,
    };
    let owner = JobMorselOwner::new(7, 2, Arc::default());
    let (release, gate) = mpsc::channel();
    let (started, ready) = mpsc::channel();
    let gate = Mutex::new(gate);
    let ready = Mutex::new(ready);
    owner.set_hooks(MorselTestHooks {
        before_run: Some(Arc::new(move |index| match index {
            0 => {
                started.send(()).unwrap();
                let _ = gate.lock().unwrap().recv_timeout(Duration::from_secs(10));
            }
            1 => {
                ready
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap();
                panic!("injected filter worker panic {}", "x".repeat(1024));
            }
            _ => {}
        })),
        ..MorselTestHooks::default()
    });
    let job = managed_job(&owner);
    let context =
        StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
    let batch = input(262_144);
    let program = compile(&batch, "price < 3.0").await;
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        program.evaluate(&batch, "quotes", &context),
    )
    .await;
    release.send(()).unwrap();
    owner.close_and_drain().await.unwrap();
    assert!(matches!(
        result.unwrap(),
        Err(crate::CalcFlowError::TaskPanicked { task_id: 1, message })
            if message.starts_with("injected filter worker panic") && message.len() <= 1024
    ));
    assert!(owner.drain_failures().await.is_empty());
    assert_eq!(owner.active_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_discards_partial_output_and_refunds_tickets() {
    let owner = JobMorselOwner::new(7, 2, Arc::default());
    let job = managed_job(&owner);
    let token = job.cancellation().clone();
    owner.set_hooks(MorselTestHooks {
        before_run: Some(Arc::new(move |i| {
            if i == 3 {
                token.cancel();
            }
        })),
        ..MorselTestHooks::default()
    });
    let context =
        StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
    let batch = input(524_289);
    let program = compile(&batch, "price < 3.0").await;
    let result = program.evaluate(&batch, "quotes", &context).await;
    assert!(matches!(
        result,
        Err(crate::CalcFlowError::Cancelled { .. })
    ));
    owner.close_and_drain().await.unwrap();
    assert!(owner.drain_failures().await.is_empty());
    assert_eq!(owner.active_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn small_batches_budget_limits_and_computed_predicates_stay_serial() {
    let launches = Arc::new(AtomicU64::default());
    let mut owner = JobMorselOwner::new(7, 4, Arc::clone(&launches));
    let large = input(262_144);
    let program = compile(&large, "price < 3.0").await;
    {
        let job = managed_job(&owner);
        let context =
            StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
        program
            .evaluate(&input(262_143), "quotes", &context)
            .await
            .unwrap();
        let computed = compile(&large, "abs(price) < 8.0").await;
        computed.evaluate(&large, "quotes", &context).await.unwrap();
        owner.set_worker_limit_for_test(1);
        program.evaluate(&large, "quotes", &context).await.unwrap();
    }
    owner.set_worker_limit_for_test(4);
    owner.cap_bytes_before_start(1024);
    let job = managed_job(&owner);
    let context =
        StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
    program.evaluate(&large, "quotes", &context).await.unwrap();
    assert_eq!(launches.load(Ordering::SeqCst), 0);
    owner.close_and_drain().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn single_block_budget_still_completes_an_ordered_group() {
    let launches = Arc::new(AtomicU64::default());
    let mut owner = JobMorselOwner::new(7, 4, Arc::clone(&launches));
    owner.cap_bytes_before_start(65_536 * 32 + 8192 + 4096);
    let job = managed_job(&owner);
    let context =
        StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
    let batch = input(262_145);
    let program = compile(&batch, "sequence % 4 = 0").await;
    let expected = program
        .evaluate(
            &batch,
            "quotes",
            &StreamOperatorContext::new(&job, "quotes", None),
        )
        .await
        .unwrap();
    let output = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        program.evaluate(&batch, "quotes", &context),
    )
    .await
    .expect("a group must not wait for more than the pool budget")
    .unwrap();
    assert_eq!(table(&output), table(&expected));
    assert_eq!(launches.load(Ordering::SeqCst), 5);
    owner.close_and_drain().await.unwrap();
    assert_eq!(owner.active_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn managed_filter_holds_no_live_output_in_its_idle_buffers() {
    let owner = JobMorselOwner::new(7, 4, Arc::default());
    let job = managed_job(&owner);
    let context =
        StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
    let batch = input(262_144);
    let program = compile(&batch, "sequence % 4 = 0").await;
    let first = program.evaluate(&batch, "quotes", &context).await.unwrap();
    let buffers = owner.filter_buffers().unwrap();
    assert_eq!(buffers.idle_bytes(), 0);
    let held = first.table_payload().unwrap().batches()[0]
        .column(0)
        .slice(1, 2);
    drop(first);
    assert_eq!(buffers.idle_bytes(), 7 * 16_384 * 8);
    let second = program.evaluate(&batch, "quotes", &context).await.unwrap();
    assert_eq!(buffers.idle_bytes(), 0);
    assert_eq!(second.num_rows(), 65_536);
    drop(buffers);
    owner.close_and_drain().await.unwrap();
    assert!(owner.filter_buffers().is_none());
    assert_eq!(
        held.as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .values()
            .as_ref(),
        &[4, 8]
    );
    assert_eq!(table(&second).num_rows(), 65_536);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn regular_filter_reserves_output_before_the_workers_run() {
    use std::sync::atomic::AtomicUsize;

    let owner = JobMorselOwner::new(7, 4, Arc::default());
    let job = managed_job(&owner);
    let context =
        StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
    let buffers = owner.filter_buffers().unwrap();
    let reserved = Arc::new(AtomicUsize::default());
    let seen = Arc::clone(&reserved);
    owner.set_hooks(MorselTestHooks {
        before_run: Some(Arc::new(move |_| {
            seen.fetch_max(buffers.idle_bytes(), Ordering::Relaxed);
        })),
        ..MorselTestHooks::default()
    });
    let batch = input(300_001);
    let program = compile(&batch, "sequence % 4 = 1").await;
    let result = program.evaluate(&batch, "quotes", &context).await.unwrap();
    assert_eq!(result.num_rows(), 75_000);
    assert_eq!(reserved.load(Ordering::Relaxed), 75_000 * 16);
    assert_eq!(owner.filter_buffers().unwrap().idle_bytes(), 0);
    owner.close_and_drain().await.unwrap();
}

#[test]
fn managed_filter_shares_the_node_name_across_blocks() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    let owner = JobMorselOwner::new(7, 4, Arc::default());
    let job = managed_job(&owner);
    let batch = input(262_144);
    let program = runtime.block_on(compile(&batch, "sequence % 4 = 0"));
    let filter = |name: &str| {
        let context =
            StreamOperatorContext::new(&job, name, None).with_task_id(Some(TaskId::new(1)));
        runtime
            .block_on(program.evaluate(&batch, name, &context))
            .unwrap()
    };
    let expected = filter("quotes");
    // Both measurements must start with the same idle output capacity.
    drop(filter("quotes"));
    // Amplify per-ticket copies without depending on the sizes of runtime
    // bookkeeping structures. Measure only the operator's calling thread.
    let long_name = "q".repeat(16_384);
    let short = allocation_counter::measure(|| drop(filter("quotes")));
    let mut output = None;
    let long = allocation_counter::measure(|| output = Some(filter(&long_name)));
    assert_eq!(table(&output.unwrap()), table(&expected));
    runtime.block_on(owner.close_and_drain()).unwrap();
    let extra = long.bytes_total.saturating_sub(short.bytes_total);
    eprintln!("filter submission short {short:?}, long {long:?}");
    assert!(extra < 2 * long_name.len() as u64, "{extra} extra bytes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filter_deadline_during_execution_retains_the_name_for_a_late_failure() {
    use std::{
        sync::{Mutex, mpsc},
        time::Duration,
    };

    let owner = JobMorselOwner::new(7, 2, Arc::default());
    let started = Arc::new(tokio::sync::Notify::new());
    let ready = Arc::clone(&started);
    let (release, gate) = mpsc::channel();
    let gate = Mutex::new(gate);
    owner.set_hooks(MorselTestHooks {
        before_run: Some(Arc::new(move |i| {
            if i == 0 {
                ready.notify_one();
                gate.lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap();
                panic!("failure after filter was dropped");
            }
        })),
        ..MorselTestHooks::default()
    });
    let now = chrono::Utc::now();
    let deadline = now + chrono::Duration::hours(1);
    let (clock, current) = tokio::sync::watch::channel(now);
    let job = StreamJobContext::new(
        7,
        "filter",
        JsonMap::new(),
        Some(deadline),
        CancellationToken::new(),
    )
    .with_deadline_clock_for_test(current)
    .with_morsel_owner(owner.clone());
    let batch = input(262_144);
    let program = compile(&batch, "sequence % 4 = 0").await;
    let task = TaskId::new(1);
    {
        let name = String::from("quotes-filter");
        let context = StreamOperatorContext::new(&job, &name, None).with_task_id(Some(task));
        let evaluation = program.evaluate(&batch, &name, &context);
        tokio::pin!(evaluation);
        tokio::select! {
            () = started.notified() => {}
            _ = &mut evaluation => panic!("first block is still held"),
        }
        clock.send(deadline).unwrap();
        let result = tokio::time::timeout(Duration::from_secs(5), evaluation)
            .await
            .unwrap();
        assert!(matches!(
            result,
            Err(crate::CalcFlowError::Cancelled { .. })
        ));
    }
    release.send(()).unwrap();
    owner.close_and_drain().await.unwrap();
    let failures = owner.drain_failures().await;
    assert_eq!(failures.len(), 1);
    assert_eq!(failures[0].task_id, task);
    assert_eq!(failures[0].task_name, "quotes-filter");
    assert!(matches!(
        &failures[0].error,
        crate::CalcFlowError::TaskPanicked { message, .. } if message == "failure after filter was dropped"
    ));
    assert_eq!(owner.active_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn large_managed_scaled_projection_uses_morsel_workers_and_matches_serial() {
    let owner = JobMorselOwner::new(19, 4, Arc::default());
    let job = managed_job(&owner);
    let serial = StreamOperatorContext::new(&job, "quotes", None);
    let managed =
        StreamOperatorContext::new(&job, "quotes", None).with_task_id(Some(TaskId::new(1)));
    let batch = input(262_144);
    let runtime = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
    let query =
        parse_select_query("SELECT sequence, price * 2.0 + 1.0 AS value FROM input").unwrap();
    let program = runtime
        .compile_stream_expression(
            &query,
            batch.table_payload().unwrap().schema().clone(),
            "quotes",
        )
        .await
        .unwrap()
        .unwrap();

    let expected = program.evaluate(&batch, "quotes", &serial).await.unwrap();
    assert_eq!(owner.started_workers(), 0);
    let output = program.evaluate(&batch, "quotes", &managed).await.unwrap();
    assert_eq!(table(&output), table(&expected));
    assert_eq!(output.metadata(), batch.metadata());
    assert!(
        owner.started_workers() >= 2,
        "scaled projection should launch morsel workers, got {}",
        owner.started_workers()
    );
    owner.close_and_drain().await.unwrap();
    assert_eq!(owner.active_bytes(), 0);
}
