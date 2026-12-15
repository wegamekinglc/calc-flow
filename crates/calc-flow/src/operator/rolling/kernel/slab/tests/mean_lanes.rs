use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    Arc, Float64Array, RecordBatch, RollingKernelPlan, RollingKernelState, StringArray, TypedFrame,
    TypedGroupPlan, input, plan,
};
use crate::{
    CancellationToken, StreamJobContext,
    operator::StreamOperatorContext,
    runtime::streaming::{TaskId, morsel_pool::JobMorselOwner},
};

fn fixture(rows: i32) -> (RollingKernelPlan, RecordBatch) {
    let mut plan = plan();
    plan.groups = vec![TypedGroupPlan::Numeric {
        input_index: 2,
        frame: TypedFrame::Rows(20),
        dispersion: false,
    }];
    plan.outputs.truncate(1);
    plan.outputs[0].min_periods = 17;
    let times = (0..rows).map(i64::from).collect::<Vec<_>>();
    let values = (0..rows)
        .map(|row| match row % 127 {
            0..=4 => None,
            5 => Some(f64::NAN),
            _ => Some(f64::from(row % 53) / 3.0),
        })
        .collect::<Vec<_>>();
    let batch = input(&times, &values);
    let mut columns = batch.columns().to_vec();
    columns[1] = Arc::new(StringArray::from_iter_values(
        ["é", "a", "c", ""].into_iter().cycle().take(times.len()),
    ));
    (plan, RecordBatch::try_new(batch.schema(), columns).unwrap())
}

fn job(owner: &JobMorselOwner) -> StreamJobContext {
    StreamJobContext::new(
        7,
        "plan",
        crate::JsonMap::new(),
        None,
        CancellationToken::new(),
    )
    .with_morsel_owner(owner.clone())
}

fn wide_fixture(rows: i32, width: usize) -> (RollingKernelPlan, RecordBatch) {
    let (plan, batch) = fixture(rows);
    let keys = (0..width)
        .map(|key| format!("k{key:03}"))
        .collect::<Vec<_>>();
    let mut columns = batch.columns().to_vec();
    columns[1] = Arc::new(StringArray::from_iter_values(
        keys.iter().cycle().take(batch.num_rows()),
    ));
    (plan, RecordBatch::try_new(batch.schema(), columns).unwrap())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mean_merge_batches_full_ticks() {
    use super::super::mean::LANE_APPENDS;

    let launches = Arc::new(AtomicU64::default());
    let owner = JobMorselOwner::new(7, 4, Arc::clone(&launches));
    let job = job(&owner);
    let context = StreamOperatorContext::new(&job, "r", None).with_task_id(Some(TaskId::new(1)));
    let mut started = 0;
    for (workers, width, rows) in [(2, 64, 262_144), (4, 64, 524_288), (4, 24, 524_304)] {
        let (plan, batch) = wide_fixture(rows, width);
        owner.set_worker_limit_for_test(workers);
        let mut serial = RollingKernelState::default();
        let mut managed = RollingKernelState::default();
        let mut reference = plan
            .prepare_slab_ordered_stream(&mut serial, &batch, "r", None)
            .unwrap();
        let expected = reference.take_columns();
        reference.commit(&mut serial);
        LANE_APPENDS.set(0);
        let mut update = plan
            .prepare_managed_slab(&mut managed, &batch, &context, None)
            .await
            .unwrap();
        started += if width == 64 && workers == 4 {
            8
        } else {
            u64::try_from(workers).unwrap()
        };
        assert_eq!(launches.load(Ordering::SeqCst), started);
        assert_eq!(update.take_columns()[0].to_data(), expected[0].to_data());
        update.commit(&mut managed);
        assert_eq!(
            managed.canonical_state_for_test(),
            serial.canonical_state_for_test()
        );
        let appends = if width == 24 {
            (batch.num_rows() / width - 1) * workers
        } else {
            0
        };
        assert_eq!(LANE_APPENDS.get(), appends);
    }
    owner.close_and_drain().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn managed_mean_is_bit_exact_across_freeze_rollback_restore_and_retry() {
    let (plan, batch) = fixture(524_288);
    let launches = Arc::new(AtomicU64::default());
    let owner = JobMorselOwner::new(7, 4, Arc::clone(&launches));
    let job = job(&owner);
    let context = StreamOperatorContext::new(&job, "r", None).with_task_id(Some(TaskId::new(1)));
    let mut serial = RollingKernelState::default();
    let mut managed = RollingKernelState::default();
    let mut expected_launches = 0;
    let mut expected_groups = 0;
    for (cpus, rows, lanes) in [
        (2, 262_144, 2),
        (1, 262_144, 0),
        (4, 262_143, 0),
        (4, 262_145, 0),
        (2, 262_144, 2),
        (4, 524_288, 4),
    ] {
        owner.set_worker_limit_for_test(cpus);
        let slice = batch.slice(0, rows);
        let mut reference = plan
            .prepare_slab_ordered_stream(&mut serial, &slice, "r", None)
            .unwrap();
        let columns = reference.take_columns();
        let expected = columns[0].as_any().downcast_ref::<Float64Array>().unwrap();
        reference.commit(&mut serial);
        let before = managed.canonical_state_for_test();
        let cut = managed.slab.as_mut().map(|table| {
            table.enable_checkpointing();
            table.freeze(1).unwrap()
        });
        for retry in [false, true] {
            let mut update = plan
                .prepare_managed_slab(&mut managed, &slice, &context, None)
                .await
                .unwrap();
            expected_launches += lanes;
            expected_groups += usize::from(lanes > 0);
            assert_eq!(owner.client().unwrap().submitted_groups(), expected_groups);
            assert_eq!(launches.load(Ordering::SeqCst), expected_launches);
            let columns = update.take_columns();
            let actual = columns[0].as_any().downcast_ref::<Float64Array>().unwrap();
            assert!(
                actual
                    .iter()
                    .map(|x| x.map(f64::to_bits))
                    .eq(expected.iter().map(|x| x.map(f64::to_bits)))
            );
            if retry {
                update.commit(&mut managed);
            } else {
                update.rollback(&mut managed);
                assert_eq!(managed.canonical_state_for_test(), before);
            }
        }
        assert_eq!(
            managed.canonical_state_for_test(),
            serial.canonical_state_for_test()
        );
        if cut.is_some() {
            managed.slab.as_mut().unwrap().abort_freeze(1).unwrap();
        }
        drop(cut);
        // Decode normalizes the physical ring head. Compare both raw and
        // persisted state with the same restore boundaries on each side.
        assert_eq!(
            RollingKernelPlan::encode_slab_state(&managed).unwrap(),
            RollingKernelPlan::encode_slab_state(&serial).unwrap(),
        );
        serial = plan
            .decode_slab_state(
                &RollingKernelPlan::encode_slab_state(&serial).unwrap(),
                RollingKernelPlan::slab_last_identity(&serial),
            )
            .unwrap();
        managed = plan
            .decode_slab_state(
                &RollingKernelPlan::encode_slab_state(&managed).unwrap(),
                RollingKernelPlan::slab_last_identity(&managed),
            )
            .unwrap();
    }
    owner.close_and_drain().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_pending_mean_restores_the_first_tick_and_drains_workers() {
    check_pending_drop(fixture(262_144), 2).await;
    check_pending_drop(wide_fixture(524_288, 64), 4).await;
}

async fn check_pending_drop((plan, batch): (RollingKernelPlan, RecordBatch), tasks: u64) {
    use crate::runtime::streaming::morsel_pool::MorselTestHooks;
    use futures::FutureExt;
    let launches = Arc::new(AtomicU64::default());
    let owner = JobMorselOwner::new(7, 2, Arc::clone(&launches));
    owner.set_worker_limit_for_test(2);
    let gate = Arc::new(parking_lot::Mutex::new(()));
    let worker_gate = Arc::clone(&gate);
    owner.set_hooks(MorselTestHooks {
        before_run: Some(Arc::new(move |_| drop(worker_gate.lock()))),
        ..MorselTestHooks::default()
    });
    let job = job(&owner);
    let context = StreamOperatorContext::new(&job, "r", None).with_task_id(Some(TaskId::new(1)));
    let mut state = RollingKernelState::default();
    for warm in [false, true] {
        if warm {
            plan.prepare_slab_ordered_stream(&mut state, &batch.slice(0, 80), "r", None)
                .unwrap()
                .commit(&mut state);
        }
        let before = state.canonical_state_for_test();
        // Poll once while the workers are held outside their first transition.
        // now_or_never drops the pending future before the gate opens.
        let held = gate.lock();
        let result = plan
            .prepare_managed_slab(&mut state, &batch, &context, None)
            .now_or_never();
        drop(held);
        assert!(result.is_none());
        assert!(owner.reserve_numeric(1, 1).is_none());
        assert!(owner.drain_failures().await.is_empty());
        assert!(owner.reserve_numeric(1, 1).is_some());
        assert_eq!(state.canonical_state_for_test(), before);
    }
    assert_eq!(launches.load(Ordering::SeqCst), 2 * tasks);
    owner.close_and_drain().await.unwrap();
    assert_eq!(owner.active_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn insufficient_mean_scratch_keeps_serial_state_and_output() {
    let (plan, batch) = fixture(262_144);
    let launches = Arc::new(AtomicU64::default());
    let mut owner = JobMorselOwner::new(7, 2, Arc::clone(&launches));
    owner.set_worker_limit_for_test(2);
    owner.cap_bytes_before_start(1024);
    let job = job(&owner);
    let context = StreamOperatorContext::new(&job, "r", None).with_task_id(Some(TaskId::new(1)));
    let mut managed = RollingKernelState::default();
    let mut serial = RollingKernelState::default();
    let mut fallback = plan
        .prepare_managed_slab(&mut managed, &batch, &context, None)
        .await
        .unwrap();
    let mut reference = plan
        .prepare_slab_ordered_stream(&mut serial, &batch, "r", None)
        .unwrap();
    assert_eq!(
        fallback.take_columns()[0].to_data(),
        reference.take_columns()[0].to_data()
    );
    fallback.commit(&mut managed);
    reference.commit(&mut serial);
    assert_eq!(
        managed.canonical_state_for_test(),
        serial.canonical_state_for_test()
    );
    assert_eq!(launches.load(Ordering::SeqCst), 0);
    owner.close_and_drain().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn busy_owner_and_checkpoint_free_jobs_keep_mean_serial() {
    let (plan, batch) = fixture(262_144);
    let launches = Arc::new(AtomicU64::default());
    let owner = JobMorselOwner::new(7, 2, Arc::clone(&launches));
    owner.set_worker_limit_for_test(2);
    let mut state = RollingKernelState::default();
    for checkpointing in [false, true] {
        let job = job(&owner).with_checkpointing(checkpointing);
        let context =
            StreamOperatorContext::new(&job, "r", None).with_task_id(Some(TaskId::new(1)));
        let held = checkpointing.then(|| owner.reserve_numeric(1, 1).unwrap());
        plan.prepare_managed_slab(&mut state, &batch, &context, None)
            .await
            .unwrap()
            .commit(&mut state);
        drop(held);
        assert_eq!(launches.load(Ordering::SeqCst), 0);
    }
    owner.close_and_drain().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mean_validity_follows_the_last_null_across_unequal_lanes() {
    use datafusion::arrow::array::Array;

    let (mut plan, batch) = fixture(262_144);
    plan.outputs[0].min_periods = 1;
    let launches = Arc::new(AtomicU64::default());
    let owner = JobMorselOwner::new(7, 2, Arc::clone(&launches));
    owner.set_worker_limit_for_test(2);
    let job = job(&owner);
    let context = StreamOperatorContext::new(&job, "r", None).with_task_id(Some(TaskId::new(1)));
    // Four keys give a two-bit stride. Check an all-valid batch, a null
    // confined to the first tick, and a longer gap in just the second lane.
    for missing in [0, 1, 23] {
        let mut columns = batch.columns().to_vec();
        let values = (0..batch.num_rows())
            .map(|row| (row % 4 != 2 || row / 4 >= missing).then_some(2.0))
            .collect::<Float64Array>();
        columns[2] = Arc::new(values);
        let input = RecordBatch::try_new(batch.schema(), columns).unwrap();
        let mut state = RollingKernelState::default();
        let mut update = plan
            .prepare_managed_slab(&mut state, &input, &context, None)
            .await
            .unwrap();
        let output = update.take_columns();
        let actual = output[0].as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(actual.null_count(), missing);
        assert_eq!(actual.nulls().is_none(), missing == 0);
        assert_eq!(actual.to_data(), input.column(2).to_data());
        update.commit(&mut state);
    }
    assert_eq!(launches.load(Ordering::SeqCst), 6);
    owner.close_and_drain().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn finer_mean_tasks_keep_serial_output_and_respect_the_pool_and_scratch_limits() {
    use crate::state::MeanLane;

    let (plan, batch) = wide_fixture(524_288, 64);
    let original_bytes = MeanLane::scratch_bytes(batch.num_rows(), 64, 20, 4).unwrap();
    for (pool, limit, tasks) in [
        (4, None, 8),
        (2, None, 4),
        (8, None, 4),
        (4, Some(original_bytes), 4),
    ] {
        let launches = Arc::new(AtomicU64::default());
        let mut owner = JobMorselOwner::new(7, pool, Arc::clone(&launches));
        owner.set_worker_limit_for_test(pool);
        if let Some(bytes) = limit {
            owner.cap_bytes_before_start(bytes);
        }
        let job = job(&owner);
        let context =
            StreamOperatorContext::new(&job, "r", None).with_task_id(Some(TaskId::new(1)));
        let mut serial = RollingKernelState::default();
        let mut managed = RollingKernelState::default();
        for i in 1..=2 {
            let mut reference = plan
                .prepare_slab_ordered_stream(&mut serial, &batch, "r", None)
                .unwrap();
            let mut update = plan
                .prepare_managed_slab(&mut managed, &batch, &context, None)
                .await
                .unwrap();
            assert_eq!(
                launches.load(Ordering::SeqCst),
                tasks * i,
                "pool {pool}, limit {limit:?}"
            );
            assert_eq!(
                update.take_columns()[0].to_data(),
                reference.take_columns()[0].to_data()
            );
            update.commit(&mut managed);
            reference.commit(&mut serial);
            assert_eq!(
                managed.canonical_state_for_test(),
                serial.canonical_state_for_test()
            );
        }
        owner.close_and_drain().await.unwrap();
        assert_eq!(owner.active_bytes(), 0);
    }
}
