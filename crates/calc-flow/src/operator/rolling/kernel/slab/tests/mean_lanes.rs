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
                .prepare_managed_slab(&mut managed, &slice, &context)
                .await
                .unwrap();
            expected_launches += lanes;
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
    use crate::runtime::streaming::morsel_pool::MorselTestHooks;
    use futures::FutureExt;
    let (plan, batch) = fixture(262_144);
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
            .prepare_managed_slab(&mut state, &batch, &context)
            .now_or_never();
        drop(held);
        assert!(result.is_none());
        assert!(owner.reserve_numeric(1, 1).is_none());
        assert!(owner.drain_failures().await.is_empty());
        assert!(owner.reserve_numeric(1, 1).is_some());
        assert_eq!(state.canonical_state_for_test(), before);
    }
    assert_eq!(launches.load(Ordering::SeqCst), 4);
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
        .prepare_managed_slab(&mut managed, &batch, &context)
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
async fn busy_owner_keeps_mean_serial() {
    let (plan, batch) = fixture(262_144);
    let launches = Arc::new(AtomicU64::default());
    let owner = JobMorselOwner::new(7, 2, Arc::clone(&launches));
    owner.set_worker_limit_for_test(2);
    let mut state = RollingKernelState::default();
    for checkpointing in [false, true] {
        let job = job(&owner).with_checkpointing(checkpointing);
        let context =
            StreamOperatorContext::new(&job, "r", None).with_task_id(Some(TaskId::new(1)));
        let held = owner.reserve_numeric(1, 1).unwrap();
        plan.prepare_managed_slab(&mut state, &batch, &context)
            .await
            .unwrap()
            .commit(&mut state);
        drop(held);
        assert_eq!(launches.load(Ordering::SeqCst), 0);
    }
    owner.close_and_drain().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn checkpoint_free_job_uses_parallel_mean_lanes_with_rollback() {
    let (plan, batch) = fixture(262_144);
    let launches = Arc::new(AtomicU64::default());
    let owner = JobMorselOwner::new(7, 2, Arc::clone(&launches));
    owner.set_worker_limit_for_test(2);
    let job = job(&owner).with_checkpointing(false);
    let context = StreamOperatorContext::new(&job, "r", None).with_task_id(Some(TaskId::new(1)));
    let mut serial = RollingKernelState::default();
    let mut managed = RollingKernelState::default();
    // Seed slab once so rollback compares against an initialized StateTable snapshot.
    for state in [&mut serial, &mut managed] {
        plan.prepare_slab_ordered_stream(state, &batch.slice(0, 16), "r", None)
            .unwrap()
            .commit(state);
    }
    let before = managed.canonical_state_for_test();
    let mut reference = plan
        .prepare_slab_ordered_stream(&mut serial, &batch, "r", None)
        .unwrap();
    let expected = reference.take_columns();
    reference.commit(&mut serial);

    let mut rolled = plan
        .prepare_managed_slab(&mut managed, &batch, &context)
        .await
        .unwrap();
    assert!(launches.load(Ordering::SeqCst) >= 2);
    rolled.rollback(&mut managed);
    assert_eq!(managed.canonical_state_for_test(), before);

    let mut committed = plan
        .prepare_managed_slab(&mut managed, &batch, &context)
        .await
        .unwrap();
    assert_eq!(committed.take_columns()[0].to_data(), expected[0].to_data());
    committed.commit(&mut managed);
    assert_eq!(
        managed.canonical_state_for_test(),
        serial.canonical_state_for_test()
    );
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
            .prepare_managed_slab(&mut state, &input, &context)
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

async fn assert_family_lanes(plan: &RollingKernelPlan, batch: &RecordBatch, lanes: u64) {
    let launches = Arc::new(AtomicU64::default());
    let owner = JobMorselOwner::new(7, 4, Arc::clone(&launches));
    owner.set_worker_limit_for_test(4);
    let job = job(&owner);
    let context = StreamOperatorContext::new(&job, "r", None).with_task_id(Some(TaskId::new(1)));
    let mut serial = RollingKernelState::default();
    let mut managed = RollingKernelState::default();
    for state in [&mut serial, &mut managed] {
        plan.prepare_slab_ordered_stream(state, &batch.slice(0, 31), "r", None)
            .unwrap()
            .commit(state);
    }
    let mut reference = plan
        .prepare_slab_ordered_stream(&mut serial, batch, "r", None)
        .unwrap();
    let expected = reference.take_columns();
    reference.commit(&mut serial);
    let before = managed.canonical_state_for_test();
    let slab = managed.slab.as_mut().unwrap();
    slab.enable_checkpointing();
    let cut = slab.freeze(1).unwrap();
    for attempt in 1..=2 {
        let mut update = plan
            .prepare_managed_slab(&mut managed, batch, &context)
            .await
            .unwrap();
        assert_eq!(launches.load(Ordering::SeqCst), attempt * lanes);
        let actual = update.take_columns();
        assert_eq!(actual.len(), expected.len());
        for (left, right) in actual.iter().zip(&expected) {
            let bits = |array: &datafusion::arrow::array::ArrayRef| {
                array
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap()
                    .iter()
                    .map(|x| x.map(f64::to_bits))
                    .collect::<Vec<_>>()
            };
            assert!(bits(left) == bits(right));
        }
        if attempt == 1 {
            update.rollback(&mut managed);
            assert_eq!(managed.canonical_state_for_test(), before);
        } else {
            update.commit(&mut managed);
        }
    }
    managed.slab.as_mut().unwrap().abort_freeze(1).unwrap();
    drop(cut);
    let after = RollingKernelPlan::encode_slab_state(&managed).unwrap();
    let reference = RollingKernelPlan::encode_slab_state(&serial).unwrap();
    assert!(after == reference, "encoded rolling states differ");
    let mut restored = plan
        .decode_slab_state(&after, RollingKernelPlan::slab_last_identity(&managed))
        .unwrap();
    // Decoding may normalize the ring head. Compare the next logical readouts.
    let tail = batch.slice(0, 128);
    let mut expected = plan
        .prepare_slab_ordered_stream(&mut serial, &tail, "r", None)
        .unwrap();
    let mut actual = plan
        .prepare_slab_ordered_stream(&mut restored, &tail, "r", None)
        .unwrap();
    for (left, right) in expected.take_columns().iter().zip(actual.take_columns()) {
        assert_eq!(left.to_data(), right.to_data());
    }
    expected.commit(&mut serial);
    actual.commit(&mut restored);
    owner.close_and_drain().await.unwrap();
    assert_eq!(owner.active_bytes(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn periodic_family_numeric_readouts_match_serial_pages() {
    use super::{Statistic, TypedOutputKind};
    let (mut plan, batch) = fixture(262_144);
    for kind in [Statistic::Sum, Statistic::Variance, Statistic::Stddev] {
        plan.groups[0] = TypedGroupPlan::Numeric {
            input_index: 2,
            frame: TypedFrame::Rows(20),
            dispersion: kind != Statistic::Sum,
        };
        plan.outputs[0].kind = TypedOutputKind::Statistic(kind);
        plan.outputs[0].ddof = 1;
        assert_family_lanes(&plan, &batch, 2).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn periodic_family_shared_windows_keep_output_order() {
    use super::{Statistic, TypedOutputKind, TypedOutputPlan};
    let (mut plan, batch) = fixture(524_288);
    plan.groups = [5, 20, 60]
        .map(|window| TypedGroupPlan::Numeric {
            input_index: 2,
            frame: TypedFrame::Rows(window),
            dispersion: window == 20,
        })
        .to_vec();
    let output = plan.outputs[0];
    plan.outputs = [(0, 5), (1, 20), (2, 60), (1, 2)]
        .into_iter()
        .enumerate()
        .map(|(index, (group, min_periods))| TypedOutputPlan {
            group,
            min_periods,
            kind: TypedOutputKind::Statistic(if index == 3 {
                Statistic::Stddev
            } else {
                Statistic::Mean
            }),
            ddof: 1,
            ..output
        })
        .collect();
    assert_family_lanes(&plan, &batch, 4).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn macd_components_keep_serial_dispatch_and_restore_across_frozen_growth() {
    use super::{TypedOutputKind, TypedOutputPlan};
    let (mut plan, mut batch) = fixture(30_000);
    plan.groups = vec![TypedGroupPlan::Macd {
        input_index: 2,
        options: crate::array::indicators::MacdOptions::default(),
    }];
    let output = plan.outputs[0];
    plan.outputs = [2, 0, 1]
        .map(|component| TypedOutputPlan {
            kind: TypedOutputKind::Macd(component),
            ..output
        })
        .to_vec();
    let mut columns = batch.columns().to_vec();
    let keys = (0..3000)
        .map(|index| format!("s{index}"))
        .collect::<Vec<_>>();
    columns[1] = Arc::new(StringArray::from_iter_values(
        keys.iter().cycle().take(30_000),
    ));
    batch = RecordBatch::try_new(batch.schema(), columns.clone()).unwrap();
    assert_family_lanes(&plan, &batch, 0).await;
    columns[1] = Arc::new(StringArray::from_iter_values(
        keys.iter().cycle().take(29_999).chain(keys.iter().take(1)),
    ));
    let skew = RecordBatch::try_new(batch.schema(), columns).unwrap();
    assert_family_lanes(&plan, &skew, 0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn managed_dual_mean_difference_scales_to_eight_lanes_and_matches_serial() {
    use super::super::super::{TypedFloatReadout, TypedFloatReadoutKind, TypedOutputKind};

    let (mut plan, base) = fixture(1_000_000);
    plan.groups = vec![
        TypedGroupPlan::Numeric {
            input_index: 2,
            frame: TypedFrame::Rows(5),
            dispersion: false,
        },
        TypedGroupPlan::Numeric {
            input_index: 2,
            frame: TypedFrame::Rows(20),
            dispersion: false,
        },
    ];
    plan.outputs = vec![super::TypedOutputPlan {
        group: 0,
        kind: TypedOutputKind::Difference {
            left: TypedFloatReadout {
                group: 0,
                kind: TypedFloatReadoutKind::Mean,
                min_periods: 5,
                ddof: 0,
            },
            right: TypedFloatReadout {
                group: 1,
                kind: TypedFloatReadoutKind::Mean,
                min_periods: 20,
                ddof: 0,
            },
        },
        storage: super::OutputStorage::Float64,
        min_periods: 0,
        ddof: 0,
    }];
    let keys = ["k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7"];
    let mut cols = base.columns().to_vec();
    cols[1] = Arc::new(StringArray::from_iter_values(
        keys.into_iter().cycle().take(1_000_000),
    ));
    // Dense finite input on 1M rows to exercise both 8-lane scaling and dense zero-ring path.
    cols[2] = Arc::new(Float64Array::from_iter_values(
        (0..1_000_000_u32).map(|r| 100.0 + f64::from(r % 97) / 8.0),
    ));
    let dense_batch = RecordBatch::try_new(base.schema(), cols).unwrap();

    let launches = Arc::new(AtomicU64::default());
    let owner = JobMorselOwner::new(7, 8, Arc::clone(&launches));
    owner.set_worker_limit_for_test(8);
    let job = job(&owner);
    let context = StreamOperatorContext::new(&job, "r", None).with_task_id(Some(TaskId::new(1)));
    let mut serial = RollingKernelState::default();
    let mut managed = RollingKernelState::default();

    let mut reference = plan
        .prepare_slab_ordered_stream(&mut serial, &dense_batch, "r", None)
        .unwrap();
    let expected = reference.take_columns();
    reference.commit(&mut serial);

    let mut update = plan
        .prepare_managed_slab(&mut managed, &dense_batch, &context)
        .await
        .unwrap();
    assert_eq!(launches.load(Ordering::SeqCst), 8);
    let actual = update.take_columns();
    let actual_arr = actual[0].as_any().downcast_ref::<Float64Array>().unwrap();
    let expected_arr = expected[0].as_any().downcast_ref::<Float64Array>().unwrap();
    assert!(
        actual_arr
            .iter()
            .map(|v| v.map(f64::to_bits))
            .eq(expected_arr.iter().map(|v| v.map(f64::to_bits)))
    );
    update.commit(&mut managed);
    assert_eq!(
        managed.canonical_state_for_test(),
        serial.canonical_state_for_test()
    );
    owner.close_and_drain().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn p9_s31_periodic_slab_admits_non_divisible_width() {
    let (plan, base) = fixture(300_000);
    let keys = ["k0", "k1", "k2", "k3", "k4", "k5"];
    let mut cols = base.columns().to_vec();
    cols[1] = Arc::new(StringArray::from_iter_values(
        keys.into_iter().cycle().take(300_000),
    ));
    let batch = RecordBatch::try_new(base.schema(), cols).unwrap();

    let launches = Arc::new(AtomicU64::default());
    let owner = JobMorselOwner::new(9, 4, Arc::clone(&launches));
    owner.set_worker_limit_for_test(4);
    let job = job(&owner);
    let context = StreamOperatorContext::new(&job, "r", None).with_task_id(Some(TaskId::new(1)));
    let mut serial = RollingKernelState::default();
    let mut managed = RollingKernelState::default();

    let mut reference = plan
        .prepare_slab_ordered_stream(&mut serial, &batch, "r", None)
        .unwrap();
    let expected = reference.take_columns();
    reference.commit(&mut serial);

    let mut update = plan
        .prepare_managed_slab(&mut managed, &batch, &context)
        .await
        .unwrap();
    assert!(
        launches.load(Ordering::SeqCst) >= 2,
        "expected >=2 parallel slab lanes for 300k rows & width=6, got {}",
        launches.load(Ordering::SeqCst)
    );
    let actual = update.take_columns();
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(&expected) {
        assert_eq!(a.as_ref(), e.as_ref());
    }
    update.commit(&mut managed);
    assert_eq!(
        managed.canonical_state_for_test(),
        serial.canonical_state_for_test()
    );
    owner.close_and_drain().await.unwrap();
}

#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "small bounded test fixture indices"
)]
fn p11_s43_chunked_batch(
    schema: &Arc<datafusion::arrow::datatypes::Schema>,
    batch_idx: usize,
) -> crate::Batch {
    use datafusion::arrow::array::{TimestampMicrosecondArray, UInt64Array};

    let width = 64_usize;
    let rows = 320_000_usize;
    let keys: Vec<String> = (0..width).map(|i| format!("S{i:03}")).collect();
    let base_tick = batch_idx * (rows / width);
    let base_seq = (batch_idx * rows) as u64;
    let rec = RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(
                TimestampMicrosecondArray::from_iter_values(
                    (0..rows).map(|r| (base_tick + r / width) as i64 * 1_000_000),
                )
                .with_timezone("UTC"),
            ),
            Arc::new(UInt64Array::from_iter_values(
                (0..rows).map(|r| base_seq + r as u64),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..rows).map(|r| keys[r % width].as_str()),
            )),
            Arc::new(Float64Array::from_iter_values(
                (0..rows).map(|r| 100.0 + ((batch_idx * 17 + r) % 257) as f64 / 8.0),
            )),
        ],
    )
    .unwrap();
    crate::Batch::table(vec![rec], crate::BatchMetadata::default()).unwrap()
}

async fn assert_p11_s43_parallel_chunked(
    spec: crate::RollingSpec,
    batch_count: usize,
    job_id: u64,
    budget: Option<crate::EdgeBudget>,
) {
    use datafusion::arrow::{
        compute::concat_batches,
        datatypes::{DataType, Field, Schema, TimeUnit},
    };

    use crate::{
        EdgeCollector, EventTime, JsonMap, OperatorMetadata, RollingOperator, StreamOperator,
    };

    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "event_time",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            false,
        ),
        Field::new("sequence", DataType::UInt64, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("price", DataType::Float64, false),
    ]));
    let mut serial_op = RollingOperator::new("r", Arc::clone(&schema), spec.clone()).unwrap();
    let mut par_op = RollingOperator::new("r", Arc::clone(&schema), spec).unwrap();
    let launches = Arc::new(AtomicU64::default());
    let owner = JobMorselOwner::new(job_id, 4, Arc::clone(&launches));
    owner.set_worker_limit_for_test(4);
    let par_job = job(&owner);
    let ser_job = StreamJobContext::new(
        job_id + 1,
        "serial-chunk-job",
        JsonMap::new(),
        None,
        CancellationToken::new(),
    );
    let mut par_ctx =
        StreamOperatorContext::new(&par_job, "r", None).with_task_id(Some(TaskId::new(1)));
    let mut ser_ctx = StreamOperatorContext::new(&ser_job, "r", None);
    if let Some(edge_budget) = budget {
        par_ctx = par_ctx.with_output_budget(edge_budget);
        ser_ctx = ser_ctx.with_output_budget(edge_budget);
    }
    let mut par_out = EdgeCollector::new(par_op.output_ports().to_vec());
    let mut ser_out = EdgeCollector::new(serial_op.output_ports().to_vec());
    for batch_idx in 0..batch_count {
        let input = p11_s43_chunked_batch(&schema, batch_idx);
        par_op
            .process_data("input", input.clone(), &par_ctx, &mut par_out)
            .await
            .unwrap();
        serial_op
            .process_data("input", input, &ser_ctx, &mut ser_out)
            .await
            .unwrap();
    }
    let wm = EventTime::from_micros(i64::MAX / 4);
    par_op
        .on_watermark(wm, &par_ctx, &mut par_out)
        .await
        .unwrap();
    serial_op
        .on_watermark(wm, &ser_ctx, &mut ser_out)
        .await
        .unwrap();
    let drain = |out: &mut EdgeCollector| -> Vec<RecordBatch> {
        out.drain("output")
            .into_iter()
            .filter_map(crate::StreamMessage::into_data)
            .flat_map(|b| b.table_payload().unwrap().batches().to_vec())
            .collect()
    };
    let par_records = drain(&mut par_out);
    let ser_records = drain(&mut ser_out);
    let max_rows = par_records
        .iter()
        .map(RecordBatch::num_rows)
        .max()
        .unwrap_or(0);
    assert!(
        max_rows <= 64_000,
        "expected chunked RecordBatches (<= 64_000 rows), got max {max_rows}"
    );
    let par_cat = concat_batches(par_op.output_ports()[0].schema().unwrap(), &par_records).unwrap();
    let ser_cat =
        concat_batches(serial_op.output_ports()[0].schema().unwrap(), &ser_records).unwrap();
    assert_eq!(par_cat, ser_cat);
    owner.close_and_drain().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn p11_s43_managed_slab_parallel_emits_chunked_batches() {
    let spec: crate::RollingSpec = serde_json::from_value(serde_json::json!({
        "configuration_version": 1,
        "state_layout_version": 1,
        "partition_by": ["symbol"],
        "event_time": "event_time",
        "sequence_by": ["sequence"],
        "outputs": [{
            "kind": "mean",
            "primitive_version": 1,
            "input": "price",
            "output": "sma20",
            "frame": {"kind": "rows", "size": 20},
            "min_periods": 20
        }],
        "allowed_lateness_micros": 0,
        "late_policy": {"kind": "error", "scope": "envelope"},
        "value_policy": "stateful_numeric_v1",
    }))
    .unwrap();
    assert_p11_s43_parallel_chunked(spec, 1, 933, None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn p11_s43_ewma_parallel_emits_chunked_batches() {
    let spec: crate::RollingSpec = serde_json::from_value(serde_json::json!({
        "configuration_version": 1,
        "state_layout_version": 2,
        "partition_by": ["symbol"],
        "event_time": "event_time",
        "sequence_by": ["sequence"],
        "outputs": [{
            "kind": "ewma",
            "primitive_version": 1,
            "input": "price",
            "output": "avg_px",
            "span": 20,
            "min_periods": 1
        }],
        "allowed_lateness_micros": 0,
        "late_policy": {"kind": "error", "scope": "envelope"},
        "value_policy": "stateful_numeric_v1",
    }))
    .unwrap();
    let tight = crate::EdgeBudget {
        max_rows: 100_000,
        max_bytes: 64 * 1024 * 1024,
    };
    assert_p11_s43_parallel_chunked(spec, 2, 936, Some(tight)).await;
}
