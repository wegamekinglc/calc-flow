#[cfg(test)]
mod tests {
    mod column_gather_tests;
    mod columnar_admission_tests;
    mod columnar_charge_tests;
    mod complete_expiry_tests;
    mod cpu_pipeline_budget_tests;
    mod cpu_pipeline_chunk_tests;
    mod cpu_pipeline_tests;
    mod expiration_heap_tests;
    mod ingress_pack_tests;
    mod lazy_delta_tests;
    mod left_anti;
    mod left_semi;
    mod morsel_tests;
    mod native_terminal;

    use std::{collections::BTreeMap, sync::Arc, time::Duration};

    use datafusion::arrow::{
        array::{
            BinaryArray, DictionaryArray, FixedSizeBinaryArray, Int32Array, Int64Array,
            StringArray, TimestampMicrosecondArray,
        },
        datatypes::{DataType, Field, Int32Type, Schema, TimeUnit},
        record_batch::RecordBatch,
    };

    use super::*;
    use crate::{
        BatchMetadata, CancellationToken, EdgeBudget, EdgeCollector, IngressProgress,
        IngressProgressSnapshot, IngressState, JsonMap, OperatorMetadata, StreamJobContext,
        StreamMessageKind, StreamOperator,
    };

    fn left_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("account_id", DataType::Int64, false),
            Field::new(
                "authorized_at",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("amount", DataType::Int64, true),
        ]))
    }

    fn right_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("account_id", DataType::Int64, false),
            Field::new(
                "paid_at",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("status", DataType::Utf8, true),
        ]))
    }

    fn spec() -> StreamJoinSpec {
        StreamJoinSpec::inner(
            ["account_id"],
            ["account_id"],
            "authorized_at",
            "paid_at",
            JoinTimeBounds::new(Duration::from_mins(5), Duration::from_mins(1)).unwrap(),
            JoinStateLimits::new(100, 1_000_000, 1_000).unwrap(),
        )
        .unwrap()
        .with_prefixes("authorization", "payment")
        .unwrap()
    }

    fn left_batch(times: Vec<i64>) -> Batch {
        left_batch_with_keys(vec![7; times.len()], times)
    }

    fn left_batch_with_keys(keys: Vec<i64>, times: Vec<i64>) -> Batch {
        let rows = times.len();
        Batch::table(
            vec![
                RecordBatch::try_new(
                    left_schema(),
                    vec![
                        Arc::new(Int64Array::from(keys)),
                        Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")),
                        Arc::new(Int64Array::from(vec![42; rows])),
                    ],
                )
                .unwrap(),
            ],
            BatchMetadata::default(),
        )
        .unwrap()
    }

    fn right_batch(times: Vec<i64>) -> Batch {
        let rows = times.len();
        Batch::table(
            vec![
                RecordBatch::try_new(
                    right_schema(),
                    vec![
                        Arc::new(Int64Array::from(vec![7; rows])),
                        Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")),
                        Arc::new(StringArray::from(vec!["paid"; rows])),
                    ],
                )
                .unwrap(),
            ],
            BatchMetadata::default(),
        )
        .unwrap()
    }

    #[test]
    fn inclusive_bound_helper_accepts_both_edges() {
        let bounds =
            JoinTimeBounds::new(Duration::from_micros(10), Duration::from_micros(20)).unwrap();
        assert!(bounds.contains_pair(100, 90));
        assert!(bounds.contains_pair(100, 120));
        assert!(!bounds.contains_pair(100, 89));
        assert!(!bounds.contains_pair(100, 121));
    }

    #[test]
    fn output_frontier_uses_live_idle_and_ended_formulas() {
        let operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let snapshot = |left_state: IngressState,
                        left: Option<i64>,
                        right_state: IngressState,
                        right: Option<i64>| {
            IngressProgressSnapshot::new(BTreeMap::from([
                (
                    "left".into(),
                    IngressProgress::new(left_state, left.map(EventTime::from_micros)),
                ),
                (
                    "right".into(),
                    IngressProgress::new(right_state, right.map(EventTime::from_micros)),
                ),
            ]))
        };
        let micros = |value: Option<EventTime>| value.map(EventTime::as_micros);

        assert_eq!(
            micros(
                operator
                    .output_frontier_candidate(&snapshot(
                        IngressState::Idle,
                        Some(400_000_000),
                        IngressState::Active,
                        Some(100_000_000),
                    ))
                    .unwrap()
            ),
            Some(40_000_000)
        );
        assert_eq!(
            micros(
                operator
                    .output_frontier_candidate(&snapshot(
                        IngressState::Active,
                        Some(400_000_000),
                        IngressState::Ended,
                        Some(100_000_000),
                    ))
                    .unwrap()
            ),
            Some(100_000_000)
        );
        assert_eq!(
            micros(
                operator
                    .output_frontier_candidate(&snapshot(
                        IngressState::Ended,
                        Some(400_000_000),
                        IngressState::Active,
                        Some(100_000_000),
                    ))
                    .unwrap()
            ),
            Some(40_000_000)
        );
        assert_eq!(
            operator
                .output_frontier_candidate(&snapshot(
                    IngressState::Ended,
                    Some(400_000_000),
                    IngressState::Ended,
                    Some(100_000_000),
                ))
                .unwrap(),
            None
        );
        assert_eq!(
            operator
                .output_frontier_candidate(&snapshot(
                    IngressState::Active,
                    None,
                    IngressState::Active,
                    Some(100_000_000),
                ))
                .unwrap(),
            None
        );
    }

    #[tokio::test]
    async fn emits_duplicate_pairs_at_both_inclusive_boundaries() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job = StreamJobContext::new(
            1,
            "fingerprint",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());

        operator
            .process_data("left", left_batch(vec![100, 100]), &context, &mut collector)
            .await
            .unwrap();
        operator
            .process_data(
                "right",
                right_batch(vec![-299_999_900, 60_000_100, 60_000_101]),
                &context,
                &mut collector,
            )
            .await
            .unwrap();

        let outputs = collector.drain("output");
        assert_eq!(outputs.len(), 1);
        assert!(
            outputs
                .iter()
                .all(|message| message.kind() == StreamMessageKind::Data)
        );
        let data = outputs[0].as_data().unwrap();
        assert_eq!(data.metadata().sequence(), 0);
        assert_eq!(data.num_rows(), 4);
        assert_eq!(
            paid_times(data),
            [-299_999_900, -299_999_900, 60_000_100, 60_000_100]
        );
    }

    #[tokio::test]
    async fn production_inner_join_uses_columnar_runs_without_sql_probe() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        operator.enable_run_core();
        let job = StreamJobContext::new(
            1,
            "fingerprint",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let job = job.with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        reset_join_work();
        operator
            .process_data("left", left_batch(vec![100, 100]), &context, &mut collector)
            .await
            .unwrap();
        operator
            .process_data("right", right_batch(vec![100]), &context, &mut collector)
            .await
            .unwrap();
        let core = operator
            .run_core
            .as_ref()
            .expect("columnar production core");
        assert_eq!(core.rows(JoinSide::Left), 2);
        assert_eq!(core.rows(JoinSide::Right), 1);
        assert_eq!(join_work().sql_probe_table_builds, 0);
        assert_eq!(operator.status().emitted_match_rows, 2);
        assert_eq!(
            collector.drain("output")[0].as_data().unwrap().num_rows(),
            2
        );
    }

    #[tokio::test]
    async fn production_interval_large_batch_emits_every_match() {
        let rows = 10_000usize;
        let interval = StreamJoinSpec::inner(
            ["account_id"],
            ["account_id"],
            "authorized_at",
            "paid_at",
            JoinTimeBounds::new(Duration::from_secs(5), Duration::from_secs(5)).unwrap(),
            JoinStateLimits::new(100_000, 1 << 30, 1_000_000).unwrap(),
        )
        .unwrap();
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), interval).unwrap();
        operator.enable_run_core();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        reset_join_work();
        let keys = (0..rows)
            .map(|row| i64::try_from(row % 64).unwrap())
            .collect::<Vec<_>>();
        let times = (0..rows)
            .map(|row| i64::try_from(row / 64).unwrap() * 1_000_000)
            .collect::<Vec<_>>();
        operator
            .process_data(
                "left",
                left_batch_with_keys(keys.clone(), times.clone()),
                &context,
                &mut collector,
            )
            .await
            .unwrap();
        let watermark = i64::try_from((rows / 64 - 1) * 1_000_000 + 1).unwrap();
        operator
            .on_ingress_progress(
                "left",
                &progress_context(
                    &job,
                    (IngressState::Active, Some(watermark)),
                    (IngressState::Active, None),
                ),
            )
            .await
            .unwrap();
        let right = RecordBatch::try_new(
            right_schema(),
            vec![
                Arc::new(Int64Array::from(keys)),
                Arc::new(TimestampMicrosecondArray::from(times).with_timezone("UTC")),
                Arc::new(StringArray::from(vec!["paid"; rows])),
            ],
        )
        .unwrap();
        operator
            .process_data(
                "right",
                Batch::table(vec![right], BatchMetadata::default()).unwrap(),
                &progress_context(
                    &job,
                    (IngressState::Active, Some(watermark)),
                    (IngressState::Active, None),
                ),
                &mut collector,
            )
            .await
            .unwrap();
        let outputs = collector.drain("output");
        let emitted = outputs
            .iter()
            .map(|message| message.as_data().unwrap().num_rows())
            .sum::<usize>();
        assert_eq!(outputs.len(), 3);
        assert_eq!(emitted, 108_080);
        assert_eq!(operator.status().emitted_match_rows, 108_080);
        assert_eq!(join_work().quantum_boundaries, 0);
    }

    #[tokio::test]
    async fn production_checkpoint_restore_continues_run_output() {
        let mut original =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        original.enable_run_core();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut original_output = EdgeCollector::new(original.output_ports().to_vec());
        original
            .process_data(
                "left",
                left_batch(vec![100, 200]),
                &context,
                &mut original_output,
            )
            .await
            .unwrap();
        original.prepare_checkpoint_async(&context).await.unwrap();
        let snapshot = original.checkpoint(Epoch::new(1).unwrap()).unwrap();
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        restored.enable_run_core();
        let mut restored_output = EdgeCollector::new(restored.output_ports().to_vec());
        for (operator, output) in [
            (&mut original, &mut original_output),
            (&mut restored, &mut restored_output),
        ] {
            operator
                .process_data("right", right_batch(vec![100, 200]), &context, output)
                .await
                .unwrap();
        }
        assert_eq!(restored.status().left.retained_rows, 2);
        let expected = original_output.drain("output");
        let actual = restored_output.drain("output");
        assert_eq!(actual.len(), 1);
        assert_eq!(actual[0].as_data().unwrap().metadata().sequence(), 0);
        assert_eq!(
            paid_times(actual[0].as_data().unwrap()),
            paid_times(expected[0].as_data().unwrap())
        );
        assert_eq!(actual[0].as_data().unwrap().num_rows(), 4);
    }

    #[tokio::test]
    async fn production_morsels_reject_the_whole_batch_at_match_limit() {
        let limited = StreamJoinSpec::inner(
            ["account_id"],
            ["account_id"],
            "authorized_at",
            "paid_at",
            JoinTimeBounds::new(Duration::from_mins(5), Duration::from_mins(1)).unwrap(),
            JoinStateLimits::new(10_000, 10_000_000, 1).unwrap(),
        )
        .unwrap();
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), limited).unwrap();
        operator.enable_run_core();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("left", left_batch(vec![100, 100]), &context, &mut collector)
            .await
            .unwrap();
        let error = operator
            .process_data(
                "right",
                right_batch(vec![100; crate::operator::keyed::MORSEL_ROWS + 1]),
                &context,
                &mut collector,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("match limit"));
        assert_eq!(operator.run_core.as_ref().unwrap().rows(JoinSide::Right), 0);
        assert_eq!(operator.state.next_right_row_id, 0);
        assert_eq!(operator.status().match_limit_failures, 1);
        assert!(collector.drain("output").is_empty());
    }

    #[tokio::test]
    async fn production_watermark_evicts_run_prefix_and_metrics() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        operator.enable_run_core();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("left", left_batch(vec![100]), &context, &mut collector)
            .await
            .unwrap();
        operator
            .on_ingress_progress(
                "right",
                &progress_context(
                    &job,
                    (IngressState::Active, Some(100)),
                    (IngressState::Active, Some(60_000_101)),
                ),
            )
            .await
            .unwrap();
        assert_eq!(operator.run_core.as_ref().unwrap().rows(JoinSide::Left), 0);
        assert_eq!(operator.status().left.retained_rows, 0);
        assert_eq!(operator.status().left.retained_bytes, 0);
        assert_eq!(operator.status().left.evicted_rows, 1);
    }

    #[tokio::test]
    async fn production_state_limit_failure_is_atomic() {
        let limited = StreamJoinSpec::inner(
            ["account_id"],
            ["account_id"],
            "authorized_at",
            "paid_at",
            JoinTimeBounds::new(Duration::from_mins(5), Duration::from_mins(1)).unwrap(),
            JoinStateLimits::new(1, 1_000_000, 1_000).unwrap(),
        )
        .unwrap();
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), limited).unwrap();
        operator.enable_run_core();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("left", left_batch(vec![0]), &context, &mut collector)
            .await
            .unwrap();
        let error = operator
            .process_data("left", left_batch(vec![1]), &context, &mut collector)
            .await
            .unwrap_err();
        assert_eq!(
            reason_of(&error),
            Some(crate::StreamingFailureReason::JoinStateLimitExceeded)
        );
        assert_eq!(operator.status().state_limit_failures, 1);
        assert_eq!(operator.status().left.retained_rows, 1);
        assert_eq!(operator.state.next_left_row_id, 1);
        assert!(collector.drain("output").is_empty());
    }

    #[tokio::test]
    async fn production_eviction_metric_overflow_is_atomic() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        operator.enable_run_core();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data(
                "left",
                left_batch(vec![3, 0, 2, 1]),
                &context,
                &mut collector,
            )
            .await
            .unwrap();
        operator.state.metrics.left.evicted_rows = u64::MAX;
        let before = operator.status();
        let fingerprint = operator.run_core.as_ref().unwrap().fingerprint();
        let error = operator
            .on_ingress_progress(
                "right",
                &progress_context(
                    &job,
                    (IngressState::Active, None),
                    (IngressState::Active, Some(60_000_004)),
                ),
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("evicted_rows"));
        assert_eq!(operator.status(), before);
        assert_eq!(
            operator.run_core.as_ref().unwrap().fingerprint(),
            fingerprint
        );
        assert!(collector.drain("output").is_empty());
    }

    fn native_manifest(operator: crate::state::v4::OperatorV4) -> crate::state::v4::V4Manifest {
        let mut manifest = crate::state::v4::V4Manifest::from_bytes(
            include_str!("../../tests/fixtures/checkpoint-v4/manifest-v4.json").as_bytes(),
        )
        .unwrap();
        manifest.operators = BTreeMap::from([("match".into(), operator)]);
        manifest.manifest_fingerprint = crate::state::v4::manifest_fingerprint(&manifest).unwrap();
        manifest
    }

    async fn persist_native_epoch(
        operator: &mut StreamJoinOperator,
        store: &mut crate::state::v4::V4Store,
        epoch: u64,
    ) -> crate::state::v4::V4Manifest {
        let capture = operator
            .native_checkpoint(Epoch::new(epoch).unwrap())
            .unwrap()
            .expect("native capture");
        let entry = crate::state::v4::native::persist_native(
            store,
            "match",
            capture,
            epoch,
            BTreeMap::new(),
            None,
        )
        .await
        .unwrap();
        let mut manifest = native_manifest(entry);
        manifest.epoch = epoch;
        manifest.manifest_fingerprint = crate::state::v4::manifest_fingerprint(&manifest).unwrap();
        store.publish_manifest(&manifest).unwrap();
        manifest
    }

    fn left_packed_slot(
        store: &mut crate::state::v4::V4Store,
        manifest: &crate::state::v4::V4Manifest,
    ) -> Option<u64> {
        let crate::state::v4::OperatorV4::Table { partitions, .. } = &manifest.operators["match"]
        else {
            panic!("expected native partition");
        };
        let crate::state::v4::ObjectPayload::Bytes(bytes) =
            store.read_object(&partitions[0].root).unwrap()
        else {
            panic!("expected partition index bytes");
        };
        let index: Value = serde_json::from_slice(&bytes).unwrap();
        index["pages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["column"] == "left/buckets")
            .map(|entry| entry["page_id"]["slot"].as_u64().unwrap())
    }

    #[tokio::test]
    async fn test_packed_native_index_persists_ten_files_and_restores_exactly() {
        let mut original =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        original.enable_native_checkpoint().unwrap();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut output = EdgeCollector::new(original.output_ports().to_vec());
        let keys = (0..64).collect::<Vec<_>>();
        for (ingress, batch) in [
            ("left", keyed_left_batch(&keys, &[100; 64])),
            ("right", keyed_right_batch(&keys, &[200; 64])),
        ] {
            original
                .process_data(ingress, batch, &context, &mut output)
                .await
                .unwrap();
        }
        assert!(!output.drain("output").is_empty());
        let temp = tempfile::tempdir().unwrap();
        let mut store = crate::state::v4::V4Store::new(temp.path().join("lineage"));
        let first = persist_native_epoch(&mut original, &mut store, 1).await;
        assert_eq!(store.stats().file_syncs, 10);
        let crate::state::v4::OperatorV4::Table { partitions, .. } = &first.operators["match"]
        else {
            panic!("expected native partition");
        };
        let pages =
            crate::state::v4::native::native_partition_handles(&mut store, &partitions[0], 1)
                .unwrap();
        assert_eq!(pages.len(), 9);
        assert!(
            pages
                .iter()
                .all(|page| temp.path().join(&page.relative_path).is_file())
        );
        let snapshot = crate::state::v4::native::load_native(&mut store, &first, "match").unwrap();
        for side in ["left", "right"] {
            assert!(snapshot.segments.contains_key(&format!("{side}/buckets")));
            assert!(
                !snapshot
                    .segments
                    .contains_key(&format!("{side}/expiration"))
            );
        }

        persist_native_epoch(&mut original, &mut store, 2).await;
        assert_eq!(store.stats().file_syncs, 12);
        assert_eq!(store.stats().carried_objects, 8);
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        assert_eq!(
            original.run_core.as_ref().unwrap().fingerprint(),
            restored.run_core.as_ref().unwrap().fingerprint()
        );
        persist_native_epoch(&mut restored, &mut store, 3).await;
        assert_eq!(restored.run_core.as_ref().unwrap().native_change_count(), 8);

        let mut restored_output = EdgeCollector::new(restored.output_ports().to_vec());
        let suffix = keyed_right_batch(&keys[..16], &[300; 16]);
        for (operator, output) in [
            (&mut original, &mut output),
            (&mut restored, &mut restored_output),
        ] {
            operator
                .process_data("right", suffix.clone(), &context, output)
                .await
                .unwrap();
        }
        let expected = output.drain("output");
        let actual = restored_output.drain("output");
        assert_eq!(expected.len(), 1);
        assert_eq!(actual.len(), 1);
        let expected = expected[0].as_data().unwrap();
        let actual = actual[0].as_data().unwrap();
        assert_eq!(expected.num_rows(), 16);
        assert_eq!(
            actual.table_payload().unwrap().batches(),
            expected.table_payload().unwrap().batches()
        );
        assert_eq!(actual.metadata(), expected.metadata());
        assert_eq!(
            original.run_core.as_ref().unwrap().fingerprint(),
            restored.run_core.as_ref().unwrap().fingerprint()
        );
    }

    #[tokio::test]
    async fn test_packed_native_index_replaces_per_key_files_across_transitions() {
        let mut original =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        original.enable_native_checkpoint().unwrap();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut output = EdgeCollector::new(original.output_ports().to_vec());
        original
            .process_data(
                "left",
                keyed_left_batch(
                    &[0, 1, 2, 3, 4, 5, 6],
                    &[0, 1000, 1000, 1000, 1000, 1000, 1000],
                ),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        let temp = tempfile::tempdir().unwrap();
        let mut store = crate::state::v4::V4Store::new(temp.path().join("lineage"));
        let first = persist_native_epoch(&mut original, &mut store, 1).await;
        let old = crate::state::v4::native::load_native(&mut store, &first, "match").unwrap();
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&old).unwrap();
        assert_eq!(
            original.run_core.as_ref().unwrap().fingerprint(),
            restored.run_core.as_ref().unwrap().fingerprint()
        );
        assert!(old.segments.contains_key("left/group-0"));

        original
            .process_data(
                "left",
                keyed_left_batch(&[7], &[1000]),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        let second = persist_native_epoch(&mut original, &mut store, 2).await;
        let packed = crate::state::v4::native::load_native(&mut store, &second, "match").unwrap();
        assert!(packed.segments.contains_key("left/buckets"));
        assert!(
            !packed
                .segments
                .keys()
                .any(|name| name.starts_with("left/group-"))
        );
        let mut mixed = packed.clone();
        mixed
            .segments
            .insert("left/group-0".into(), old.segments["left/group-0"].clone());
        assert!(restored.restore(&mixed).is_err());

        original
            .on_ingress_progress(
                "right",
                &progress_context(
                    &job,
                    (IngressState::Active, None),
                    (IngressState::Active, Some(60_000_001)),
                ),
            )
            .await
            .unwrap();
        let third = persist_native_epoch(&mut original, &mut store, 3).await;
        let sparse = crate::state::v4::native::load_native(&mut store, &third, "match").unwrap();
        assert!(sparse.segments.contains_key("left/buckets"));
        assert!(
            !sparse
                .segments
                .keys()
                .any(|name| name.starts_with("left/group-"))
        );
        restored.restore(&sparse).unwrap();
        assert_eq!(restored.status().left.retained_rows, 7);
        assert_eq!(
            original.run_core.as_ref().unwrap().fingerprint(),
            restored.run_core.as_ref().unwrap().fingerprint()
        );

        original
            .process_data(
                "left",
                keyed_left_batch(&[8], &[2_000]),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        let fourth = persist_native_epoch(&mut original, &mut store, 4).await;
        let fourth_snapshot =
            crate::state::v4::native::load_native(&mut store, &fourth, "match").unwrap();
        assert!(fourth_snapshot.segments.contains_key("left/buckets"));
        assert!(
            !fourth_snapshot
                .segments
                .keys()
                .any(|name| name.starts_with("left/group-"))
        );
    }

    #[tokio::test]
    async fn test_packed_native_index_keeps_its_slot_across_an_empty_side() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        operator.enable_native_checkpoint().unwrap();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        let keys = (0..64).collect::<Vec<_>>();
        operator
            .process_data(
                "left",
                keyed_left_batch(&keys, &[1000; 64]),
                &context,
                &mut output,
            )
            .await
            .unwrap();

        let temp = tempfile::tempdir().unwrap();
        let mut store = crate::state::v4::V4Store::new(temp.path().join("lineage"));
        let first = persist_native_epoch(&mut operator, &mut store, 1).await;
        let slot = left_packed_slot(&mut store, &first).expect("initial packed bucket slot");
        operator
            .on_ingress_progress(
                "right",
                &progress_context(
                    &job,
                    (IngressState::Active, None),
                    (IngressState::Active, Some(60_010_000)),
                ),
            )
            .await
            .unwrap();
        assert_eq!(operator.status().left.retained_rows, 0);
        let empty = persist_native_epoch(&mut operator, &mut store, 2).await;
        assert_eq!(left_packed_slot(&mut store, &empty), Some(slot));
        let snapshot = crate::state::v4::native::load_native(&mut store, &empty, "match").unwrap();
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.status().left.retained_rows, 0);
        let empty_again = persist_native_epoch(&mut restored, &mut store, 3).await;
        assert_eq!(left_packed_slot(&mut store, &empty_again), Some(slot));

        restored
            .process_data(
                "left",
                keyed_left_batch(&keys, &[61_000_000; 64]),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        assert_eq!(restored.status().left.retained_rows, 64);
        let refilled = persist_native_epoch(&mut restored, &mut store, 4).await;
        assert_eq!(left_packed_slot(&mut store, &refilled), Some(slot));
        let snapshot =
            crate::state::v4::native::load_native(&mut store, &refilled, "match").unwrap();
        operator.restore(&snapshot).unwrap();
        assert_eq!(operator.status().left.retained_rows, 64);
        assert_eq!(
            operator.run_core.as_ref().unwrap().fingerprint(),
            restored.run_core.as_ref().unwrap().fingerprint()
        );
    }

    #[tokio::test]
    async fn test_packed_native_index_imports_separate_expiration_at_the_same_slot() {
        let mut legacy =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        legacy.enable_native_checkpoint().unwrap();
        legacy
            .run_core
            .as_mut()
            .unwrap()
            .write_separate_packed_pages_for_test();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut output = EdgeCollector::new(legacy.output_ports().to_vec());
        legacy
            .process_data(
                "left",
                keyed_left_batch(&(0..64).collect::<Vec<_>>(), &[1000; 64]),
                &context,
                &mut output,
            )
            .await
            .unwrap();

        let temp = tempfile::tempdir().unwrap();
        let mut store = crate::state::v4::V4Store::new(temp.path().join("lineage"));
        let first = persist_native_epoch(&mut legacy, &mut store, 1).await;
        let slot = left_packed_slot(&mut store, &first).expect("legacy packed slot");
        let previous = crate::state::v4::native::load_native(&mut store, &first, "match").unwrap();
        let control: Value = serde_json::from_slice(previous.segments["control"].bytes()).unwrap();
        assert_eq!(control["version"], 2);
        assert!(previous.segments.contains_key("left/expiration"));

        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        operator.restore(&previous).unwrap();
        let combined = persist_native_epoch(&mut operator, &mut store, 2).await;
        assert_eq!(left_packed_slot(&mut store, &combined), Some(slot));
        let restored =
            crate::state::v4::native::load_native(&mut store, &combined, "match").unwrap();
        let control: Value = serde_json::from_slice(restored.segments["control"].bytes()).unwrap();
        assert_eq!(control["version"], 3);
        assert!(!restored.segments.contains_key("left/expiration"));
        assert!(restored.segments.contains_key("right/expiration"));
        operator.restore(&restored).unwrap();
        assert_eq!(
            operator.run_core.as_ref().unwrap().fingerprint(),
            legacy.run_core.as_ref().unwrap().fingerprint()
        );

        let mut mixed = restored;
        mixed.segments.insert(
            "left/expiration".into(),
            previous.segments["left/expiration"].clone(),
        );
        assert!(operator.restore(&mixed).is_err());
    }

    #[tokio::test]
    async fn test_packed_native_index_retires_after_exceeding_the_group_limit() {
        let mut join_spec = spec();
        join_spec.limits = JoinStateLimits::new(256, 1_000_000, 1_000).unwrap();
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), join_spec.clone())
                .unwrap();
        operator.enable_native_checkpoint().unwrap();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data(
                "left",
                keyed_left_batch(&(0..8).collect::<Vec<_>>(), &[2_000; 8]),
                &context,
                &mut output,
            )
            .await
            .unwrap();

        let temp = tempfile::tempdir().unwrap();
        let mut store = crate::state::v4::V4Store::new(temp.path().join("lineage"));
        let first = persist_native_epoch(&mut operator, &mut store, 1).await;
        let snapshot = crate::state::v4::native::load_native(&mut store, &first, "match").unwrap();
        assert!(snapshot.segments.contains_key("left/buckets"));

        operator
            .process_data(
                "left",
                keyed_left_batch(&(8..129).collect::<Vec<_>>(), &[1_000; 121]),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        let assert_per_key = |snapshot: &OperatorStateSnapshot, groups| {
            assert!(!snapshot.segments.contains_key("left/buckets"));
            assert_eq!(
                snapshot
                    .segments
                    .keys()
                    .filter(|name| name.starts_with("left/group-"))
                    .count(),
                groups
            );
        };
        let second = persist_native_epoch(&mut operator, &mut store, 2).await;
        let snapshot = crate::state::v4::native::load_native(&mut store, &second, "match").unwrap();
        assert_per_key(&snapshot, 129);

        operator
            .on_ingress_progress(
                "right",
                &progress_context(
                    &job,
                    (IngressState::Active, None),
                    (IngressState::Active, Some(60_001_500)),
                ),
            )
            .await
            .unwrap();
        let third = persist_native_epoch(&mut operator, &mut store, 3).await;
        let snapshot = crate::state::v4::native::load_native(&mut store, &third, "match").unwrap();
        assert_per_key(&snapshot, 8);
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), join_spec).unwrap();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.status().left.retained_rows, 8);
        assert_eq!(
            restored.run_core.as_ref().unwrap().fingerprint(),
            operator.run_core.as_ref().unwrap().fingerprint()
        );
    }

    #[tokio::test]
    async fn test_dropped_row_frontier_commits_only_after_a_successful_retry_and_v4_cut() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        operator.enable_run_core();
        let job = job().with_checkpointing(false);
        let progress = || {
            progress_context(
                &job,
                (IngressState::Active, None),
                (IngressState::Active, Some(100)),
            )
        };
        let mut out = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("left", left_batch(vec![200]), &progress(), &mut out)
            .await
            .unwrap();
        let rows = right_batch(vec![200, 99]);
        let tight = progress().with_output_budget(EdgeBudget::new(1, 1).unwrap());
        let err = operator
            .process_data("right", rows.clone(), &tight, &mut out)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("edge byte budget"), "{err}");
        assert!(out.drain("output").is_empty());
        assert_eq!(operator.state.next_right_row_id, 0);
        assert_eq!(operator.status().right.late_rows, 0);
        operator
            .process_data("right", rows, &progress(), &mut out)
            .await
            .unwrap();
        let messages = out.drain("output");
        assert_eq!(messages.len(), 1);
        let batch = messages[0].as_data().unwrap();
        assert_eq!(batch.metadata().sequence(), 0);
        assert_eq!(batch.num_rows(), 1);
        let tmp = tempfile::tempdir().unwrap();
        let mut store = crate::state::v4::V4Store::new(tmp.path().join("lineage"));
        let cut = persist_native_epoch(&mut operator, &mut store, 1).await;
        let snapshot = crate::state::v4::native::load_native(&mut store, &cut, "match").unwrap();
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.state.next_right_row_id, 2);
        assert_eq!(restored.status().right.late_rows, 1);
        assert_eq!(restored.state.next_output_sequence, 1);
        restored
            .process_data("right", right_batch(vec![199]), &progress(), &mut out)
            .await
            .unwrap();
        assert_eq!(
            out.drain("output")[0]
                .as_data()
                .unwrap()
                .metadata()
                .sequence(),
            1
        );
        assert_eq!(restored.state.next_right_row_id, 3);
    }

    fn assert_native_counts(operator: &StreamJoinOperator, reuse: [usize; 3], changes: usize) {
        assert_eq!(
            operator
                .run_core
                .as_ref()
                .unwrap()
                .native_reuse_and_change_counts(),
            (reuse, changes)
        );
    }

    async fn assert_clean_native_epoch(
        original: &mut StreamJoinOperator,
        store: &mut crate::state::v4::V4Store,
    ) {
        persist_native_epoch(original, store, 3).await;
        assert_eq!(store.stats().carried_objects, 15);
        assert_eq!(
            original.run_core.as_ref().unwrap().native_reuse_counts(),
            [3, 6, 2]
        );
        assert_eq!(original.run_core.as_ref().unwrap().native_change_count(), 0);
        assert_eq!(crate::state::v4::native::materializations(), 1);
    }

    #[tokio::test]
    async fn native_empty_checkpoint_roundtrip_preserves_identity() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        operator.enable_native_checkpoint().unwrap();
        let temporary = tempfile::tempdir().unwrap();
        let mut store = crate::state::v4::V4Store::new(temporary.path().join("lineage"));
        let manifest = persist_native_epoch(&mut operator, &mut store, 1).await;
        manifest.validate_structure().unwrap();
        let snapshot =
            crate::state::v4::native::load_native(&mut store, &manifest, "match").unwrap();
        assert_eq!(snapshot.inline_metadata["layout_version"], 12);
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.status().left.retained_rows, 0);
        assert_eq!(restored.state.last_checkpoint_epoch, Epoch::new(1));
        assert!(
            restored
                .native_checkpoint(Epoch::new(2).unwrap())
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test]
    async fn native_run_checkpoint_restore_continues_bitwise() {
        crate::state::v4::native::reset_materializations();
        let mut original =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        original.enable_run_core();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut original_output = EdgeCollector::new(original.output_ports().to_vec());
        original
            .process_data(
                "left",
                left_batch(vec![100, 200]),
                &context,
                &mut original_output,
            )
            .await
            .unwrap();
        original
            .on_ingress_progress(
                "right",
                &progress_context(
                    &job,
                    (IngressState::Active, None),
                    (IngressState::Active, Some(60_000_150)),
                ),
            )
            .await
            .unwrap();
        let temporary = tempfile::tempdir().unwrap();
        let mut store = crate::state::v4::V4Store::new(temporary.path().join("lineage"));
        let manifest = persist_native_epoch(&mut original, &mut store, 1).await;
        let snapshot =
            crate::state::v4::native::load_native(&mut store, &manifest, "match").unwrap();
        let mut missing = snapshot.clone();
        missing.segments.remove("left/expiration");
        assert_eq!(crate::state::v4::native::materializations(), 1);
        let mut rejected =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        assert!(rejected.restore(&missing).is_err());
        assert_eq!(rejected.state.next_left_row_id, 0);
        let mut counters = snapshot.clone();
        counters
            .inline_metadata
            .insert("next_left_row_id".into(), 99.into());
        let mut rejected =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        assert!(rejected.restore(&counters).is_err());
        assert_eq!(rejected.state.next_left_row_id, 0);
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        restored.enable_run_core();
        assert_eq!(
            original.run_core.as_ref().unwrap().fingerprint(),
            restored.run_core.as_ref().unwrap().fingerprint()
        );
        assert_eq!(
            original.status().left.retained_bytes,
            restored.status().left.retained_bytes
        );
        let mut restored_output = EdgeCollector::new(restored.output_ports().to_vec());
        for (operator, output) in [
            (&mut original, &mut original_output),
            (&mut restored, &mut restored_output),
        ] {
            operator
                .process_data("right", right_batch(vec![200]), &context, output)
                .await
                .unwrap();
        }
        let expected = original_output.drain("output");
        let actual = restored_output.drain("output");
        assert_eq!(actual.len(), 1);
        assert_eq!(actual[0].as_data().unwrap().metadata().sequence(), 0);
        assert_eq!(actual[0].as_data().unwrap().num_rows(), 1);
        assert_eq!(
            paid_times(actual[0].as_data().unwrap()),
            paid_times(expected[0].as_data().unwrap())
        );
        assert_eq!(
            original.run_core.as_ref().unwrap().fingerprint(),
            restored.run_core.as_ref().unwrap().fingerprint()
        );
        let second = persist_native_epoch(&mut original, &mut store, 2).await;
        let second_snapshot =
            crate::state::v4::native::load_native(&mut store, &second, "match").unwrap();
        assert!(second_snapshot.segments.contains_key("left/group-0"));
        assert!(second_snapshot.segments.contains_key("right/group-0"));
        assert!(!second_snapshot.segments.contains_key("left/index"));
        let mut second_restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        second_restored.restore(&second_snapshot).unwrap();
        assert_eq!(
            original.run_core.as_ref().unwrap().fingerprint(),
            second_restored.run_core.as_ref().unwrap().fingerprint()
        );
        assert_eq!(store.stats().carried_objects, 5);
        assert_native_counts(&original, [1, 2, 1], 5);
        assert_eq!(crate::state::v4::native::materializations(), 1);
        assert_clean_native_epoch(&mut original, &mut store).await;
        assert_native_eof_matches(&mut original, &mut restored, &job).await;
    }

    #[tokio::test]
    async fn native_group_capture_rebuilds_only_touched_bucket() {
        let mut original =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        original.enable_run_core();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut output = EdgeCollector::new(original.output_ports().to_vec());
        original
            .process_data(
                "left",
                left_batch_with_keys(vec![7, 8], vec![100, 100]),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        let temporary = tempfile::tempdir().unwrap();
        let mut store = crate::state::v4::V4Store::new(temporary.path().join("lineage"));
        persist_native_epoch(&mut original, &mut store, 1).await;
        original
            .process_data(
                "left",
                left_batch_with_keys(vec![7], vec![200]),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        let second = persist_native_epoch(&mut original, &mut store, 2).await;
        assert_eq!(store.stats().carried_objects, 5);
        assert_eq!(
            original.run_core.as_ref().unwrap().native_reuse_counts(),
            [1, 2, 1]
        );
        let snapshot = crate::state::v4::native::load_native(&mut store, &second, "match").unwrap();
        assert!(snapshot.segments.contains_key("left/group-0"));
        assert!(snapshot.segments.contains_key("left/group-1"));
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.status().left.retained_rows, 3);
    }

    #[tokio::test]
    async fn native_eviction_reuses_surviving_pages_and_drops_retired_runs() {
        let mut original =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        original.enable_run_core();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut output = EdgeCollector::new(original.output_ports().to_vec());
        original
            .process_data("left", left_batch(vec![100, 200]), &context, &mut output)
            .await
            .unwrap();
        let temporary = tempfile::tempdir().unwrap();
        let mut store = crate::state::v4::V4Store::new(temporary.path().join("lineage"));
        persist_native_epoch(&mut original, &mut store, 1).await;
        original
            .on_ingress_progress(
                "right",
                &progress_context(
                    &job,
                    (IngressState::Active, None),
                    (IngressState::Active, Some(60_000_150)),
                ),
            )
            .await
            .unwrap();
        let second = persist_native_epoch(&mut original, &mut store, 2).await;
        let crate::state::v4::OperatorV4::Table { partitions, .. } = &second.operators["match"]
        else {
            unreachable!()
        };
        let crate::state::v4::ObjectPayload::Bytes(root) =
            store.read_object(&partitions[0].root).unwrap()
        else {
            unreachable!()
        };
        let index: Value = serde_json::from_slice(&root).unwrap();
        let epochs = index["pages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|page| {
                (
                    page["column"].as_str().unwrap().to_owned(),
                    page["page_id"]["generation"].as_u64().unwrap(),
                    page["handle"]["epoch"].as_u64().unwrap(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            store.stats().carried_objects,
            3,
            "reuse counts: {:?}; pages: {epochs:?}",
            original.run_core.as_ref().unwrap().native_reuse_counts()
        );
        assert_eq!(
            original.run_core.as_ref().unwrap().native_reuse_counts(),
            [0, 1, 1]
        );
        assert_eq!(original.run_core.as_ref().unwrap().native_change_count(), 4);
        let snapshot = crate::state::v4::native::load_native(&mut store, &second, "match").unwrap();
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.status().left.retained_rows, 1);
        original
            .on_ingress_progress(
                "right",
                &progress_context(
                    &job,
                    (IngressState::Active, None),
                    (IngressState::Active, Some(600_000_000)),
                ),
            )
            .await
            .unwrap();
        let third = persist_native_epoch(&mut original, &mut store, 3).await;
        assert_eq!(store.stats().carried_objects, 5);
        assert_eq!(
            original.run_core.as_ref().unwrap().native_reuse_counts(),
            [0, 2, 2]
        );
        assert_eq!(original.run_core.as_ref().unwrap().native_change_count(), 5);
        let snapshot = crate::state::v4::native::load_native(&mut store, &third, "match").unwrap();
        assert!(!snapshot.segments.contains_key("left/run-0/payload"));
        assert!(!snapshot.segments.contains_key("left/run-0/identity"));
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.status().left.retained_rows, 0);
    }

    async fn assert_native_eof_matches(
        original: &mut StreamJoinOperator,
        restored: &mut StreamJoinOperator,
        job: &StreamJobContext,
    ) {
        for operator in [&mut *original, &mut *restored] {
            for ingress in ["right", "left"] {
                operator
                    .on_ingress_progress(
                        ingress,
                        &progress_context(
                            job,
                            (IngressState::Ended, None),
                            (IngressState::Ended, None),
                        ),
                    )
                    .await
                    .unwrap();
            }
        }
        assert_eq!(
            original.run_core.as_ref().unwrap().fingerprint(),
            restored.run_core.as_ref().unwrap().fingerprint()
        );
        assert_eq!(original.status().left.retained_bytes, 0);
        assert_eq!(original.status().right.retained_bytes, 0);
    }

    #[tokio::test]
    async fn native_legacy_restore_continues_with_run_core() {
        let mut original =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job = job();
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut original_output = EdgeCollector::new(original.output_ports().to_vec());
        original
            .process_data(
                "left",
                left_batch(vec![100, 200]),
                &context,
                &mut original_output,
            )
            .await
            .unwrap();
        original.enable_native_checkpoint().unwrap();
        let temporary = tempfile::tempdir().unwrap();
        let mut store = crate::state::v4::V4Store::new(temporary.path().join("lineage"));
        let manifest = persist_native_epoch(&mut original, &mut store, 1).await;
        let snapshot =
            crate::state::v4::native::load_native(&mut store, &manifest, "match").unwrap();
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        assert!(restored.run_core.is_some());
        let mut restored_output = EdgeCollector::new(restored.output_ports().to_vec());
        for (operator, output) in [
            (&mut original, &mut original_output),
            (&mut restored, &mut restored_output),
        ] {
            operator
                .process_data("right", right_batch(vec![200]), &context, output)
                .await
                .unwrap();
        }
        let expected = original_output.drain("output");
        let actual = restored_output.drain("output");
        assert_eq!(actual.len(), 1);
        assert_eq!(actual[0].as_data().unwrap().metadata().sequence(), 0);
        assert_eq!(actual[0].as_data().unwrap().num_rows(), 2);
        assert_eq!(
            paid_times(actual[0].as_data().unwrap()),
            paid_times(expected[0].as_data().unwrap())
        );
    }

    fn paid_times(data: &Batch) -> Vec<i64> {
        data.table_payload()
            .unwrap()
            .batches()
            .iter()
            .flat_map(|record| {
                let times = record
                    .column_by_name("payment__paid_at")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<TimestampMicrosecondArray>()
                    .unwrap();
                (0..record.num_rows()).map(move |index| times.value(index))
            })
            .collect()
    }

    fn keyed_left_batch(keys: &[i64], times: &[i64]) -> Batch {
        Batch::table(
            vec![
                RecordBatch::try_new(
                    left_schema(),
                    vec![
                        Arc::new(Int64Array::from(keys.to_vec())),
                        Arc::new(
                            TimestampMicrosecondArray::from(times.to_vec()).with_timezone("UTC"),
                        ),
                        Arc::new(Int64Array::from(vec![42; keys.len()])),
                    ],
                )
                .unwrap(),
            ],
            BatchMetadata::default(),
        )
        .unwrap()
    }

    fn keyed_right_batch(keys: &[i64], times: &[i64]) -> Batch {
        Batch::table(
            vec![
                RecordBatch::try_new(
                    right_schema(),
                    vec![
                        Arc::new(Int64Array::from(keys.to_vec())),
                        Arc::new(
                            TimestampMicrosecondArray::from(times.to_vec()).with_timezone("UTC"),
                        ),
                        Arc::new(StringArray::from(vec!["paid"; keys.len()])),
                    ],
                )
                .unwrap(),
            ],
            BatchMetadata::default(),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn cross_batch_matches_preserve_dictionary_encoded_payloads() {
        // Retained rows from different input batches can carry the same
        // dictionary type over different dictionaries; one probe batch that
        // matches both must concatenate their dictionary columns without
        // losing or remapping values (Copilot review of PR #298).
        let dict_schema = Arc::new(Schema::new(vec![
            Field::new("account_id", DataType::Int64, false),
            Field::new(
                "authorized_at",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new(
                "amount",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
        ]));
        let dictionary_row = |values: Vec<&str>, key: i32| {
            Batch::table(
                vec![
                    RecordBatch::try_new(
                        Arc::clone(&dict_schema),
                        vec![
                            Arc::new(Int64Array::from(vec![7])),
                            Arc::new(
                                TimestampMicrosecondArray::from(vec![100]).with_timezone("UTC"),
                            ),
                            Arc::new(DictionaryArray::<Int32Type>::new(
                                Int32Array::from(vec![key]),
                                Arc::new(StringArray::from(values)),
                            )),
                        ],
                    )
                    .unwrap(),
                ],
                BatchMetadata::default(),
            )
            .unwrap()
        };
        let mut operator =
            StreamJoinOperator::new("match", Arc::clone(&dict_schema), right_schema(), spec())
                .unwrap();
        operator.enable_run_core();
        let job = StreamJobContext::new(
            1,
            "fingerprint",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        )
        .with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());

        // The same logical value "paid" under two distinct dictionaries.
        operator
            .process_data(
                "left",
                dictionary_row(vec!["paid"], 0),
                &context,
                &mut collector,
            )
            .await
            .unwrap();
        operator
            .process_data(
                "left",
                dictionary_row(vec!["other", "paid"], 1),
                &context,
                &mut collector,
            )
            .await
            .unwrap();
        operator
            .process_data("right", right_batch(vec![100]), &context, &mut collector)
            .await
            .unwrap();

        let outputs = collector.drain("output");
        assert_eq!(outputs.len(), 1);
        let data = outputs[0].as_data().unwrap();
        assert_eq!(data.num_rows(), 2);
        assert_eq!(
            dictionary_strings(data, "authorization__amount"),
            ["paid", "paid"]
        );
    }

    /// Decodes one dictionary-encoded output column back to its strings.
    fn dictionary_strings(data: &Batch, name: &str) -> Vec<String> {
        data.table_payload()
            .unwrap()
            .batches()
            .iter()
            .flat_map(|record| {
                let column = record
                    .column_by_name(name)
                    .expect("prefixed dictionary payload column");
                assert_eq!(
                    column.data_type(),
                    &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
                );
                let typed = column
                    .as_any()
                    .downcast_ref::<DictionaryArray<Int32Type>>()
                    .expect("declared dictionary column");
                let strings = typed
                    .values()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .expect("utf8 dictionary values");
                (0..record.num_rows()).map(move |index| {
                    strings
                        .value(usize::try_from(typed.keys().value(index)).unwrap())
                        .to_owned()
                })
            })
            .collect()
    }

    #[tokio::test]
    async fn matched_rows_accumulate_into_one_batched_message() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job = StreamJobContext::new(
            1,
            "fingerprint",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());

        operator
            .process_data(
                "left",
                keyed_left_batch(&[1, 2, 3], &[100, 100, 100]),
                &context,
                &mut collector,
            )
            .await
            .unwrap();
        operator
            .process_data(
                "right",
                keyed_right_batch(&[3, 1, 2], &[100, 100, 100]),
                &context,
                &mut collector,
            )
            .await
            .unwrap();

        let outputs = collector.drain("output");
        assert_eq!(
            outputs.len(),
            1,
            "one input batch's matched rows must leave as one message"
        );
        let data = outputs[0].as_data().unwrap();
        assert_eq!(data.metadata().sequence(), 0);
        assert_eq!(data.num_rows(), 3);
        // Rows keep the matched-pair order (probe position, then event time
        // and row id), so the right batch's key order drives the output.
        let keys = |name: &str| {
            data.table_payload()
                .unwrap()
                .batches()
                .iter()
                .flat_map(|record| {
                    let column = record
                        .column_by_name(name)
                        .unwrap()
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    (0..record.num_rows()).map(move |index| column.value(index))
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(keys("payment__account_id"), [3, 1, 2]);
        assert_eq!(keys("authorization__account_id"), [3, 1, 2]);
        assert_eq!(operator.status().emitted_match_rows, 3);
    }

    #[tokio::test]
    async fn batched_output_splits_into_edge_budget_chunks_in_order() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job = StreamJobContext::new(
            1,
            "fingerprint",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let context = StreamOperatorContext::new(&job, "match", None)
            .with_output_budget(EdgeBudget::new(2, 8 << 20).unwrap());
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());

        operator
            .process_data(
                "left",
                keyed_left_batch(&[1, 2, 3, 4], &[100, 100, 100, 100]),
                &context,
                &mut collector,
            )
            .await
            .unwrap();
        operator
            .process_data(
                "right",
                keyed_right_batch(&[1, 2, 3, 4], &[100, 100, 100, 100]),
                &context,
                &mut collector,
            )
            .await
            .unwrap();

        let outputs = collector.drain("output");
        assert_eq!(
            outputs.len(),
            2,
            "max_rows=2 splits four rows into two chunks"
        );
        assert_eq!(
            outputs
                .iter()
                .map(|message| message.as_data().unwrap().metadata().sequence())
                .collect::<Vec<_>>(),
            [0, 1]
        );
        let rows = outputs
            .iter()
            .flat_map(|message| {
                let data = message.as_data().unwrap();
                data.table_payload()
                    .unwrap()
                    .batches()
                    .iter()
                    .flat_map(|record| {
                        let column = record
                            .column_by_name("authorization__account_id")
                            .unwrap()
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap();
                        (0..record.num_rows()).map(move |index| column.value(index))
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_eq!(rows, [1, 2, 3, 4], "chunking preserves matched order");
    }

    #[tokio::test]
    async fn output_chunks_own_only_their_materialized_payload() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job = job();
        let context = StreamOperatorContext::new(&job, "match", None)
            .with_output_budget(EdgeBudget::new(2, 8 << 20).unwrap());
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("left", left_batch(vec![100; 4]), &context, &mut collector)
            .await
            .unwrap();
        let right = Batch::table(
            vec![
                RecordBatch::try_new(
                    right_schema(),
                    vec![
                        Arc::new(Int64Array::from(vec![7])),
                        Arc::new(TimestampMicrosecondArray::from(vec![100]).with_timezone("UTC")),
                        Arc::new(StringArray::from(vec!["r".repeat(1024)])),
                    ],
                )
                .unwrap(),
            ],
            BatchMetadata::default(),
        )
        .unwrap();
        operator
            .process_data("right", right, &context, &mut collector)
            .await
            .unwrap();
        let outputs = collector.drain("output");
        assert_eq!(outputs.len(), 2);
        for (sequence, message) in outputs.iter().enumerate() {
            let batch = message.as_data().unwrap();
            assert_eq!(
                batch.metadata().sequence(),
                u64::try_from(sequence).unwrap()
            );
            let record = &batch.table_payload().unwrap().batches()[0];
            let payload = record
                .column(5)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            assert_eq!(payload.len(), 2);
            assert_eq!(payload.value(0), "r".repeat(1024));
            assert_eq!(
                payload.value_data().len(),
                2048,
                "a chunk must not retain the full fan-out output buffer"
            );
        }
    }

    #[tokio::test]
    async fn chunk_preflight_ignores_unreferenced_dictionary_payloads() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("account_id", DataType::Int64, false),
            left_schema().field(1).clone(),
            Field::new(
                "amount",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                false,
            ),
        ]));
        let mut operator =
            StreamJoinOperator::new("match", Arc::clone(&schema), right_schema(), spec()).unwrap();
        let job = job();
        let context = StreamOperatorContext::new(&job, "match", None)
            .with_output_budget(EdgeBudget::new(1, 64).unwrap());
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        for unused in ["a".repeat(512), "b".repeat(512)] {
            let record = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(vec![7])),
                    Arc::new(TimestampMicrosecondArray::from(vec![100]).with_timezone("UTC")),
                    Arc::new(DictionaryArray::<Int32Type>::new(
                        Int32Array::from(vec![1]),
                        Arc::new(StringArray::from(vec![unused.as_str(), "paid"])),
                    )),
                ],
            )
            .unwrap();
            operator
                .process_data(
                    "left",
                    Batch::table(vec![record], BatchMetadata::default()).unwrap(),
                    &context,
                    &mut output,
                )
                .await
                .unwrap();
        }
        operator
            .process_data("right", right_batch(vec![100]), &context, &mut output)
            .await
            .unwrap();
        let chunks = output.drain("output");
        assert_eq!(chunks.len(), 2);
        for chunk in chunks {
            let batch = chunk.as_data().unwrap();
            assert!(batch.estimated_bytes().unwrap() <= 64);
            assert_eq!(dictionary_strings(batch, "authorization__amount"), ["paid"]);
        }
    }

    #[tokio::test]
    async fn oversized_row_fails_loudly_before_any_emission() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job = StreamJobContext::new(
            1,
            "fingerprint",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        );
        let context = StreamOperatorContext::new(&job, "match", None)
            .with_output_budget(EdgeBudget::new(10_000, 64).unwrap());
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());

        operator
            .process_data("left", left_batch(vec![100, 100]), &context, &mut collector)
            .await
            .unwrap();
        let wide = Batch::table(
            vec![
                RecordBatch::try_new(
                    right_schema(),
                    vec![
                        Arc::new(Int64Array::from(vec![7, 7])),
                        Arc::new(
                            TimestampMicrosecondArray::from(vec![100, 100]).with_timezone("UTC"),
                        ),
                        Arc::new(StringArray::from(vec!["paid".to_owned(), "p".repeat(512)])),
                    ],
                )
                .unwrap(),
            ],
            BatchMetadata::default(),
        )
        .unwrap();
        let failure = operator
            .process_data("right", wide, &context, &mut collector)
            .await
            .unwrap_err();
        assert!(
            failure
                .to_string()
                .contains("one stream Join output row exceeds the effective edge byte budget"),
            "{failure}"
        );
        assert!(
            collector.drain("output").is_empty(),
            "an over-budget row must fail before any message leaves the operator"
        );
        assert_eq!(operator.status().emitted_match_rows, 0);
        assert_eq!(operator.status().right.retained_rows, 0);
    }

    struct BlockingChunkCollector {
        accepted: Vec<Batch>,
        cancel: CancellationToken,
    }

    #[async_trait]
    impl StreamCollector for BlockingChunkCollector {
        async fn emit(&mut self, _port: &str, batch: Batch) -> Result<()> {
            if self.accepted.is_empty() {
                self.accepted.push(batch);
                Ok(())
            } else {
                self.cancel.cancel();
                std::future::pending().await
            }
        }
    }

    #[tokio::test]
    async fn blocked_chunk_cancellation_restores_the_last_committed_checkpoint() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let cancel = CancellationToken::new();
        let run = StreamJobContext::new(1, "fingerprint", JsonMap::new(), None, cancel.clone());
        let budget = EdgeBudget::new(2, 8 << 20).unwrap();
        let context = StreamOperatorContext::new(&run, "match", None).with_output_budget(budget);
        let mut preload = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("left", left_batch(vec![100; 4]), &context, &mut preload)
            .await
            .unwrap();
        let checkpoint = operator.checkpoint(Epoch::new(1).unwrap()).unwrap();
        let mut blocked = BlockingChunkCollector {
            accepted: Vec::new(),
            cancel: cancel.clone(),
        };
        tokio::time::timeout(Duration::from_secs(1), async {
            tokio::select! {
                () = cancel.cancelled() => {},
                result = operator.process_data("right", right_batch(vec![100]), &context, &mut blocked) => {
                    panic!("second chunk must block until cancelled: {result:?}");
                }
            }
        }).await.unwrap();
        assert_eq!(blocked.accepted.len(), 1);
        assert_eq!(blocked.accepted[0].metadata().sequence(), 0);
        assert_eq!(operator.status().right.retained_rows, 0);
        assert_eq!(operator.status().emitted_match_rows, 0);
        assert_eq!(operator.state.next_output_sequence, 1);
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&checkpoint).unwrap();
        let resumed_job = job();
        let resumed =
            StreamOperatorContext::new(&resumed_job, "match", None).with_output_budget(budget);
        let mut output = EdgeCollector::new(restored.output_ports().to_vec());
        restored
            .process_data("right", right_batch(vec![100]), &resumed, &mut output)
            .await
            .unwrap();
        let chunks = output.drain("output");
        assert_eq!(
            chunks
                .iter()
                .map(|message| message.as_data().unwrap().num_rows())
                .sum::<usize>(),
            4
        );
        assert_eq!(
            chunks
                .iter()
                .map(|message| message.as_data().unwrap().metadata().sequence())
                .collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(restored.status().emitted_match_rows, 4);
        assert_eq!(restored.status().right.retained_rows, 1);
    }

    #[tokio::test]
    async fn wide_rows_split_along_the_byte_budget_axis() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job = job();
        // max_rows alone would keep all four wide rows in one message; the
        // byte bound is what must drive the split.
        let budget = EdgeBudget::new(1_000, 800).unwrap();
        let context = StreamOperatorContext::new(&job, "match", None).with_output_budget(budget);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());

        operator
            .process_data("left", left_batch(vec![100]), &context, &mut collector)
            .await
            .unwrap();
        let wide = Batch::table(
            vec![
                RecordBatch::try_new(
                    right_schema(),
                    vec![
                        Arc::new(Int64Array::from(vec![7; 4])),
                        Arc::new(
                            TimestampMicrosecondArray::from(vec![100, 100, 100, 100])
                                .with_timezone("UTC"),
                        ),
                        Arc::new(StringArray::from(vec!["s".repeat(256); 4])),
                    ],
                )
                .unwrap(),
            ],
            BatchMetadata::default(),
        )
        .unwrap();
        operator
            .process_data("right", wide, &context, &mut collector)
            .await
            .unwrap();

        let outputs = collector.drain("output");
        assert!(
            outputs.len() > 1,
            "the byte bound must split rows that max_rows would keep together"
        );
        for message in &outputs {
            let data = message.as_data().unwrap();
            assert!(
                data.estimated_bytes().unwrap() <= budget.max_bytes,
                "every emitted message must respect the byte budget"
            );
        }
        let sequences = outputs
            .iter()
            .map(|message| message.as_data().unwrap().metadata().sequence())
            .collect::<Vec<_>>();
        assert_eq!(
            sequences,
            (0..u64::try_from(outputs.len()).unwrap()).collect::<Vec<_>>(),
            "sequences stay dense and increasing across byte-driven chunks"
        );
        let rows = outputs
            .iter()
            .flat_map(|message| {
                let data = message.as_data().unwrap();
                data.table_payload()
                    .unwrap()
                    .batches()
                    .iter()
                    .flat_map(|record| {
                        let column = record
                            .column_by_name("payment__status")
                            .unwrap()
                            .as_any()
                            .downcast_ref::<StringArray>()
                            .unwrap();
                        (0..record.num_rows()).map(move |index| column.value(index).len())
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_eq!(rows, [256; 4], "all four wide rows arrive in order");
    }

    #[tokio::test]
    async fn sparse_null_payloads_fit_the_chunk_validity_bitmap_budget() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job = job();
        let budget = EdgeBudget::new(100, 433).unwrap();
        let context = StreamOperatorContext::new(&job, "match", None).with_output_budget(budget);
        let keys = (0..9).collect::<Vec<_>>();
        let record = RecordBatch::try_new(
            left_schema(),
            vec![
                Arc::new(Int64Array::from(keys.clone())),
                Arc::new(TimestampMicrosecondArray::from(vec![100; 9]).with_timezone("UTC")),
                Arc::new(Int64Array::from(
                    (0..9)
                        .map(|index| (index != 5).then_some(42))
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        let mut output = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data(
                "left",
                Batch::table(vec![record], BatchMetadata::default()).unwrap(),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        operator
            .process_data(
                "right",
                keyed_right_batch(&keys, &[100; 9]),
                &context,
                &mut output,
            )
            .await
            .unwrap();
        let chunks = output.drain("output");
        assert_eq!(chunks.len(), 2);
        let mut values = Vec::new();
        for chunk in chunks {
            let batch = chunk.as_data().unwrap();
            assert!(batch.estimated_bytes().unwrap() <= budget.max_bytes);
            for record in batch.table_payload().unwrap().batches() {
                let column = record
                    .column(2)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                values.extend(column.iter());
            }
        }
        assert_eq!(
            values,
            (0..9)
                .map(|index| (index != 5).then_some(42))
                .collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn exhausted_output_sequence_fails_before_building_a_message() {
        let mut seed =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job = job();
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut collector = EdgeCollector::new(seed.output_ports().to_vec());
        seed.process_data("left", left_batch(vec![100]), &context, &mut collector)
            .await
            .unwrap();
        let mut exhausted = seed.checkpoint(Epoch::new(1).unwrap()).unwrap();
        exhausted
            .inline_metadata
            .insert("next_output_sequence".into(), u64::MAX.into());

        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        operator.restore(&exhausted).unwrap();
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        let failure = operator
            .process_data("right", right_batch(vec![100]), &context, &mut collector)
            .await
            .unwrap_err();
        assert!(
            failure
                .to_string()
                .contains("output sequence overflowed before emission"),
            "{failure}"
        );
        assert!(collector.drain("output").is_empty());
        assert_eq!(operator.status().emitted_match_rows, 0);
    }

    fn job() -> StreamJobContext {
        StreamJobContext::new(
            1,
            "fingerprint",
            JsonMap::new(),
            None,
            CancellationToken::new(),
        )
    }

    fn progress_context(
        job_context: &StreamJobContext,
        left: (IngressState, Option<i64>),
        right: (IngressState, Option<i64>),
    ) -> StreamOperatorContext<'_> {
        let snapshot = IngressProgressSnapshot::new(BTreeMap::from([
            (
                "left".into(),
                IngressProgress::new(left.0, left.1.map(EventTime::from_micros)),
            ),
            (
                "right".into(),
                IngressProgress::new(right.0, right.1.map(EventTime::from_micros)),
            ),
        ]));
        StreamOperatorContext::for_task(
            job_context,
            "match",
            None,
            snapshot,
            EdgeBudget::default(),
            Arc::new(NoopLateMetrics),
        )
    }

    struct NoopLateMetrics;

    impl crate::operator::LateMetricSink for NoopLateMetrics {
        fn record(&self, _delta: crate::operator::LateMetricDelta) -> Result<()> {
            Ok(())
        }
    }

    fn reason_of(error: &CalcFlowError) -> Option<crate::StreamingFailureReason> {
        match error {
            CalcFlowError::OperatorReason { reason_code, .. } => Some(*reason_code),
            _ => None,
        }
    }

    fn checkpoint_metadata(operator: &mut StreamJoinOperator, epoch: u64) -> JsonMap {
        operator
            .checkpoint(Epoch::new(epoch).unwrap())
            .unwrap()
            .inline_metadata
    }

    #[tokio::test]
    async fn status_tracks_ingress_watermark_idle_reactivation_and_end() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let initial = operator.status();
        assert_eq!(initial.left.watermark_micros, None);
        assert!(!initial.left.idle && !initial.left.ended);
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("right", right_batch(vec![0]), &context, &mut collector)
            .await
            .unwrap();
        for (state, watermark) in [
            (IngressState::Active, i64::MIN),
            (IngressState::Idle, i64::MIN),
            (IngressState::Active, i64::MAX),
            (IngressState::Ended, i64::MAX),
        ] {
            let context = progress_context(
                &job_context,
                (IngressState::Active, None),
                (state, Some(watermark)),
            );
            operator
                .on_ingress_progress("right", &context)
                .await
                .unwrap();
            let status = operator.status();
            assert_eq!(
                status.right.watermark_micros,
                Some(EventTime::from_micros(watermark))
            );
            assert_eq!(status.right.idle, state == IngressState::Idle);
            assert_eq!(status.right.ended, state == IngressState::Ended);
            assert_eq!(status.left.watermark_micros, None);
        }
        let snapshot = operator.checkpoint(Epoch::INITIAL).unwrap();
        assert_eq!(snapshot.inline_metadata["layout_version"], 2);
        assert!(
            snapshot.inline_metadata["metrics"]["right"]
                .get("watermark_micros")
                .is_none()
        );
        operator.restore(&snapshot).unwrap();
        assert_eq!(operator.status().right.watermark_micros, None);
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator.on_end(&context, &mut collector).await.unwrap();
        assert!(operator.status().left.ended && operator.status().right.ended);
        operator.reset().unwrap();
        assert!(!operator.status().right.ended);
        assert_eq!(operator.status().right.watermark_micros, None);
    }

    #[tokio::test]
    async fn late_rows_are_dropped_with_metrics_and_never_retained() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = progress_context(
            &job_context,
            (IngressState::Active, Some(500_000_000)),
            (IngressState::Active, None),
        );
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());

        operator
            .process_data(
                "left",
                left_batch(vec![100_000_000, 499_999_999]),
                &context,
                &mut collector,
            )
            .await
            .unwrap();

        assert!(collector.drain("output").is_empty());
        let metadata = checkpoint_metadata(&mut operator, 1);
        let state = serde_json::to_string(&metadata["metrics"]["left"]).unwrap();
        assert!(state.contains("\"late_rows\":2"), "{state}");
        assert!(
            state.contains("\"late_affected_batches\":1")
                && state.contains("\"max_lateness_micros\":400000000"),
            "{state}"
        );
        assert!(
            state.contains("\"retained_rows\":0"),
            "late rows must never be retained: {state}"
        );
    }

    #[tokio::test]
    async fn null_event_time_and_null_key_rows_are_counted_not_stored() {
        let nullable_time_schema = Arc::new(Schema::new(vec![
            Field::new("account_id", DataType::Int64, false),
            Field::new(
                "authorized_at",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                true,
            ),
            Field::new("amount", DataType::Int64, true),
        ]));
        let nullable_key_schema = Arc::new(Schema::new(vec![
            Field::new("account_id", DataType::Int64, true),
            Field::new(
                "paid_at",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("status", DataType::Utf8, true),
        ]));
        let mut operator = StreamJoinOperator::new(
            "match",
            Arc::clone(&nullable_time_schema),
            Arc::clone(&nullable_key_schema),
            spec(),
        )
        .unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());

        let null_time = Batch::table(
            vec![
                RecordBatch::try_new(
                    Arc::clone(&nullable_time_schema),
                    vec![
                        Arc::new(Int64Array::from(vec![7])),
                        Arc::new(
                            TimestampMicrosecondArray::from(vec![None::<i64>]).with_timezone("UTC"),
                        ),
                        Arc::new(Int64Array::from(vec![42])),
                    ],
                )
                .unwrap(),
            ],
            BatchMetadata::default(),
        )
        .unwrap();
        let nullable_key_schema = Arc::new(Schema::new(vec![
            Field::new("account_id", DataType::Int64, true),
            Field::new(
                "paid_at",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("status", DataType::Utf8, true),
        ]));
        let null_key = Batch::table(
            vec![
                RecordBatch::try_new(
                    Arc::clone(&nullable_key_schema),
                    vec![
                        Arc::new(Int64Array::from(vec![None::<i64>])),
                        Arc::new(TimestampMicrosecondArray::from(vec![0]).with_timezone("UTC")),
                        Arc::new(StringArray::from(vec!["paid"])),
                    ],
                )
                .unwrap(),
            ],
            BatchMetadata::default(),
        )
        .unwrap();

        operator
            .process_data("left", null_time, &context, &mut collector)
            .await
            .unwrap();
        operator
            .process_data("right", null_key, &context, &mut collector)
            .await
            .unwrap();

        assert!(collector.drain("output").is_empty());
        let metadata = checkpoint_metadata(&mut operator, 1);
        assert_eq!(metadata["metrics"]["left"]["null_event_time_rows"], 1);
        assert_eq!(metadata["metrics"]["right"]["null_key_rows"], 1);
        assert_eq!(metadata["metrics"]["left"]["retained_rows"], 0);
        assert_eq!(metadata["metrics"]["right"]["retained_rows"], 0);
    }

    #[tokio::test]
    async fn watermark_progress_evicts_expired_opposite_rows_and_end_clears_them() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data(
                "left",
                left_batch(vec![0, 100_000_000]),
                &context,
                &mut collector,
            )
            .await
            .unwrap();
        let metadata = checkpoint_metadata(&mut operator, 1);
        assert_eq!(metadata["metrics"]["left"]["retained_rows"], 2);
        let right_plan = operator.side_plan("right").unwrap();
        operator.opposite_state_keys(&right_plan).unwrap();
        assert!(operator.retained_key_cache.left.is_some());

        let eviction = progress_context(
            &job_context,
            (IngressState::Active, Some(1_000_000)),
            (IngressState::Active, Some(150_000_000)),
        );
        operator
            .on_ingress_progress("right", &eviction)
            .await
            .unwrap();
        assert!(operator.retained_key_cache.left.is_none());
        let metadata = checkpoint_metadata(&mut operator, 2);
        let left_metrics = serde_json::to_string(&metadata["metrics"]["left"]).unwrap();
        assert!(
            left_metrics.contains("\"retained_rows\":1")
                && left_metrics.contains("\"evicted_rows\":1"),
            "{left_metrics}"
        );

        let ended = progress_context(
            &job_context,
            (IngressState::Active, Some(1_000_000)),
            (IngressState::Ended, Some(50_000_000)),
        );
        operator.opposite_state_keys(&right_plan).unwrap();
        assert!(operator.retained_key_cache.left.is_some());
        operator.on_ingress_progress("right", &ended).await.unwrap();
        assert!(operator.retained_key_cache.left.is_none());
        let metadata = checkpoint_metadata(&mut operator, 3);
        assert_eq!(metadata["metrics"]["left"]["retained_rows"], 0);
    }

    #[tokio::test]
    async fn unknown_ingress_and_data_after_end_fail_loudly() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());

        let unknown = operator
            .process_data("middle", left_batch(vec![0]), &context, &mut collector)
            .await
            .unwrap_err();
        assert!(unknown.to_string().contains("unknown ingress"), "{unknown}");

        operator.on_end(&context, &mut collector).await.unwrap();
        let after_end = operator
            .process_data("left", left_batch(vec![0]), &context, &mut collector)
            .await
            .unwrap_err();
        assert!(
            after_end.to_string().contains("data after end-of-input"),
            "{after_end}"
        );

        let progress = IngressProgressSnapshot::new(BTreeMap::from([
            (
                "left".into(),
                IngressProgress::new(IngressState::Active, Some(EventTime::from_micros(1))),
            ),
            (
                "right".into(),
                IngressProgress::new(IngressState::Active, Some(EventTime::from_micros(1))),
            ),
            (
                "middle".into(),
                IngressProgress::new(IngressState::Active, Some(EventTime::from_micros(1))),
            ),
        ]));
        let unknown_progress = operator
            .on_ingress_progress(
                "middle",
                &StreamOperatorContext::for_task(
                    &job_context,
                    "match",
                    None,
                    progress,
                    EdgeBudget::default(),
                    Arc::new(NoopLateMetrics),
                ),
            )
            .await
            .unwrap_err();
        assert!(
            unknown_progress.to_string().contains("unknown ingress"),
            "{unknown_progress}"
        );
    }

    #[tokio::test]
    async fn state_row_limit_failure_is_atomic_with_typed_reason() {
        let limited = StreamJoinSpec::inner(
            ["account_id"],
            ["account_id"],
            "authorized_at",
            "paid_at",
            JoinTimeBounds::new(Duration::from_mins(5), Duration::from_mins(1)).unwrap(),
            JoinStateLimits::new(1, 1_000_000, 1_000).unwrap(),
        )
        .unwrap();
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), limited).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());

        operator
            .process_data("left", left_batch(vec![0]), &context, &mut collector)
            .await
            .unwrap();
        let failure = operator
            .process_data("left", left_batch(vec![1]), &context, &mut collector)
            .await
            .unwrap_err();
        assert_eq!(
            reason_of(&failure),
            Some(crate::StreamingFailureReason::JoinStateLimitExceeded)
        );

        let metadata = checkpoint_metadata(&mut operator, 1);
        assert_eq!(metadata["metrics"]["state_limit_failures"], 1);
        assert_eq!(metadata["metrics"]["left"]["retained_rows"], 1);
        assert!(collector.drain("output").is_empty());
    }

    #[tokio::test]
    async fn match_limit_failure_is_atomic_with_typed_reason() {
        let limited = StreamJoinSpec::inner(
            ["account_id"],
            ["account_id"],
            "authorized_at",
            "paid_at",
            JoinTimeBounds::new(Duration::from_mins(5), Duration::from_mins(1)).unwrap(),
            JoinStateLimits::new(100, 1_000_000, 1).unwrap(),
        )
        .unwrap();
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), limited).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());

        operator
            .process_data("left", left_batch(vec![0, 0]), &context, &mut collector)
            .await
            .unwrap();
        let failure = operator
            .process_data("right", right_batch(vec![0, 0]), &context, &mut collector)
            .await
            .unwrap_err();
        assert_eq!(
            reason_of(&failure),
            Some(crate::StreamingFailureReason::JoinMatchLimitExceeded)
        );

        let metadata = checkpoint_metadata(&mut operator, 1);
        assert_eq!(metadata["metrics"]["match_limit_failures"], 1);
        assert_eq!(metadata["metrics"]["right"]["retained_rows"], 0);
        assert!(collector.drain("output").is_empty());
    }

    #[tokio::test]
    async fn test_checkpoint_disabled_join_preserves_matches_without_pending_rows() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job = job().with_checkpointing(false);
        let context = StreamOperatorContext::new(&job, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("left", left_batch(vec![0, 1]), &context, &mut collector)
            .await
            .unwrap();
        assert_eq!(operator.status().left.retained_rows, 2);
        assert!(operator.status().left.retained_bytes > 0);
        let mut enabled =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let enabled_job = self::job();
        let enabled_context = StreamOperatorContext::new(&enabled_job, "match", None);
        enabled
            .process_data(
                "left",
                left_batch(vec![0, 1]),
                &enabled_context,
                &mut collector,
            )
            .await
            .unwrap();
        assert_eq!(
            operator.status().left.retained_bytes,
            enabled.status().left.retained_bytes
        );
        assert!(operator.state.deltas.is_clean());
        operator
            .process_data("right", right_batch(vec![0]), &context, &mut collector)
            .await
            .unwrap();
        assert_eq!(operator.status().emitted_match_rows, 2);
        assert_eq!(
            collector.drain("output")[0].as_data().unwrap().num_rows(),
            2
        );
        let progress = progress_context(
            &job,
            (IngressState::Active, None),
            (IngressState::Active, Some(60_000_002)),
        );
        operator
            .on_ingress_progress("right", &progress)
            .await
            .unwrap();
        assert_eq!(operator.status().left.retained_rows, 0);
        assert_eq!(operator.status().left.retained_bytes, 0);
        assert!(operator.state.deltas.is_clean());
        operator.on_end(&context, &mut collector).await.unwrap();
        assert!(operator.state.deltas.is_clean());
        assert_eq!(operator.status().right.retained_rows, 0);
    }

    #[tokio::test]
    async fn checkpoint_and_restore_round_trip_preserves_state_and_counters() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("left", left_batch(vec![0]), &context, &mut collector)
            .await
            .unwrap();
        operator
            .process_data("right", right_batch(vec![1]), &context, &mut collector)
            .await
            .unwrap();
        collector.drain("output");
        let snapshot = operator.checkpoint(Epoch::new(7).unwrap()).unwrap();

        let same_epoch = operator.checkpoint(Epoch::new(7).unwrap()).unwrap_err();
        assert!(
            same_epoch.to_string().contains("did not advance"),
            "{same_epoch}"
        );

        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        let round_trip = restored.checkpoint(Epoch::new(8).unwrap()).unwrap();
        let mut expected_metadata = snapshot.inline_metadata.clone();
        expected_metadata.insert("epoch".into(), 8.into());
        assert_eq!(round_trip.inline_metadata, expected_metadata);
        assert_eq!(round_trip.segments, snapshot.segments);

        let mut collector = EdgeCollector::new(restored.output_ports().to_vec());
        restored
            .process_data("right", right_batch(vec![0]), &context, &mut collector)
            .await
            .unwrap();
        let outputs = collector.drain("output");
        assert_eq!(outputs.len(), 1, "restored left state must still match");
    }

    #[tokio::test]
    async fn no_expiry_progress_visits_neither_retained_rows_nor_pending_ops() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data(
                "left",
                left_batch((0..80).collect()),
                &context,
                &mut collector,
            )
            .await
            .unwrap();
        reset_join_work();
        let progress = progress_context(
            &job_context,
            (IngressState::Active, None),
            (IngressState::Active, Some(60_000_000)),
        );
        operator
            .on_ingress_progress("right", &progress)
            .await
            .unwrap();
        let work = join_work();
        assert_eq!(work.retained_visits, 0);
        assert_eq!(work.retained_chunk_visits, 0);
        assert_eq!(work.retained_descriptor_views, 0);
        assert_eq!(work.expiration_head_steps, 0);
        assert_eq!(work.native_dense_repairs, 0);
        assert_eq!(work.tombstone_appends, 0);
        assert_eq!(operator.status().left.retained_rows, 80);
    }

    #[tokio::test]
    async fn sparse_out_of_order_eviction_visits_only_expired_identities() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        let mut times = (2..80).rev().collect::<Vec<_>>();
        times.splice(20..20, [0, 1]);
        operator
            .process_data("left", left_batch(times), &context, &mut collector)
            .await
            .unwrap();
        reset_join_work();
        let progress = progress_context(
            &job_context,
            (IngressState::Active, None),
            (IngressState::Active, Some(60_000_002)),
        );
        operator
            .on_ingress_progress("right", &progress)
            .await
            .unwrap();
        let work = join_work();
        // Bulk eviction cuts the run's prefix once (spec FR10): one heap pop,
        // one chunk pass, and no per-row descriptor work.
        assert_eq!(work.retained_visits, 0);
        assert_eq!(work.retained_chunk_visits, 1);
        assert_eq!(work.retained_descriptor_views, 0);
        assert_eq!(work.expiration_head_steps, 1);
        assert_eq!(work.expiration_run_cuts, 1);
        assert_eq!(work.native_dense_repairs, 0);
        // Neither evicted row was ever captured, so nothing is recorded.
        assert_eq!(work.tombstone_appends, 0);
        assert_eq!(operator.status().left.retained_rows, 78);
        assert_eq!(operator.status().left.evicted_rows, 2);
        let snapshot = operator.checkpoint(Epoch::INITIAL).unwrap();
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        restored
            .on_ingress_progress("right", &progress)
            .await
            .unwrap();
        assert_eq!(restored.status(), operator.status());
    }

    #[tokio::test]
    async fn retained_row_key_is_encoded_once_and_reused_for_its_charge() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        reset_join_work();
        operator
            .process_data("left", left_batch(vec![0, 1, 2]), &context, &mut collector)
            .await
            .unwrap();
        assert_eq!(join_work().key_encodings, 1);
        assert_eq!(operator.state.left.len(), 3);
        let key = operator.state.left.key_at(0);
        for row in operator.state.left.iter() {
            assert!(Arc::ptr_eq(&row.encoded_key, key));
            assert_eq!(
                row.charge,
                state_columns_charge_with_key(
                    row.record.columns(),
                    row.record.offset(),
                    key.len(),
                    "match",
                )
                .unwrap()
            );
        }
        // The derived capture encodes exactly these three rows above the
        // watermark, reusing each row's interned key Arc (spec FR1/FR3).
        assert_eq!(operator.state.deltas.dirty[0], 3);
        assert!(operator.state.deltas.tombstones[0].is_empty());
    }

    #[tokio::test]
    async fn dirty_log_coalescing_visits_only_the_evicted_upsert() {
        for count in [3, 80] {
            let mut operator =
                StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
            let job_context = job();
            let context = StreamOperatorContext::new(&job_context, "match", None);
            let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
            operator
                .process_data(
                    "left",
                    left_batch((0..count).collect()),
                    &context,
                    &mut collector,
                )
                .await
                .unwrap();
            reset_join_work();
            let progress = progress_context(
                &job_context,
                (IngressState::Active, None),
                (IngressState::Active, Some(60_000_001)),
            );
            operator
                .on_ingress_progress("right", &progress)
                .await
                .unwrap();
            // The evicted row was never captured, so it coalesces away
            // instead of being recorded (spec FR2).
            assert_eq!(join_work().tombstone_appends, 0);
            let snapshot = operator.checkpoint(Epoch::INITIAL).unwrap();
            let mut restored =
                StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
            restored.restore(&snapshot).unwrap();
            assert_eq!(
                restored.status().left.retained_rows,
                u64::try_from(count - 1).unwrap()
            );
        }
    }

    #[tokio::test]
    async fn terminal_tombstones_preserve_stable_retention_order_after_sparse_eviction() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data(
                "left",
                left_batch(vec![3, 0, 4, 1, 5, 2]),
                &context,
                &mut collector,
            )
            .await
            .unwrap();
        operator.checkpoint(Epoch::new(1).unwrap()).unwrap();
        for (epoch, watermark) in [(2, 60_000_001), (3, 60_000_003)] {
            let progress = progress_context(
                &job_context,
                (IngressState::Active, None),
                (IngressState::Active, Some(watermark)),
            );
            operator
                .on_ingress_progress("right", &progress)
                .await
                .unwrap();
            operator.checkpoint(Epoch::new(epoch).unwrap()).unwrap();
        }
        operator.on_end(&context, &mut collector).await.unwrap();
        assert_eq!(operator.state.deltas.tombstones[0].row_ids, vec![0, 2, 4]);
    }

    #[tokio::test]
    async fn timestamp_type_is_decoded_once_per_input_record() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        reset_join_work();
        operator
            .process_data("left", left_batch(vec![0, 1, 2]), &context, &mut collector)
            .await
            .unwrap();
        assert_eq!(join_work().time_decoders, 1);
    }

    #[tokio::test]
    async fn batch_timestamp_decoding_preserves_units_nulls_and_negative_floor() {
        for timezone in [None, Some("UTC".into())] {
            for (unit, values, expected) in [
                (
                    TimeUnit::Second,
                    vec![Some(-1), None, Some(2)],
                    vec![-1_000_000, 2_000_000],
                ),
                (
                    TimeUnit::Millisecond,
                    vec![Some(-1), None, Some(2)],
                    vec![-1_000, 2_000],
                ),
                (
                    TimeUnit::Microsecond,
                    vec![Some(-1), None, Some(2)],
                    vec![-1, 2],
                ),
                (
                    TimeUnit::Nanosecond,
                    vec![Some(-1), None, Some(1_999)],
                    vec![-1, 1],
                ),
            ] {
                let data_type = DataType::Timestamp(unit, timezone.clone());
                let schema = Arc::new(Schema::new(vec![
                    Field::new("account_id", DataType::Int64, false),
                    Field::new("authorized_at", data_type.clone(), true),
                    Field::new("amount", DataType::Int64, true),
                ]));
                let times = datafusion::arrow::compute::cast(&Int64Array::from(values), &data_type)
                    .unwrap();
                let record = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(vec![7; 3])),
                        times,
                        Arc::new(Int64Array::from(vec![42; 3])),
                    ],
                )
                .unwrap();
                let mut operator =
                    StreamJoinOperator::new("match", schema, right_schema(), spec()).unwrap();
                let job_context = job();
                let context = StreamOperatorContext::new(&job_context, "match", None);
                let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
                operator
                    .process_data(
                        "left",
                        Batch::table(vec![record], BatchMetadata::default()).unwrap(),
                        &context,
                        &mut collector,
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    operator
                        .state
                        .left
                        .iter()
                        .map(|row| row.event_time.as_micros())
                        .collect::<Vec<_>>(),
                    expected
                );
                assert_eq!(operator.state.next_left_row_id, 3);
                assert_eq!(operator.status().left.null_event_time_rows, 1);
            }
        }
    }

    #[tokio::test]
    async fn batch_timestamp_overflow_keeps_the_failure_reason_and_drop_precedence() {
        for unit in [TimeUnit::Second, TimeUnit::Millisecond] {
            let data_type = DataType::Timestamp(unit, None);
            let schema = Arc::new(Schema::new(vec![
                Field::new("account_id", DataType::Int64, true),
                Field::new("authorized_at", data_type.clone(), true),
                Field::new("amount", DataType::Int64, true),
            ]));
            let times = datafusion::arrow::compute::cast(
                &Int64Array::from(vec![Some(0), Some(i64::MAX)]),
                &data_type,
            )
            .unwrap();
            let record = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(vec![Some(7), None])),
                    times,
                    Arc::new(Int64Array::from(vec![42; 2])),
                ],
            )
            .unwrap();
            let mut operator =
                StreamJoinOperator::new("match", schema, right_schema(), spec()).unwrap();
            let job_context = job();
            let context = StreamOperatorContext::new(&job_context, "match", None);
            let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
            let error = operator
                .process_data(
                    "left",
                    Batch::table(vec![record], BatchMetadata::default()).unwrap(),
                    &context,
                    &mut collector,
                )
                .await
                .unwrap_err();
            assert!(matches!(
                error,
                CalcFlowError::OperatorReason {
                    reason_code: crate::StreamingFailureReason::JoinTimeConversionFailed,
                    ..
                }
            ));
            assert!(collector.drain("output").is_empty());
            assert_eq!(operator.state.next_left_row_id, 0);
            assert_eq!(operator.status().left.retained_rows, 0);
        }
    }

    mod checkpoint_compaction_tests;
    mod checkpoint_v2_tests;
    mod columnar_state_tests;
    mod empty_checkpoint_tests;
    mod j2a_dictionary_tests;
    pub(super) mod native_lookup_tests;
    mod optimization_tests;
    mod ordered_probe_tests;
    mod output_gather_tests;
    mod owned_probe_tests;
    mod persistent_dictionary_cooperation_tests;
    mod persistent_dictionary_exhaustion_tests;
    mod persistent_dictionary_refusal_tests;
    mod persistent_dictionary_restore_tests;
    mod persistent_dictionary_semantics_tests;
    mod persistent_dictionary_tests;
    mod persistent_dictionary_worker_tests;
    mod sql_key_scratch_tests;

    async fn v1_fixture_captures() -> Vec<OperatorStateSnapshot> {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data(
                "left",
                left_batch(vec![30, 0, 40, 1, 50, 2]),
                &context,
                &mut collector,
            )
            .await
            .unwrap();
        let mut captures = vec![operator.checkpoint_v1(Epoch::new(1).unwrap()).unwrap()];
        let progress = progress_context(
            &job_context,
            (IngressState::Active, None),
            (IngressState::Active, Some(60_000_001)),
        );
        operator
            .on_ingress_progress("right", &progress)
            .await
            .unwrap();
        captures.push(operator.checkpoint_v1(Epoch::new(2).unwrap()).unwrap());
        operator
            .process_data("left", left_batch(vec![20]), &context, &mut collector)
            .await
            .unwrap();
        captures.push(operator.checkpoint_v1(Epoch::new(3).unwrap()).unwrap());
        let progress = progress_context(
            &job_context,
            (IngressState::Active, None),
            (IngressState::Active, Some(60_000_003)),
        );
        operator
            .on_ingress_progress("right", &progress)
            .await
            .unwrap();
        captures.push(operator.checkpoint_v1(Epoch::new(4).unwrap()).unwrap());
        operator.prepare_compaction(&context).await.unwrap();
        operator
            .process_data("left", left_batch(vec![]), &context, &mut collector)
            .await
            .unwrap();
        captures.push(operator.checkpoint_v1(Epoch::new(5).unwrap()).unwrap());
        captures
    }

    #[tokio::test]
    async fn frozen_v1_checkpoint_fixture_restores_and_continues() {
        let frozen: Vec<Value> =
            serde_json::from_str(include_str!("join/fixtures/checkpoint-v1.json")).unwrap();
        let snapshot = frozen.last().unwrap();
        let snapshot = OperatorStateSnapshot {
            inline_metadata: serde_json::from_value(snapshot["inline_metadata"].clone()).unwrap(),
            segments: snapshot["segments"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(name, bytes)| {
                    (
                        name.clone(),
                        StateSegment::new(hex::decode(bytes.as_str().unwrap()).unwrap()),
                    )
                })
                .collect(),
        };
        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.status().left.retained_rows, 4);
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(restored.output_ports().to_vec());
        restored
            .process_data("right", right_batch(vec![20]), &context, &mut collector)
            .await
            .unwrap();
        assert_eq!(restored.status().emitted_match_rows, 4);
        assert_eq!(
            collector.drain("output")[0]
                .as_data()
                .unwrap()
                .metadata()
                .sequence(),
            0
        );
    }

    #[tokio::test]
    async fn checkpoint_derives_dirty_upserts_from_live_state_above_the_watermark() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("left", left_batch(vec![0, 1, 2]), &context, &mut collector)
            .await
            .unwrap();
        // The derived capture reads the live rows above the watermark through
        // the per-chunk id seek, so its cost tracks the dirty window rather
        // than the total retained state (spec FR3); an emptied side derives
        // an empty delta instead of resurrecting removed rows.
        operator.state.left.clear();
        operator.state.deltas.dirty[0] = 0;
        operator.state.metrics.left.retained_rows = 0;
        operator.state.metrics.left.retained_bytes = 0;
        let snapshot = operator.checkpoint(Epoch::INITIAL).unwrap();

        let mut restored =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        restored.restore(&snapshot).unwrap();
        assert_eq!(restored.status().left.retained_rows, 0);
    }

    #[tokio::test]
    async fn checkpoint_shares_carried_segment_allocations_across_epochs() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("left", left_batch(vec![0]), &context, &mut collector)
            .await
            .unwrap();
        let first = operator.checkpoint_v1(Epoch::INITIAL).unwrap();
        operator
            .process_data("left", left_batch(vec![1]), &context, &mut collector)
            .await
            .unwrap();
        let second = operator
            .checkpoint_v1(Epoch::INITIAL.next().unwrap())
            .unwrap();

        // Capture cost must stay proportional to the dirty set (spec FR47): a
        // segment the operator already encoded is carried into the next
        // snapshot by sharing its allocation, never by copying its bytes.
        let mut shared = 0_usize;
        for (segment_id, carried) in &second.segments {
            if let Some(original) = first.segments.get(segment_id) {
                assert!(
                    Arc::ptr_eq(&original.bytes_arc(), &carried.bytes_arc()),
                    "carried segment {segment_id:?} must share its allocation"
                );
                shared += 1;
            }
        }
        assert_eq!(shared, 1, "epoch 1 delta carries into epoch 2");
        assert!(
            second.segments.contains_key("left-delta-2"),
            "epoch 2 dirty ops encode a fresh segment"
        );
    }

    #[tokio::test]
    async fn restore_rejects_tampered_checkpoints() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("left", left_batch(vec![0]), &context, &mut collector)
            .await
            .unwrap();
        let snapshot = operator.checkpoint_v1(Epoch::new(1).unwrap()).unwrap();

        let fresh = |snapshot: &OperatorStateSnapshot| {
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec())
                .unwrap()
                .restore(snapshot)
        };

        let mut bad_magic = snapshot.clone();
        bad_magic
            .segments
            .insert("left-delta-1".into(), StateSegment::new(vec![0_u8; 8]));
        assert!(fresh(&bad_magic).is_err(), "invalid magic must be rejected");

        let mut short_inventory = snapshot.clone();
        short_inventory.segments.remove("left-delta-1");
        assert!(
            fresh(&short_inventory).is_err(),
            "missing segment must be rejected"
        );

        let mut truncated = snapshot.clone();
        let segment = truncated.segments.get_mut("left-delta-1").unwrap();
        let mut bytes = segment.bytes().to_vec();
        bytes.truncate(bytes.len() - 1);
        *segment = StateSegment::new(bytes);
        assert!(
            fresh(&truncated).is_err(),
            "truncated segment must be rejected"
        );

        let mut wrong_layout = snapshot.clone();
        wrong_layout
            .inline_metadata
            .insert("layout_version".into(), 2.into());
        assert!(
            fresh(&wrong_layout).is_err(),
            "layout bump must be rejected"
        );

        let mut wrong_metrics = snapshot.clone();
        wrong_metrics
            .inline_metadata
            .entry("metrics".into())
            .or_default()["left"]["retained_rows"] = 99.into();
        assert!(
            fresh(&wrong_metrics).is_err(),
            "inconsistent retained metrics must be rejected"
        );

        let mut wrong_limits = snapshot.clone();
        wrong_limits
            .inline_metadata
            .entry("spec".into())
            .or_default()["limits"]["max_state_rows_per_side"] = 5.into();
        assert!(
            fresh(&wrong_limits).is_err(),
            "spec change must be rejected"
        );

        let mut bad_metadata = snapshot.clone();
        bad_metadata
            .inline_metadata
            .insert("layout_version".into(), "not-a-number".into());
        assert!(
            fresh(&bad_metadata).is_err(),
            "invalid metadata must be rejected"
        );

        assert!(fresh(&snapshot).is_ok(), "the untampered snapshot restores");
    }

    #[test]
    fn reset_clears_state_for_reuse() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let record = left_batch(vec![0]).table_payload().unwrap().batches()[0].slice(0, 1);
        operator.state.left.push(StoredRow {
            encoded_key: Arc::new(encode_join_key_v1(&record, 0, &[0]).unwrap().into()),
            record: record.into(),
            event_time: EventTime::from_micros(0),
            row_id: 0,
            charge: 64,
        });
        operator.state.metrics.left.retained_rows = 1;

        operator.reset().unwrap();

        assert!(operator.state.left.is_empty());
        assert_eq!(operator.state.metrics.left.retained_rows, 0);
    }

    #[test]
    fn unchanged_opposite_state_reuses_join_key_arrays() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let first_record = right_batch(vec![0]).table_payload().unwrap().batches()[0].clone();
        operator.state.right.push(StoredRow {
            encoded_key: Arc::new(encode_join_key_v1(&first_record, 0, &[0]).unwrap().into()),
            record: first_record.into(),
            event_time: EventTime::from_micros(0),
            row_id: 0,
            charge: 64,
        });
        let plan = operator.side_plan("left").unwrap();
        let first = operator.opposite_state_keys(&plan).unwrap();
        let reused = operator.opposite_state_keys(&plan).unwrap();
        assert!(Arc::ptr_eq(first.column(0), reused.column(0)));

        let second_record = right_batch(vec![1]).table_payload().unwrap().batches()[0].clone();
        operator.state.right.push(StoredRow {
            encoded_key: Arc::new(encode_join_key_v1(&second_record, 0, &[0]).unwrap().into()),
            record: second_record.into(),
            event_time: EventTime::from_micros(1),
            row_id: 1,
            charge: 64,
        });
        let rebuilt = operator.opposite_state_keys(&plan).unwrap();
        assert!(!Arc::ptr_eq(first.column(0), rebuilt.column(0)));
        assert_eq!(rebuilt.num_rows(), 2);
    }

    #[tokio::test]
    async fn admitted_rows_release_the_previous_key_cache() {
        let mut operator =
            StreamJoinOperator::new("match", left_schema(), right_schema(), spec()).unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());
        operator
            .process_data("left", left_batch(vec![0]), &context, &mut collector)
            .await
            .unwrap();
        let plan = operator.side_plan("right").unwrap();
        operator.opposite_state_keys(&plan).unwrap();
        assert!(operator.retained_key_cache.left.is_some());
        operator
            .process_data("left", left_batch(vec![1]), &context, &mut collector)
            .await
            .unwrap();
        assert!(operator.retained_key_cache.left.is_none());
    }

    #[tokio::test]
    async fn variable_width_payloads_are_charged_and_limited_deterministically() {
        let payload_schema = Arc::new(Schema::new(vec![
            Field::new("account_id", DataType::Int64, false),
            Field::new(
                "authorized_at",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("notes", DataType::Utf8, true),
            Field::new("blob", DataType::Binary, true),
            Field::new("tag", DataType::FixedSizeBinary(4), true),
        ]));
        let keys_schema = Arc::new(Schema::new(vec![
            Field::new("account_id", DataType::Int64, false),
            Field::new(
                "paid_at",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("status", DataType::Utf8, true),
        ]));
        let tiny = StreamJoinSpec::inner(
            ["account_id"],
            ["account_id"],
            "authorized_at",
            "paid_at",
            JoinTimeBounds::new(Duration::from_mins(5), Duration::from_mins(1)).unwrap(),
            JoinStateLimits::new(100, 96, 1_000).unwrap(),
        )
        .unwrap();
        let mut operator =
            StreamJoinOperator::new("match", Arc::clone(&payload_schema), keys_schema, tiny)
                .unwrap();
        let job_context = job();
        let context = StreamOperatorContext::new(&job_context, "match", None);
        let mut collector = EdgeCollector::new(operator.output_ports().to_vec());

        let batch = Batch::table(
            vec![
                RecordBatch::try_new(
                    payload_schema,
                    vec![
                        Arc::new(Int64Array::from(vec![7])),
                        Arc::new(TimestampMicrosecondArray::from(vec![0]).with_timezone("UTC")),
                        Arc::new(StringArray::from(vec!["0123456789"])),
                        Arc::new(BinaryArray::from_opt_vec(vec![Some(&[0_u8; 8][..])])),
                        Arc::new(
                            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                                vec![Some([1_u8; 4])].into_iter(),
                                4,
                            )
                            .unwrap(),
                        ),
                    ],
                )
                .unwrap(),
            ],
            BatchMetadata::default(),
        )
        .unwrap();

        let failure = operator
            .process_data("left", batch, &context, &mut collector)
            .await
            .unwrap_err();
        assert_eq!(
            reason_of(&failure),
            Some(crate::StreamingFailureReason::JoinStateLimitExceeded)
        );
        let metadata = checkpoint_metadata(&mut operator, 1);
        assert_eq!(metadata["metrics"]["left"]["retained_rows"], 0);
    }
}
#[cfg(test)]
use std::{collections::BTreeMap, io::Cursor, mem::size_of};
use std::{collections::BTreeSet, fmt, sync::Arc, time::Duration};

use async_trait::async_trait;
use datafusion::arrow::{
    array::{
        Array, ArrayAccessor, ArrayRef, BinaryArray, BinaryViewArray, DictionaryArray,
        FixedSizeListArray, LargeBinaryArray, LargeListArray, LargeListViewArray, LargeStringArray,
        ListArray, ListViewArray, MapArray, PrimitiveArray, RunArray, StringArray, StringViewArray,
        StructArray, TimestampMicrosecondArray, TimestampMillisecondArray,
        TimestampNanosecondArray, TimestampSecondArray, UnionArray, new_empty_array,
    },
    compute::concat,
    datatypes::{
        ArrowPrimitiveType, DataType, Field, Int32Type, IntervalUnit, Schema, SchemaRef, TimeUnit,
        TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
        TimestampSecondType,
    },
    record_batch::RecordBatch,
};
#[cfg(test)]
use datafusion::arrow::{
    array::{BooleanArray, UInt64Array},
    datatypes::{
        Date32Type, Date64Type, Int8Type, Int16Type, Int64Type, UInt8Type, UInt16Type, UInt32Type,
        UInt64Type,
    },
    ipc::reader::StreamReader,
};
use datafusion::execution::memory_pool::MemoryReservation;
#[cfg(test)]
use datafusion::execution::memory_pool::UnboundedMemoryPool;
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, de::Error as _};
use serde_json::Value;

use crate::{
    Batch, BatchKind, CalcFlowError, DataFusionConfig, Epoch, EventTime, IngressProgress,
    IngressProgressSnapshot, JsonMap, OperatorStateSnapshot, Port, Result, StreamCollector,
    StreamOperator, StreamOperatorContext, UdfRegistrySnapshot,
};
#[cfg(test)]
use crate::{
    BatchMetadata, StateSegment, StreamJobContext,
    expression::{ValidatedQuery, parse_select_query},
};

#[cfg(test)]
use std::collections::HashMap;

use super::{OperatorMetadata, StreamRuntimeState, is_portable_identifier, validate_operator_name};

#[derive(Default)]
#[cfg(test)]
struct KeyDiagnostics {
    dictionary_grant_refusals: u64,
    needs_rebuild_routes: u64,
    legacy_key_encodings: u64,
    sql_probe_table_builds: u64,
    rebuild_attempts: u64,
    rebuild_completions: u64,
    closed_restore_routes: u64,
}

#[cfg(test)]
#[derive(Clone, Copy, Default)]
struct JoinWork {
    retained_visits: usize,
    retained_chunk_visits: usize,
    retained_descriptor_views: usize,
    retained_sparse_checks: usize,
    expiration_head_steps: usize,
    native_dense_repairs: usize,
    tombstone_appends: usize,
    tombstone_peak: usize,
    expiration_run_cuts: usize,
    key_encodings: usize,
    time_decoders: usize,
    sql_probe_table_builds: usize,
    native_range_visits: usize,
    native_boundary_visits: usize,
    admission_mask_blocks: usize,
    native_shifted_entries: usize,
    native_eviction_comparisons: usize,
    native_funding_refunds: usize,
    output_column_views: usize,
    output_column_takes: usize,
    output_column_interleaves: usize,
    output_peak_bytes: usize,
    output_source_lookups: usize,
    native_key_lookups: usize,
    native_content_hashes: usize,
    dictionary_snapshot_visits: usize,
    dictionary_capacity_replacements: usize,
    dictionary_reference_visits: usize,
    dictionary_unlink_visits: usize,
    scalar_admissions: usize,
    generic_fast_rows: usize,
    admission_grants: usize,
    admitted_row_records: usize,
    admission_segment_lookups: usize,
    sql_probe_segment_selects: usize,
    output_row_batch_views: usize,
    sparse_index_writes: usize,
    sparse_prefix_promoted: usize,
    quantum_steps: usize,
    quantum_boundaries: usize,
    borrowed_key_hashes: usize,
    borrowed_key_equalities: usize,
    key_type_resolutions: usize,
    arena_frames: usize,
    normalized_time_visits: usize,
    temporal_mask_visits: usize,
    scalar_charge_cells: usize,
    charge_column_resolutions: usize,
    charge_bitmap_words: usize,
    charge_sparse_validity_visits: usize,
    charge_offset_reads: usize,
    charge_range_sums: usize,
    charge_nested_rows: usize,
    charge_scalar_fallbacks: usize,
    dictionary_probes: usize,
}

#[cfg(test)]
thread_local! {
    static JOIN_WORK: std::cell::Cell<JoinWork> = const { std::cell::Cell::new(JoinWork {
        retained_visits: 0, retained_chunk_visits: 0, retained_descriptor_views: 0, retained_sparse_checks: 0, expiration_head_steps: 0, native_dense_repairs: 0, tombstone_appends: 0, tombstone_peak: 0, expiration_run_cuts: 0, key_encodings: 0, time_decoders: 0,
        sql_probe_table_builds: 0, native_range_visits: 0, native_boundary_visits: 0,
        admission_mask_blocks: 0, native_shifted_entries: 0,
        native_eviction_comparisons: 0, native_funding_refunds: 0,
        output_column_views: 0, output_column_takes: 0, output_column_interleaves: 0,
        output_peak_bytes: 0,
        output_source_lookups: 0,
        native_key_lookups: 0,
        native_content_hashes: 0, dictionary_snapshot_visits: 0, dictionary_capacity_replacements: 0, dictionary_reference_visits: 0, dictionary_unlink_visits: 0,
        scalar_admissions: 0, generic_fast_rows: 0, admission_grants: 0,
        admitted_row_records: 0, admission_segment_lookups: 0, sql_probe_segment_selects: 0, output_row_batch_views: 0, sparse_index_writes: 0, sparse_prefix_promoted: 0,
        quantum_steps: 0, quantum_boundaries: 0,
        borrowed_key_hashes: 0, borrowed_key_equalities: 0,
        key_type_resolutions: 0, arena_frames: 0,
        normalized_time_visits: 0, temporal_mask_visits: 0,
        scalar_charge_cells: 0,
        charge_column_resolutions: 0, charge_bitmap_words: 0,
        charge_sparse_validity_visits: 0, charge_offset_reads: 0,
        charge_range_sums: 0, charge_nested_rows: 0, charge_scalar_fallbacks: 0,
        dictionary_probes: 0,
    }) };
}

#[cfg(test)]
fn join_work() -> JoinWork {
    JOIN_WORK.get()
}

#[cfg(test)]
fn reset_join_work() {
    JOIN_WORK.set(JoinWork::default());
}

#[cfg(test)]
fn note_join_work(note: impl FnOnce(&mut JoinWork)) {
    let mut work = join_work();
    note(&mut work);
    JOIN_WORK.set(work);
}

/// The fixed logical bookkeeping charge for one retained Join row.
pub const STREAM_JOIN_STATE_ROW_OVERHEAD_BYTES_V1: u64 = 64;

/// Largest integer that round-trips exactly through ordinary JSON numbers.
pub const STREAM_JOIN_MAX_SAFE_JSON_INTEGER: u64 = 9_007_199_254_740_991;

/// Supported Join semantics.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StreamJoinType {
    /// Emit every pair with equal non-null keys and an event time inside the
    /// configured inclusive interval.
    Inner,
    /// Emit each left row once, when its first eligible right match is observed.
    LeftSemi,
    /// Emit each left row once absence of an eligible right witness is established.
    LeftAnti,
}

impl StreamJoinType {
    const fn native_layout(self) -> u32 {
        match self {
            Self::Inner => 12,
            Self::LeftSemi => 13,
            Self::LeftAnti => 14,
        }
    }
}

/// Inclusive event-time distance around one left row.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JoinTimeBounds {
    #[schemars(range(min = 0, max = 9_007_199_254_740_991_u64))]
    before_micros: u64,
    #[schemars(range(min = 0, max = 9_007_199_254_740_991_u64))]
    after_micros: u64,
}

impl JoinTimeBounds {
    /// Creates exact, non-negative microsecond bounds.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when either duration has
    /// sub-microsecond precision or exceeds the exact JSON integer domain.
    pub fn new(before: Duration, after: Duration) -> Result<Self> {
        Ok(Self {
            before_micros: exact_safe_duration_micros(before, "stream_join.bounds.before_micros")?,
            after_micros: exact_safe_duration_micros(after, "stream_join.bounds.after_micros")?,
        })
    }

    pub(crate) fn from_micros(before_micros: u64, after_micros: u64) -> Result<Self> {
        validate_safe_integer(before_micros, false, "stream_join.bounds.before_micros")?;
        validate_safe_integer(after_micros, false, "stream_join.bounds.after_micros")?;
        Ok(Self {
            before_micros,
            after_micros,
        })
    }

    /// Returns the exact preceding distance in microseconds.
    pub const fn before_micros(self) -> u64 {
        self.before_micros
    }

    /// Returns the exact following distance in microseconds.
    pub const fn after_micros(self) -> u64 {
        self.after_micros
    }

    /// Returns the preceding distance.
    pub const fn before(self) -> Duration {
        Duration::from_micros(self.before_micros)
    }

    /// Returns the following distance.
    pub const fn after(self) -> Duration {
        Duration::from_micros(self.after_micros)
    }

    #[cfg(test)]
    pub(crate) fn contains_pair(self, left_micros: i64, right_micros: i64) -> bool {
        let left = i128::from(left_micros);
        let right = i128::from(right_micros);
        right >= left - i128::from(self.before_micros)
            && right <= left + i128::from(self.after_micros)
    }
}

impl<'de> Deserialize<'de> for JoinTimeBounds {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            before_micros: u64,
            after_micros: u64,
        }

        let fields = Fields::deserialize(deserializer)?;
        Self::from_micros(fields.before_micros, fields.after_micros).map_err(D::Error::custom)
    }
}

/// Hard logical state and per-input fan-out limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, JsonSchema)]
#[allow(
    clippy::struct_field_names,
    reason = "the frozen public JSON field names all use the max_ limit prefix"
)]
#[serde(deny_unknown_fields)]
pub struct JoinStateLimits {
    #[schemars(range(min = 1, max = 9_007_199_254_740_991_u64))]
    max_state_rows_per_side: u64,
    #[schemars(range(min = 1, max = 9_007_199_254_740_991_u64))]
    max_state_bytes_per_side: u64,
    #[schemars(range(min = 1, max = 9_007_199_254_740_991_u64))]
    max_matches_per_input_batch: u64,
}

impl JoinStateLimits {
    /// Creates required positive Join limits.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] when a value is zero or is
    /// larger than [`STREAM_JOIN_MAX_SAFE_JSON_INTEGER`].
    pub fn new(
        max_state_rows_per_side: u64,
        max_state_bytes_per_side: u64,
        max_matches_per_input_batch: u64,
    ) -> Result<Self> {
        validate_safe_integer(
            max_state_rows_per_side,
            true,
            "stream_join.limits.max_state_rows_per_side",
        )?;
        validate_safe_integer(
            max_state_bytes_per_side,
            true,
            "stream_join.limits.max_state_bytes_per_side",
        )?;
        validate_safe_integer(
            max_matches_per_input_batch,
            true,
            "stream_join.limits.max_matches_per_input_batch",
        )?;
        Ok(Self {
            max_state_rows_per_side,
            max_state_bytes_per_side,
            max_matches_per_input_batch,
        })
    }

    /// Maximum retained rows on either side.
    pub const fn max_state_rows_per_side(self) -> u64 {
        self.max_state_rows_per_side
    }

    /// Maximum logical retained bytes on either side.
    pub const fn max_state_bytes_per_side(self) -> u64 {
        self.max_state_bytes_per_side
    }

    /// Maximum pairs one accepted input batch may emit.
    pub const fn max_matches_per_input_batch(self) -> u64 {
        self.max_matches_per_input_batch
    }
}

impl<'de> Deserialize<'de> for JoinStateLimits {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[allow(
            clippy::struct_field_names,
            reason = "the wire DTO must preserve the frozen max_ field names"
        )]
        #[serde(deny_unknown_fields)]
        struct Fields {
            max_state_rows_per_side: u64,
            max_state_bytes_per_side: u64,
            max_matches_per_input_batch: u64,
        }

        let fields = Fields::deserialize(deserializer)?;
        Self::new(
            fields.max_state_rows_per_side,
            fields.max_state_bytes_per_side,
            fields.max_matches_per_input_batch,
        )
        .map_err(D::Error::custom)
    }
}

/// Immutable declaration for a two-input bounded event-time Join.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StreamJoinSpec {
    join_type: StreamJoinType,
    left_keys: Vec<String>,
    right_keys: Vec<String>,
    left_event_time: String,
    right_event_time: String,
    bounds: JoinTimeBounds,
    limits: JoinStateLimits,
    left_prefix: String,
    right_prefix: String,
}

impl StreamJoinSpec {
    /// Canonical `left_prefix` default materialized after a clean raw pass.
    pub const DEFAULT_LEFT_PREFIX: &'static str = "left";

    /// Canonical `right_prefix` default materialized after a clean raw pass.
    pub const DEFAULT_RIGHT_PREFIX: &'static str = "right";

    /// Creates an inner Join with canonical `left` and `right` prefixes.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for empty, duplicate, or
    /// unequally sized key declarations and invalid event-time names.
    pub fn inner<L, R, LI, RI>(
        left_keys: L,
        right_keys: R,
        left_event_time: &str,
        right_event_time: &str,
        bounds: JoinTimeBounds,
        limits: JoinStateLimits,
    ) -> Result<Self>
    where
        L: IntoIterator<Item = LI>,
        R: IntoIterator<Item = RI>,
        LI: Into<String>,
        RI: Into<String>,
    {
        Self::new(
            StreamJoinType::Inner,
            left_keys,
            right_keys,
            left_event_time,
            right_event_time,
            bounds,
            limits,
        )
    }

    /// Creates a bounded event-time Join of the selected type.
    ///
    /// A left semi Join emits the left row after its first witness. A left anti
    /// Join returns an unwitnessed row once its interval has closed. Both use the left schema.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for invalid key or time column names.
    ///
    /// # Example
    /// ```
    /// # use calc_flow::{JoinStateLimits, JoinTimeBounds, Result, StreamJoinSpec, StreamJoinType};
    /// # fn example(bounds: JoinTimeBounds, limits: JoinStateLimits) -> Result<()> {
    /// let spec = StreamJoinSpec::new(
    ///     StreamJoinType::LeftSemi, ["asset"], ["symbol"], "trade_time", "quote_time",
    ///     bounds, limits,
    /// )?;
    /// assert_eq!(spec.join_type(), StreamJoinType::LeftSemi);
    /// # Ok(())
    /// # }
    /// ```
    pub fn new<L, R, LI, RI>(
        join_type: StreamJoinType,
        left_keys: L,
        right_keys: R,
        left_event_time: &str,
        right_event_time: &str,
        bounds: JoinTimeBounds,
        limits: JoinStateLimits,
    ) -> Result<Self>
    where
        L: IntoIterator<Item = LI>,
        R: IntoIterator<Item = RI>,
        LI: Into<String>,
        RI: Into<String>,
    {
        let left_keys = left_keys.into_iter().map(Into::into).collect::<Vec<_>>();
        let right_keys = right_keys.into_iter().map(Into::into).collect::<Vec<_>>();
        validate_key_names(&left_keys, &right_keys)?;
        validate_column_name(left_event_time, "stream_join.left_event_time")?;
        validate_column_name(right_event_time, "stream_join.right_event_time")?;
        Ok(Self {
            join_type,
            left_keys,
            right_keys,
            left_event_time: left_event_time.into(),
            right_event_time: right_event_time.into(),
            bounds,
            limits,
            left_prefix: "left".into(),
            right_prefix: "right".into(),
        })
    }

    /// Replaces both output prefixes without mutating the original value.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] unless both values are
    /// distinct portable identifiers.
    pub fn with_prefixes(mut self, left_prefix: &str, right_prefix: &str) -> Result<Self> {
        validate_prefixes(left_prefix, right_prefix)?;
        self.left_prefix = left_prefix.into();
        self.right_prefix = right_prefix.into();
        Ok(self)
    }

    pub const fn join_type(&self) -> StreamJoinType {
        self.join_type
    }

    pub fn left_keys(&self) -> &[String] {
        &self.left_keys
    }

    pub fn right_keys(&self) -> &[String] {
        &self.right_keys
    }

    pub fn left_event_time(&self) -> &str {
        &self.left_event_time
    }

    pub fn right_event_time(&self) -> &str {
        &self.right_event_time
    }

    pub const fn bounds(&self) -> JoinTimeBounds {
        self.bounds
    }

    pub const fn limits(&self) -> JoinStateLimits {
        self.limits
    }

    pub fn left_prefix(&self) -> &str {
        &self.left_prefix
    }

    pub fn right_prefix(&self) -> &str {
        &self.right_prefix
    }
}

impl<'de> Deserialize<'de> for StreamJoinSpec {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            join_type: StreamJoinType,
            left_keys: Vec<String>,
            right_keys: Vec<String>,
            left_event_time: String,
            right_event_time: String,
            bounds: JoinTimeBounds,
            limits: JoinStateLimits,
            #[serde(default = "default_left_prefix")]
            left_prefix: String,
            #[serde(default = "default_right_prefix")]
            right_prefix: String,
        }

        let fields = Fields::deserialize(deserializer)?;
        Self::new(
            fields.join_type,
            fields.left_keys,
            fields.right_keys,
            &fields.left_event_time,
            &fields.right_event_time,
            fields.bounds,
            fields.limits,
        )
        .and_then(|spec| spec.with_prefixes(&fields.left_prefix, &fields.right_prefix))
        .map_err(D::Error::custom)
    }
}

/// Payload-free status snapshot for one side of a retained Join state
/// (api note "Payload-free Join status").
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct StreamJoinSideStatus {
    /// Logically retained rows on this side.
    pub retained_rows: u64,
    /// Versioned logical byte charge of the retained rows.
    pub retained_bytes: u64,
    /// Rows removed by watermark eviction or a side End.
    pub evicted_rows: u64,
    /// Rows dropped as late under this side's watermark.
    pub late_rows: u64,
    /// Input batches that contained at least one late row.
    pub late_affected_batches: u64,
    /// Largest observed lateness, if any late row was seen.
    pub max_lateness: Option<Duration>,
    /// Rows dropped because their event time was null.
    pub null_event_time_rows: u64,
    /// Rows dropped because a key component was null.
    pub null_key_rows: u64,
    /// Most recent accepted ingress watermark, if one has been established.
    pub watermark_micros: Option<EventTime>,
    /// Whether this input is currently idle; idle preserves its watermark.
    pub idle: bool,
    /// Whether this input has permanently ended.
    pub ended: bool,
}

/// Payload-free Join status for one node (api note "Payload-free Join status").
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct StreamJoinStatus {
    /// Retained left-side state.
    pub left: StreamJoinSideStatus,
    /// Retained right-side state.
    pub right: StreamJoinSideStatus,
    /// Match rows emitted so far.
    pub emitted_match_rows: u64,
    /// State-limit admission failures.
    pub state_limit_failures: u64,
    /// Match-limit admission failures.
    pub match_limit_failures: u64,
}

impl StreamJoinStatus {
    pub(crate) fn with_ingress_progress(mut self, progress: &IngressProgressSnapshot) -> Self {
        for (name, side) in [("left", &mut self.left), ("right", &mut self.right)] {
            if let Some(ingress) = progress.get(name) {
                side.watermark_micros = ingress.watermark();
                side.idle = ingress.state() == crate::IngressState::Idle;
                side.ended = ingress.state() == crate::IngressState::Ended;
            }
        }
        self
    }
}

fn side_status(metrics: &SideMetrics) -> StreamJoinSideStatus {
    StreamJoinSideStatus {
        retained_rows: metrics.retained_rows,
        retained_bytes: metrics.retained_bytes,
        evicted_rows: metrics.evicted_rows,
        late_rows: metrics.late_rows,
        late_affected_batches: metrics.late_affected_batches,
        max_lateness: metrics.max_lateness_micros.map(Duration::from_micros),
        null_event_time_rows: metrics.null_event_time_rows,
        null_key_rows: metrics.null_key_rows,
        watermark_micros: None,
        idle: false,
        ended: false,
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Eq, PartialEq)]
enum RunCoreMode {
    Legacy,
    Columnar,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct HotProjection {
    pub(crate) sequence: usize,
    pub(crate) right_sequence: Option<usize>,
    pub(crate) left_price: usize,
    pub(crate) right_price: usize,
}

/// Stateful two-input bounded event-time Join.
pub struct StreamJoinOperator {
    name: String,
    spec: StreamJoinSpec,
    input_ports: [Port; 2],
    output_ports: [Port; 1],
    logical_output_schema: SchemaRef,
    output_columns: Option<Arc<[usize]>>,
    hot_projection: Option<HotProjection>,
    hot_output_packing: HotOutputPacking,
    #[cfg(test)]
    payload_projection: Option<Arc<state_projection::Layout>>,
    #[cfg(test)]
    checkpoint_identity: checkpoint_v2::HistoryIdentity,
    compiled: CompiledJoin,
    #[cfg(test)]
    payload_schema_bytes: [Option<usize>; 2],
    #[cfg(test)]
    payload_native_eligible: bool,
    runtime: StreamRuntimeState,
    state: StreamJoinState,
    run_core: Option<Box<production::RunCore>>,
    #[cfg(test)]
    run_core_enabled: RunCoreMode,
    #[cfg(test)]
    retained_key_cache: RetainedKeyCache,
    #[cfg(test)]
    key_dictionary: key_dictionary::Dictionary,
    #[cfg(test)]
    key_bindings: key_dictionary::Bindings,
    #[cfg(test)]
    key_work: KeyDiagnostics,
    #[cfg(test)]
    key_dictionary_needs_rebuild: bool,
    #[cfg(test)]
    legacy_restore_capture: Option<key_restore::Capture>,
    ingress_progress: IngressProgressSnapshot,
    #[cfg(test)]
    compaction_release: Option<tokio::sync::oneshot::Receiver<()>>,
    #[cfg(test)]
    compaction_cleanup: Option<crate::runtime::streaming::gather_work::AttemptCleanup>,
    #[cfg(test)]
    probe_control: Option<Arc<MemoryReservation>>,
    #[cfg(test)]
    probe_test_hook: Option<data_work::TestHook>,
    #[cfg(test)]
    probe_unit_test_hook: Option<data_work::UnitTestHook>,
    #[cfg(test)]
    probe_result_test_gate: Option<Arc<data_work::ResultTestGate>>,
    #[cfg(test)]
    key_restore_test_hook: Option<key_restore::TestHook>,
    #[cfg(test)]
    v2_containers: Option<Arc<checkpoint_v2::ContainerFunding>>,
    #[cfg(test)]
    v2_writer: checkpoint_v2::WriterState,
    #[cfg(test)]
    checkpoint_v1_test_producer: bool,
    #[cfg(test)]
    checkpoint_gate: Option<std::sync::Mutex<checkpoint_compaction::TestGate>>,
    #[cfg(test)]
    checkpoint_retirement_gate: Option<std::sync::Mutex<checkpoint_compaction::TestRetirementGate>>,
    #[cfg(test)]
    metadata_test_hook: Option<MetadataTestHook>,
    #[cfg(test)]
    schema_test_hook: Option<SchemaTestHook>,
    #[cfg(test)]
    decoded_row_test_hook: Option<DecodedRowTestHook>,
    #[cfg(test)]
    checkpoint_writer_test_hook: Option<checkpoint_v2::WriterTestHook>,
    #[cfg(test)]
    checkpoint_writer_base_test_hook: Option<checkpoint_v2::WriterTestHook>,
}

#[cfg(test)]
const MAX_RETAINED_KEY_CACHE_BYTES_PER_SIDE: usize = 32 * 1024 * 1024;

#[cfg(test)]
#[derive(Default)]
struct RetainedKeyCache {
    left: Option<CachedRetainedKeys>,
    right: Option<CachedRetainedKeys>,
}

#[cfg(test)]
struct CachedRetainedKeys {
    row_ids: Vec<u64>,
    batch: RecordBatch,
    scratch_funding: Option<Arc<sql_key_scratch::ScratchFunding>>,
}

#[cfg(test)]
struct SqlKeyOwners {
    _retained: Arc<StateRows>,
    admitted: AdmittedBatch,
    scratch: Option<Arc<sql_key_scratch::ScratchFunding>>,
}

#[cfg(test)]
impl SqlKeyOwners {
    fn finish(self) -> AdmittedBatch {
        let Self {
            _retained: retained,
            admitted,
            scratch,
        } = self;
        drop(retained);
        drop(scratch);
        admitted
    }
}

#[derive(Clone)]
struct CompiledJoin {
    left_key_indices: Vec<usize>,
    right_key_indices: Vec<usize>,
    left_event_time_index: usize,
    right_event_time_index: usize,
    #[cfg(test)]
    equality_query: ValidatedQuery,
}

/// Scratch-table alias holding the admitted rows of the current input batch.
#[cfg(test)]
const PROBE_TABLE: &str = "probe_input";
/// Scratch-table alias holding the opposite side's retained state rows.
#[cfg(test)]
const STATE_TABLE: &str = "state_input";
/// Renamed key column prefix shared by both scratch tables.
#[cfg(test)]
const KEY_COLUMN_PREFIX: &str = "__cf_join_key_";
/// Position of one admitted row inside [`PROBE_TABLE`].
#[cfg(test)]
const PROBE_POS_COLUMN: &str = "__cf_join_pos";
/// Retained-state row id inside [`STATE_TABLE`].
#[cfg(test)]
const STATE_RID_COLUMN: &str = "__cf_join_row_id";

/// One incoming row that passed null-key, null-event-time, and lateness admission.
#[cfg(test)]
struct AdmittedRow {
    record: columnar::RowPayload,
    event_time: EventTime,
    row_id: u64,
    retain: bool,
}

/// Scratch accumulator for one input batch's admission pass.
struct AdmissionBundle {
    quantum: columnar_quantum::Quantum,
    next_row_id: u64,
    metrics: SideMetrics,
    admitted: AdmittedBatch,
    absent_null_ids: Vec<u64>,
    had_late: bool,
}

/// Why an incoming physical row was dropped during admission.
#[derive(Clone, Copy)]
enum DropKind {
    NullEventTime,
    NullKey,
    Late(u64),
}

/// Classified disposition of one incoming physical row.
enum RowAdmission {
    Dropped(DropKind),
    Unmatchable,
    Admitted(EventTime),
}

/// One time-qualified key-equal pair, ordered for emission.
#[cfg(test)]
#[derive(Clone, Copy)]
struct MatchedPair {
    pos: usize,
    opposite_index: usize,
}

#[derive(Clone)]
#[cfg(test)]
struct StoredRow {
    record: columnar::RowPayload,
    event_time: EventTime,
    row_id: u64,
    charge: u64,
    encoded_key: Arc<columnar::FramedKey>,
}

/// One side of the Join state, in durable-identity order.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum JoinSide {
    Left,
    Right,
}

impl JoinSide {
    #[cfg(test)]
    const fn as_str(self) -> &'static str {
        match self {
            JoinSide::Left => "left",
            JoinSide::Right => "right",
        }
    }

    const fn index(self) -> usize {
        match self {
            JoinSide::Left => 0,
            JoinSide::Right => 1,
        }
    }
}

/// One dirty state change since the last captured checkpoint (spec FR45).
///
/// Test-only oracle shape: production derives the same ops from the live
/// state at capture (spec FR3), so this type survives only as the
/// byte-equivalence oracle and as a constructor for encoder tests.
#[cfg(test)]
#[derive(Clone)]
enum PendingOp {
    Upsert {
        side: JoinSide,
        row_id: u64,
        event_time: EventTime,
        encoded_key: Arc<columnar::FramedKey>,
        record: columnar::RowPayload,
        charge: u64,
    },
    Tombstone {
        side: JoinSide,
        row_id: u64,
        event_time: EventTime,
        encoded_key: Arc<columnar::FramedKey>,
    },
}

#[cfg(test)]
impl PendingOp {
    fn identity(&self) -> (JoinSide, u64) {
        match self {
            PendingOp::Upsert { side, row_id, .. } | PendingOp::Tombstone { side, row_id, .. } => {
                (*side, *row_id)
            }
        }
    }

    #[cfg(test)]
    const fn side(&self) -> JoinSide {
        match self {
            PendingOp::Upsert { side, .. } | PendingOp::Tombstone { side, .. } => *side,
        }
    }
}

/// Test-only arrival-order log the pre-change production code maintained:
/// the oracle replays schedules through it and compares encodings (spec
/// FR4).
#[cfg(test)]
#[derive(Default)]
struct PendingLog {
    slots: Vec<Option<PendingEntry>>,
    free: Vec<usize>,
    upserts: HashMap<(JoinSide, u64), usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

#[cfg(test)]
struct PendingEntry {
    op: PendingOp,
    previous: Option<usize>,
    next: Option<usize>,
}

#[cfg(test)]
impl PendingLog {
    fn iter(&self) -> impl Iterator<Item = &PendingOp> {
        let mut next = self.head;
        std::iter::from_fn(move || {
            let entry = self.slots[next?].as_ref().expect("live pending link");
            next = entry.next;
            Some(&entry.op)
        })
    }

    fn push(&mut self, op: PendingOp) {
        let slot = self.free.pop().unwrap_or(self.slots.len());
        if matches!(&op, PendingOp::Upsert { .. }) {
            let previous = self.upserts.insert(op.identity(), slot);
            debug_assert!(previous.is_none(), "pending upsert identities are unique");
        }
        let entry = Some(PendingEntry {
            op,
            previous: self.tail,
            next: None,
        });
        if slot == self.slots.len() {
            self.slots.push(entry);
        } else {
            self.slots[slot] = entry;
        }
        if let Some(tail) = self.tail {
            self.slots[tail].as_mut().expect("live pending tail").next = Some(slot);
        } else {
            self.head = Some(slot);
        }
        self.tail = Some(slot);
    }

    fn remove_upsert(&mut self, identity: (JoinSide, u64)) -> bool {
        let Some(slot) = self.upserts.remove(&identity) else {
            return false;
        };
        let entry = self.slots[slot].take().expect("indexed pending upsert");
        if let Some(previous) = entry.previous {
            self.slots[previous]
                .as_mut()
                .expect("live previous pending entry")
                .next = entry.next;
        } else {
            self.head = entry.next;
        }
        if let Some(next) = entry.next {
            self.slots[next]
                .as_mut()
                .expect("live next pending entry")
                .previous = entry.previous;
        } else {
            self.tail = entry.previous;
        }
        self.free.push(slot);
        true
    }
}

/// Per-side compact columnar tombstone list (spec FR2): one entry per evicted
/// row whose `row_id` lies below the side's capture watermark. Entries drain
/// at each capture; the peak stays reservation-covered.
#[cfg(test)]
#[derive(Default)]
struct Tombstones {
    row_ids: Vec<u64>,
    times: Vec<i64>,
    keys: Vec<Arc<columnar::FramedKey>>,
    credit: Option<MemoryReservation>,
    charged: usize,
}

#[cfg(test)]
impl Tombstones {
    fn len(&self) -> usize {
        self.row_ids.len()
    }

    fn is_empty(&self) -> bool {
        self.row_ids.is_empty()
    }

    /// Extends the list's reservation-backed capacity for `count` further
    /// entries against the side's expiration credit before any mutation, so
    /// a refusal leaves the list untouched (spec FR8). Unfunded (legacy)
    /// sides skip the charge, mirroring the optional expiration credit.
    fn reserve(
        &mut self,
        origin: Option<&MemoryReservation>,
        count: usize,
        name: &str,
    ) -> Result<()> {
        let required = self
            .len()
            .checked_add(count)
            .ok_or_else(|| counter_overflow(name, "tombstone entries"))?;
        let capacity = self
            .keys
            .capacity()
            .max(required)
            .max(4)
            .checked_next_power_of_two()
            .ok_or_else(|| counter_overflow(name, "tombstone capacity"))?;
        if let Some(origin) = origin {
            let credit = self.credit.get_or_insert_with(|| origin.new_empty());
            let bytes = capacity
                .checked_sub(self.charged)
                .and_then(|delta| delta.checked_mul(3 * size_of::<u64>()))
                .ok_or_else(|| counter_overflow(name, "tombstone bytes"))?;
            checkpoint_v2::grow_expiration_credit(credit, bytes)?;
            self.charged = capacity;
        }
        for column_bytes in [
            self.row_ids
                .try_reserve_exact(capacity - self.row_ids.len()),
            self.times.try_reserve_exact(capacity - self.times.len()),
            self.keys.try_reserve_exact(capacity - self.keys.len()),
        ] {
            column_bytes.map_err(|_| counter_overflow(name, "tombstone capacity"))?;
        }
        if self.row_ids.capacity() > capacity
            || self.times.capacity() > capacity
            || self.keys.capacity() > capacity
        {
            return Err(CalcFlowError::Internal {
                message: format!("stream Join {name:?} tombstone capacity exceeded its credit"),
            });
        }
        Ok(())
    }

    /// Appends one entry; capacity must already be reserved.
    fn push(&mut self, row_id: u64, event_time: EventTime, key: Arc<columnar::FramedKey>) {
        #[cfg(test)]
        note_join_work(|work| work.tombstone_appends += 1);
        self.row_ids.push(row_id);
        self.times.push(event_time.as_micros());
        self.keys.push(key);
        #[cfg(test)]
        note_join_work(|work| work.tombstone_peak = work.tombstone_peak.max(self.len()));
    }

    /// Drains every entry at a capture, right-sizing the columns and the
    /// expiration credit to the drained run (spec FR8 keeps reservation
    /// before mutation). Holding the drained run's power-of-two capacity
    /// preserves steady-state reuse across captures, while releasing the
    /// capacity a whole-side flush spiked to instead of keeping it resident
    /// for the operator's lifetime.
    fn drain(&mut self) {
        let target = self.len().max(4).next_power_of_two();
        if self.charged > target {
            self.row_ids = Vec::with_capacity(target);
            self.times = Vec::with_capacity(target);
            self.keys = Vec::with_capacity(target);
            if let Some(credit) = self.credit.as_ref() {
                let bytes = (self.charged - target).saturating_mul(3 * size_of::<u64>());
                credit.shrink(bytes);
            }
            self.charged = target;
        } else {
            self.row_ids.clear();
            self.times.clear();
            self.keys.clear();
        }
    }

    fn entry(&self, index: usize) -> (u64, EventTime, &Arc<columnar::FramedKey>) {
        (
            self.row_ids[index],
            EventTime::from_micros(self.times[index]),
            &self.keys[index],
        )
    }
}

/// Lazy checkpoint delta state (spec FR1-FR3): a per-side capture watermark
/// plus compact tombstone lists replace the per-row pending log, and a
/// capture derives upserts from the live rows at or above the watermark.
///
/// Bulk encoding and compaction are prepared asynchronously before capture;
/// `checkpoint` only shares the prepared segment allocations and encodes the
/// derived delta.
#[derive(Default)]
#[cfg(test)]
struct DeltaTracking {
    base: BTreeMap<&'static str, StateSegment>,
    segments: BTreeMap<(u64, &'static str), StateSegment>,
    watermark: [u64; 2],
    dirty: [u64; 2],
    tombstones: [Tombstones; 2],
    segments_since_base: u32,
    needs_compaction: bool,
}

#[cfg(test)]
impl DeltaTracking {
    fn restored(
        next_row_ids: [u64; 2],
        base: BTreeMap<&'static str, StateSegment>,
        segments: BTreeMap<(u64, &'static str), StateSegment>,
        segments_since_base: u32,
    ) -> Self {
        Self {
            base,
            segments,
            // Restored rows always sit below the allocation frontier, so the
            // restored history already persists them (spec FR1/FR15).
            watermark: next_row_ids,
            dirty: [0; 2],
            tombstones: std::array::from_fn(|_| Tombstones::default()),
            segments_since_base,
            needs_compaction: false,
        }
    }

    fn note_admitted(&mut self, side: JoinSide, count: u64, name: &str) -> Result<()> {
        self.dirty[side.index()] = self.dirty[side.index()]
            .checked_add(count)
            .ok_or_else(|| counter_overflow(name, "dirty rows"))?;
        Ok(())
    }

    /// Preflights the aggregate removal of never-captured rows (spec FR2).
    fn dirty_after_eviction(&self, side: JoinSide, count: u64, name: &str) -> Result<u64> {
        self.dirty[side.index()]
            .checked_sub(count)
            .ok_or_else(|| counter_overflow(name, "dirty rows"))
    }

    fn is_clean(&self) -> bool {
        self.dirty == [0; 2] && self.tombstones.iter().all(Tombstones::is_empty)
    }

    /// Test view of the derived dirty window: the tombstone entries plus the
    /// uncaptured live rows that the old pending log held as upserts.
    #[cfg(test)]
    fn pending_count_for_test(&self) -> usize {
        self.dirty
            .iter()
            .map(|&count| usize::try_from(count).unwrap_or(usize::MAX))
            .sum::<usize>()
            + self.tombstones.iter().map(Tombstones::len).sum::<usize>()
    }

    /// Advances both watermarks to the allocation frontiers and drains the
    /// tombstone lists exactly where the pending log used to clear (spec
    /// FR5).
    fn drained_at_capture(&mut self, next_row_ids: [u64; 2]) {
        self.watermark = next_row_ids;
        self.dirty = [0; 2];
        for list in &mut self.tombstones {
            list.drain();
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
struct SideMetrics {
    retained_rows: u64,
    retained_bytes: u64,
    evicted_rows: u64,
    late_rows: u64,
    late_affected_batches: u64,
    max_lateness_micros: Option<u64>,
    null_event_time_rows: u64,
    null_key_rows: u64,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
struct JoinMetrics {
    left: SideMetrics,
    right: SideMetrics,
    emitted_match_rows: u64,
    state_limit_failures: u64,
    match_limit_failures: u64,
}

#[derive(Default)]
struct StreamJoinState {
    #[cfg(test)]
    left: RetainedRows,
    #[cfg(test)]
    right: RetainedRows,
    #[cfg(test)]
    left_expirations: ExpirationIndex,
    #[cfg(test)]
    right_expirations: ExpirationIndex,
    next_left_row_id: u64,
    next_right_row_id: u64,
    next_output_sequence: u64,
    metrics: JoinMetrics,
    ended: bool,
    #[cfg(test)]
    last_checkpoint_epoch: Option<Epoch>,
    #[cfg(test)]
    deltas: DeltaTracking,
}

#[cfg(test)]
#[derive(Default)]
struct RetainedRows(
    Arc<StateRows>,
    Option<Arc<native_lookup::NativeIndex>>,
    columnar::SparseQueue,
);

#[cfg(test)]
impl From<Vec<StoredRow>> for RetainedRows {
    fn from(rows: Vec<StoredRow>) -> Self {
        let mut state = StateRows::default();
        state.append(rows);
        Self(Arc::new(state), None, columnar::SparseQueue::default())
    }
}

#[cfg(test)]
impl RetainedRows {
    fn extend(&mut self, chunks: retained::Append, dictionary: &key_dictionary::Dictionary) {
        for owner in chunks.payload_owners() {
            #[cfg(test)]
            note_join_work(|work| work.retained_sparse_checks += 1);
            self.2.enqueue_if_due(owner);
        }
        if let Some(index) = &mut self.1 {
            Arc::get_mut(index)
                .expect("native probe released before retained append")
                .append_prepared_indices(&chunks, dictionary);
        }
        (**self).commit(chunks);
    }

    #[cfg(test)]
    fn remove_bound(&mut self, index: usize, bindings: &key_dictionary::SideBindings) -> StoredRow {
        let row = (**self).remove(index);
        if let Some(native) = &mut self.1 {
            let native = Arc::get_mut(native).expect("native probe released before eviction");
            native.remove_stable(&row, bindings.canonical(&row), |index| {
                bindings.canonical_key(self.0.row_id(index), self.0.key(index))
            });
        }
        row
    }

    fn remove_bulk(&mut self, groups: &BTreeMap<usize, [u64; 16]>) {
        let state = Arc::get_mut(&mut self.0).expect("compaction input released before eviction");
        state.remove_bulk(groups, &mut self.2);
    }

    fn clear(&mut self) {
        (**self).clear();
        self.1 = None;
        self.2.clear();
    }
}

#[cfg(test)]
impl std::ops::Deref for RetainedRows {
    type Target = StateRows;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[cfg(test)]
impl std::ops::DerefMut for RetainedRows {
    fn deref_mut(&mut self) -> &mut Self::Target {
        Arc::get_mut(&mut self.0).expect("compaction input released before retained mutation")
    }
}

#[cfg(test)]
impl IntoIterator for RetainedRows {
    type Item = StoredRow;
    type IntoIter = std::vec::IntoIter<StoredRow>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter().collect::<Vec<_>>().into_iter()
    }
}

#[cfg(test)]
impl Rows for RetainedRows {
    fn batches(&self) -> Box<dyn Iterator<Item = retained::RowBatch<'_>> + Send + '_> {
        self.0.batches()
    }

    fn references(&self) -> Box<dyn Iterator<Item = usize> + Send + '_> {
        self.0.references()
    }

    fn references_from(&self, watermark: u64) -> Box<dyn Iterator<Item = usize> + Send + '_> {
        self.0.references_from(watermark)
    }

    fn len(&self) -> usize {
        self.0.len()
    }
    fn row(&self, index: usize) -> StoredRow {
        self.0.row(index)
    }
    fn charge(&self, index: usize) -> u64 {
        self.0.charge(index)
    }
    fn identity(&self, index: usize) -> (EventTime, u64) {
        self.0.identity(index)
    }
    fn payload(&self, index: usize) -> PayloadRef<'_> {
        self.0.payload(index)
    }
    fn cursor_payload<'a>(
        &'a self,
        index: usize,
        cursor: &mut Option<(usize, &'a retained::Chunk)>,
    ) -> PayloadRef<'a> {
        self.0.cursor_payload(index, cursor)
    }
    fn key(&self, index: usize) -> &Arc<columnar::FramedKey> {
        self.0.key(index)
    }
    fn indexed(&self) -> Box<dyn Iterator<Item = (usize, StoredRow)> + Send + '_> {
        self.0.indexed()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct JoinCheckpointMetadata {
    layout_version: u32,
    spec: StreamJoinSpec,
    next_left_row_id: u64,
    next_right_row_id: u64,
    next_output_sequence: u64,
    metrics: JoinMetrics,
    ended: bool,
    epoch: u64,
}

#[cfg(test)]
pub(crate) fn with_one_gib_pool(mut operator: StreamJoinOperator) -> StreamJoinOperator {
    operator
        .runtime
        .initialize_benchmark_pool(Arc::new(
            datafusion::execution::memory_pool::GreedyMemoryPool::new(1 << 30),
        ))
        .unwrap();
    operator
}

#[cfg(test)]
type MetadataTestHook = Arc<dyn Fn(Option<&MemoryReservation>, bool) + Send + Sync>;

#[cfg(test)]
type SchemaTestHook = MetadataTestHook;

#[cfg(test)]
type DecodedRowTestHook =
    Arc<dyn Fn(Option<&MemoryReservation>, Option<(usize, usize)>, bool, bool) + Send + Sync>;

#[cfg(test)]
#[derive(Clone, Copy)]
struct RestoreSchema<'a> {
    schema: &'a Schema,
    historical: Option<historical_validation::Validation<'a>>,
    #[cfg(test)]
    hook: Option<&'a SchemaTestHook>,
    #[cfg(test)]
    credit: Option<&'a MemoryReservation>,
    #[cfg(test)]
    decoded_row_hook: Option<&'a DecodedRowTestHook>,
    #[cfg(test)]
    decoded_row_credit: Option<&'a MemoryReservation>,
    #[cfg(test)]
    decoded_owned_work: bool,
}

#[cfg(test)]
mod admission_charge;
#[cfg(test)]
mod admission_flat;
pub(crate) mod admission_masks;
mod admitted;
mod dimension_parallel;
#[cfg(test)]
mod dimension_parallel_tests;
mod finite;
#[cfg(test)]
use admitted::AdmittedRows;
use admitted::{AdmittedBatch, PayloadRef};
#[cfg(test)]
mod borrowed_key;
#[cfg(test)]
mod checkpoint_compaction;
#[cfg(test)]
mod checkpoint_v2;
#[cfg(test)]
mod columnar;
mod columnar_quantum;
#[cfg(test)]
mod data_work;
#[cfg(test)]
mod expiration;
#[cfg(test)]
mod matches;
#[cfg(test)]
mod retained;
mod runs;
#[cfg(test)]
use expiration::ExpirationIndex;
#[cfg(test)]
use retained::{Rows, StateRows};
#[cfg(test)]
mod historical_validation;
mod hot;
#[cfg(test)]
mod key_arena;
#[cfg(test)]
mod key_dictionary;
#[cfg(test)]
mod key_lifecycle;
#[cfg(test)]
mod key_restore;
#[cfg(test)]
mod materialization;
#[cfg(test)]
mod metadata_validation;
mod native_dictionary;
mod native_lookup;
mod output_gather;
mod output_projection;
use output_projection::HotOutputPacking;
mod production;
#[cfg(test)]
mod row_ipc;
#[cfg(test)]
#[path = "join/run_tests.rs"]
mod run_tests;
#[cfg(test)]
mod sql_key_scratch;
#[cfg(test)]
mod state_projection;
#[cfg(test)]
mod typed_key;

#[cfg(test)]
struct PreparedMatches {
    pairs: matches::Selection,
    keys: Option<native_lookup::NativeKeys>,
    credit: Option<MemoryReservation>,
    deferred: Option<Box<data_work::DeferredProbe>>,
}

#[cfg(test)]
impl PreparedMatches {
    fn legacy(pairs: Vec<MatchedPair>) -> Self {
        Self {
            pairs: pairs.into(),
            keys: None,
            credit: None,
            deferred: None,
        }
    }
}

#[cfg(test)]
struct PreparedJoinBatch {
    output: matches::Selection,
    deferred: Option<Box<data_work::DeferredProbe>>,
    gathered: Option<data_work::GatheredOutput>,
    admitted: AdmittedBatch,
    incoming_is_left: bool,
    chunks: retained::Append,
    next_row_id: u64,
    metrics: SideMetrics,
    /// Conservative per-admitted-row logical charges enabling the single
    /// chunk fast path; `None` keeps the generic measured planning.
    admitted_charges: Option<Vec<u64>>,
    native_append: Option<native_lookup::AppendCredit>,
    dictionary: Option<key_dictionary::Pending>,
    legacy_key_references: bool,
    _native_scratch: Option<MemoryReservation>,
}

impl StreamJoinOperator {
    /// Compiles one Join declaration against two exact Arrow schemas.
    ///
    /// # Errors
    ///
    /// Returns [`CalcFlowError::InvalidArgument`] for declaration errors and
    /// [`CalcFlowError::Compile`] for incompatible schemas.
    pub fn new(
        name: &str,
        left_schema: SchemaRef,
        right_schema: SchemaRef,
        spec: StreamJoinSpec,
    ) -> Result<Self> {
        validate_operator_name(name)?;
        validate_payload_charge_support(&left_schema, "left")?;
        validate_payload_charge_support(&right_schema, "right")?;
        let (output_schema, compiled) = compile_schemas(&left_schema, &right_schema, &spec)?;
        #[cfg(test)]
        let payload_native_eligible = native_lookup::eligible(&compiled, &left_schema);
        #[cfg(test)]
        let checkpoint_identity =
            checkpoint_v2::HistoryIdentity::full([&left_schema, &right_schema]);
        #[cfg(test)]
        let payload_schema_bytes = [
            columnar::schema_inventory(&left_schema),
            columnar::schema_inventory(&right_schema),
        ];
        Ok(Self {
            name: name.into(),
            spec,
            #[cfg(test)]
            payload_schema_bytes,
            #[cfg(test)]
            payload_native_eligible,
            input_ports: [
                Port::with_schema_ref("left", BatchKind::Table, true, Some(left_schema))?,
                Port::with_schema_ref("right", BatchKind::Table, true, Some(right_schema))?,
            ],
            output_ports: [Port::with_schema_ref(
                "output",
                BatchKind::Table,
                true,
                Some(Arc::clone(&output_schema)),
            )?],
            logical_output_schema: output_schema,
            output_columns: None,
            hot_projection: None,
            hot_output_packing: HotOutputPacking::PerMorsel,
            #[cfg(test)]
            payload_projection: None,
            #[cfg(test)]
            checkpoint_identity,
            compiled,
            runtime: StreamRuntimeState::new(),
            state: StreamJoinState::default(),
            run_core: None,
            #[cfg(test)]
            run_core_enabled: RunCoreMode::Legacy,
            #[cfg(test)]
            retained_key_cache: RetainedKeyCache::default(),
            #[cfg(test)]
            key_dictionary: key_dictionary::Dictionary::default(),
            #[cfg(test)]
            key_bindings: key_dictionary::Bindings::default(),
            #[cfg(test)]
            key_work: KeyDiagnostics::default(),
            #[cfg(test)]
            key_dictionary_needs_rebuild: false,
            #[cfg(test)]
            legacy_restore_capture: None,
            ingress_progress: IngressProgressSnapshot::default(),
            #[cfg(test)]
            compaction_release: None,
            #[cfg(test)]
            compaction_cleanup: None,
            #[cfg(test)]
            probe_control: None,
            #[cfg(test)]
            probe_test_hook: None,
            #[cfg(test)]
            probe_unit_test_hook: None,
            #[cfg(test)]
            probe_result_test_gate: None,
            #[cfg(test)]
            key_restore_test_hook: None,
            #[cfg(test)]
            v2_containers: None,
            #[cfg(test)]
            v2_writer: checkpoint_v2::WriterState::with_identity(checkpoint_identity),
            #[cfg(test)]
            checkpoint_gate: None,
            #[cfg(test)]
            checkpoint_retirement_gate: None,
            #[cfg(test)]
            metadata_test_hook: None,
            #[cfg(test)]
            schema_test_hook: None,
            #[cfg(test)]
            decoded_row_test_hook: None,
            #[cfg(test)]
            checkpoint_writer_test_hook: None,
            #[cfg(test)]
            checkpoint_v1_test_producer: false,
            #[cfg(test)]
            checkpoint_writer_base_test_hook: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn set_checkpoint_metadata_test_hook(&mut self, hook: MetadataTestHook) {
        self.metadata_test_hook = Some(hook);
    }

    #[cfg(test)]
    pub(crate) fn set_checkpoint_schema_test_hook(&mut self, hook: SchemaTestHook) {
        self.schema_test_hook = Some(hook);
    }

    #[cfg(test)]
    pub(crate) fn set_checkpoint_decoded_row_test_hook(&mut self, hook: DecodedRowTestHook) {
        self.decoded_row_test_hook = Some(hook);
    }

    #[cfg(test)]
    pub(crate) fn set_checkpoint_v1_test_producer(&mut self) {
        self.checkpoint_v1_test_producer = true;
    }

    #[cfg(test)]
    pub(crate) fn checkpoint_v1_test_producer(&self) -> bool {
        self.checkpoint_v1_test_producer
    }

    #[cfg(test)]
    pub(crate) fn set_checkpoint_writer_test_hook(&mut self, hook: checkpoint_v2::WriterTestHook) {
        self.checkpoint_writer_test_hook = Some(hook);
    }

    #[cfg(test)]
    pub(crate) fn set_checkpoint_writer_base_test_hook(
        &mut self,
        hook: checkpoint_v2::WriterTestHook,
    ) {
        self.checkpoint_writer_base_test_hook = Some(hook);
    }

    /// Returns the immutable Join declaration.
    pub const fn spec(&self) -> &StreamJoinSpec {
        &self.spec
    }

    /// Returns a payload-free snapshot of retained state and observed ingress progress.
    ///
    /// Standalone restore has no ingress progress until a handler context supplies it.
    /// Non-terminal managed restart publishes restored progress before the running
    /// job's startup acknowledgement.
    pub fn status(&self) -> StreamJoinStatus {
        let mut status = StreamJoinStatus {
            left: side_status(&self.state.metrics.left),
            right: side_status(&self.state.metrics.right),
            emitted_match_rows: self.state.metrics.emitted_match_rows,
            state_limit_failures: self.state.metrics.state_limit_failures,
            match_limit_failures: self.state.metrics.match_limit_failures,
        }
        .with_ingress_progress(&self.ingress_progress);
        if self.state.ended {
            status.left.ended = true;
            status.right.ended = true;
            status.left.idle = false;
            status.right.idle = false;
        }
        status
    }

    pub(crate) fn validate_terminal_recovery_state(&self) -> Result<()> {
        let empty = self.run_core.as_ref().map_or_else(
            || {
                #[cfg(test)]
                {
                    self.state.left.is_empty() && self.state.right.is_empty()
                }
                #[cfg(not(test))]
                {
                    true
                }
            },
            |core| core.rows(JoinSide::Left) == 0 && core.rows(JoinSide::Right) == 0,
        );
        if self.state.ended
            && empty
            && self.state.metrics.left.retained_rows == 0
            && self.state.metrics.right.retained_rows == 0
            && self.state.metrics.left.retained_bytes == 0
            && self.state.metrics.right.retained_bytes == 0
        {
            return Ok(());
        }
        Err(CalcFlowError::CheckpointMismatch {
            message: format!(
                "stream Join {:?} terminal checkpoint contains non-ended or retained native state",
                self.name
            ),
        })
    }

    pub(crate) fn set_stream_resources(
        &mut self,
        config: DataFusionConfig,
        udfs: UdfRegistrySnapshot,
    ) {
        self.runtime.set_resources(config, udfs, Vec::new());
    }

    pub(crate) const fn stream_runtime_initialized(&self) -> bool {
        self.runtime.is_initialized()
    }

    pub(crate) fn prepare_checkpoint_preload_runtime(&mut self) -> Result<()> {
        self.runtime.runtime()?;
        Ok(())
    }

    pub(crate) fn reserve_checkpoint_preload(&self, bytes: usize) -> Result<MemoryReservation> {
        let runtime = self
            .runtime
            .runtime
            .as_ref()
            .ok_or_else(|| CalcFlowError::Internal {
                message: "Join checkpoint preload runtime was not prepared".into(),
            })?;
        let credit = runtime.incremental_reservation("stream-join-preload");
        credit
            .try_grow(bytes)
            .map_err(|error| CalcFlowError::DataFusion {
                node_id: Some(self.name.clone()),
                message: error.to_string(),
            })?;
        Ok(credit)
    }

    #[cfg(test)]
    pub(crate) fn checkpoint_preload_test_pool(
        &mut self,
    ) -> Result<Arc<dyn datafusion::execution::memory_pool::MemoryPool>> {
        Ok(self.runtime.runtime()?.incremental_memory_pool())
    }

    pub(crate) fn output_frontier_candidate(
        &self,
        progress: &IngressProgressSnapshot,
    ) -> Result<Option<EventTime>> {
        let left = progress.get("left").ok_or_else(|| {
            operator_error(
                &self.name,
                "missing left ingress progress for output frontier",
            )
        })?;
        let right = progress.get("right").ok_or_else(|| {
            operator_error(
                &self.name,
                "missing right ingress progress for output frontier",
            )
        })?;
        let left_live = left.state() != crate::IngressState::Ended;
        let right_live = right.state() != crate::IngressState::Ended;
        let candidate = match (left_live, right_live) {
            (true, true) => match (left.watermark(), right.watermark()) {
                (Some(left), Some(right)) => Some(
                    (i128::from(left.as_micros()) - i128::from(self.spec.bounds.before_micros))
                        .min(
                            i128::from(right.as_micros())
                                - i128::from(self.spec.bounds.after_micros),
                        ),
                ),
                _ => None,
            },
            (true, false) => left.watermark().map(|left| {
                i128::from(left.as_micros()) - i128::from(self.spec.bounds.before_micros)
            }),
            (false, true) => right.watermark().map(|right| {
                i128::from(right.as_micros()) - i128::from(self.spec.bounds.after_micros)
            }),
            (false, false) => None,
        };
        candidate
            .filter(|candidate| *candidate >= i128::from(i64::MIN))
            .map(|candidate| {
                i64::try_from(candidate)
                    .map(EventTime::from_micros)
                    .map_err(|_| operator_error(&self.name, "output frontier exceeds EventTime"))
            })
            .transpose()
    }

    #[cfg(test)]
    async fn prepare_batch(
        &mut self,
        ingress: &str,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<PreparedJoinBatch> {
        #[cfg(feature = "benchmark-internals")]
        let _phase =
            context
                .job()
                .join_cpu_trace()
                .stage(&self.name, "prepare_batch", batch.num_rows());
        let plan = self.begin_batch(ingress, batch)?;
        let mut bundle = self.admission_bundle(&plan, batch)?;
        let mut charges = Some(Vec::new());
        for record in batch.table_payload()?.batches() {
            append_admission_charges(&mut charges, record)?;
        }
        self.admit_batch_records(ingress, batch, &plan, context, &mut bundle)
            .await?;
        bundle.finish(&self.name)?;
        let matches = self
            .evaluate_matches(&plan, &mut bundle.admitted, context)
            .await?;
        let admitted_charges = admitted_charge_cache(charges, &bundle.admitted);
        self.finish_prepared(&plan, &mut bundle, matches, admitted_charges, context)
            .await
    }

    #[cfg(test)]
    async fn admit_batch_records(
        &mut self,
        ingress: &str,
        batch: &Batch,
        plan: &SidePlan,
        context: &StreamOperatorContext<'_>,
        bundle: &mut AdmissionBundle,
    ) -> Result<()> {
        let mut empty = std::collections::VecDeque::new();
        self.admit_batch_records_with_drained(ingress, batch, plan, context, bundle, &mut empty)
            .await
    }

    async fn admit_batch_records_with_drained(
        &mut self,
        ingress: &str,
        batch: &Batch,
        plan: &SidePlan,
        context: &StreamOperatorContext<'_>,
        bundle: &mut AdmissionBundle,
        drained: &mut std::collections::VecDeque<admission_masks::JoinIngressItem>,
    ) -> Result<()> {
        let mut source_row_base = 0_usize;
        for record in batch.table_payload()?.batches() {
            let mut quantum = std::mem::take(&mut bundle.quantum);
            let result = self
                .admit_record_with_drained(
                    (record, plan, ingress, source_row_base),
                    context,
                    bundle,
                    &mut quantum,
                    drained,
                )
                .await;
            bundle.quantum = quantum;
            result?;
            source_row_base += record.num_rows();
        }
        Ok(())
    }

    #[cfg(test)]
    async fn finish_prepared(
        &mut self,
        plan: &SidePlan,
        bundle: &mut AdmissionBundle,
        mut matches: PreparedMatches,
        admitted_charges: Option<Vec<u64>>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<PreparedJoinBatch> {
        #[cfg(feature = "benchmark-internals")]
        let _phase = context.job().join_cpu_trace().stage(
            &self.name,
            "state_prepare",
            bundle.admitted.len(),
        );
        bundle.admitted.prepare_retained_parents();
        let legacy_key_references = matches.keys.is_none();
        let chunks = if matches.keys.is_some() {
            let reuse_only = !self
                .runtime
                .runtime()?
                .incremental_memory_pool()
                .is::<UnboundedMemoryPool>();
            let master = self
                .runtime
                .runtime()?
                .incremental_reservation("stream-join-state-chunks");
            let retained = retained::ColumnarPlan::prepare_owned(
                &mut bundle.admitted,
                &mut matches.keys,
                &master,
                reuse_only,
                context,
            )
            .await?;
            self.validate_state_totals(plan.incoming_is_left, retained.len(), retained.bytes)?;
            self.project_admitted_payloads(&mut bundle.admitted, plan.port_index, context)
                .await?;
            let current = if plan.incoming_is_left {
                &self.state.left
            } else {
                &self.state.right
            };
            current
                .prepare_columns_owned(
                    &mut bundle.admitted,
                    &mut matches.keys,
                    retained,
                    &master,
                    reuse_only,
                    context,
                )
                .await?
        } else {
            let mut retained = retained_rows(
                &bundle.admitted,
                &plan.key_indices,
                &self.name,
                None,
                &self.key_dictionary,
                context,
                &mut self.key_work,
            )
            .await?;
            self.key_dictionary
                .validate_known_references(&retained, context, &self.name)
                .await?;
            self.validate_state_admission(plan.incoming_is_left, &retained)?;
            self.project_admitted(
                &mut bundle.admitted,
                &mut retained,
                plan.port_index,
                context,
            )
            .await?;
            self.prepare_chunk_state(plan.incoming_is_left, &retained, true, context)
                .await?
        };
        let dictionary = matches
            .keys
            .as_mut()
            .and_then(|keys| keys.dictionary.take());
        if let Some(deferred) = &mut matches.deferred {
            deferred.attach_keys(matches.keys.take());
        }
        Ok(PreparedJoinBatch {
            chunks,
            output: matches.pairs,
            deferred: matches.deferred,
            gathered: None,
            admitted: std::mem::take(&mut bundle.admitted),
            incoming_is_left: plan.incoming_is_left,
            next_row_id: bundle.next_row_id,
            metrics: std::mem::take(&mut bundle.metrics),
            admitted_charges,
            native_append: None,
            dictionary,
            legacy_key_references,
            _native_scratch: matches.credit,
        })
    }

    #[cfg(test)]
    fn reserve_retained_append(
        &mut self,
        incoming_is_left: bool,
        retained: &dyn Rows,
    ) -> Result<Option<native_lookup::AppendCredit>> {
        if retained.batches().all(|batch| {
            batch
                .distinct_keys()
                .all(|(_, key)| key.address().is_some())
        }) {
            return self.reserve_native_append(incoming_is_left, retained.len());
        }
        self.drop_native_index(incoming_is_left);
        Ok(None)
    }

    #[cfg(test)]
    async fn prepare_chunk_state(
        &mut self,
        incoming_is_left: bool,
        retained: &[StoredRow],
        legacy: bool,
        context: &StreamOperatorContext<'_>,
    ) -> Result<retained::Append> {
        let master = self
            .runtime
            .runtime()?
            .incremental_reservation("stream-join-state-chunks");
        let current = if incoming_is_left {
            &self.state.left
        } else {
            &self.state.right
        };
        current
            .prepare_append(retained, &master, context, legacy)
            .await
    }

    /// Validates the ingress and port contract before any admission work.
    fn begin_batch(&self, ingress: &str, batch: &Batch) -> Result<SidePlan> {
        if self.state.ended {
            return Err(operator_error(
                &self.name,
                "received data after end-of-input",
            ));
        }
        let plan = self.side_plan(ingress)?;
        self.input_ports[plan.port_index].validate(batch, &format!("{}.{}", self.name, ingress))?;
        Ok(plan)
    }

    fn side_plan(&self, ingress: &str) -> Result<SidePlan> {
        match ingress {
            "left" => Ok(SidePlan {
                incoming_is_left: true,
                port_index: 0,
                event_time_index: self.compiled.left_event_time_index,
                key_indices: self.compiled.left_key_indices.clone(),
            }),
            "right" => Ok(SidePlan {
                incoming_is_left: false,
                port_index: 1,
                event_time_index: self.compiled.right_event_time_index,
                key_indices: self.compiled.right_key_indices.clone(),
            }),
            _ => Err(operator_error(
                &self.name,
                &format!("unknown ingress {ingress:?}; expected left or right"),
            )),
        }
    }

    fn admission_bundle(&mut self, plan: &SidePlan, batch: &Batch) -> Result<AdmissionBundle> {
        let (next_row_id, metrics) = if plan.incoming_is_left {
            (self.state.next_left_row_id, self.state.metrics.left.clone())
        } else {
            (
                self.state.next_right_row_id,
                self.state.metrics.right.clone(),
            )
        };
        Ok(AdmissionBundle {
            quantum: columnar_quantum::Quantum::default(),
            next_row_id,
            metrics,
            admitted: AdmittedBatch::reserve(self, batch)?,
            absent_null_ids: Vec::new(),
            had_late: false,
        })
    }

    #[cfg(test)]
    async fn admit_record(
        &mut self,
        record: &RecordBatch,
        plan: &SidePlan,
        ingress: &str,
        context: &StreamOperatorContext<'_>,
        bundle: &mut AdmissionBundle,
        source_row_base: usize,
    ) -> Result<()> {
        let mut quantum = std::mem::take(&mut bundle.quantum);
        let mut empty = std::collections::VecDeque::new();
        let result = self
            .admit_record_with_drained(
                (record, plan, ingress, source_row_base),
                context,
                bundle,
                &mut quantum,
                &mut empty,
            )
            .await;
        bundle.quantum = quantum;
        result
    }

    async fn admit_record_with_drained(
        &mut self,
        source: (&RecordBatch, &SidePlan, &str, usize),
        context: &StreamOperatorContext<'_>,
        bundle: &mut AdmissionBundle,
        quantum: &mut columnar_quantum::Quantum,
        drained: &mut std::collections::VecDeque<admission_masks::JoinIngressItem>,
    ) -> Result<()> {
        let (record, plan, ingress, source_row_base) = source;
        let index = bundle
            .admitted
            .begin_record(bundle.next_row_id, source_row_base);
        #[cfg(test)]
        let copy = self
            .can_copy_admitted_payload(record, plan, context, quantum)
            .await?;
        self.admit_legacy_record_with_drained(
            (record, plan, ingress, index),
            context,
            bundle,
            quantum,
            drained,
        )
        .await?;
        #[cfg(test)]
        {
            let range = bundle.admitted.group_range(index);
            if copy && !range.is_empty() {
                let rows = admitted::AdmittedGroup::new(&bundle.admitted, range);
                if let Some(chunk) = self
                    .owned_payload(
                        record,
                        plan.port_index,
                        columnar::SelectedRows::Admitted(rows),
                        context,
                        quantum,
                    )
                    .await?
                {
                    bundle
                        .admitted
                        .replace(index, columnar::RowPayload::Shared { chunk, row: 0 });
                }
            }
        }
        bundle.admitted.complete_record();
        Ok(())
    }

    fn admission_mask_context<'a>(
        &self,
        source: (&'a RecordBatch, &'a SidePlan, &str),
        context: &StreamOperatorContext<'_>,
    ) -> admission_masks::AdmissionMaskContext<'a> {
        let (record, plan, ingress) = source;
        admission_masks::AdmissionMaskContext {
            record,
            plan,
            side_progress: context.ingress_progress().get(ingress),
            opposite: context.ingress_progress().get(plan.opposite_ingress()),
            bounds: self.spec.bounds,
        }
    }

    fn masked_row(
        &self,
        masks: &admission_masks::AdmissionMasks,
        offset: usize,
        ingress: &str,
        bundle: &mut AdmissionBundle,
    ) -> Result<(u64, RowAdmission)> {
        #[cfg(test)]
        note_join_work(|work| work.scalar_admissions += 1);
        let row_id = bundle.reserve_row_id(&self.name)?;
        let anti_left = self.spec.join_type == StreamJoinType::LeftAnti && ingress == "left";
        let admission = masks.at(offset, &self.name, ingress, anti_left)?;
        Ok((row_id, admission))
    }

    async fn next_ingress_item(
        context: &StreamOperatorContext<'_>,
        drained: &mut std::collections::VecDeque<admission_masks::JoinIngressItem>,
    ) -> Result<Option<admission_masks::JoinIngressItem>> {
        if let Some(item) = drained.pop_front() {
            return Ok(Some(item));
        }
        let Some(prep) = context
            .ingress_preparation()
            .filter(|prep| prep.is_join_stream())
        else {
            return Ok(None);
        };
        let item = prep.join_stream().await?;
        context.check_cancelled()?;
        Ok(Some(item))
    }

    async fn admit_masked_blocks(
        &self,
        args: (
            &admission_masks::AdmissionMaskContext<'_>,
            &BatchEventTimes<'_>,
            (&RecordBatch, &SidePlan, &str, usize),
        ),
        context: &StreamOperatorContext<'_>,
        bundle: &mut AdmissionBundle,
        quantum: &mut columnar_quantum::Quantum,
        prepared: &mut admission_masks::PreparedMasks,
    ) -> Result<()> {
        let (config, times, source) = args;
        let (record, _, _, _) = source;
        for start in (0..record.num_rows()).step_by(64) {
            let length = (record.num_rows() - start).min(64);
            let masks = admission_masks::AdmissionMasks::new(
                config, times, start, length, context, quantum, prepared,
            )
            .await?;
            self.append_masked_rows(source, (start, length, &masks), context, bundle, quantum)
                .await?;
        }
        Ok(())
    }

    async fn admit_legacy_record_with_drained(
        &self,
        source: (&RecordBatch, &SidePlan, &str, usize),
        context: &StreamOperatorContext<'_>,
        bundle: &mut AdmissionBundle,
        quantum: &mut columnar_quantum::Quantum,
        drained: &mut std::collections::VecDeque<admission_masks::JoinIngressItem>,
    ) -> Result<()> {
        let (record, plan, ingress, _) = source;
        let times = BatchEventTimes::new(
            record.column(plan.event_time_index).as_ref(),
            &self.name,
            ingress,
        )?;
        let config = self.admission_mask_context((record, plan, ingress), context);
        let mut prepared = match Self::next_ingress_item(context, drained).await? {
            Some(admission_masks::JoinIngressItem::CleanMicros(facts)) => {
                return self
                    .admit_clean_micros_record(
                        (&config, &times, source, facts),
                        context,
                        bundle,
                        quantum,
                    )
                    .await;
            }
            Some(admission_masks::JoinIngressItem::Masks(chunk)) => {
                admission_masks::PreparedMasks::from_chunk(chunk)
            }
            None => admission_masks::PreparedMasks::default(),
        };
        self.admit_masked_blocks(
            (&config, &times, source),
            context,
            bundle,
            quantum,
            &mut prepared,
        )
        .await
    }

    fn uniform_clean_retain(
        config: &admission_masks::AdmissionMaskContext<'_>,
        facts: admission_masks::CleanRecordFacts,
    ) -> Option<bool> {
        let watermark = admission_masks::watermark_for(config);
        if i128::from(facts.min_time) < watermark {
            return None;
        }
        let threshold = admission_masks::retain_threshold_for(config);
        if i128::from(facts.min_time) >= threshold {
            Some(true)
        } else if i128::from(facts.max_time) < threshold {
            Some(false)
        } else {
            None
        }
    }

    fn try_push_clean_bulk(
        config: &admission_masks::AdmissionMaskContext<'_>,
        times: &BatchEventTimes<'_>,
        record_index: usize,
        facts: admission_masks::CleanRecordFacts,
        bundle: &mut AdmissionBundle,
    ) -> bool {
        let Some(retain_all) = Self::uniform_clean_retain(config, facts) else {
            return false;
        };
        let Some(next_id) = bundle.next_row_id.checked_add(facts.rows as u64) else {
            return false;
        };
        bundle.next_row_id = next_id;
        bundle
            .admitted
            .push_clean_bulk(record_index, times.values, retain_all);
        true
    }

    async fn admit_clean_micros_record(
        &self,
        args: (
            &admission_masks::AdmissionMaskContext<'_>,
            &BatchEventTimes<'_>,
            (&RecordBatch, &SidePlan, &str, usize),
            admission_masks::CleanRecordFacts,
        ),
        context: &StreamOperatorContext<'_>,
        bundle: &mut AdmissionBundle,
        quantum: &mut columnar_quantum::Quantum,
    ) -> Result<()> {
        let (config, times, source, facts) = args;
        let (record, _, _, record_index) = source;
        if facts.rows == 0 {
            return Ok(());
        }
        context.check_cancelled()?;
        if Self::try_push_clean_bulk(config, times, record_index, facts, bundle) {
            return Ok(());
        }
        for start in (0..record.num_rows()).step_by(64) {
            let length = (record.num_rows() - start).min(64);
            let masks = admission_masks::AdmissionMasks::new_inline(
                config, times, start, length, context, quantum,
            )
            .await?;
            self.append_masked_rows(source, (start, length, &masks), context, bundle, quantum)
                .await?;
        }
        Ok(())
    }

    async fn append_masked_rows(
        &self,
        source: (&RecordBatch, &SidePlan, &str, usize),
        block: (usize, usize, &admission_masks::AdmissionMasks),
        context: &StreamOperatorContext<'_>,
        bundle: &mut AdmissionBundle,
        quantum: &mut columnar_quantum::Quantum,
    ) -> Result<()> {
        let (_, _, ingress, record_index) = source;
        let (start, length, masks) = block;
        if masks.all_admitted(length) && bundle.next_row_id.checked_add(length as u64).is_some() {
            return Self::append_proven_rows(record_index, block, context, bundle, quantum).await;
        }
        for offset in 0..length {
            quantum.step(context, 4, 16).await?;
            let admission = self.masked_row(masks, offset, ingress, bundle)?;
            self.append_classified_row(
                (
                    record_index,
                    start + offset,
                    admission,
                    masks.retain(offset),
                ),
                context,
                bundle,
                quantum,
            )
            .await?;
        }
        Ok(())
    }

    async fn append_classified_row(
        &self,
        row: (usize, usize, (u64, RowAdmission), bool),
        context: &StreamOperatorContext<'_>,
        bundle: &mut AdmissionBundle,
        quantum: &mut columnar_quantum::Quantum,
    ) -> Result<()> {
        let (record_index, physical, (row_id, admission), retain) = row;
        match admission {
            RowAdmission::Dropped(kind) => bundle.note_dropped(kind, &self.name)?,
            RowAdmission::Unmatchable => {
                if bundle.absent_null_ids.len() as u64
                    <= self.spec.limits.max_matches_per_input_batch()
                {
                    bundle.absent_null_ids.push(row_id);
                }
            }
            RowAdmission::Admitted(event_time) => {
                bundle
                    .admitted
                    .ensure_selection(record_index, physical, context, quantum)
                    .await?;
                bundle
                    .admitted
                    .push_ready(record_index, physical, event_time, retain);
            }
        }
        Ok(())
    }

    async fn append_proven_rows(
        source: usize,
        block: (usize, usize, &admission_masks::AdmissionMasks),
        context: &StreamOperatorContext<'_>,
        bundle: &mut AdmissionBundle,
        quantum: &mut columnar_quantum::Quantum,
    ) -> Result<()> {
        let (start, length, masks) = block;
        let mut offset = 0;
        while offset < length {
            let grant = quantum.grant_admission(context, length - offset).await?;
            // The immutable whole-block check proves every chunk's ID range fits.
            bundle.next_row_id += grant as u64;
            bundle
                .append_granted_rows(
                    source,
                    (start, offset..offset + grant, masks),
                    context,
                    quantum,
                )
                .await?;
            offset += grant;
        }
        Ok(())
    }

    #[cfg(test)]
    async fn evaluate_matches(
        &mut self,
        plan: &SidePlan,
        admitted: &mut AdmittedBatch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<PreparedMatches> {
        let opposite = if plan.incoming_is_left {
            &self.state.right
        } else {
            &self.state.left
        };
        if admitted.is_empty() {
            return Ok(PreparedMatches::legacy(Vec::new()));
        }
        let opposite_empty = opposite.is_empty();
        let keys = self
            .prepare_key_identities(plan, admitted, Some(context))
            .await?;
        if opposite_empty {
            return Ok(PreparedMatches {
                pairs: Vec::new().into(),
                keys,
                credit: None,
                deferred: None,
            });
        }
        let owned = self
            .owned_native_matches(plan, admitted, keys, context)
            .await;
        let keys = match owned {
            data_work::ProbeAttempt::Complete(result) => return result,
            data_work::ProbeAttempt::Serial(keys) => keys,
        };
        self.serial_matches(plan, admitted, keys, context).await
    }

    #[cfg(test)]
    async fn serial_matches(
        &mut self,
        plan: &SidePlan,
        admitted: &mut AdmittedBatch,
        keys: Option<native_lookup::NativeKeys>,
        context: &StreamOperatorContext<'_>,
    ) -> Result<PreparedMatches> {
        let Some(keys) = keys else {
            return self
                .legacy_matches(plan, admitted, context)
                .await
                .map(PreparedMatches::legacy);
        };
        if let Some(native) = self.native_pairs(plan, admitted, &keys)? {
            return Ok(PreparedMatches {
                pairs: native.pairs,
                keys: Some(keys),
                credit: Some(native.credit),
                deferred: None,
            });
        }
        let pairs = self.legacy_matches(plan, admitted, context).await?;
        Ok(PreparedMatches {
            pairs: pairs.into(),
            keys: Some(keys),
            credit: None,
            deferred: None,
        })
    }

    #[cfg(test)]
    async fn legacy_matches(
        &mut self,
        plan: &SidePlan,
        admitted: &mut AdmittedBatch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<Vec<MatchedPair>> {
        let state_keys = self.owned_state_keys(plan, context).await?;
        let pairs = self.sql_key_pairs_owned(plan, admitted, state_keys).await?;
        self.ordered_sql_matches(plan, admitted, pairs)
    }

    #[cfg(test)]
    fn ordered_sql_matches(
        &mut self,
        plan: &SidePlan,
        admitted: &dyn AdmittedRows,
        equal_pairs: Vec<(u64, u64)>,
    ) -> Result<Vec<MatchedPair>> {
        let opposite = if plan.incoming_is_left {
            &self.state.right as &dyn Rows
        } else {
            &self.state.left as &dyn Rows
        };
        let matched =
            filter_and_order_pairs(&self.spec.bounds, plan, admitted, opposite, equal_pairs);
        enforce_match_limit(
            matched.len(),
            &mut self.state.metrics.match_limit_failures,
            self.spec.limits.max_matches_per_input_batch,
            &self.name,
        )?;
        Ok(matched)
    }

    #[cfg(test)]
    async fn sql_key_pairs(
        &mut self,
        plan: &SidePlan,
        admitted: &dyn AdmittedRows,
        state_keys: RecordBatch,
    ) -> Result<Vec<(u64, u64)>> {
        let probe = probe_key_batch(
            admitted,
            &plan.key_indices,
            Some(self.input_schema(plan.port_index)),
        )?;
        let tables = self.sql_equality_tables(probe, state_keys)?;
        let result = self
            .runtime
            .runtime()?
            .sql_validated(&self.compiled.equality_query, &tables, Some(&self.name))
            .await?;
        decode_key_pairs(&result)
    }

    #[cfg(test)]
    async fn sql_key_pairs_owned(
        &mut self,
        plan: &SidePlan,
        admitted: &mut AdmittedBatch,
        state_keys: sql_key_scratch::KeyBatch,
    ) -> Result<Vec<(u64, u64)>> {
        if !self.runtime.runtime()?.serial_owned_sql() || !admitted.detach(self)? {
            drop(state_keys);
            return self.legacy_key_retry(plan, admitted).await;
        }
        let retained = if plan.incoming_is_left {
            &self.state.right.0
        } else {
            &self.state.left.0
        };
        let owner = SqlKeyOwners {
            _retained: Arc::clone(retained),
            admitted: std::mem::take(admitted),
            scratch: state_keys.funding,
        };
        let tables = probe_key_batch(&owner.admitted, &plan.key_indices, None)
            .and_then(|probe| self.sql_equality_tables(probe, state_keys.batch));
        let tables = match tables {
            Ok(tables) => tables,
            Err(error) => {
                *admitted = owner.finish();
                return Err(error);
            }
        };
        if let Some(containers) = &self.v2_containers {
            let owner = checkpoint_v2::V2SqlOwners::new(owner, Arc::clone(containers));
            self.run_v2_owned_key_query(
                plan,
                crate::datafusion::owned::Input::new(tables, owner),
                admitted,
            )
            .await
        } else {
            self.run_owned_key_query(
                plan,
                crate::datafusion::owned::Input::new(tables, owner),
                admitted,
            )
            .await
        }
    }

    #[cfg(test)]
    async fn run_owned_key_query(
        &mut self,
        plan: &SidePlan,
        input: crate::datafusion::owned::Input<SqlKeyOwners>,
        admitted: &mut AdmittedBatch,
    ) -> Result<Vec<(u64, u64)>> {
        let result = self
            .runtime
            .runtime()
            .expect("initialized by scratch construction")
            .sql_equality_owned(&self.compiled.equality_query, input, Some(&self.name))
            .await;
        match result {
            Ok(result) => {
                let pairs = decode_key_pairs(result.batch());
                *admitted = result.finish().finish();
                pairs
            }
            Err(failure) => {
                self.finish_owned_key_failure(failure, admitted)?;
                self.legacy_key_retry(plan, admitted).await
            }
        }
    }

    #[cfg(test)]
    fn finish_owned_key_failure(
        &mut self,
        failure: crate::datafusion::owned::Failure<SqlKeyOwners>,
        admitted: &mut AdmittedBatch,
    ) -> Result<()> {
        let retry = failure
            .error
            .retry_legacy(failure.input.owner().scratch.is_some());
        let (error, input) = failure.into_parts(Some(&self.name));
        *admitted = input.finish().finish();
        if retry {
            Ok(())
        } else {
            Err(error.expect("non-retry failure keeps its source"))
        }
    }

    #[cfg(test)]
    fn discard_paid_key_cache(&mut self, plan: &SidePlan) {
        let cached = if plan.incoming_is_left {
            &mut self.retained_key_cache.right
        } else {
            &mut self.retained_key_cache.left
        };
        if cached
            .as_ref()
            .is_some_and(|entry| entry.scratch_funding.is_some())
        {
            *cached = None;
        }
    }

    #[cfg(test)]
    async fn legacy_key_retry(
        &mut self,
        plan: &SidePlan,
        admitted: &AdmittedBatch,
    ) -> Result<Vec<(u64, u64)>> {
        self.discard_paid_key_cache(plan);
        match self.opposite_state_keys(plan) {
            Ok(keys) => self.sql_key_pairs(plan, admitted, keys).await,
            Err(error) => Err(error),
        }
    }

    #[cfg(test)]
    fn opposite_state_keys(&mut self, plan: &SidePlan) -> Result<RecordBatch> {
        let declared = Arc::clone(self.retained_schema(1 - plan.port_index));
        let compiled = self.retained_compiled().clone();
        let (opposite, cached) = if plan.incoming_is_left {
            (&self.state.right, &mut self.retained_key_cache.right)
        } else {
            (&self.state.left, &mut self.retained_key_cache.left)
        };
        if let Some(existing) = cached.as_ref()
            && existing.row_ids.len() == opposite.len()
            && existing
                .row_ids
                .iter()
                .zip(
                    opposite
                        .references()
                        .map(|index| opposite.identity(index).1),
                )
                .all(|(row_id, actual)| *row_id == actual)
        {
            return Ok(existing.batch.clone());
        }
        let batch = state_key_batch(opposite, &compiled, plan, Some(&declared))?;
        let bytes = batch
            .columns()
            .iter()
            .try_fold(0_usize, |total, array| {
                total.checked_add(array.get_array_memory_size())
            })
            .and_then(|total| total.checked_add(opposite.len().checked_mul(size_of::<u64>())?));
        *cached = bytes
            .filter(|&bytes| bytes <= MAX_RETAINED_KEY_CACHE_BYTES_PER_SIDE)
            .map(|_| CachedRetainedKeys {
                row_ids: opposite
                    .references()
                    .map(|index| opposite.identity(index).1)
                    .collect(),
                batch: batch.clone(),
                scratch_funding: None,
            });
        Ok(batch)
    }

    #[cfg(test)]
    async fn owned_state_keys(
        &mut self,
        plan: &SidePlan,
        context: &StreamOperatorContext<'_>,
    ) -> Result<sql_key_scratch::KeyBatch> {
        let compiled = self
            .payload_projection
            .as_ref()
            .map_or(&self.compiled, |layout| &layout.compiled);
        let (rows, indices, cached) = if plan.incoming_is_left {
            (
                &self.state.right,
                &compiled.right_key_indices,
                &mut self.retained_key_cache.right,
            )
        } else {
            (
                &self.state.left,
                &compiled.left_key_indices,
                &mut self.retained_key_cache.left,
            )
        };
        if let Some(existing) = cached.as_ref()
            && existing.scratch_funding.is_some()
            && existing
                .row_ids
                .iter()
                .copied()
                .eq(rows.references().map(|index| rows.identity(index).1))
        {
            return Ok(sql_key_scratch::KeyBatch {
                batch: existing.batch.clone(),
                funding: existing.scratch_funding.clone(),
            });
        }
        let keys =
            sql_key_scratch::state_keys(self.runtime.runtime()?, rows, indices, context).await?;
        if let Some(keys) = keys {
            let batch = keys.batch_owner();
            *cached = keys.into_cache();
            return Ok(batch);
        }
        self.discard_paid_key_cache(plan);
        self.opposite_state_keys(plan)
            .map(|batch| sql_key_scratch::KeyBatch {
                batch,
                funding: None,
            })
    }

    #[cfg(test)]
    fn validate_state_admission(
        &mut self,
        incoming_is_left: bool,
        retained: &dyn Rows,
    ) -> Result<()> {
        let (rows, bytes) =
            prospective_state_charge(&SideMetrics::default(), retained, &self.name)?;
        self.validate_state_totals(
            incoming_is_left,
            usize::try_from(rows).map_err(|_| counter_overflow(&self.name, "state rows"))?,
            bytes,
        )
    }

    #[cfg(test)]
    fn validate_state_totals(
        &mut self,
        incoming_is_left: bool,
        count: usize,
        charge: u64,
    ) -> Result<()> {
        let current = if incoming_is_left {
            &self.state.metrics.left
        } else {
            &self.state.metrics.right
        };
        let rows = current
            .retained_rows
            .checked_add(
                u64::try_from(count).map_err(|_| counter_overflow(&self.name, "state rows"))?,
            )
            .ok_or_else(|| counter_overflow(&self.name, "state rows"))?;
        let bytes = current
            .retained_bytes
            .checked_add(charge)
            .ok_or_else(|| counter_overflow(&self.name, "state bytes"))?;
        if !super::StateBudget::new(
            self.spec.limits.max_state_rows_per_side,
            self.spec.limits.max_state_bytes_per_side,
        )?
        .allows(rows, bytes)
        {
            self.state.metrics.state_limit_failures = checked_metric(
                self.state.metrics.state_limit_failures,
                1,
                &self.name,
                "state_limit_failures",
            )?;
            return Err(operator_reason(
                &self.name,
                crate::StreamingFailureReason::JoinStateLimitExceeded,
                "retained state limit exceeded",
            ));
        }
        Ok(())
    }

    #[cfg(test)]
    fn validate_restored_limits(&self, left: &[StoredRow], right: &[StoredRow]) -> Result<()> {
        for (side, rows) in [("left", left), ("right", right)] {
            let row_count =
                u64::try_from(rows.len()).map_err(|_| CalcFlowError::CheckpointMismatch {
                    message: format!("stream Join {:?} {side} row count is too large", self.name),
                })?;
            let byte_count = rows
                .iter()
                .try_fold(0_u64, |total, row| total.checked_add(row.charge))
                .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                    message: format!("stream Join {:?} {side} byte charge overflowed", self.name),
                })?;
            if !super::StateBudget::new(
                self.spec.limits.max_state_rows_per_side,
                self.spec.limits.max_state_bytes_per_side,
            )?
            .allows(row_count, byte_count)
            {
                return Err(CalcFlowError::CheckpointMismatch {
                    message: format!(
                        "stream Join {:?} restored {side} state exceeds configured limits",
                        self.name
                    ),
                });
            }
        }
        Ok(())
    }

    /// Emits the prepared output as sequential chunk messages.
    ///
    /// If `output.emit` fails after k of n chunks, those k chunks have escaped
    /// while `commit_prepared` never runs. The failure aborts the operator task
    /// and job convergence discards the run's state, so no resumption observes
    /// the emitted-but-uncommitted gap.
    #[cfg(test)]
    async fn emit_prepared(
        &mut self,
        prepared: &PreparedJoinBatch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<u64> {
        if let Some(gathered) = &prepared.gathered {
            let emitted = Self::prepared_emitted_count(
                self.state.metrics.emitted_match_rows,
                gathered.rows(),
                &self.name,
            )?;
            gathered
                .emit(
                    &self.name,
                    context,
                    output,
                    &mut self.state.next_output_sequence,
                )
                .await?;
            return Ok(emitted);
        }
        self.emit_matched(prepared, context, output).await
    }

    #[cfg(test)]
    async fn emit_matched(
        &mut self,
        prepared: &PreparedJoinBatch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<u64> {
        if prepared.output.is_empty() {
            return Ok(self.state.metrics.emitted_match_rows);
        }
        let runtime = self.runtime.runtime()?;
        let materializer = materialization::JoinOutput {
            schema: self.output_ports[0]
                .schema()
                .expect("compiled Join output schema"),
            projection: self.output_columns.as_ref(),
            admitted: &prepared.admitted,
            opposite: if prepared.incoming_is_left {
                &self.state.right
            } else {
                &self.state.left
            },
            matched: &prepared.output,
            incoming_is_left: prepared.incoming_is_left,
            operator_id: &self.name,
            admitted_charges: prepared.admitted_charges.as_deref(),
        };
        let ranges = materializer.ranges(context.output_budget())?;
        super::output_chunk::validate_output_sequence_range(
            &self.name,
            self.state.next_output_sequence,
            ranges.len(),
        )?;
        let emitted = Self::prepared_emitted_count(
            self.state.metrics.emitted_match_rows,
            prepared.output.len(),
            &self.name,
        )?;
        materializer
            .emit_ranges(
                ranges,
                runtime,
                context,
                output,
                &mut self.state.next_output_sequence,
                &mut self.compaction_cleanup,
            )
            .await?;
        Ok(emitted)
    }

    #[cfg(test)]
    fn prepared_emitted_count(current: u64, rows: usize, operator_id: &str) -> Result<u64> {
        let emitted =
            u64::try_from(rows).map_err(|_| counter_overflow(operator_id, "emitted rows"))?;
        checked_metric(current, emitted, operator_id, "emitted_match_rows")
    }

    #[cfg(test)]
    fn commit_prepared(
        &mut self,
        ingress: &str,
        prepared: PreparedJoinBatch,
        checkpointing: bool,
        expiration_append: expiration::AppendPlan,
    ) -> Result<()> {
        let mut metrics = prepared.metrics;
        (metrics.retained_rows, metrics.retained_bytes) =
            prospective_state_charge(&metrics, &prepared.chunks, &self.name)?;
        let side = if ingress == "left" {
            JoinSide::Left
        } else {
            JoinSide::Right
        };
        self.commit_key_references(
            prepared.dictionary,
            prepared.legacy_key_references,
            &prepared.chunks,
        );
        if checkpointing {
            self.state.deltas.note_admitted(
                side,
                u64::try_from(prepared.chunks.len())
                    .map_err(|_| counter_overflow(&self.name, "retained rows"))?,
                &self.name,
            )?;
        }
        for batch in prepared.chunks.batches() {
            for offset in batch.references() {
                batch
                    .payload(offset)
                    .mark_live(prepared.chunks.indices[offset]);
            }
        }
        if side == JoinSide::Left {
            self.state.next_left_row_id = prepared.next_row_id;
            if !prepared.chunks.is_empty() {
                self.retained_key_cache.left = None;
            }
            self.state.left_expirations.append(expiration_append);
            self.state
                .left
                .extend(prepared.chunks, &self.key_dictionary);
            self.state.metrics.left = metrics;
        } else {
            self.state.next_right_row_id = prepared.next_row_id;
            if !prepared.chunks.is_empty() {
                self.retained_key_cache.right = None;
            }
            self.state.right_expirations.append(expiration_append);
            self.state
                .right
                .extend(prepared.chunks, &self.key_dictionary);
            self.state.metrics.right = metrics;
        }
        if let Some(credit) = prepared.native_append {
            credit.commit();
        }
        Ok(())
    }

    #[cfg(test)]
    fn commit_key_references(
        &mut self,
        dictionary: Option<key_dictionary::Pending>,
        legacy: bool,
        retained: &dyn Rows,
    ) {
        if let Some(dictionary) = dictionary {
            self.key_dictionary.commit(dictionary);
        }
        if legacy {
            self.key_dictionary.commit_known_references(retained);
        }
        self.key_dictionary_needs_rebuild |= retained.batches().any(|batch| {
            batch
                .distinct_keys()
                .any(|(_, key)| self.key_dictionary.lease(key).is_none())
        });
    }

    #[cfg(test)]
    fn evict_progress(
        &mut self,
        ingress: &str,
        progress: IngressProgress,
        checkpointing: bool,
    ) -> Result<()> {
        match ingress {
            "left" => {
                let before = self.state.right.len();
                evict_opposite(
                    &mut self.state.right,
                    &mut self.state.right_expirations,
                    key_lifecycle::Retirement {
                        dictionary: &mut self.key_dictionary,
                        bindings: &mut self.key_bindings.right,
                    },
                    progress,
                    &mut self.state.metrics.right,
                    checkpointing.then_some(&mut self.state.deltas),
                    EvictionPolicy {
                        extension_micros: self.spec.bounds.before_micros,
                        side: JoinSide::Right,
                        operator_id: &self.name,
                    },
                )?;
                if self.state.right.len() != before {
                    self.retained_key_cache.right = None;
                }
            }
            "right" => {
                let before = self.state.left.len();
                evict_opposite(
                    &mut self.state.left,
                    &mut self.state.left_expirations,
                    key_lifecycle::Retirement {
                        dictionary: &mut self.key_dictionary,
                        bindings: &mut self.key_bindings.left,
                    },
                    progress,
                    &mut self.state.metrics.left,
                    checkpointing.then_some(&mut self.state.deltas),
                    EvictionPolicy {
                        extension_micros: self.spec.bounds.after_micros,
                        side: JoinSide::Left,
                        operator_id: &self.name,
                    },
                )?;
                if self.state.left.len() != before {
                    self.retained_key_cache.left = None;
                }
            }
            _ => {
                return Err(operator_error(
                    &self.name,
                    &format!("unknown ingress progress {ingress:?}"),
                ));
            }
        }
        Ok(())
    }

    fn required_progress(
        &self,
        ingress: &str,
        context: &StreamOperatorContext<'_>,
    ) -> Result<IngressProgress> {
        context.ingress_progress().get(ingress).ok_or_else(|| {
            operator_error(
                &self.name,
                &format!("missing progress for ingress {ingress:?}"),
            )
        })
    }

    #[cfg(test)]
    fn decode_restored_sides(
        &self,
        snapshot: &OperatorStateSnapshot,
        schemas: Option<&metadata_validation::schema::OwnedExpectedSchemas>,
        issue: &historical_validation::Issue,
    ) -> Result<(Vec<StoredRow>, Vec<StoredRow>)> {
        let mut left = self.restore_schema(schemas, 0);
        let mut right = self.restore_schema(schemas, 1);
        left.historical = Some(historical_validation::Validation {
            event_index: self.compiled.left_event_time_index,
            issue,
        });
        right.historical = Some(historical_validation::Validation {
            event_index: self.compiled.right_event_time_index,
            issue,
        });
        restore_sides_from_segments(
            snapshot,
            left,
            right,
            &self.compiled.left_key_indices,
            &self.compiled.right_key_indices,
            &self.name,
        )
    }

    #[cfg(test)]
    fn restore_schema<'a>(
        &'a self,
        schemas: Option<&'a metadata_validation::schema::OwnedExpectedSchemas>,
        side: usize,
    ) -> RestoreSchema<'a> {
        RestoreSchema {
            historical: None,
            schema: schemas.map_or_else(
                || self.input_schema(side).as_ref(),
                |schemas| schemas.schema(side),
            ),
            #[cfg(test)]
            hook: self.schema_test_hook.as_ref(),
            #[cfg(test)]
            credit: schemas.map(metadata_validation::schema::OwnedExpectedSchemas::credit),
            #[cfg(test)]
            decoded_row_hook: self.decoded_row_test_hook.as_ref(),
            #[cfg(test)]
            decoded_row_credit: None,
            #[cfg(test)]
            decoded_owned_work: false,
        }
    }

    fn input_schema(&self, port_index: usize) -> &SchemaRef {
        self.input_ports[port_index]
            .schema()
            .expect("stream Join inputs always have an exact schema")
    }

    pub(super) fn retained_schema(&self, side: usize) -> &SchemaRef {
        #[cfg(test)]
        if let Some(layout) = &self.payload_projection {
            return &layout.schemas[side];
        }
        self.input_schema(side)
    }

    fn retained_compiled(&self) -> &CompiledJoin {
        #[cfg(test)]
        if let Some(layout) = &self.payload_projection {
            return &layout.compiled;
        }
        &self.compiled
    }

    pub(super) fn optional_credit(&mut self, bytes: usize) -> Result<Option<MemoryReservation>> {
        let credit = self
            .runtime
            .runtime()?
            .incremental_reservation("stream-join-native")
            .new_empty();
        match credit.try_grow(bytes) {
            Ok(()) => Ok(Some(credit)),
            Err(datafusion::common::DataFusionError::ResourcesExhausted(_)) => Ok(None),
            Err(error) => Err(CalcFlowError::DataFusion {
                node_id: Some(self.name.clone()),
                message: error.to_string(),
            }),
        }
    }

    #[cfg(test)]
    pub(in crate::operator::join) async fn project_admitted_payloads(
        &mut self,
        admitted: &mut AdmittedBatch,
        side: usize,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        self.project_admitted_payloads_legacy(admitted, side, context)
            .await
    }

    #[cfg(test)]
    fn validate_restored_join_rows(
        &self,
        metadata: &metadata_validation::ValidatedMetadata,
        left: &[StoredRow],
        right: &[StoredRow],
    ) -> Result<[bool; 2]> {
        let left_repeats = validate_restored_rows(
            left,
            metadata.next_left_row_id,
            self.compiled.left_event_time_index,
            &self.compiled.left_key_indices,
            &self.name,
            "left",
        )?;
        let right_repeats = validate_restored_rows(
            right,
            metadata.next_right_row_id,
            self.compiled.right_event_time_index,
            &self.compiled.right_key_indices,
            &self.name,
            "right",
        )?;
        Ok([left_repeats, right_repeats])
    }
}

impl fmt::Debug for StreamJoinOperator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamJoinOperator")
            .field("name", &self.name)
            .field("spec", &self.spec)
            .field("input_ports", &self.input_ports)
            .field("output_ports", &self.output_ports)
            .finish_non_exhaustive()
    }
}

impl StreamJoinOperator {
    #[cfg(test)]
    fn enable_run_core(&mut self) {
        self.run_core_enabled = RunCoreMode::Columnar;
    }

    fn initialize_run_core(&mut self) -> Result<()> {
        #[cfg(test)]
        let core = production::RunCore::from_legacy(self)?;
        #[cfg(not(test))]
        let core = production::RunCore::new(self)?;
        self.run_core = Some(Box::new(core));
        Ok(())
    }

    #[cfg(test)]
    async fn end_legacy_state(&mut self, context: &StreamOperatorContext<'_>) -> Result<()> {
        self.await_compaction_release(context).await?;
        if context.job().checkpointing() {
            self.record_terminal_tombstones()?;
        } else {
            self.v2_writer.invalidate_history()?;
        }
        self.state.left.clear();
        self.state.right.clear();
        self.key_dictionary = key_dictionary::Dictionary::default();
        self.key_bindings = key_dictionary::Bindings::default();
        self.key_dictionary_needs_rebuild = false;
        self.state.left_expirations = ExpirationIndex::default();
        self.state.right_expirations = ExpirationIndex::default();
        self.retained_key_cache = RetainedKeyCache::default();
        if self.run_core.is_none() {
            self.state.metrics.left.retained_rows = 0;
            self.state.metrics.left.retained_bytes = 0;
            self.state.metrics.right.retained_rows = 0;
            self.state.metrics.right.retained_bytes = 0;
        }
        Ok(())
    }

    #[cfg(test)]
    fn record_terminal_tombstones(&mut self) -> Result<()> {
        self.v2_writer.changed(true)?;
        // Reserve both sides before recording any terminal tombstones.
        let left_origin = self.state.left_expirations.tombstone_origin();
        let right_origin = self.state.right_expirations.tombstone_origin();
        let left_watermark = self.state.deltas.watermark[0];
        let right_watermark = self.state.deltas.watermark[1];
        let left_captured = self
            .state
            .left
            .indexed()
            .filter(|(_, row)| row.row_id < left_watermark)
            .count();
        let right_captured = self
            .state
            .right
            .indexed()
            .filter(|(_, row)| row.row_id < right_watermark)
            .count();
        self.state.deltas.tombstones[0].reserve(left_origin, left_captured, &self.name)?;
        self.state.deltas.tombstones[1].reserve(right_origin, right_captured, &self.name)?;
        for (side, watermark) in [(0, left_watermark), (1, right_watermark)] {
            let rows = if side == 0 {
                &self.state.left
            } else {
                &self.state.right
            };
            for (_, row) in rows.indexed() {
                if row.row_id < watermark {
                    self.state.deltas.tombstones[side].push(
                        row.row_id,
                        row.event_time,
                        Arc::clone(&row.encoded_key),
                    );
                }
            }
            self.state.deltas.dirty[side] = 0;
        }
        Ok(())
    }

    async fn finalize_runs(
        &mut self,
        right: Option<IngressProgress>,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        context.check_cancelled()?;
        if self.run_core.is_none() {
            self.initialize_run_core()?;
        }
        let mut core = self.run_core.take().expect("initialized run core");
        let result = core.release_closed(self, right, context, output).await;
        self.run_core = Some(core);
        result
    }

    async fn process_runs(
        &mut self,
        ingress: &str,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        if self.run_core.is_none() {
            self.initialize_run_core()?;
        }
        let mut core = self.run_core.take().expect("initialized run core");
        let result = core.process(self, ingress, batch, context, output).await;
        self.run_core = Some(core);
        result
    }

    #[cfg(test)]
    fn sync_run_checkpoint(&mut self) -> Result<()> {
        let Some(core) = self.run_core.take() else {
            return Ok(());
        };
        let result = core.sync_legacy(self);
        self.run_core = Some(core);
        result
    }

    #[cfg(test)]
    async fn prepare_data_append(
        &mut self,
        ingress: &str,
        batch: &Batch,
        context: &StreamOperatorContext<'_>,
    ) -> Result<(PreparedJoinBatch, expiration::AppendPlan)> {
        let mut prepared = self.prepare_batch(ingress, batch, context).await?;
        #[cfg(feature = "benchmark-internals")]
        let _phase = context.job().join_cpu_trace().stage(
            &self.name,
            "append_prepare",
            prepared.admitted.len(),
        );
        let master = self
            .runtime
            .runtime()?
            .incremental_reservation("stream-join-expiration");
        let expirations = if prepared.incoming_is_left {
            &mut self.state.left_expirations
        } else {
            &mut self.state.right_expirations
        };
        expirations.fund_origin(&master);
        let expiration_append = expirations
            .prepare_append(
                &prepared.chunks,
                &prepared.chunks.indices,
                context,
                prepared.chunks.is_unfunded(),
            )
            .await?;
        prepared.native_append =
            self.reserve_retained_append(prepared.incoming_is_left, &prepared.chunks)?;
        if context.job().checkpointing() {
            self.v2_writer.changed(true)?;
        }
        Ok((prepared, expiration_append))
    }

    #[cfg(test)]
    async fn finish_data(
        &mut self,
        ingress: &str,
        mut prepared: PreparedJoinBatch,
        expiration_append: expiration::AppendPlan,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        #[cfg(feature = "benchmark-internals")]
        let _phase = context.job().join_cpu_trace().stage(
            &self.name,
            "finish_data",
            prepared.admitted.len(),
        );
        self.finish_morsels(&mut prepared, context).await?;
        let emitted = self.emit_prepared(&prepared, context, output).await?;
        self.state.metrics.emitted_match_rows = emitted;
        {
            #[cfg(feature = "benchmark-internals")]
            let _phase = context.job().join_cpu_trace().stage(
                &self.name,
                "state_commit",
                prepared.admitted.len(),
            );
            self.commit_prepared(
                ingress,
                prepared,
                context.job().checkpointing(),
                expiration_append,
            )?;
        }
        if self.has_sparse_candidates() {
            return self.repair_sparse_chunks(context).await;
        }
        self.ingress_progress = context.ingress_progress().clone();
        Ok(())
    }

    #[cfg(test)]
    fn note_checkpoint_mutation(&mut self, checkpointing: bool) -> Result<()> {
        if checkpointing {
            self.v2_writer.changed(true)
        } else {
            self.v2_writer.invalidate_history()
        }
    }
}

impl OperatorMetadata for StreamJoinOperator {
    fn name(&self) -> &str {
        &self.name
    }

    fn input_ports(&self) -> &[Port] {
        &self.input_ports
    }

    fn output_ports(&self) -> &[Port] {
        &self.output_ports
    }

    fn configuration(&self) -> JsonMap {
        let value = serde_json::to_value(&self.spec)
            .expect("validated stream Join configuration remains serializable");
        let Value::Object(values) = crate::json::sort_value(&value) else {
            unreachable!("stream Join configuration serializes as an object")
        };
        values.into_iter().collect()
    }
}

#[async_trait]
impl StreamOperator for StreamJoinOperator {
    async fn process_data(
        &mut self,
        ingress: &str,
        batch: Batch,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        context.check_cancelled()?;
        #[cfg(test)]
        {
            self.await_compaction_release(context).await?;
            if !context.job().checkpointing() {
                self.v2_writer.invalidate_history()?;
            }
        }
        #[cfg(not(test))]
        let use_runs = production::supported(self);
        #[cfg(test)]
        let use_runs = production::supported(self)
            && (self.run_core.is_some() || self.run_core_enabled == RunCoreMode::Columnar);
        if use_runs {
            return self.process_runs(ingress, &batch, context, output).await;
        }
        #[cfg(test)]
        {
            let (prepared, expiration_append) =
                self.prepare_data_append(ingress, &batch, context).await?;
            return self
                .finish_data(ingress, prepared, expiration_append, context, output)
                .await;
        }
        #[cfg(not(test))]
        self.process_runs(ingress, &batch, context, output).await
    }

    async fn on_ingress_progress_with_output(
        &mut self,
        ingress: &str,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        if self.spec.join_type != StreamJoinType::LeftAnti || ingress != "right" {
            return self.on_ingress_progress(ingress, context).await;
        }
        self.finalize_runs(
            Some(self.required_progress(ingress, context)?),
            context,
            output,
        )
        .await?;
        self.ingress_progress = context.ingress_progress().clone();
        Ok(())
    }

    async fn on_ingress_progress(
        &mut self,
        ingress: &str,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        if self.spec.join_type == StreamJoinType::LeftAnti && ingress == "right" {
            return Err(operator_error(
                &self.name,
                "left anti join right progress requires an output collector",
            ));
        }
        let progress = self.required_progress(ingress, context)?;
        #[cfg(test)]
        if self.compaction_release.is_some() || self.compaction_cleanup.is_some() {
            self.await_compaction_release(context).await?;
        }
        context.check_cancelled()?;
        #[cfg(test)]
        self.note_checkpoint_mutation(context.job().checkpointing())?;
        #[cfg(not(test))]
        let use_runs = production::supported(self);
        #[cfg(test)]
        let use_runs = self.run_core.is_some();
        if use_runs {
            if self.run_core.is_none() {
                self.initialize_run_core()?;
            }
            let mut core = self.run_core.take().expect("initialized run core");
            let result = core.evict(self, ingress, progress);
            self.run_core = Some(core);
            result?;
            self.ingress_progress = context.ingress_progress().clone();
            return Ok(());
        }
        #[cfg(test)]
        {
            self.evict_progress(ingress, progress, context.job().checkpointing())?;
            self.rebuild_key_identities(context).await?;
            if self.has_sparse_candidates() {
                return self.repair_sparse_chunks(context).await;
            }
            self.ingress_progress = context.ingress_progress().clone();
            return Ok(());
        }
        #[cfg(not(test))]
        unreachable!("validated stream Join keys always use native runs")
    }

    async fn on_watermark(
        &mut self,
        _watermark: EventTime,
        _context: &StreamOperatorContext<'_>,
        _output: &mut dyn StreamCollector,
    ) -> Result<()> {
        Ok(())
    }

    async fn on_end(
        &mut self,
        context: &StreamOperatorContext<'_>,
        output: &mut dyn StreamCollector,
    ) -> Result<()> {
        context.check_cancelled()?;
        if self.run_core.is_some() || self.spec.join_type == StreamJoinType::LeftAnti {
            self.finalize_runs(None, context, output).await?;
        }
        #[cfg(test)]
        self.end_legacy_state(context).await?;
        self.state.ended = true;
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        #[cfg(test)]
        let writer = self.v2_writer.next_owner(false)?;
        self.state = StreamJoinState::default();
        self.run_core = None;
        #[cfg(test)]
        {
            self.key_dictionary = key_dictionary::Dictionary::default();
            self.key_bindings = key_dictionary::Bindings::default();
            self.key_dictionary_needs_rebuild = false;
            self.retained_key_cache = RetainedKeyCache::default();
        }
        self.ingress_progress = IngressProgressSnapshot::default();
        #[cfg(test)]
        {
            self.v2_containers = None;
            self.v2_writer = writer;
        }
        Ok(())
    }

    async fn prepare_checkpoint_async(
        &mut self,
        context: &StreamOperatorContext<'_>,
    ) -> Result<()> {
        #[cfg(test)]
        {
            self.sync_run_checkpoint()?;
        }
        #[cfg(test)]
        {
            if self.checkpoint_v1_test_producer {
                self.check_v1_test_layout()?;
                return self.prepare_compaction(context).await;
            }
            return self.prepare_v2_checkpoint_automatic(context).await;
        }
        #[cfg(not(test))]
        {
            let _ = context;
            Ok(())
        }
    }

    fn checkpoint(&mut self, epoch: Epoch) -> Result<OperatorStateSnapshot> {
        #[cfg(test)]
        {
            self.sync_run_checkpoint()?;
        }
        #[cfg(test)]
        {
            if self.checkpoint_v1_test_producer {
                return self.checkpoint_v1(epoch);
            }
            self.capture_v2_checkpoint(epoch)
        }
        #[cfg(not(test))]
        match self.native_checkpoint(epoch)? {
            Some(capture) => capture.into_snapshot(),
            None => Err(CalcFlowError::CheckpointMismatch {
                message: format!(
                    "stream Join {:?} native checkpoint capture is unavailable",
                    self.name
                ),
            }),
        }
    }

    fn restore(&mut self, snapshot: &OperatorStateSnapshot) -> Result<()> {
        if snapshot
            .inline_metadata
            .get("layout_version")
            .and_then(Value::as_u64)
            .is_some_and(|layout| matches!(layout, 12..=14))
        {
            return self.restore_native(snapshot);
        }
        #[cfg(test)]
        {
            if snapshot
                .inline_metadata
                .get("layout_version")
                .and_then(Value::as_u64)
                .is_some_and(|layout| {
                    matches!(layout, 2 | 3) || layout == 1 && self.payload_projection.is_some()
                })
            {
                return self.restore_v2_snapshot(snapshot);
            }
            let metadata = self.parse_restore_metadata(snapshot)?;
            self.install_restored_metadata(snapshot, metadata, &|| Ok(()))
        }
        #[cfg(not(test))]
        Err(CalcFlowError::CheckpointMismatch {
            message: format!(
                "stream Join {:?} requires native layout {} checkpoint state",
                self.name,
                self.spec.join_type.native_layout()
            ),
        })
    }
}

impl StreamJoinOperator {
    pub(crate) fn native_checkpoint(
        &mut self,
        epoch: Epoch,
    ) -> Result<Option<crate::state::v4::native::NativeCapture>> {
        if !production::supported(self) {
            return Ok(None);
        }
        #[cfg(test)]
        if self.checkpoint_v1_test_producer
            || self.run_core_enabled != RunCoreMode::Columnar && self.run_core.is_none()
        {
            return Ok(None);
        }
        let rebuild = self.run_core.is_none();
        #[cfg(test)]
        let rebuild = rebuild
            || self.run_core.as_ref().is_some_and(|core| {
                (!self.state.left.is_empty() && core.rows(JoinSide::Left) != self.state.left.len())
                    || (!self.state.right.is_empty()
                        && core.rows(JoinSide::Right) != self.state.right.len())
            });
        if rebuild {
            self.initialize_run_core()?;
        }
        let mut core = self
            .run_core
            .take()
            .expect("native run core was initialized");
        let result = core.native_capture(self, epoch);
        self.run_core = Some(core);
        result
    }

    #[cfg(test)]
    pub(crate) async fn restore_managed_snapshot(
        &mut self,
        snapshot: &mut OperatorStateSnapshot,
        job: &StreamJobContext,
        task: Option<crate::runtime::streaming::gather_work::TaskId>,
    ) -> Result<()> {
        if snapshot
            .inline_metadata
            .get("layout_version")
            .and_then(Value::as_u64)
            .is_some_and(|layout| matches!(layout, 12..=14))
        {
            return self.restore_native(snapshot);
        }
        self.restore_managed_snapshot_legacy(snapshot, job, task)
            .await
    }

    pub(crate) fn restore_native(&mut self, snapshot: &OperatorStateSnapshot) -> Result<()> {
        let filtered = OperatorStateSnapshot {
            inline_metadata: snapshot
                .inline_metadata
                .iter()
                .filter(|(key, _)| key.as_str() != crate::pipeline::OUTPUT_FRONTIER_METADATA_KEY_V1)
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
            segments: snapshot.segments.clone(),
        };
        let metadata = decode_join_metadata(&filtered, &self.name)?;
        if metadata.layout_version != self.spec.join_type.native_layout()
            || metadata.spec != self.spec
        {
            return Err(CalcFlowError::CheckpointMismatch {
                message: format!(
                    "stream Join {:?} native metadata is incompatible",
                    self.name
                ),
            });
        }
        Epoch::new(metadata.epoch).ok_or_else(|| CalcFlowError::CheckpointMismatch {
            message: format!("stream Join {:?} native epoch is zero", self.name),
        })?;
        let core = production::RunCore::restore_native(self, &metadata, &snapshot.segments)?;
        core.validate_native_metadata(self, &metadata)?;
        self.state = StreamJoinState {
            #[cfg(test)]
            left: RetainedRows::default(),
            #[cfg(test)]
            right: RetainedRows::default(),
            #[cfg(test)]
            left_expirations: ExpirationIndex::default(),
            #[cfg(test)]
            right_expirations: ExpirationIndex::default(),
            next_left_row_id: metadata.next_left_row_id,
            next_right_row_id: metadata.next_right_row_id,
            next_output_sequence: metadata.next_output_sequence,
            metrics: metadata.metrics,
            ended: metadata.ended,
            #[cfg(test)]
            last_checkpoint_epoch: Some(
                Epoch::new(metadata.epoch).expect("validated native epoch"),
            ),
            #[cfg(test)]
            deltas: DeltaTracking::default(),
        };
        self.run_core = Some(Box::new(core));
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn enable_native_checkpoint(&mut self) -> Result<()> {
        self.run_core_enabled = RunCoreMode::Columnar;
        self.run_core = Some(Box::new(production::RunCore::new(self)?));
        Ok(())
    }

    #[cfg(test)]
    fn check_v1_test_layout(&self) -> Result<()> {
        if self.payload_projection.is_some() {
            return Err(CalcFlowError::CheckpointMismatch {
                message: "legacy V1 test producer requires full retained payloads".into(),
            });
        }
        Ok(())
    }

    #[cfg(test)]
    fn checkpoint_v1(&mut self, epoch: Epoch) -> Result<OperatorStateSnapshot> {
        self.check_v1_test_layout()?;
        if self
            .state
            .last_checkpoint_epoch
            .is_some_and(|previous| epoch <= previous)
        {
            return Err(CalcFlowError::CheckpointMismatch {
                message: format!(
                    "stream Join {:?} checkpoint epoch did not advance strictly",
                    self.name
                ),
            });
        }
        let metadata = JoinCheckpointMetadata {
            layout_version: 1,
            spec: self.spec.clone(),
            next_left_row_id: self.state.next_left_row_id,
            next_right_row_id: self.state.next_right_row_id,
            next_output_sequence: self.state.next_output_sequence,
            metrics: self.state.metrics.clone(),
            ended: self.state.ended,
            epoch: epoch.as_u64(),
        };
        let Value::Object(inline_metadata) =
            serde_json::to_value(metadata).map_err(|error| CalcFlowError::Internal {
                message: format!("stream Join checkpoint metadata encoding failed: {error}"),
            })?
        else {
            unreachable!("stream Join checkpoint metadata is an object")
        };
        // O(dirty/segment metadata) capture (spec FR47): prepared base and
        // carried delta segments share their allocations without copying, and
        // only the dirty ops since the last epoch encode here.
        let mut segments = BTreeMap::new();
        for (side, segment) in &self.state.deltas.base {
            segments.insert(format!("{side}-base"), segment.clone());
        }
        for ((segment_epoch, side), segment) in &self.state.deltas.segments {
            segments.insert(format!("{side}-delta-{segment_epoch}"), segment.clone());
        }
        self.capture_v1_pending(epoch, &mut segments)?;
        self.state.last_checkpoint_epoch = Some(epoch);
        Ok(OperatorStateSnapshot {
            inline_metadata: inline_metadata.into_iter().collect(),
            segments,
        })
    }

    #[cfg(test)]
    fn capture_v1_pending(
        &mut self,
        epoch: Epoch,
        segments: &mut BTreeMap<String, StateSegment>,
    ) -> Result<()> {
        if !self.state.deltas.is_clean() {
            for (side, bytes) in encode_pending_delta(&self.state, epoch, &self.name)? {
                let segment = StateSegment::new(bytes);
                self.state
                    .deltas
                    .segments
                    .insert((epoch.as_u64(), side.as_str()), segment.clone());
                segments.insert(
                    format!("{}-delta-{}", side.as_str(), epoch.as_u64()),
                    segment,
                );
            }
            self.state
                .deltas
                .drained_at_capture([self.state.next_left_row_id, self.state.next_right_row_id]);
            self.state.deltas.segments_since_base += 1;
            if self.state.deltas.segments_since_base >= JOIN_DELTA_COMPACTION_SEGMENTS {
                self.state.deltas.needs_compaction = true;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn parse_restore_metadata(
        &self,
        snapshot: &OperatorStateSnapshot,
    ) -> Result<metadata_validation::ValidatedMetadata> {
        #[cfg(test)]
        if let Some(hook) = &self.metadata_test_hook {
            hook(None, false);
        }
        let metadata = decode_join_metadata(snapshot, &self.name)?;
        #[cfg(test)]
        if let Some(hook) = &self.metadata_test_hook {
            hook(None, true);
        }
        if !checkpoint_metadata_compatible(&metadata, &self.spec) {
            return Err(CalcFlowError::CheckpointMismatch {
                message: format!(
                    "stream Join {:?} checkpoint layout or specification is incompatible",
                    self.name
                ),
            });
        }
        Ok(metadata_validation::ValidatedMetadata::from(metadata))
    }

    #[cfg(test)]
    fn install_restored_metadata(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        metadata: metadata_validation::ValidatedMetadata,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        self.install_restored_metadata_with_schemas(snapshot, metadata, None, check)
    }

    #[cfg(test)]
    fn install_restored_metadata_with_schemas(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        metadata: metadata_validation::ValidatedMetadata,
        schemas: Option<&metadata_validation::schema::OwnedExpectedSchemas>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        let issue = historical_validation::Issue::default();
        let (left, right) =
            if snapshot.segments.is_empty() && empty_retained_metrics(&metadata.metrics) {
                (Vec::new(), Vec::new())
            } else {
                self.decode_restored_sides(snapshot, schemas, &issue)?
            };
        self.install_restored_rows(snapshot, metadata, left, right, issue.into_inner(), check)
    }

    #[cfg(test)]
    fn install_restored_rows(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        metadata: metadata_validation::ValidatedMetadata,
        left: Vec<StoredRow>,
        right: Vec<StoredRow>,
        historical_error: Option<CalcFlowError>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        let (state, repeated_ids) = self.prepare_restored_state(snapshot, metadata, left, right)?;
        mark_restored_rows([&state.left, &state.right]);
        check()?;
        let writer = self.v2_writer.next_owner(true)?;
        if let Some(error) = historical_error {
            return Err(error);
        }
        validate_restored_row_ids(repeated_ids, &self.name)?;
        self.install_legacy_keys(state, writer, check)
    }

    #[cfg(test)]
    fn prepare_restored_state(
        &self,
        snapshot: &OperatorStateSnapshot,
        metadata: metadata_validation::ValidatedMetadata,
        left: Vec<StoredRow>,
        right: Vec<StoredRow>,
    ) -> Result<(StreamJoinState, [bool; 2])> {
        let repeated_ids = self.validate_restored_join_rows(&metadata, &left, &right)?;
        restored_retained_metrics_match(&metadata.metrics, &left, &right, &self.name)?;
        self.validate_restored_limits(&left, &right)?;
        let carried = carried_delta_segments(snapshot, &self.name)?;
        let base = carried_base_segments(snapshot);
        let segments_since_base =
            u32::try_from(carried.len()).map_err(|_| counter_overflow(&self.name, "segments"))?;
        Ok((
            StreamJoinState {
                left_expirations: ExpirationIndex::restored(&left)?,
                right_expirations: ExpirationIndex::restored(&right)?,
                left: left.into(),
                right: right.into(),
                next_left_row_id: metadata.next_left_row_id,
                next_right_row_id: metadata.next_right_row_id,
                next_output_sequence: metadata.next_output_sequence,
                metrics: metadata.metrics,
                ended: metadata.ended,
                last_checkpoint_epoch: Epoch::new(metadata.epoch),
                deltas: DeltaTracking::restored(
                    [metadata.next_left_row_id, metadata.next_right_row_id],
                    base,
                    carried,
                    segments_since_base,
                ),
            },
            repeated_ids,
        ))
    }
}

#[cfg(test)]
fn mark_restored_rows(rows: [&RetainedRows; 2]) {
    for rows in rows {
        for (dense, row) in rows.indexed() {
            row.record.mark_live(dense);
        }
    }
}

/// Compile-time per-ingress lookup for one input batch.
struct SidePlan {
    incoming_is_left: bool,
    port_index: usize,
    event_time_index: usize,
    key_indices: Vec<usize>,
}

impl SidePlan {
    fn opposite_ingress(&self) -> &'static str {
        if self.incoming_is_left {
            "right"
        } else {
            "left"
        }
    }
}

impl AdmissionBundle {
    async fn append_granted_rows(
        &mut self,
        record_index: usize,
        block: (
            usize,
            std::ops::Range<usize>,
            &admission_masks::AdmissionMasks,
        ),
        context: &StreamOperatorContext<'_>,
        quantum: &mut columnar_quantum::Quantum,
    ) -> Result<()> {
        let (start, offsets, masks) = block;
        self.admitted
            .ensure_selection(record_index, start + offsets.start, context, quantum)
            .await?;
        #[cfg(test)]
        note_join_work(|work| {
            work.admission_grants += 1;
            work.generic_fast_rows += offsets.len();
        });
        self.admitted
            .push_block(record_index, start, offsets, masks);
        Ok(())
    }

    fn reserve_row_id(&mut self, operator_id: &str) -> Result<u64> {
        let row_id = self.next_row_id;
        self.next_row_id = self
            .next_row_id
            .checked_add(1)
            .ok_or_else(|| counter_overflow(operator_id, "row_id"))?;
        Ok(row_id)
    }

    fn note_dropped(&mut self, kind: DropKind, operator_id: &str) -> Result<()> {
        match kind {
            DropKind::NullEventTime => {
                self.metrics.null_event_time_rows = checked_metric(
                    self.metrics.null_event_time_rows,
                    1,
                    operator_id,
                    "null_event_time_rows",
                )?;
            }
            DropKind::NullKey => {
                self.metrics.null_key_rows =
                    checked_metric(self.metrics.null_key_rows, 1, operator_id, "null_key_rows")?;
            }
            DropKind::Late(lateness) => {
                self.metrics.late_rows =
                    checked_metric(self.metrics.late_rows, 1, operator_id, "late_rows")?;
                self.metrics.max_lateness_micros = Some(
                    self.metrics
                        .max_lateness_micros
                        .map_or(lateness, |current| current.max(lateness)),
                );
                self.had_late = true;
            }
        }
        Ok(())
    }

    fn finish(&mut self, operator_id: &str) -> Result<()> {
        if self.had_late {
            self.metrics.late_affected_batches = checked_metric(
                self.metrics.late_affected_batches,
                1,
                operator_id,
                "late_affected_batches",
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
fn checkpoint_metadata_compatible(
    metadata: &JoinCheckpointMetadata,
    spec: &StreamJoinSpec,
) -> bool {
    metadata.layout_version == 1 && metadata.spec == *spec
}

fn decode_join_metadata(
    snapshot: &OperatorStateSnapshot,
    operator_id: &str,
) -> Result<JoinCheckpointMetadata> {
    serde_json::from_value::<JoinCheckpointMetadata>(Value::Object(
        snapshot.inline_metadata.clone().into_iter().collect(),
    ))
    .map_err(|error| CalcFlowError::CheckpointMismatch {
        message: format!("stream Join {operator_id:?} metadata is invalid: {error}"),
    })
}

/// Recomputes retained charges and rejects checkpoints that disagree with them.
#[cfg(test)]
fn restored_retained_metrics_match(
    metrics: &JoinMetrics,
    left: &[StoredRow],
    right: &[StoredRow],
    operator_id: &str,
) -> Result<()> {
    let mut left_metrics = metrics.left.clone();
    let mut right_metrics = metrics.right.clone();
    refresh_retained_metrics(&mut left_metrics, left, operator_id)?;
    refresh_retained_metrics(&mut right_metrics, right, operator_id)?;
    if side_retained_matches(&metrics.left, &left_metrics)
        && side_retained_matches(&metrics.right, &right_metrics)
    {
        return Ok(());
    }
    Err(CalcFlowError::CheckpointMismatch {
        message: format!("stream Join {operator_id:?} restored state charge is inconsistent"),
    })
}

#[cfg(test)]
fn side_retained_matches(recorded: &SideMetrics, recomputed: &SideMetrics) -> bool {
    recorded.retained_rows == recomputed.retained_rows
        && recorded.retained_bytes == recomputed.retained_bytes
}

#[cfg(test)]
fn empty_retained_metrics(metrics: &JoinMetrics) -> bool {
    [&metrics.left, &metrics.right]
        .iter()
        .all(|side| side.retained_rows == 0 && side.retained_bytes == 0)
}

/// Prospective (rows, bytes) charge if `retained` were installed next to `current`.
#[cfg(test)]
fn prospective_state_charge(
    current: &SideMetrics,
    retained: &dyn Rows,
    operator_id: &str,
) -> Result<(u64, u64)> {
    let rows = current
        .retained_rows
        .checked_add(state_row_count(retained, operator_id)?)
        .ok_or_else(|| counter_overflow(operator_id, "state rows"))?;
    let bytes = retained
        .batches()
        .try_fold(current.retained_bytes, |total, batch| {
            batch.references().try_fold(total, |total, reference| {
                total.checked_add(batch.charge(reference))
            })
        })
        .ok_or_else(|| counter_overflow(operator_id, "state bytes"))?;
    Ok((rows, bytes))
}

#[cfg(test)]
fn state_row_count(rows: &dyn Rows, operator_id: &str) -> Result<u64> {
    u64::try_from(rows.len()).map_err(|_| counter_overflow(operator_id, "state rows"))
}

#[cfg(test)]
async fn retained_rows(
    admitted: &dyn AdmittedRows,
    key_indices: &[usize],
    operator_id: &str,
    native_keys: Option<&native_lookup::NativeKeys>,
    dictionary: &key_dictionary::Dictionary,
    context: &StreamOperatorContext<'_>,
    work: &mut KeyDiagnostics,
) -> Result<Vec<StoredRow>> {
    let mut retained = Vec::new();
    let mut flow = typed_key::KeyFlow::new(Some(context));
    let mut quantum = columnar_quantum::Quantum::default();
    let mut group_start = 0;
    for group in admitted.groups() {
        // Fully expired groups never enter state, so neither the payload
        // charge walk nor a row visit may touch their rows.
        if group.any_retained() {
            for start in (0..group.len()).step_by(64) {
                let end = (start + 64).min(group.len());
                let selected = group.retained_bits(start, end - start);
                if selected == 0 {
                    continue;
                }
                let block = group.block(start, end);
                let charges =
                    admission_charge::PayloadCharges::new(block, selected, context, &mut quantum)
                        .await?;
                let mut bits = selected;
                while bits != 0 {
                    let index = start + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let row = group.row(index);
                    flow.step(1, 0).await?;
                    let encoded_key = match native_keys {
                        Some(keys) => Arc::clone(keys.key(group_start + index)),
                        None => {
                            legacy_retained_key(
                                row.record,
                                key_indices,
                                dictionary,
                                operator_id,
                                work,
                                &mut flow,
                            )
                            .await?
                        }
                    };
                    let charge = charges.state_charge(
                        index - start,
                        row.record,
                        encoded_key.len(),
                        operator_id,
                    )?;
                    retained.push(StoredRow {
                        encoded_key,
                        record: row.record.owned(),
                        event_time: row.event_time,
                        row_id: row.row_id,
                        charge,
                    });
                }
            }
        }
        group_start += group.len();
    }
    Ok(retained)
}

#[cfg(test)]
async fn legacy_retained_key(
    record: PayloadRef<'_>,
    key_indices: &[usize],
    dictionary: &key_dictionary::Dictionary,
    name: &str,
    work: &mut KeyDiagnostics,
    flow: &mut typed_key::KeyFlow<'_, '_>,
) -> Result<Arc<columnar::FramedKey>> {
    let next = checked_metric(work.legacy_key_encodings, 1, name, "legacy_key_encodings")?;
    let bytes = encode_join_key_columns_v1(record.columns(), record.offset(), key_indices)?;
    work.legacy_key_encodings = next;
    Ok(dictionary
        .canonical_bytes(&bytes, flow)
        .await?
        .unwrap_or_else(|| Arc::new(bytes.into())))
}

#[cfg(test)]
fn admitted_charge_cache(charges: Option<Vec<u64>>, rows: &dyn AdmittedRows) -> Option<Vec<u64>> {
    charges.map(|charges| {
        let mut admitted = Vec::with_capacity(rows.len());
        for group in rows.groups() {
            admitted.extend(group.source_indices().map(|index| charges[index]));
        }
        admitted
    })
}

#[cfg(test)]
fn append_admission_charges(charges: &mut Option<Vec<u64>>, record: &RecordBatch) -> Result<()> {
    let current =
        admission_flat::flat_row_charges(record, STREAM_JOIN_STATE_ROW_OVERHEAD_BYTES_V1)?;
    match (current, charges.as_mut()) {
        (Some(current), Some(charges)) => charges.extend(current),
        _ => *charges = None,
    }
    Ok(())
}

fn enforce_match_limit(
    count: usize,
    failures: &mut u64,
    limit: u64,
    operator_id: &str,
) -> Result<()> {
    let count = u64::try_from(count).map_err(|_| counter_overflow(operator_id, "match_count"))?;
    if count > limit {
        *failures = checked_metric(*failures, 1, operator_id, "match_limit_failures")?;
        return Err(operator_reason(
            operator_id,
            crate::StreamingFailureReason::JoinMatchLimitExceeded,
            "input batch match limit exceeded",
        ));
    }
    Ok(())
}

/// Builds the admitted-row scratch table with renamed key columns.
#[cfg(test)]
fn probe_key_batch(
    admitted: &dyn AdmittedRows,
    key_indices: &[usize],
    declared: Option<&Schema>,
) -> Result<RecordBatch> {
    let first = admitted.row(0);
    let schema = declared.unwrap_or(first.record.schema_ref());
    let mut fields = Vec::with_capacity(key_indices.len() + 1);
    let mut columns = Vec::with_capacity(key_indices.len() + 1);
    for (position, &key_index) in key_indices.iter().enumerate() {
        let field = schema.field(key_index);
        fields.push(Field::new(
            format!("{KEY_COLUMN_PREFIX}{position}"),
            field.data_type().clone(),
            field.is_nullable(),
        ));
        let selected = admitted
            .groups()
            .map(|group| selected_probe_column(group, key_index))
            .collect::<Result<Vec<_>>>()?;
        let references = selected.iter().map(AsRef::as_ref).collect::<Vec<_>>();
        columns.push(canonical_column(
            concat_column(&references)?,
            field.data_type(),
        ));
    }
    fields.push(Field::new(PROBE_POS_COLUMN, DataType::UInt64, false));
    columns.push(Arc::new(UInt64Array::from_iter_values(
        (0..admitted.len()).map(|index| index as u64),
    )));
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).map_err(|error| {
        CalcFlowError::Internal {
            message: format!("stream Join equality probe assembly failed: {error}"),
        }
    })
}

#[cfg(test)]
fn selected_probe_column(group: admitted::AdmittedGroup<'_>, key_index: usize) -> Result<ArrayRef> {
    let first = group.row(0).record;
    let contiguous = group
        .iter()
        .enumerate()
        .all(|(index, row)| row.record.offset() == first.offset() + index);
    #[cfg(test)]
    note_join_work(|work| work.sql_probe_segment_selects += 1);
    if contiguous {
        return Ok(first.column(key_index).slice(first.offset(), group.len()));
    }
    let indices = UInt64Array::from_iter_values(group.iter().map(|row| row.record.offset() as u64));
    datafusion::arrow::compute::take(first.column(key_index).as_ref(), &indices, None).map_err(
        |error| CalcFlowError::Internal {
            message: format!("stream Join selected key column failed: {error}"),
        },
    )
}

/// Builds the retained-state scratch table with renamed key columns and row ids.
#[cfg(test)]
fn state_key_batch(
    opposite: &dyn Rows,
    compiled: &CompiledJoin,
    plan: &SidePlan,
    declared: Option<&Schema>,
) -> Result<RecordBatch> {
    let key_indices = if plan.incoming_is_left {
        &compiled.right_key_indices
    } else {
        &compiled.left_key_indices
    };
    let references = opposite.references().collect::<Vec<_>>();
    let first = opposite.payload(references[0]);
    let schema = declared.unwrap_or(first.schema_ref());
    let gather =
        output_gather::SideGather::new(references.iter().map(|&index| opposite.payload(index)));
    let mut fields = Vec::with_capacity(key_indices.len() + 1);
    let mut columns = Vec::with_capacity(key_indices.len() + 1);
    for (position, &index) in key_indices.iter().enumerate() {
        let field = schema.field(index);
        fields.push(Field::new(
            format!("{KEY_COLUMN_PREFIX}{position}"),
            field.data_type().clone(),
            field.is_nullable(),
        ));
        let column = gather
            .as_ref()
            .expect("nonempty state selection")
            .selected_column(index)?;
        columns.push(canonical_column(column, field.data_type()));
    }
    fields.push(Field::new(STATE_RID_COLUMN, DataType::UInt64, false));
    columns.push(Arc::new(UInt64Array::from_iter_values(
        references.iter().map(|&index| opposite.identity(index).1),
    )));
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).map_err(|error| {
        CalcFlowError::Internal {
            message: format!("stream Join equality probe assembly failed: {error}"),
        }
    })
}

fn concat_column(slices: &[&dyn Array]) -> Result<ArrayRef> {
    concat(slices).map_err(|error| CalcFlowError::Internal {
        message: format!("stream Join column concatenation failed: {error}"),
    })
}

#[cfg(test)]
fn equality_tables(probe: RecordBatch, state_keys: RecordBatch) -> Result<BTreeMap<String, Batch>> {
    #[cfg(test)]
    note_join_work(|work| work.sql_probe_table_builds += 1);
    Ok(BTreeMap::from([
        (
            PROBE_TABLE.into(),
            Batch::table(vec![probe], BatchMetadata::default())?,
        ),
        (
            STATE_TABLE.into(),
            Batch::table(vec![state_keys], BatchMetadata::default())?,
        ),
    ]))
}

#[cfg(test)]
fn decode_key_pairs(result: &Batch) -> Result<Vec<(u64, u64)>> {
    let mut pairs = Vec::new();
    for record in result.table_payload()?.batches() {
        let positions = u64_column(record, 0, "probe position")?;
        let row_ids = u64_column(record, 1, "state row id")?;
        for row_index in 0..record.num_rows() {
            pairs.push((positions.value(row_index), row_ids.value(row_index)));
        }
    }
    Ok(pairs)
}

#[cfg(test)]
fn u64_column<'a>(
    record: &'a RecordBatch,
    column_index: usize,
    field: &str,
) -> Result<&'a UInt64Array> {
    record
        .column(column_index)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| CalcFlowError::Internal {
            message: format!("stream Join equality result is missing the {field} column"),
        })
}

#[cfg(test)]
fn filter_and_order_pairs(
    bounds: &JoinTimeBounds,
    plan: &SidePlan,
    admitted: &dyn AdmittedRows,
    opposite: &dyn Rows,
    equal_pairs: Vec<(u64, u64)>,
) -> Vec<MatchedPair> {
    let row_id_index = index_by_row_id(opposite);
    let mut matched = equal_pairs
        .into_iter()
        .filter_map(|(pos, rid)| {
            let pos = usize::try_from(pos).expect("probe positions index admitted rows");
            let opposite_index = *row_id_index
                .get(&rid)
                .expect("state row ids index retained rows");
            let incoming = admitted.row(pos);
            let candidate_time = opposite.identity(opposite_index).0;
            let in_bounds = if plan.incoming_is_left {
                bounds.contains_pair(incoming.event_time.as_micros(), candidate_time.as_micros())
            } else {
                bounds.contains_pair(candidate_time.as_micros(), incoming.event_time.as_micros())
            };
            in_bounds.then_some(MatchedPair {
                pos,
                opposite_index,
            })
        })
        .collect::<Vec<_>>();
    matched.sort_by_key(|pair| {
        let (time, row_id) = opposite.identity(pair.opposite_index);
        (pair.pos, time, row_id)
    });
    matched
}

#[cfg(test)]
fn index_by_row_id(opposite: &dyn Rows) -> BTreeMap<u64, usize> {
    opposite
        .references()
        .map(|index| (opposite.identity(index).1, index))
        .collect()
}

/// Materializes one validated chunk of matched pairs into an independent record.
///
/// Columns use take/interleave in matched-pair order and detach encoded children.
#[cfg(test)]
#[cfg(test)]
fn materialize_output_record(
    output_schema: &SchemaRef,
    admitted: &dyn AdmittedRows,
    opposite: &dyn Rows,
    matched: &dyn matches::Matches,
    incoming_is_left: bool,
    operator_id: &str,
) -> Result<RecordBatch> {
    materialization::JoinOutput {
        schema: output_schema,
        projection: None,
        admitted,
        opposite,
        matched,
        incoming_is_left,
        operator_id,
        admitted_charges: None,
    }
    .materialize(0..matched.len())
}

fn concat_output_column(slices: &[&dyn Array]) -> Result<ArrayRef> {
    if slices.len() > 1 && !matches!(slices[0].data_type(), DataType::Dictionary(..)) {
        return concat_column(slices);
    }
    // Avoid Arrow's singleton slice shortcut and discard unused dictionary values.
    let empty = new_empty_array(slices[0].data_type());
    let mut inputs = slices.to_vec();
    inputs.push(empty.as_ref());
    concat_column(&inputs)
}

fn canonical_column(column: ArrayRef, canonical: &DataType) -> ArrayRef {
    match canonical {
        DataType::Timestamp(TimeUnit::Second, _) => {
            canonical_timestamp::<TimestampSecondType>(&column, canonical)
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            canonical_timestamp::<TimestampMillisecondType>(&column, canonical)
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            canonical_timestamp::<TimestampMicrosecondType>(&column, canonical)
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            canonical_timestamp::<TimestampNanosecondType>(&column, canonical)
        }
        _ => column,
    }
}

fn canonical_timestamp<T: ArrowPrimitiveType>(column: &ArrayRef, canonical: &DataType) -> ArrayRef {
    Arc::new(
        column
            .as_any()
            .downcast_ref::<PrimitiveArray<T>>()
            .expect("validated timestamp type")
            .clone()
            .with_data_type(canonical.clone()),
    )
}

fn exact_safe_duration_micros(duration: Duration, field: &str) -> Result<u64> {
    if !duration.subsec_nanos().is_multiple_of(1_000) {
        return Err(CalcFlowError::InvalidArgument {
            field: field.into(),
            message: "must be an exact multiple of one microsecond".into(),
        });
    }
    let micros =
        u64::try_from(duration.as_micros()).map_err(|_| CalcFlowError::InvalidArgument {
            field: field.into(),
            message: format!("must be at most {STREAM_JOIN_MAX_SAFE_JSON_INTEGER}"),
        })?;
    validate_safe_integer(micros, false, field)?;
    Ok(micros)
}

fn validate_safe_integer(value: u64, positive: bool, field: &str) -> Result<()> {
    if (positive && value == 0) || value > STREAM_JOIN_MAX_SAFE_JSON_INTEGER {
        return Err(CalcFlowError::InvalidArgument {
            field: field.into(),
            message: if positive {
                format!("must be in 1..={STREAM_JOIN_MAX_SAFE_JSON_INTEGER}")
            } else {
                format!("must be in 0..={STREAM_JOIN_MAX_SAFE_JSON_INTEGER}")
            },
        });
    }
    Ok(())
}

fn validate_key_names(left: &[String], right: &[String]) -> Result<()> {
    if left.is_empty() || left.len() != right.len() {
        return Err(CalcFlowError::InvalidArgument {
            field: "stream_join.keys".into(),
            message: "left_keys and right_keys must be non-empty and equally sized".into(),
        });
    }
    for (side, keys) in [("left", left), ("right", right)] {
        if keys.iter().any(String::is_empty)
            || keys.iter().collect::<BTreeSet<_>>().len() != keys.len()
        {
            return Err(CalcFlowError::InvalidArgument {
                field: format!("stream_join.{side}_keys"),
                message: "must contain unique non-empty column names".into(),
            });
        }
    }
    Ok(())
}

fn validate_column_name(value: &str, field: &str) -> Result<()> {
    if value.is_empty() {
        Err(CalcFlowError::InvalidArgument {
            field: field.into(),
            message: "must name one column".into(),
        })
    } else {
        Ok(())
    }
}

fn validate_prefixes(left: &str, right: &str) -> Result<()> {
    if !is_portable_identifier(left) || !is_portable_identifier(right) || left == right {
        return Err(CalcFlowError::InvalidArgument {
            field: "stream_join.prefixes".into(),
            message: "must be distinct non-empty portable identifiers".into(),
        });
    }
    Ok(())
}

fn compile_schemas(
    left: &Schema,
    right: &Schema,
    spec: &StreamJoinSpec,
) -> Result<(SchemaRef, CompiledJoin)> {
    validate_unique_fields(left, "left")?;
    validate_unique_fields(right, "right")?;
    let (left_key_indices, right_key_indices) = compile_key_pair_indices(left, right, spec)?;
    let left_event_time_index = event_time_index(left, &spec.left_event_time, "left_event_time")?;
    let right_event_time_index =
        event_time_index(right, &spec.right_event_time, "right_event_time")?;
    let output = match spec.join_type {
        StreamJoinType::Inner => Schema::new(prefixed_output_fields(left, right, spec)),
        StreamJoinType::LeftSemi | StreamJoinType::LeftAnti => left.clone(),
    };
    Ok((
        Arc::new(output),
        CompiledJoin {
            left_key_indices,
            right_key_indices,
            left_event_time_index,
            right_event_time_index,
            #[cfg(test)]
            equality_query: parse_select_query(&equality_query(spec.left_keys.len()))?,
        },
    ))
}

fn compile_key_pair_indices(
    left: &Schema,
    right: &Schema,
    spec: &StreamJoinSpec,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let mut left_key_indices = Vec::with_capacity(spec.left_keys.len());
    let mut right_key_indices = Vec::with_capacity(spec.right_keys.len());
    for (index, (left_key, right_key)) in spec.left_keys.iter().zip(&spec.right_keys).enumerate() {
        let left_field = field_by_name(left, left_key, "left_keys", index)?;
        let right_field = field_by_name(right, right_key, "right_keys", index)?;
        validate_key_pair_types(index, left_field, right_field)?;
        left_key_indices.push(
            left.index_of(left_key)
                .expect("field lookup succeeded above"),
        );
        right_key_indices.push(
            right
                .index_of(right_key)
                .expect("field lookup succeeded above"),
        );
    }
    Ok((left_key_indices, right_key_indices))
}

fn validate_key_pair_types(index: usize, left_field: &Field, right_field: &Field) -> Result<()> {
    if left_field.data_type() != right_field.data_type()
        || !supported_key_type(left_field.data_type())
    {
        return Err(CalcFlowError::Compile {
            message: format!(
                "stream Join key pair {index} requires identical supported Arrow types; left is {} and right is {}",
                left_field.data_type(),
                right_field.data_type()
            ),
        });
    }
    Ok(())
}

fn event_time_index(schema: &Schema, name: &str, field: &str) -> Result<usize> {
    validate_event_time(schema, name, field)?;
    Ok(schema
        .index_of(name)
        .expect("event-time lookup succeeded above"))
}

fn prefixed_output_fields(left: &Schema, right: &Schema, spec: &StreamJoinSpec) -> Vec<Arc<Field>> {
    left.fields()
        .iter()
        .map(|field| {
            Arc::new(field.as_ref().clone().with_name(format!(
                "{}__{}",
                spec.left_prefix,
                field.name()
            )))
        })
        .chain(right.fields().iter().map(|field| {
            Arc::new(field.as_ref().clone().with_name(format!(
                "{}__{}",
                spec.right_prefix,
                field.name()
            )))
        }))
        .collect()
}

/// One batched key-equality probe over the per-batch scratch tables.
///
/// The query returns the admitted-row position and the retained-state row id
/// for every key-equal pair; the closed time bound is applied afterwards in
/// checked `i128` Rust arithmetic.
#[cfg(test)]
fn equality_query(key_count: usize) -> String {
    let equality = (0..key_count)
        .map(|position| {
            let column = quote_identifier(&format!("{KEY_COLUMN_PREFIX}{position}"));
            format!("{PROBE_TABLE}.{column} = {STATE_TABLE}.{column}")
        })
        .collect::<Vec<_>>()
        .join(" AND ");
    format!(
        "SELECT {PROBE_TABLE}.{pos}, {STATE_TABLE}.{rid} FROM {PROBE_TABLE} INNER JOIN {STATE_TABLE} ON {equality}",
        pos = quote_identifier(PROBE_POS_COLUMN),
        rid = quote_identifier(STATE_RID_COLUMN),
    )
}

#[cfg(test)]
fn quote_identifier(value: &str) -> String {
    format!("\"{}\"", value.replace('"', "\"\""))
}

/// Reports whether the frozen v1 state-charge table covers `data_type`
/// recursively; a genuinely new Arrow payload type fails construction instead
/// of being charged as zero (spec FR16/D16).
fn payload_charge_supported(data_type: &DataType) -> bool {
    match data_type {
        DataType::Null
        | DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float16
        | DataType::Float32
        | DataType::Float64
        | DataType::Date32
        | DataType::Date64
        | DataType::Time32(_)
        | DataType::Time64(_)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_)
        | DataType::Interval(_)
        | DataType::Decimal32(_, _)
        | DataType::Decimal64(_, _)
        | DataType::Decimal128(_, _)
        | DataType::Decimal256(_, _)
        | DataType::FixedSizeBinary(_)
        | DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView => true,
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => payload_charge_supported(field.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .all(|field| payload_charge_supported(field.data_type())),
        DataType::Union(fields, _) => fields
            .iter()
            .all(|(_type_id, field)| payload_charge_supported(field.data_type())),
        DataType::Dictionary(_, value) => payload_charge_supported(value),
        DataType::RunEndEncoded(_, values) => payload_charge_supported(values.data_type()),
    }
}

/// Rejects schemas whose payload types have no versioned state charge.
fn validate_payload_charge_support(schema: &Schema, side: &str) -> Result<()> {
    for field in schema.fields() {
        if !payload_charge_supported(field.data_type()) {
            return Err(CalcFlowError::InvalidArgument {
                field: format!("stream_join.{side}_schema.{}", field.name()),
                message: format!(
                    "unsupported_payload_type: {} has no versioned state charge",
                    field.data_type()
                ),
            });
        }
    }
    Ok(())
}

fn validate_unique_fields(schema: &Schema, side: &str) -> Result<()> {
    let mut names = BTreeSet::new();
    if schema.fields().is_empty()
        || schema
            .fields()
            .iter()
            .any(|field| !names.insert(field.name()))
    {
        return Err(CalcFlowError::Compile {
            message: format!("stream Join {side} schema must be non-empty with unique field names"),
        });
    }
    Ok(())
}

fn field_by_name<'a>(
    schema: &'a Schema,
    name: &str,
    field: &str,
    index: usize,
) -> Result<&'a Field> {
    schema
        .field_with_name(name)
        .map_err(|_| CalcFlowError::Compile {
            message: format!("stream_join.{field}[{index}] names missing column {name:?}"),
        })
}

fn validate_event_time(schema: &Schema, name: &str, field: &str) -> Result<()> {
    let column = schema
        .field_with_name(name)
        .map_err(|_| CalcFlowError::Compile {
            message: format!("stream_join.{field} names missing column {name:?}"),
        })?;
    let DataType::Timestamp(_, timezone) = column.data_type() else {
        return Err(CalcFlowError::Compile {
            message: format!("stream_join.{field} must be an Arrow timestamp"),
        });
    };
    if timezone
        .as_deref()
        .is_some_and(|timezone| timezone != "UTC")
    {
        return Err(CalcFlowError::Compile {
            message: format!("stream_join.{field} timestamp timezone must be UTC or absent"),
        });
    }
    Ok(())
}

pub(crate) fn supported_key_type(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Date32
            | DataType::Date64
            | DataType::Timestamp(_, _)
    )
}

#[cfg(test)]
const JOIN_STATE_MAGIC: &[u8; 8] = b"CFJOIN1\0";

/// Number of carried delta segments that triggers compaction on the next
/// asynchronous checkpoint preparation (spec FR10).
#[cfg(test)]
const JOIN_DELTA_COMPACTION_SEGMENTS: u32 = 4;

#[cfg(test)]
const JOIN_DELTA_MAGIC: &[u8; 8] = b"CFJDLT1\0";
#[cfg(test)]
const JOIN_DELTA_UPSERT_TAG: u8 = 1;
#[cfg(test)]
const JOIN_DELTA_TOMBSTONE_TAG: u8 = 2;

/// Encodes the derived dirty ops of one epoch into per-side delta segments.
///
/// Upserts derive from the live rows at or above the watermark (spec FR3), so
/// the encode cost stays proportional to the dirty set, never to the full
/// state (spec FR47). Identities stay unique per segment, so the sequential
/// V1 restore fold keeps applying regardless of the derived order.
#[cfg(test)]
fn encode_pending_delta(
    state: &StreamJoinState,
    epoch: Epoch,
    operator_id: &str,
) -> Result<Vec<(JoinSide, Vec<u8>)>> {
    let mut encoded = Vec::new();
    let mut ipc_encoder = row_ipc::RowIpcEncoder::default();
    for side in [JoinSide::Left, JoinSide::Right] {
        let rows = if side == JoinSide::Left {
            &state.left
        } else {
            &state.right
        };
        let watermark = state.deltas.watermark[side.index()];
        let list = &state.deltas.tombstones[side.index()];
        if state.deltas.dirty[side.index()] == 0 && list.is_empty() {
            continue;
        }
        let mut segment = Vec::new();
        let mut count = 0_usize;
        segment.extend_from_slice(JOIN_DELTA_MAGIC);
        segment.extend_from_slice(&0_u64.to_le_bytes());
        let mut upserts = rows.references_from(watermark).collect::<Vec<_>>();
        upserts.sort_unstable_by_key(|&index| rows.identity(index).1);
        for index in upserts {
            let (event_time, row_id) = rows.identity(index);
            encode_delta_upsert(
                &mut segment,
                (row_id, event_time),
                rows.key(index).as_slice(),
                rows.charge(index),
                &rows.payload(index),
                &mut ipc_encoder,
                (operator_id, side),
            )?;
            count += 1;
        }
        let mut order = (0..list.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&entry| list.row_ids[entry]);
        for entry in order {
            let (row_id, event_time, key) = list.entry(entry);
            encode_delta_tombstone(&mut segment, row_id, event_time, key.as_slice());
            count += 1;
        }
        let _ = epoch;
        segment[JOIN_DELTA_MAGIC.len()..JOIN_DELTA_MAGIC.len() + 8].copy_from_slice(
            &u64::try_from(count)
                .map_err(|_| counter_overflow(operator_id, "delta ops"))?
                .to_le_bytes(),
        );
        encoded.push((side, segment));
    }
    Ok(encoded)
}

/// Appends one derived upsert's tag, identity and carried row IPC.
#[cfg(test)]
fn encode_delta_upsert(
    segment: &mut Vec<u8>,
    identity: (u64, EventTime),
    encoded_key: &[u8],
    charge: u64,
    payload: &PayloadRef<'_>,
    ipc_encoder: &mut row_ipc::RowIpcEncoder,
    context: (&str, JoinSide),
) -> Result<()> {
    let (operator_id, side) = context;
    let (row_id, event_time) = identity;
    segment.push(JOIN_DELTA_UPSERT_TAG);
    segment.extend_from_slice(&row_id.to_le_bytes());
    segment.extend_from_slice(&event_time.as_micros().to_le_bytes());
    segment.extend_from_slice(
        &u64::try_from(encoded_key.len())
            .map_err(|_| counter_overflow(operator_id, "encoded key length"))?
            .to_le_bytes(),
    );
    segment.extend_from_slice(encoded_key);
    segment.extend_from_slice(&charge.to_le_bytes());
    let ipc = ipc_encoder.encode(&payload.view(), operator_id, side.as_str())?;
    segment.extend_from_slice(
        &u64::try_from(ipc.len())
            .map_err(|_| counter_overflow(operator_id, "IPC length"))?
            .to_le_bytes(),
    );
    segment.extend_from_slice(&ipc);
    Ok(())
}

/// Appends one derived tombstone's tag and identity.
#[cfg(test)]
fn encode_delta_tombstone(
    segment: &mut Vec<u8>,
    row_id: u64,
    event_time: EventTime,
    encoded_key: &[u8],
) {
    segment.push(JOIN_DELTA_TOMBSTONE_TAG);
    segment.extend_from_slice(&row_id.to_le_bytes());
    segment.extend_from_slice(&event_time.as_micros().to_le_bytes());
    segment.extend_from_slice(&encoded_key.len().to_le_bytes());
    segment.extend_from_slice(encoded_key);
}

/// Restores both sides by folding the base segment and the delta segments in
/// ascending `(epoch, segment_id)` order; later operations win (spec FR45).
#[cfg(test)]
fn restore_sides_from_segments(
    snapshot: &OperatorStateSnapshot,
    left_schema: RestoreSchema<'_>,
    right_schema: RestoreSchema<'_>,
    left_key_indices: &[usize],
    right_key_indices: &[usize],
    operator_id: &str,
) -> Result<(Vec<StoredRow>, Vec<StoredRow>)> {
    restore_sides_from_segments_checked(
        snapshot,
        left_schema,
        right_schema,
        left_key_indices,
        right_key_indices,
        operator_id,
        &|| Ok(()),
    )
}

#[cfg(test)]
fn restore_sides_from_segments_checked(
    snapshot: &OperatorStateSnapshot,
    left_schema: RestoreSchema<'_>,
    right_schema: RestoreSchema<'_>,
    left_key_indices: &[usize],
    right_key_indices: &[usize],
    operator_id: &str,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Vec<StoredRow>, Vec<StoredRow>)> {
    let inventory = restore_segment_inventory(snapshot, operator_id, check)?;
    check()?;
    let left = fold_side(
        &snapshot.segments,
        &inventory,
        JoinSide::Left,
        left_schema,
        left_key_indices,
        operator_id,
        check,
    )?;
    check()?;
    let right = fold_side(
        &snapshot.segments,
        &inventory,
        JoinSide::Right,
        right_schema,
        right_key_indices,
        operator_id,
        check,
    )?;
    sort_restored_sides(left, right, check)
}

#[cfg(test)]
fn restore_segment_inventory<'a>(
    snapshot: &'a OperatorStateSnapshot,
    operator_id: &str,
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<(&'a str, SegmentKind)>> {
    let mut inventory = Vec::new();
    for segment_id in snapshot.segments.keys() {
        check()?;
        inventory.push((
            segment_id.as_str(),
            parse_segment_kind(segment_id, operator_id)?,
        ));
    }
    if inventory.is_empty() {
        return Err(CalcFlowError::CheckpointMismatch {
            message: format!("stream Join {operator_id:?} segment inventory is empty"),
        });
    }
    Ok(inventory)
}

#[cfg(test)]
fn sort_restored_sides(
    mut left: Vec<StoredRow>,
    mut right: Vec<StoredRow>,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Vec<StoredRow>, Vec<StoredRow>)> {
    check()?;
    left.sort_by(identity_order);
    check()?;
    right.sort_by(identity_order);
    check()?;
    Ok((left, right))
}

#[cfg(test)]
fn identity_order(left: &StoredRow, right: &StoredRow) -> std::cmp::Ordering {
    (
        left.encoded_key.as_slice(),
        left.event_time.as_micros(),
        left.row_id,
    )
        .cmp(&(
            right.encoded_key.as_slice(),
            right.event_time.as_micros(),
            right.row_id,
        ))
}

/// Rebuilds the carried delta-segment map from a restored snapshot so the
/// next checkpoint carries them forward without re-encoding.
#[cfg(test)]
type CarriedDeltaSegments = BTreeMap<(u64, &'static str), StateSegment>;

#[cfg(test)]
fn carried_base_segments(snapshot: &OperatorStateSnapshot) -> BTreeMap<&'static str, StateSegment> {
    let mut base = BTreeMap::new();
    for (segment_id, segment) in &snapshot.segments {
        if let Some(side) = ["left", "right"]
            .into_iter()
            .find(|side| segment_id == &format!("{side}-base"))
        {
            base.insert(side, segment.clone());
        }
    }
    base
}

#[cfg(test)]
fn carried_delta_segments(
    snapshot: &OperatorStateSnapshot,
    operator_id: &str,
) -> Result<CarriedDeltaSegments> {
    let mut carried = BTreeMap::new();
    for (segment_id, segment) in &snapshot.segments {
        let side = ["left", "right"]
            .into_iter()
            .find(|side| segment_id.starts_with(side) && segment_id.contains("-delta-"));
        let Some(side) = side else {
            continue;
        };
        let epoch = segment_id
            .rsplit('-')
            .next()
            .and_then(|value| value.parse::<u64>().ok())
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: format!("stream Join {operator_id:?} segment id is invalid"),
            })?;
        carried.insert((epoch, side), segment.clone());
    }
    Ok(carried)
}

#[cfg(test)]
enum SegmentKind {
    Base,
    Delta(u64),
}

#[cfg(test)]
fn parse_segment_kind(segment_id: &str, operator_id: &str) -> Result<SegmentKind> {
    for side in ["left", "right"] {
        if segment_id == format!("{side}-base") {
            return Ok(SegmentKind::Base);
        }
        if let Some(rest) = segment_id.strip_prefix(&format!("{side}-delta-")) {
            let epoch = rest
                .parse::<u64>()
                .map_err(|_| CalcFlowError::CheckpointMismatch {
                    message: format!("stream Join {operator_id:?} segment id is invalid"),
                })?;
            return Ok(SegmentKind::Delta(epoch));
        }
    }
    Err(CalcFlowError::CheckpointMismatch {
        message: format!("stream Join {operator_id:?} segment id is invalid"),
    })
}

/// Folds one side's base and deltas into durable-identity order.
#[cfg(test)]
fn fold_side(
    segments: &BTreeMap<String, StateSegment>,
    inventory: &[(&str, SegmentKind)],
    side: JoinSide,
    schema: RestoreSchema<'_>,
    key_indices: &[usize],
    operator_id: &str,
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<StoredRow>> {
    let mut folded = BTreeMap::new();
    let side_str = side.as_str();
    let ordered = ordered_restore_segments(segments, inventory, side_str, check)?;
    let decoder = RestoreDecoder {
        schema,
        key_indices,
        name: operator_id,
        side: side_str,
    };
    for (_segment_id, kind, segment) in ordered {
        check()?;
        fold_restore_segment(segment.bytes(), kind, &decoder, &mut folded, check)?;
    }
    check()?;
    let rows = folded.into_values().collect();
    check()?;
    Ok(rows)
}

#[cfg(test)]
type OrderedRestoreSegments<'a> = Vec<(&'a str, &'a SegmentKind, &'a StateSegment)>;
#[cfg(test)]
type FoldedRestoreRows = BTreeMap<(Vec<u8>, i64, u64), StoredRow>;

#[cfg(test)]
fn ordered_restore_segments<'a>(
    segments: &'a BTreeMap<String, StateSegment>,
    inventory: &'a [(&'a str, SegmentKind)],
    side: &str,
    check: &dyn Fn() -> Result<()>,
) -> Result<OrderedRestoreSegments<'a>> {
    let mut ordered: OrderedRestoreSegments<'_> = inventory
        .iter()
        .filter(|(segment_id, _)| segment_id.starts_with(side))
        .map(|(segment_id, kind)| (*segment_id, kind, &segments[*segment_id]))
        .collect();
    // BTreeMap iteration gives ascending segment ids; the base folds first.
    check()?;
    ordered.sort_by_key(|(segment_id, kind, _)| match kind {
        SegmentKind::Base => (u64::MIN, (*segment_id).to_owned()),
        SegmentKind::Delta(epoch) => (*epoch, (*segment_id).to_owned()),
    });
    check()?;
    Ok(ordered)
}

#[cfg(test)]
fn fold_restore_segment(
    bytes: &[u8],
    kind: &SegmentKind,
    decoder: &RestoreDecoder<'_>,
    folded: &mut FoldedRestoreRows,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    match kind {
        SegmentKind::Base => fold_base_rows(bytes, decoder, folded, check),
        SegmentKind::Delta(_) => decode_delta_segment(bytes, decoder, folded, check),
    }
}

#[cfg(test)]
fn fold_base_rows(
    bytes: &[u8],
    decoder: &RestoreDecoder<'_>,
    folded: &mut FoldedRestoreRows,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    for row in decode_side(
        bytes,
        decoder.schema,
        decoder.key_indices,
        decoder.name,
        decoder.side,
        check,
    )? {
        check()?;
        folded.insert(
            (
                row.encoded_key.to_vec(),
                row.event_time.as_micros(),
                row.row_id,
            ),
            row,
        );
    }
    Ok(())
}

/// Applies one delta segment's upserts and tombstones to the fold.
#[cfg(test)]
fn decode_delta_segment(
    bytes: &[u8],
    decoder: &RestoreDecoder<'_>,
    folded: &mut FoldedRestoreRows,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    let mut offset = 0_usize;
    let op_count = delta_op_count(bytes, &mut offset, decoder.name, decoder.side)?;
    let mut seen_identities = BTreeSet::new();
    for _ in 0..op_count {
        check()?;
        apply_unique_delta_op(
            bytes,
            &mut offset,
            decoder,
            &mut seen_identities,
            folded,
            check,
        )?;
    }
    check()?;
    if offset != bytes.len() {
        return Err(checkpoint_error(
            decoder.name,
            decoder.side,
            "delta segment has trailing bytes",
        ));
    }
    Ok(())
}

#[cfg(test)]
fn apply_unique_delta_op(
    bytes: &[u8],
    offset: &mut usize,
    decoder: &RestoreDecoder<'_>,
    seen: &mut BTreeSet<(Vec<u8>, i64, u64)>,
    folded: &mut FoldedRestoreRows,
    check: &dyn Fn() -> Result<()>,
) -> Result<()> {
    let header = decode_delta_header(bytes, offset, decoder.name, decoder.side)?;
    let identity = (
        header.key.clone(),
        header.event_time.as_micros(),
        header.row_id,
    );
    if !seen.insert(identity.clone()) {
        return Err(checkpoint_error(
            decoder.name,
            decoder.side,
            "delta segment repeats one row identity",
        ));
    }
    check()?;
    apply_delta_op(bytes, offset, decoder, header, identity, folded)
}

#[cfg(test)]
struct RestoreDecoder<'a> {
    schema: RestoreSchema<'a>,
    key_indices: &'a [usize],
    name: &'a str,
    side: &'a str,
}

#[cfg(test)]
struct DeltaHeader {
    tag: u8,
    row_id: u64,
    event_time: EventTime,
    key: Vec<u8>,
}

#[cfg(test)]
fn delta_op_count(bytes: &[u8], offset: &mut usize, name: &str, side: &str) -> Result<usize> {
    if take_segment_bytes(bytes, offset, JOIN_DELTA_MAGIC.len())? != JOIN_DELTA_MAGIC {
        return Err(checkpoint_error(name, side, "delta magic is invalid"));
    }
    usize::try_from(read_segment_u64(bytes, offset)?)
        .map_err(|_| checkpoint_error(name, side, "delta op count is invalid"))
}

#[cfg(test)]
fn decode_delta_header(
    bytes: &[u8],
    offset: &mut usize,
    name: &str,
    side: &str,
) -> Result<DeltaHeader> {
    let tag = take_segment_bytes(bytes, offset, 1)?[0];
    let row_id = read_segment_u64(bytes, offset)?;
    let event_time = EventTime::from_micros(read_segment_i64(bytes, offset)?);
    let length = usize::try_from(read_segment_u64(bytes, offset)?)
        .map_err(|_| checkpoint_error(name, side, "delta key length is invalid"))?;
    let key = take_segment_bytes(bytes, offset, length)?.to_vec();
    Ok(DeltaHeader {
        tag,
        row_id,
        event_time,
        key,
    })
}

#[cfg(test)]
fn apply_delta_op(
    bytes: &[u8],
    offset: &mut usize,
    decoder: &RestoreDecoder<'_>,
    header: DeltaHeader,
    identity: (Vec<u8>, i64, u64),
    folded: &mut BTreeMap<(Vec<u8>, i64, u64), StoredRow>,
) -> Result<()> {
    match header.tag {
        JOIN_DELTA_UPSERT_TAG => {
            let row = decode_delta_upsert(bytes, offset, decoder, header)?;
            folded.insert(identity, row);
        }
        JOIN_DELTA_TOMBSTONE_TAG => {
            folded.remove(&identity);
        }
        _ => {
            return Err(checkpoint_error(
                decoder.name,
                decoder.side,
                "delta op tag is invalid",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
fn decode_delta_upsert(
    bytes: &[u8],
    offset: &mut usize,
    decoder: &RestoreDecoder<'_>,
    header: DeltaHeader,
) -> Result<StoredRow> {
    let RestoreDecoder {
        schema,
        key_indices,
        name,
        side,
    } = *decoder;
    let charge = read_segment_u64(bytes, offset)?;
    let record = read_ipc_record(bytes, offset, schema, name, side)?;
    if encode_join_key_v1(&record, 0, key_indices)? != header.key {
        return Err(checkpoint_error(
            name,
            side,
            "delta upsert key does not match its record",
        ));
    }
    let row = StoredRow {
        record: record.into(),
        event_time: header.event_time,
        row_id: header.row_id,
        charge,
        encoded_key: Arc::new(header.key.into()),
    };
    if let Some(validation) = schema.historical {
        validation.record(&row, key_indices, name, side);
    }
    Ok(row)
}

#[cfg(test)]
fn read_ipc_record(
    bytes: &[u8],
    offset: &mut usize,
    schema: RestoreSchema<'_>,
    name: &str,
    side: &str,
) -> Result<RecordBatch> {
    let length = usize::try_from(read_segment_u64(bytes, offset)?)
        .map_err(|_| checkpoint_error(name, side, "IPC length is invalid"))?;
    decode_ipc_row(
        take_segment_bytes(bytes, offset, length)?,
        schema,
        name,
        side,
    )
}

#[cfg(test)]
#[cfg(test)]
fn encode_side(
    rows: &dyn Rows,
    operator_id: &str,
    side: &str,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<u8>> {
    let ordered = ordered_checkpoint_rows(rows, check)?;
    let mut output = Vec::new();
    output.extend_from_slice(JOIN_STATE_MAGIC);
    output.extend_from_slice(
        &u64::try_from(ordered.len())
            .map_err(|_| counter_overflow(operator_id, "checkpoint rows"))?
            .to_le_bytes(),
    );
    let mut ipc_encoder = row_ipc::RowIpcEncoder::default();
    for row in ordered {
        check()?;
        append_stored_row(&mut output, &row, &mut ipc_encoder, operator_id, side)?;
    }
    check()?;
    Ok(output)
}

#[cfg(test)]
#[cfg(test)]
fn ordered_checkpoint_rows(
    rows: &dyn Rows,
    check: &impl Fn() -> Result<()>,
) -> Result<Vec<StoredRow>> {
    check()?;
    let mut ordered = rows.iter().collect::<Vec<_>>();
    check()?;
    ordered.sort_by(identity_order);
    check()?;
    Ok(ordered)
}

#[cfg(test)]
#[cfg(test)]
fn append_stored_row(
    output: &mut Vec<u8>,
    row: &StoredRow,
    ipc_encoder: &mut row_ipc::RowIpcEncoder,
    operator_id: &str,
    side: &str,
) -> Result<()> {
    let ipc = ipc_encoder.encode(&row.record.view(), operator_id, side)?;
    output.extend_from_slice(&row.row_id.to_le_bytes());
    output.extend_from_slice(&row.event_time.as_micros().to_le_bytes());
    output.extend_from_slice(&row.charge.to_le_bytes());
    output.extend_from_slice(
        &u64::try_from(ipc.len())
            .map_err(|_| counter_overflow(operator_id, "IPC length"))?
            .to_le_bytes(),
    );
    output.extend_from_slice(&ipc);
    Ok(())
}

#[cfg(test)]
fn decode_side(
    bytes: &[u8],
    expected_schema: RestoreSchema<'_>,
    key_indices: &[usize],
    operator_id: &str,
    side: &str,
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<StoredRow>> {
    let mut offset = 0_usize;
    let row_count = decode_side_header(bytes, &mut offset, operator_id, side)?;
    let rows = decode_side_rows(
        bytes,
        &mut offset,
        row_count,
        expected_schema,
        key_indices,
        (operator_id, side),
        check,
    )?;
    if offset != bytes.len() {
        return Err(checkpoint_error(
            operator_id,
            side,
            "state segment has trailing bytes",
        ));
    }
    Ok(rows)
}

/// Validates the state magic and returns the declared row count.
#[cfg(test)]
fn decode_side_header(
    bytes: &[u8],
    offset: &mut usize,
    operator_id: &str,
    side: &str,
) -> Result<u64> {
    if take_segment_bytes(bytes, offset, JOIN_STATE_MAGIC.len())? != JOIN_STATE_MAGIC {
        return Err(checkpoint_error(
            operator_id,
            side,
            "state magic is invalid",
        ));
    }
    read_segment_u64(bytes, offset)
}

#[cfg(test)]
fn decode_side_rows(
    bytes: &[u8],
    offset: &mut usize,
    row_count: u64,
    expected_schema: RestoreSchema<'_>,
    key_indices: &[usize],
    location: (&str, &str),
    check: &dyn Fn() -> Result<()>,
) -> Result<Vec<StoredRow>> {
    let (operator_id, side) = location;
    let row_capacity = decode_row_capacity(row_count, bytes.len(), operator_id, side)?;
    let mut rows = Vec::with_capacity(row_capacity);
    for _ in 0..row_count {
        check()?;
        let row = decode_stored_row(
            bytes,
            offset,
            expected_schema,
            key_indices,
            operator_id,
            side,
        )?;
        check()?;
        rows.push(row);
    }
    Ok(rows)
}

#[cfg(test)]
fn decode_row_capacity(
    row_count: u64,
    segment_len: usize,
    operator_id: &str,
    side: &str,
) -> Result<usize> {
    usize::try_from(row_count)
        .ok()
        .filter(|count| *count <= segment_len)
        .ok_or_else(|| checkpoint_error(operator_id, side, "row count is invalid"))
}

#[cfg(test)]
fn decode_stored_row(
    bytes: &[u8],
    offset: &mut usize,
    expected_schema: RestoreSchema<'_>,
    key_indices: &[usize],
    operator_id: &str,
    side: &str,
) -> Result<StoredRow> {
    let row_id = read_segment_u64(bytes, offset)?;
    let event_time = EventTime::from_micros(read_segment_i64(bytes, offset)?);
    let charge = read_segment_u64(bytes, offset)?;
    let record = read_ipc_record(bytes, offset, expected_schema, operator_id, side)?;
    let encoded_key = Arc::new(encode_join_key_v1(&record, 0, key_indices)?.into());
    let record: columnar::RowPayload = record.into();
    let row = StoredRow {
        record,
        event_time,
        row_id,
        charge,
        encoded_key,
    };
    observe_restored_row(&row, expected_schema, key_indices, operator_id, side);
    Ok(row)
}

#[cfg(test)]
fn observe_restored_row(
    row: &StoredRow,
    expected_schema: RestoreSchema<'_>,
    key_indices: &[usize],
    operator_id: &str,
    side: &str,
) {
    #[cfg(test)]
    if let Some(hook) = expected_schema.decoded_row_hook
        && expected_schema.decoded_row_credit.is_none()
    {
        hook(None, row.record.funded_owner(), true, false);
    }
    if let Some(validation) = expected_schema.historical {
        validation.record(row, key_indices, operator_id, side);
    }
}

#[cfg(test)]
fn decode_ipc_row(
    ipc: &[u8],
    expected_schema: RestoreSchema<'_>,
    operator_id: &str,
    side: &str,
) -> Result<RecordBatch> {
    #[cfg(test)]
    if let Some(hook) = expected_schema.decoded_row_hook {
        hook(
            expected_schema.decoded_row_credit,
            None,
            false,
            expected_schema.decoded_owned_work,
        );
    }
    let mut reader = StreamReader::try_new(Cursor::new(ipc), None).map_err(|error| {
        checkpoint_error(
            operator_id,
            side,
            &format!("IPC header is invalid: {error}"),
        )
    })?;
    #[cfg(test)]
    if let Some(hook) = expected_schema.hook {
        hook(expected_schema.credit, false);
    }
    if reader.schema().as_ref() != expected_schema.schema {
        return Err(checkpoint_error(
            operator_id,
            side,
            "IPC schema is incompatible",
        ));
    }
    let record = reader
        .next()
        .transpose()
        .map_err(|error| {
            checkpoint_error(operator_id, side, &format!("IPC row is invalid: {error}"))
        })?
        .filter(|record| record.num_rows() == 1)
        .ok_or_else(|| checkpoint_error(operator_id, side, "IPC must contain one row"))?;
    if reader.next().is_some() {
        return Err(checkpoint_error(
            operator_id,
            side,
            "IPC contains extra record batches",
        ));
    }
    Ok(record)
}

#[cfg(test)]
fn take_segment_bytes<'a>(bytes: &'a [u8], offset: &mut usize, length: usize) -> Result<&'a [u8]> {
    let end = offset
        .checked_add(length)
        .ok_or_else(|| CalcFlowError::CheckpointMismatch {
            message: "stream Join state segment offset overflowed".into(),
        })?;
    let value = bytes
        .get(*offset..end)
        .ok_or_else(|| CalcFlowError::CheckpointMismatch {
            message: "stream Join state segment is truncated".into(),
        })?;
    *offset = end;
    Ok(value)
}

#[cfg(test)]
fn read_segment_u64(bytes: &[u8], offset: &mut usize) -> Result<u64> {
    let value = take_segment_bytes(bytes, offset, 8)?;
    Ok(u64::from_le_bytes(
        value.try_into().expect("exact eight-byte segment slice"),
    ))
}

#[cfg(test)]
fn read_segment_i64(bytes: &[u8], offset: &mut usize) -> Result<i64> {
    let value = take_segment_bytes(bytes, offset, 8)?;
    Ok(i64::from_le_bytes(
        value.try_into().expect("exact eight-byte segment slice"),
    ))
}

#[cfg(test)]
fn validate_restored_rows(
    rows: &[StoredRow],
    next_row_id: u64,
    event_index: usize,
    key_indices: &[usize],
    operator_id: &str,
    side: &str,
) -> Result<bool> {
    let mut identities = BTreeSet::new();
    let mut repeated = false;
    for row in rows {
        validate_restored_row_identity(row, &mut identities, next_row_id, operator_id, side)?;
        validate_restored_row_payload(row, event_index, key_indices, operator_id, side)?;
        repeated |= restored_row_id_repeats(&identities, row.row_id);
    }
    Ok(repeated)
}

#[cfg(test)]
fn restored_row_id_repeats(identities: &BTreeSet<(u64, i64)>, row_id: u64) -> bool {
    identities
        .range((row_id, i64::MIN)..=(row_id, i64::MAX))
        .nth(1)
        .is_some()
}

#[cfg(test)]
fn validate_restored_row_ids(repeated: [bool; 2], operator_id: &str) -> Result<()> {
    for (side, repeated) in ["left", "right"].into_iter().zip(repeated) {
        if repeated {
            return Err(checkpoint_error(
                operator_id,
                side,
                "live row ID is duplicated",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
fn validate_restored_row_identity(
    row: &StoredRow,
    identities: &mut BTreeSet<(u64, i64)>,
    next_row_id: u64,
    operator_id: &str,
    side: &str,
) -> Result<()> {
    if row.row_id >= next_row_id || !identities.insert((row.row_id, row.event_time.as_micros())) {
        return Err(checkpoint_error(
            operator_id,
            side,
            "row identity is invalid",
        ));
    }
    Ok(())
}

#[cfg(test)]
fn validate_restored_row_payload(
    row: &StoredRow,
    event_index: usize,
    key_indices: &[usize],
    operator_id: &str,
    side: &str,
) -> Result<()> {
    let record = row.record.view();
    let restored_event_time = event_time_at(&record, event_index, 0, operator_id, side)?
        .ok_or_else(|| checkpoint_error(operator_id, side, "stored event time is null"))?;
    let restored_charge = state_row_charge(&record, 0, key_indices, operator_id)?;
    if restored_event_time != row.event_time || restored_charge != row.charge {
        return Err(checkpoint_error(
            operator_id,
            side,
            "row event time or charge is inconsistent",
        ));
    }
    Ok(())
}

#[cfg(test)]
fn checkpoint_error(operator_id: &str, side: &str, message: &str) -> CalcFlowError {
    CalcFlowError::CheckpointMismatch {
        message: format!("stream Join {operator_id:?} {side} {message}"),
    }
}

#[derive(Clone, Copy)]
#[cfg(test)]
struct EvictionPolicy<'a> {
    extension_micros: u64,
    side: JoinSide,
    operator_id: &'a str,
}

/// One planned eviction (spec FR10/FR8): the expired prefix of every
/// expiration run is planned read-only, so a tombstone funding refusal
/// leaves state, watermark, and list unchanged.
#[cfg(test)]
#[derive(Default)]
struct EvictionPlan {
    cuts: Vec<(usize, usize)>,
    row_ids: Vec<u64>,
    tombstones: Vec<(u64, EventTime, Arc<columnar::FramedKey>)>,
    coordinates: BTreeMap<usize, [u64; 16]>,
    per_key: Vec<(Arc<columnar::FramedKey>, u64)>,
    count: u64,
    bytes: u64,
    captured: usize,
    coalesced: u64,
}

#[cfg(test)]
thread_local! {
    static EVICTION_RAW_KEY_CLONES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
impl EvictionPlan {
    fn plan(
        rows: &RetainedRows,
        expirations: &ExpirationIndex,
        expired: &dyn Fn(EventTime) -> bool,
        bindings: &key_dictionary::SideBindings,
        watermark: Option<u64>,
        name: &str,
    ) -> Result<Self> {
        let mut plan = Self {
            cuts: expirations.expired_cuts(rows, expired),
            ..Self::default()
        };
        let capacity = plan
            .cuts
            .iter()
            .fold(0usize, |count, (_, cut)| count.saturating_add(*cut))
            .min(64);
        let mut per_key_index = HashMap::with_capacity(capacity);
        for ordinal in 0..plan.cuts.len() {
            let (id, cut) = plan.cuts[ordinal];
            #[cfg(test)]
            note_join_work(|work| work.expiration_run_cuts += 1);
            plan.row_ids.reserve(cut);
            if watermark.is_some() {
                plan.tombstones.reserve(cut);
            }
            let mut batch = None;
            let mut previous_chunk = usize::MAX;
            for index in expirations.run_entries(id, cut) {
                let chunk = index / retained::CHUNK_ROWS;
                if chunk != previous_chunk {
                    batch = Some(rows.batch_at(index));
                    previous_chunk = chunk;
                }
                let batch = batch.as_ref().expect("bound expiration chunk");
                plan.append_entry(index, batch, bindings, watermark, &mut per_key_index, name)?;
            }
        }
        Ok(plan)
    }

    fn append_entry(
        &mut self,
        index: usize,
        batch: &retained::RowBatch<'_>,
        bindings: &key_dictionary::SideBindings,
        watermark: Option<u64>,
        per_key_index: &mut HashMap<*const columnar::FramedKey, usize>,
        name: &str,
    ) -> Result<()> {
        let (time, row_id) = batch.identity(index);
        self.bytes = self
            .bytes
            .checked_add(batch.charge(index))
            .ok_or_else(|| counter_overflow(name, "evicted bytes"))?;
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| counter_overflow(name, "evicted rows"))?;
        let key = batch.key(index);
        if watermark.is_some_and(|watermark| row_id < watermark) {
            self.captured = self
                .captured
                .checked_add(1)
                .ok_or_else(|| counter_overflow(name, "tombstone entries"))?;
            #[cfg(test)]
            EVICTION_RAW_KEY_CLONES.set(EVICTION_RAW_KEY_CLONES.get() + 1);
            self.tombstones.push((row_id, time, Arc::clone(key)));
        } else if watermark.is_some() {
            self.coalesced = self
                .coalesced
                .checked_add(1)
                .ok_or_else(|| counter_overflow(name, "evicted rows"))?;
        }
        // Resolve restored leases in first-appearance expiration-plan order.
        let canonical = bindings.canonical_key(row_id, key);
        match per_key_index.entry(Arc::as_ptr(canonical)) {
            std::collections::hash_map::Entry::Occupied(slot) => {
                let count = &mut self.per_key[*slot.get()].1;
                *count = count
                    .checked_add(1)
                    .ok_or_else(|| counter_overflow(name, "key_references"))?;
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(self.per_key.len());
                self.per_key.push((Arc::clone(canonical), 1));
            }
        }
        self.row_ids.push(row_id);
        let offset = index % retained::CHUNK_ROWS;
        let bits = self
            .coordinates
            .entry(index / retained::CHUNK_ROWS)
            .or_default();
        bits[offset / 64] |= 1_u64 << (offset % 64);
        Ok(())
    }

    fn is_empty(&self) -> bool {
        self.count == 0
    }
}

#[cfg(test)]
fn evict_opposite(
    rows: &mut RetainedRows,
    expirations: &mut ExpirationIndex,
    retirement: key_lifecycle::Retirement<'_>,
    progress: IngressProgress,
    metrics: &mut SideMetrics,
    deltas: Option<&mut DeltaTracking>,
    policy: EvictionPolicy<'_>,
) -> Result<()> {
    if expires_all(expirations, progress, policy.extension_micros) {
        return evict_all(rows, expirations, retirement, metrics, deltas, policy);
    }
    evict_expired(
        rows,
        expirations,
        retirement,
        progress,
        metrics,
        deltas,
        policy,
    )
}

#[cfg(test)]
fn expires_all(expirations: &ExpirationIndex, progress: IngressProgress, extension: u64) -> bool {
    expirations.last_time().is_some_and(|time| {
        progress.state() == crate::IngressState::Ended
            || progress.watermark().is_some_and(|watermark| {
                i128::from(time.as_micros()) + i128::from(extension)
                    < i128::from(watermark.as_micros())
            })
    })
}

#[cfg(test)]
fn expired_predicate(
    progress: IngressProgress,
    extension_micros: u64,
) -> impl Fn(EventTime) -> bool {
    move |time| {
        progress.state() == crate::IngressState::Ended
            || progress.watermark().is_some_and(|watermark| {
                i128::from(time.as_micros()) + i128::from(extension_micros)
                    < i128::from(watermark.as_micros())
            })
    }
}

#[cfg(test)]
fn evict_expired(
    rows: &mut RetainedRows,
    expirations: &mut ExpirationIndex,
    mut retirement: key_lifecycle::Retirement<'_>,
    progress: IngressProgress,
    metrics: &mut SideMetrics,
    mut deltas: Option<&mut DeltaTracking>,
    policy: EvictionPolicy<'_>,
) -> Result<()> {
    let EvictionPolicy {
        extension_micros,
        side,
        operator_id,
    } = policy;
    let expired = expired_predicate(progress, extension_micros);
    let watermark = deltas.as_ref().map(|deltas| deltas.watermark[side.index()]);
    let plan = EvictionPlan::plan(
        rows,
        expirations,
        &expired,
        retirement.bindings,
        watermark,
        operator_id,
    )?;
    if plan.is_empty() {
        return Ok(());
    }
    let mut next_metrics = metrics.clone();
    update_evicted_metrics(&mut next_metrics, plan.count, plan.bytes, operator_id)?;
    let next_dirty = deltas.as_ref().map_or(Ok(0), |deltas| {
        deltas.dirty_after_eviction(side, plan.coalesced, operator_id)
    })?;
    if let Some(deltas) = &mut deltas {
        deltas.tombstones[side.index()].reserve(
            expirations.tombstone_origin(),
            plan.captured,
            operator_id,
        )?;
    }
    apply_eviction_plan(
        rows,
        expirations,
        &mut retirement,
        &plan,
        &expired,
        operator_id,
    )?;
    if let Some(deltas) = deltas {
        for (row_id, time, key) in plan.tombstones {
            deltas.tombstones[side.index()].push(row_id, time, key);
        }
        deltas.dirty[side.index()] = next_dirty;
    }
    *metrics = next_metrics;
    Ok(())
}

#[cfg(test)]
fn apply_eviction_plan(
    rows: &mut RetainedRows,
    expirations: &mut ExpirationIndex,
    retirement: &mut key_lifecycle::Retirement<'_>,
    plan: &EvictionPlan,
    expired: &dyn Fn(EventTime) -> bool,
    operator_id: &str,
) -> Result<()> {
    expirations.apply_cuts(&plan.cuts, &*rows, expired);
    rows.remove_bulk(&plan.coordinates);
    let (state, native) = (&rows.0, &mut rows.1);
    if let Some(native) = native
        .as_mut()
        .map(|native| Arc::get_mut(native).expect("native probe released before eviction"))
    {
        for (key, count) in &plan.per_key {
            native.truncate_key(
                key,
                *count,
                expired,
                |dense| {
                    retirement
                        .bindings
                        .canonical_key(state.row_id(dense), state.key(dense))
                },
                operator_id,
            )?;
        }
    }
    for row_id in &plan.row_ids {
        retirement.bindings.remove(*row_id);
    }
    for (key, count) in &plan.per_key {
        retirement.retire_n(key, *count, operator_id)?;
    }
    Ok(())
}

#[cfg(test)]
fn evict_all(
    rows: &mut RetainedRows,
    expirations: &mut ExpirationIndex,
    mut retirement: key_lifecycle::Retirement<'_>,
    metrics: &mut SideMetrics,
    mut deltas: Option<&mut DeltaTracking>,
    policy: EvictionPolicy<'_>,
) -> Result<()> {
    let EvictionPolicy {
        side, operator_id, ..
    } = policy;
    let count =
        u64::try_from(rows.len()).map_err(|_| counter_overflow(operator_id, "evicted rows"))?;
    let bytes = metrics.retained_bytes;
    // Under checkpointing the whole-side flush appends one bulk tombstone
    // per already-captured row, each carrying its own row_id (spec FR14);
    // uncaptured rows coalesce away. Funding refuses before any clearing.
    if let Some(deltas) = &mut deltas {
        let watermark = deltas.watermark[side.index()];
        let mut captured = Vec::new();
        for index in rows.0.references() {
            let (time, row_id) = rows.0.identity(index);
            if row_id < watermark {
                captured.push((row_id, time, Arc::clone(rows.0.key(index))));
            }
        }
        if !captured.is_empty() {
            deltas.tombstones[side.index()].reserve(
                expirations.tombstone_origin(),
                captured.len(),
                operator_id,
            )?;
            for (row_id, time, key) in captured {
                deltas.tombstones[side.index()].push(row_id, time, key);
            }
        }
        deltas.dirty[side.index()] = 0;
    }
    let mut next_metrics = metrics.clone();
    update_evicted_metrics(&mut next_metrics, count, bytes, operator_id)?;
    rows.1 = None;
    for row in rows.0.iter() {
        rows.2.remove(&row.record);
        retirement.retire(&row, operator_id)?;
    }
    rows.clear();
    expirations.clear();
    *metrics = next_metrics;
    Ok(())
}

#[cfg(test)]
fn update_evicted_metrics(
    metrics: &mut SideMetrics,
    count: u64,
    bytes: u64,
    name: &str,
) -> Result<()> {
    metrics.evicted_rows = checked_metric(metrics.evicted_rows, count, name, "evicted_rows")?;
    metrics.retained_rows = metrics
        .retained_rows
        .checked_sub(count)
        .ok_or_else(|| counter_overflow(name, "retained rows"))?;
    metrics.retained_bytes = metrics
        .retained_bytes
        .checked_sub(bytes)
        .ok_or_else(|| counter_overflow(name, "retained bytes"))?;
    Ok(())
}

#[cfg(test)]
fn refresh_retained_metrics(
    metrics: &mut SideMetrics,
    rows: &[StoredRow],
    operator_id: &str,
) -> Result<()> {
    metrics.retained_rows =
        u64::try_from(rows.len()).map_err(|_| counter_overflow(operator_id, "retained rows"))?;
    metrics.retained_bytes = rows
        .iter()
        .try_fold(0_u64, |total, row| {
            #[cfg(test)]
            note_join_work(|work| work.retained_visits += 1);
            total.checked_add(row.charge)
        })
        .ok_or_else(|| counter_overflow(operator_id, "retained bytes"))?;
    Ok(())
}

#[cfg(test)]
fn event_time_at(
    record: &RecordBatch,
    column_index: usize,
    row_index: usize,
    operator_id: &str,
    side: &str,
) -> Result<Option<EventTime>> {
    #[cfg(test)]
    note_join_work(|work| work.time_decoders += 1);
    let array = record.column(column_index).as_ref();
    if array.is_null(row_index) {
        return Ok(None);
    }
    let data_type = record.schema().field(column_index).data_type().clone();
    let value = match &data_type {
        DataType::Timestamp(TimeUnit::Second, _) => {
            downcast_timestamp::<TimestampSecondArray>(array, row_index, operator_id, side)?
        }
        DataType::Timestamp(TimeUnit::Millisecond, _) => {
            downcast_timestamp::<TimestampMillisecondArray>(array, row_index, operator_id, side)?
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            downcast_timestamp::<TimestampMicrosecondArray>(array, row_index, operator_id, side)?
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            downcast_timestamp::<TimestampNanosecondArray>(array, row_index, operator_id, side)?
        }
        _ => {
            return Err(operator_reason(
                operator_id,
                crate::StreamingFailureReason::JoinTimeConversionFailed,
                &format!("{side} event time is not a timestamp"),
            ));
        }
    };
    EventTime::import_timestamp(value, &data_type, &format!("stream_join.{side}_event_time"))
        .map(Some)
        .map_err(|_| {
            operator_reason(
                operator_id,
                crate::StreamingFailureReason::JoinTimeConversionFailed,
                &format!("{side} event time cannot be represented"),
            )
        })
}

struct BatchEventTimes<'a> {
    array: &'a dyn Array,
    values: &'a [i64],
    unit: TimeUnit,
}

impl<'a> BatchEventTimes<'a> {
    fn new(array: &'a dyn Array, operator_id: &str, side: &str) -> Result<Self> {
        #[cfg(test)]
        note_join_work(|work| work.time_decoders += 1);
        let DataType::Timestamp(unit, timezone) = array.data_type() else {
            return Err(operator_reason(
                operator_id,
                crate::StreamingFailureReason::JoinTimeConversionFailed,
                &format!("{side} event time is not a timestamp"),
            ));
        };
        if timezone
            .as_deref()
            .is_some_and(|timezone| timezone != "UTC")
        {
            return Err(operator_reason(
                operator_id,
                crate::StreamingFailureReason::JoinTimeConversionFailed,
                &format!("{side} event time cannot be represented"),
            ));
        }
        macro_rules! values {
            ($array:ty) => {
                array
                    .as_any()
                    .downcast_ref::<$array>()
                    .map(|typed| typed.values().as_ref())
                    .ok_or_else(|| {
                        operator_reason(
                            operator_id,
                            crate::StreamingFailureReason::JoinTimeConversionFailed,
                            &format!("{side} timestamp array type mismatch"),
                        )
                    })?
            };
        }
        let values = match unit {
            TimeUnit::Second => values!(TimestampSecondArray),
            TimeUnit::Millisecond => values!(TimestampMillisecondArray),
            TimeUnit::Microsecond => values!(TimestampMicrosecondArray),
            TimeUnit::Nanosecond => values!(TimestampNanosecondArray),
        };
        Ok(Self {
            array,
            values,
            unit: *unit,
        })
    }
}

#[cfg(test)]
fn downcast_timestamp<T>(
    array: &dyn Array,
    row_index: usize,
    operator_id: &str,
    side: &str,
) -> Result<i64>
where
    T: Array + 'static,
    for<'a> &'a T: TimestampValue,
{
    let typed = array.as_any().downcast_ref::<T>().ok_or_else(|| {
        operator_reason(
            operator_id,
            crate::StreamingFailureReason::JoinTimeConversionFailed,
            &format!("{side} timestamp array type mismatch"),
        )
    })?;
    Ok(typed.timestamp_value(row_index))
}

#[cfg(test)]
trait TimestampValue {
    fn timestamp_value(self, row_index: usize) -> i64;
}

#[cfg(test)]
macro_rules! impl_timestamp_value {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl TimestampValue for &$ty {
                fn timestamp_value(self, row_index: usize) -> i64 {
                    self.value(row_index)
                }
            }
        )+
    };
}

#[cfg(test)]
impl_timestamp_value!(
    TimestampSecondArray,
    TimestampMillisecondArray,
    TimestampMicrosecondArray,
    TimestampNanosecondArray,
);

#[cfg(test)]
fn state_row_charge(
    record: &RecordBatch,
    row_index: usize,
    key_indices: &[usize],
    operator_id: &str,
) -> Result<u64> {
    let encoded_key = encode_join_key_v1(record, row_index, key_indices)?;
    state_row_charge_with_key(record, row_index, encoded_key.len(), operator_id)
}

#[cfg(test)]
fn state_row_charge_with_key(
    record: &RecordBatch,
    row_index: usize,
    encoded_key_len: usize,
    operator_id: &str,
) -> Result<u64> {
    state_columns_charge_with_key(record.columns(), row_index, encoded_key_len, operator_id)
}

#[cfg(test)]
fn state_columns_charge_with_key(
    columns: &[ArrayRef],
    row_index: usize,
    encoded_key_len: usize,
    operator_id: &str,
) -> Result<u64> {
    let key_bytes =
        u64::try_from(encoded_key_len).map_err(|_| counter_overflow(operator_id, "encoded key"))?;
    let payload = columns.iter().try_fold(0_u64, |total, column| {
        let charge = logical_cell_charge(column.as_ref(), row_index)?;
        total
            .checked_add(charge)
            .ok_or_else(|| counter_overflow(operator_id, "logical payload bytes"))
    })?;
    STREAM_JOIN_STATE_ROW_OVERHEAD_BYTES_V1
        .checked_add(key_bytes)
        .and_then(|value| value.checked_add(16))
        .and_then(|value| value.checked_add(payload))
        .ok_or_else(|| counter_overflow(operator_id, "state row charge"))
}

/// Logical charge of one non-null cell under the frozen V1 accounting table,
/// including its validity byte.
fn logical_cell_charge(array: &dyn Array, row_index: usize) -> Result<u64> {
    #[cfg(test)]
    note_join_work(|work| work.scalar_charge_cells += 1);
    if array.is_null(row_index) {
        return Ok(1);
    }
    let data_type = array.data_type();
    if let Some(value) = fixed_cell_charge(data_type) {
        return validity_wrapped(value);
    }
    let Some(value) = variable_cell_charge(array, row_index)? else {
        return sized_cell_charge(array, row_index).and_then(validity_wrapped);
    };
    validity_wrapped(value)
}

fn fixed_cell_charge(data_type: &DataType) -> Option<u64> {
    if matches!(data_type, DataType::Null) {
        return Some(0);
    }
    if matches!(
        data_type,
        DataType::Boolean | DataType::Int8 | DataType::UInt8
    ) {
        return Some(1);
    }
    if matches!(
        data_type,
        DataType::Int16 | DataType::UInt16 | DataType::Float16
    ) {
        return Some(2);
    }
    if is_four_byte_cell(data_type) {
        return Some(4);
    }
    if is_eight_byte_cell(data_type) {
        return Some(8);
    }
    fixed_wide_cell_charge(data_type)
}

fn fixed_wide_cell_charge(data_type: &DataType) -> Option<u64> {
    if is_sixteen_byte_cell(data_type) {
        return Some(16);
    }
    if matches!(data_type, DataType::Decimal256(_, _)) {
        return Some(32);
    }
    None
}

fn is_four_byte_cell(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int32
            | DataType::UInt32
            | DataType::Float32
            | DataType::Date32
            | DataType::Time32(_)
            | DataType::Interval(IntervalUnit::YearMonth)
            | DataType::Decimal32(_, _)
    )
}

fn is_eight_byte_cell(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int64
            | DataType::UInt64
            | DataType::Float64
            | DataType::Date64
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_)
            | DataType::Interval(IntervalUnit::DayTime)
            | DataType::Decimal64(_, _)
    )
}

fn is_sixteen_byte_cell(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Interval(IntervalUnit::MonthDayNano) | DataType::Decimal128(_, _)
    )
}

fn variable_cell_charge(array: &dyn Array, row_index: usize) -> Result<Option<u64>> {
    if let DataType::FixedSizeBinary(size) = array.data_type() {
        return fixed_size_binary_charge(*size).map(Some);
    }
    string_cell_charge(array, row_index)
        .or(binary_cell_charge(array, row_index))
        .transpose()
}

fn fixed_size_binary_charge(size: i32) -> Result<u64> {
    u64::try_from(size).map_err(|_| CalcFlowError::Internal {
        message: "negative FixedSizeBinary width".into(),
    })
}

fn string_cell_charge(array: &dyn Array, row_index: usize) -> Option<Result<u64>> {
    match array.data_type() {
        DataType::Utf8 => Some(downcast_cell_charge::<StringArray>(
            array, row_index, 4, "Utf8",
        )),
        DataType::LargeUtf8 => Some(downcast_cell_charge::<LargeStringArray>(
            array,
            row_index,
            8,
            "LargeUtf8",
        )),
        DataType::Utf8View => Some(downcast_cell_charge::<StringViewArray>(
            array, row_index, 16, "Utf8View",
        )),
        _ => None,
    }
}

fn binary_cell_charge(array: &dyn Array, row_index: usize) -> Option<Result<u64>> {
    match array.data_type() {
        DataType::Binary => Some(downcast_cell_charge::<BinaryArray>(
            array, row_index, 4, "Binary",
        )),
        DataType::LargeBinary => Some(downcast_cell_charge::<LargeBinaryArray>(
            array,
            row_index,
            8,
            "LargeBinary",
        )),
        DataType::BinaryView => Some(downcast_cell_charge::<BinaryViewArray>(
            array,
            row_index,
            16,
            "BinaryView",
        )),
        _ => None,
    }
}

/// Downcasts one variable-length array kind and charges prefix plus value.
fn downcast_cell_charge<T>(
    array: &dyn Array,
    row_index: usize,
    prefix: u64,
    label: &str,
) -> Result<u64>
where
    T: Array + 'static,
    for<'a> &'a T: CellBytes,
{
    let typed = array
        .as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| CalcFlowError::Internal {
            message: format!("{label} array type mismatch"),
        })?;
    prefix_cell_charge(prefix, typed.cell_len(row_index), label)
}

fn prefix_cell_charge(prefix: u64, len: usize, label: &str) -> Result<u64> {
    prefix
        .checked_add(u64::try_from(len).unwrap_or(u64::MAX))
        .ok_or_else(|| CalcFlowError::Internal {
            message: format!("{label} cell charge overflow"),
        })
}

trait CellBytes {
    fn cell_len(self, row_index: usize) -> usize;
}

macro_rules! impl_cell_bytes {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl CellBytes for &$ty {
                fn cell_len(self, row_index: usize) -> usize {
                    self.value(row_index).len()
                }
            }
        )+
    };
}

impl_cell_bytes!(
    StringArray,
    LargeStringArray,
    StringViewArray,
    BinaryArray,
    LargeBinaryArray,
    BinaryViewArray,
);

/// Charges nested and dictionary-encoded cells from the frozen logical table
/// (state-byte accounting v1); every traversal is by logical value, never by
/// buffer capacity.
fn sized_cell_charge(array: &dyn Array, row_index: usize) -> Result<u64> {
    match array.data_type() {
        DataType::List(_) => {
            let typed = list_array::<ListArray>(array)?;
            list_cell_charge(typed.value(row_index).as_ref(), 4)
        }
        DataType::LargeList(_) => {
            let typed = list_array::<LargeListArray>(array)?;
            list_cell_charge(typed.value(row_index).as_ref(), 8)
        }
        DataType::Map(_, _) => {
            let typed = list_array::<MapArray>(array)?;
            let entries = typed.value(row_index);
            let entries: &dyn Array = &entries;
            list_cell_charge(entries, 4)
        }
        DataType::ListView(_) => {
            let typed = list_array::<ListViewArray>(array)?;
            let child = typed.value(row_index);
            let child: &dyn Array = &child;
            list_cell_charge(child, 8)
        }
        DataType::LargeListView(_) => {
            let typed = list_array::<LargeListViewArray>(array)?;
            let child = typed.value(row_index);
            let child: &dyn Array = &child;
            list_cell_charge(child, 16)
        }
        DataType::FixedSizeList(_, _) => {
            let typed = array
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .ok_or_else(|| charge_type_mismatch("FixedSizeList"))?;
            let child = typed.value(row_index);
            let child: &dyn Array = &child;
            list_cell_charge(child, 0)
        }
        DataType::Struct(_) => {
            let typed = array
                .as_any()
                .downcast_ref::<StructArray>()
                .ok_or_else(|| charge_type_mismatch("Struct"))?;
            typed.columns().iter().try_fold(0_u64, |total, column| {
                total
                    .checked_add(logical_cell_charge(column.as_ref(), row_index)?)
                    .ok_or_else(|| charge_overflow("struct cell"))
            })
        }
        DataType::Union(_, _) => {
            let typed = array
                .as_any()
                .downcast_ref::<UnionArray>()
                .ok_or_else(|| charge_type_mismatch("Union"))?;
            let child = typed.child(typed.type_id(row_index));
            let charge = logical_cell_charge(child.as_ref(), typed.value_offset(row_index))?;
            charge
                .checked_add(1)
                .ok_or_else(|| charge_overflow("union cell"))
        }
        DataType::Dictionary(_, _) => {
            let typed = array
                .as_any()
                .downcast_ref::<DictionaryArray<Int32Type>>()
                .ok_or_else(|| charge_type_mismatch("Dictionary"))?;
            let index =
                typed
                    .keys()
                    .value(row_index)
                    .try_into()
                    .map_err(|_| CalcFlowError::Internal {
                        message: "dictionary key does not fit usize".into(),
                    })?;
            logical_cell_charge(typed.values().as_ref(), index)
        }
        DataType::RunEndEncoded(..) => {
            let typed = array
                .as_any()
                .downcast_ref::<RunArray<Int32Type>>()
                .ok_or_else(|| charge_type_mismatch("RunEndEncoded"))?;
            logical_cell_charge(typed.values().as_ref(), typed.get_physical_index(row_index))
        }
        _ => Err(unsupported_payload_type(array.data_type())),
    }
}

/// Charges one list-like child slice: prefix plus each child cell.
fn list_cell_charge(child: &(dyn Array + '_), prefix: u64) -> Result<u64> {
    let sum = (0..child.len()).try_fold(0_u64, |total, index| {
        total
            .checked_add(logical_cell_charge(child, index)?)
            .ok_or_else(|| charge_overflow("list child cell"))
    })?;
    prefix
        .checked_add(sum)
        .ok_or_else(|| charge_overflow("list cell"))
}

fn list_array<'a, T>(array: &'a dyn Array) -> Result<&'a T>
where
    &'a T: ArrayAccessor,
    T: 'static + Array,
{
    array
        .as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| charge_type_mismatch("list"))
}

fn charge_type_mismatch(label: &str) -> CalcFlowError {
    CalcFlowError::Internal {
        message: format!("{label} array type mismatch in logical charge"),
    }
}

fn charge_overflow(label: &str) -> CalcFlowError {
    CalcFlowError::Internal {
        message: format!("logical {label} charge overflow"),
    }
}

/// Reports the construction-time rejection for payload types outside the
/// frozen state-byte accounting table (spec FR16/D16).
fn unsupported_payload_type(data_type: &DataType) -> CalcFlowError {
    CalcFlowError::InvalidArgument {
        field: "stream_join.schema".into(),
        message: format!("unsupported_payload_type: {data_type} has no versioned state charge"),
    }
}

/// Version-1 type-tagged, length-delimited join key encoding (spec FR44).
///
/// Each key column contributes one block: tag byte, timezone length, timezone
/// bytes, value length, and raw value bytes. The encoding is stable and
/// unambiguous across units, timezone metadata, and column order.
#[cfg(test)]
fn encode_join_key_v1(
    record: &RecordBatch,
    row_index: usize,
    key_indices: &[usize],
) -> Result<Vec<u8>> {
    encode_join_key_columns_v1(record.columns(), row_index, key_indices)
}

#[cfg(test)]
fn encode_join_key_columns_v1(
    columns: &[ArrayRef],
    row_index: usize,
    key_indices: &[usize],
) -> Result<Vec<u8>> {
    #[cfg(test)]
    note_join_work(|work| work.key_encodings += 1);
    let mut encoded = Vec::new();
    for &index in key_indices {
        append_key_block(&mut encoded, columns[index].as_ref(), row_index)?;
    }
    Ok(encoded)
}

#[cfg(test)]
fn append_key_block(encoded: &mut Vec<u8>, array: &dyn Array, row_index: usize) -> Result<()> {
    let data_type = array.data_type();
    let tag = key_type_tag(data_type)?;
    let timezone = match data_type {
        DataType::Timestamp(_, Some(tz)) => tz.as_bytes(),
        _ => &[],
    };
    let value = key_value_bytes(array, row_index)?;
    encoded.push(tag);
    encoded.extend_from_slice(
        &u32::try_from(timezone.len())
            .map_err(|_| charge_overflow("key timezone length"))?
            .to_le_bytes(),
    );
    encoded.extend_from_slice(timezone);
    encoded.extend_from_slice(
        &u32::try_from(value.len())
            .map_err(|_| charge_overflow("key value length"))?
            .to_le_bytes(),
    );
    encoded.extend_from_slice(&value);
    Ok(())
}

#[cfg(test)]
fn key_type_tag(data_type: &DataType) -> Result<u8> {
    Ok(match data_type {
        DataType::Boolean => 1,
        DataType::Int8 => 2,
        DataType::Int16 => 3,
        DataType::Int32 => 4,
        DataType::Int64 => 5,
        DataType::UInt8 => 6,
        DataType::UInt16 => 7,
        DataType::UInt32 => 8,
        DataType::UInt64 => 9,
        DataType::Utf8 => 10,
        DataType::LargeUtf8 => 11,
        DataType::Date32 => 12,
        DataType::Date64 => 13,
        DataType::Timestamp(TimeUnit::Second, _) => 14,
        DataType::Timestamp(TimeUnit::Millisecond, _) => 15,
        DataType::Timestamp(TimeUnit::Microsecond, _) => 16,
        DataType::Timestamp(TimeUnit::Nanosecond, _) => 17,
        _ => {
            return Err(CalcFlowError::Internal {
                message: format!("join key type {data_type} has no version-1 tag"),
            });
        }
    })
}

#[cfg(test)]
fn key_value_bytes(array: &dyn Array, row_index: usize) -> Result<Vec<u8>> {
    match array.data_type() {
        DataType::Timestamp(unit, _) => timestamp_key_bytes(array, row_index, *unit),
        DataType::Boolean => {
            let typed = array
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| charge_type_mismatch("Boolean"))?;
            Ok(vec![u8::from(typed.value(row_index))])
        }
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::Date32
        | DataType::Date64 => signed_key_bytes(array, row_index),
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
            unsigned_key_bytes(array, row_index)
        }
        DataType::Utf8 | DataType::LargeUtf8 => string_key_bytes(array, row_index),
        data_type => Err(key_encoding_type_error(data_type)),
    }
}

#[cfg(test)]
fn signed_key_bytes(array: &dyn Array, row_index: usize) -> Result<Vec<u8>> {
    match array.data_type() {
        DataType::Int8 => Ok(primitive::<Int8Type>(array)?
            .value(row_index)
            .to_le_bytes()
            .to_vec()),
        DataType::Int16 => little_endian_key_bytes::<Int16Type>(array, row_index),
        DataType::Int32 => little_endian_key_bytes::<Int32Type>(array, row_index),
        DataType::Int64 => little_endian_key_bytes::<Int64Type>(array, row_index),
        DataType::Date32 => little_endian_key_bytes::<Date32Type>(array, row_index),
        DataType::Date64 => little_endian_key_bytes::<Date64Type>(array, row_index),
        data_type => Err(key_encoding_type_error(data_type)),
    }
}

#[cfg(test)]
fn unsigned_key_bytes(array: &dyn Array, row_index: usize) -> Result<Vec<u8>> {
    match array.data_type() {
        DataType::UInt8 => Ok(vec![primitive::<UInt8Type>(array)?.value(row_index)]),
        DataType::UInt16 => little_endian_key_bytes::<UInt16Type>(array, row_index),
        DataType::UInt32 => little_endian_key_bytes::<UInt32Type>(array, row_index),
        DataType::UInt64 => little_endian_key_bytes::<UInt64Type>(array, row_index),
        data_type => Err(key_encoding_type_error(data_type)),
    }
}

#[cfg(test)]
fn string_key_bytes(array: &dyn Array, row_index: usize) -> Result<Vec<u8>> {
    Ok(match array.data_type() {
        DataType::Utf8 => array
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| charge_type_mismatch("Utf8 key"))?
            .value(row_index)
            .as_bytes()
            .to_vec(),
        DataType::LargeUtf8 => array
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .ok_or_else(|| charge_type_mismatch("LargeUtf8 key"))?
            .value(row_index)
            .as_bytes()
            .to_vec(),
        data_type => return Err(key_encoding_type_error(data_type)),
    })
}

#[cfg(test)]
fn key_encoding_type_error(data_type: &DataType) -> CalcFlowError {
    CalcFlowError::Internal {
        message: format!("join key type {data_type} has no version-1 encoding"),
    }
}

/// Little-endian key encoding shared by the fixed-width join key natives.
#[cfg(test)]
trait KeyLeBytes {
    fn key_le_bytes(self) -> Vec<u8>;
}

#[cfg(test)]
macro_rules! impl_key_le_bytes {
    ($($native:ty),* $(,)?) => {
        $(
            impl KeyLeBytes for $native {
                fn key_le_bytes(self) -> Vec<u8> {
                    self.to_le_bytes().to_vec()
                }
            }
        )*
    };
}

#[cfg(test)]
impl_key_le_bytes!(i16, i32, i64, u16, u32, u64);

#[cfg(test)]
fn little_endian_key_bytes<T>(array: &dyn Array, row_index: usize) -> Result<Vec<u8>>
where
    T: ArrowPrimitiveType,
    T::Native: KeyLeBytes,
{
    Ok(primitive::<T>(array)?.value(row_index).key_le_bytes())
}

#[cfg(test)]
fn primitive<T>(array: &dyn Array) -> Result<&PrimitiveArray<T>>
where
    T: ArrowPrimitiveType,
{
    array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .ok_or_else(|| charge_type_mismatch("primitive key"))
}

fn validity_wrapped(value_bytes: u64) -> Result<u64> {
    value_bytes
        .checked_add(1)
        .ok_or_else(|| CalcFlowError::Internal {
            message: "logical cell charge overflow".into(),
        })
}

fn checked_metric(current: u64, delta: u64, operator_id: &str, field: &str) -> Result<u64> {
    current
        .checked_add(delta)
        .ok_or_else(|| counter_overflow(operator_id, field))
}

fn counter_overflow(operator_id: &str, field: &str) -> CalcFlowError {
    operator_reason(
        operator_id,
        crate::StreamingFailureReason::JoinCounterOverflow,
        &format!("{field} counter overflowed"),
    )
}

fn operator_reason(
    operator_id: &str,
    reason_code: crate::StreamingFailureReason,
    message: &str,
) -> CalcFlowError {
    CalcFlowError::OperatorReason {
        node_id: operator_id.into(),
        reason_code,
        message: message.into(),
    }
}

fn operator_error(operator_id: &str, message: &str) -> CalcFlowError {
    CalcFlowError::Operator {
        node_id: operator_id.into(),
        message: message.into(),
    }
}

fn default_left_prefix() -> String {
    "left".into()
}

fn default_right_prefix() -> String {
    "right".into()
}

/// Encodes one timestamp key value as its native unit's little-endian bytes.
/// The key block already carries the unit-specific type tag and timezone, so
/// cross-unit unambiguity does not depend on converting to microseconds here.
#[cfg(test)]
fn timestamp_key_bytes(array: &dyn Array, row_index: usize, unit: TimeUnit) -> Result<Vec<u8>> {
    let raw = match unit {
        TimeUnit::Second => array
            .as_any()
            .downcast_ref::<TimestampSecondArray>()
            .ok_or_else(|| charge_type_mismatch("timestamp key"))?
            .value(row_index),
        TimeUnit::Millisecond => array
            .as_any()
            .downcast_ref::<TimestampMillisecondArray>()
            .ok_or_else(|| charge_type_mismatch("timestamp key"))?
            .value(row_index),
        TimeUnit::Microsecond => array
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .ok_or_else(|| charge_type_mismatch("timestamp key"))?
            .value(row_index),
        TimeUnit::Nanosecond => array
            .as_any()
            .downcast_ref::<TimestampNanosecondArray>()
            .ok_or_else(|| charge_type_mismatch("timestamp key"))?
            .value(row_index),
    };
    Ok(raw.to_le_bytes().to_vec())
}
