//! Synchronous execution for admitted cross-section operators.

use std::cmp::Ordering;

use async_trait::async_trait;
use datafusion::arrow::record_batch::RecordBatch;

use super::{
    CrossSectionOperator, Groups, PendingColumnarChunk, StateCharge,
    bounded_pending_columnar_charge, build_grouped_record, chunk_output_record, columnar,
    operator_error, read_rows,
};
use crate::{
    Batch, Epoch, EventTime, JsonMap, OperatorMetadata, OperatorStateSnapshot, Port, Result,
    StreamJobContext, StreamOperator, UdfReference,
    operator::{
        LateMetricDelta, LatePolicySpec, accumulate_late_metrics, late_output,
        sync_operator::{Emitter, PrepareContext, SyncContext, SyncStreamOperator},
    },
};

pub(crate) struct SyncCrossSectionOperator {
    inner: CrossSectionOperator,
}

impl CrossSectionOperator {
    pub(crate) const fn supports_sync(&self) -> bool {
        !matches!(self.spec.late_policy, LatePolicySpec::SideOutput { .. })
    }

    pub(crate) fn prefers_parallel_columnar(&self, job: &StreamJobContext) -> bool {
        self.supports_columnar_input()
            && self.spec.allowed_lateness_micros == 0
            && job.morsel_owner().is_some()
            && job.morsel_worker_count() >= 2
            && tokio::runtime::Handle::try_current()
                .is_ok_and(|runtime| runtime.metrics().num_workers() >= 2)
    }

    pub(crate) fn into_sync(self) -> SyncCrossSectionOperator {
        SyncCrossSectionOperator { inner: self }
    }
}

fn record_late_metrics(context: &SyncContext<'_>, metrics: LateMetricDelta) -> Result<()> {
    context.late_metrics().record(LateMetricDelta {
        late_rows: metrics.late_rows,
        affected_batches: u64::from(metrics.late_rows > 0),
        max_lateness_micros: metrics.max_lateness_micros,
        null_event_time_rows: 0,
        null_event_time_batches: 0,
    })
}

impl SyncCrossSectionOperator {
    fn observe(&self, context: &SyncContext<'_>) -> Result<()> {
        late_output::ensure_can_continue(
            self.inner.state.late_output_failed,
            context.operator_id(),
        )?;
        if self
            .inner
            .state
            .pipeline_fingerprint
            .as_deref()
            .is_some_and(|value| value != context.fingerprint())
        {
            return Err(operator_error(
                context.operator_id(),
                "cross-section state was used with a different pipeline fingerprint",
            ));
        }
        if self
            .inner
            .state
            .operator_id
            .as_deref()
            .is_some_and(|value| value != context.operator_id())
        {
            return Err(operator_error(
                context.operator_id(),
                "cross-section state was used with a different operator ID",
            ));
        }
        Ok(())
    }

    fn install_identity(&mut self, context: &SyncContext<'_>) {
        self.inner
            .state
            .pipeline_fingerprint
            .get_or_insert_with(|| context.fingerprint().to_owned());
        self.inner
            .state
            .operator_id
            .get_or_insert_with(|| context.operator_id().to_owned());
    }

    fn validate_data(&self, batch: &Batch, context: &SyncContext<'_>) -> Result<()> {
        self.inner.input_ports[0].validate(batch, &format!("{}.input", self.inner.name))?;
        self.observe(context)?;
        if self.inner.state.ended {
            return Err(operator_error(
                context.operator_id(),
                "received data after end-of-input",
            ));
        }
        Ok(())
    }

    fn can_buffer_columnar(&self) -> bool {
        self.inner.supports_columnar_input() && self.inner.state.groups.is_empty()
    }

    fn push_pending_columnar(
        &mut self,
        incoming: RecordBatch,
        incoming_charge: StateCharge,
        context: &SyncContext<'_>,
    ) -> Result<bool> {
        let Ok(charge) = self
            .inner
            .state
            .charge
            .checked_add(incoming_charge, context.operator_id())
        else {
            return Ok(false);
        };
        if !self.inner.state_budget.allows(charge.rows, charge.bytes) {
            return Ok(false);
        }
        record_late_metrics(context, LateMetricDelta::default())?;
        self.inner
            .state
            .pending_columnar
            .push_back(PendingColumnarChunk {
                record: incoming,
                charge: incoming_charge,
            });
        self.inner.state.charge = charge;
        self.install_identity(context);
        Ok(true)
    }

    fn join_pending_columnar_boundary(
        &mut self,
        incoming: &RecordBatch,
        context: &SyncContext<'_>,
    ) -> Result<bool> {
        let node_id = context.operator_id();
        let (head, tail, replaced) = self.inner.split_back_tail();
        let Some((head_chunk, joined_chunk)) = self
            .inner
            .prepare_boundary_chunks(incoming, head, &tail, node_id)?
        else {
            return Ok(false);
        };
        let Some(next_charge) = self.inner.boundary_replacement_charge(
            replaced,
            head_chunk.as_ref().map(|chunk| chunk.charge),
            joined_chunk.charge,
            node_id,
        )?
        else {
            return Ok(false);
        };
        record_late_metrics(context, LateMetricDelta::default())?;
        self.inner.state.pending_columnar.pop_back();
        if let Some(head_chunk) = head_chunk {
            self.inner.state.pending_columnar.push_back(head_chunk);
        }
        self.inner.state.pending_columnar.push_back(joined_chunk);
        self.inner.state.charge = next_charge;
        self.install_identity(context);
        Ok(true)
    }

    fn append_pending_columnar(
        &mut self,
        incoming: RecordBatch,
        incoming_charge: StateCharge,
        context: &SyncContext<'_>,
    ) -> Result<bool> {
        let Some(back) = self.inner.state.pending_columnar.back() else {
            return self.push_pending_columnar(incoming, incoming_charge, context);
        };
        let back_last = columnar::last_time(&back.record, &self.inner.compiled);
        let in_first = columnar::first_time(&incoming, &self.inner.compiled);
        match back_last.cmp(&in_first) {
            Ordering::Less => self.push_pending_columnar(incoming, incoming_charge, context),
            Ordering::Equal => self.join_pending_columnar_boundary(&incoming, context),
            Ordering::Greater => Ok(false),
        }
    }

    fn try_buffer_columnar(&mut self, batch: &Batch, context: &SyncContext<'_>) -> Result<bool> {
        if !self.can_buffer_columnar() {
            return Ok(false);
        }
        self.validate_data(batch, context)?;
        let effective_watermark = context
            .input_watermark()
            .and_then(|wm| self.inner.effective_columnar_watermark(wm));
        let Some(incoming) = columnar::ordered_record(
            batch.table_payload()?.batches(),
            &self.inner.compiled,
            effective_watermark,
        ) else {
            return Ok(false);
        };
        if columnar::last_time(&incoming, &self.inner.compiled)
            .checked_add_unsigned(self.inner.spec.allowed_lateness_micros)
            .is_none()
        {
            return Ok(false);
        }
        let Some(incoming_charge) = bounded_pending_columnar_charge(
            &incoming,
            &self.inner.compiled,
            context.operator_id(),
        )?
        else {
            return Ok(false);
        };
        self.append_pending_columnar(incoming, incoming_charge, context)
    }

    fn prepare_accepted_data(
        &self,
        batch: &Batch,
        context: &SyncContext<'_>,
    ) -> Result<(super::AcceptedRows, LateMetricDelta, LateMetricDelta)> {
        self.validate_data(batch, context)?;
        let rows = read_rows(
            batch.table_payload()?,
            &self.inner.compiled,
            &self.inner.name,
        )?;
        let (accepted, metrics) =
            self.inner
                .classify_envelope(rows, context.input_watermark(), context.operator_id())?;
        let next_metrics = accumulate_late_metrics(self.inner.state.metrics, metrics)?;
        Ok((accepted, metrics, next_metrics))
    }

    fn accept_data(&mut self, batch: &Batch, context: &SyncContext<'_>) -> Result<()> {
        let (accepted, metrics, next_metrics) = self.prepare_accepted_data(batch, context)?;
        self.inner
            .validate_state_admission(&accepted, context.operator_id())?;
        record_late_metrics(context, metrics)?;
        self.inner
            .install_accepted_rows(accepted, context.operator_id())?;
        self.inner.state.metrics = next_metrics;
        self.install_identity(context);
        Ok(())
    }

    fn data(&mut self, batch: &Batch, context: &SyncContext<'_>) -> Result<()> {
        if self.try_buffer_columnar(batch, context)? {
            return Ok(());
        }
        let pending = self.inner.state.pending_columnar.clone();
        let pending_charge = self.inner.state.charge;
        self.inner
            .materialize_pending_columnar(context.operator_id())?;
        let result = self.accept_data(batch, context);
        if result.is_err() && !pending.is_empty() {
            self.inner.state.groups.clear();
            self.inner.state.identity_groups.clear();
            self.inner.state.charge = pending_charge;
            self.inner.state.pending_columnar = pending;
        }
        result
    }

    fn emit_record(
        &mut self,
        record: &RecordBatch,
        context: &SyncContext<'_>,
        out: &mut Emitter,
    ) -> Result<()> {
        let batches = chunk_output_record(
            record,
            context.operator_id(),
            self.inner.state.next_output_sequence,
            context.output_budget(),
        )?;
        let chunk_count = u64::try_from(batches.len()).map_err(|_| {
            operator_error(
                context.operator_id(),
                "output chunk count does not fit the sequence range",
            )
        })?;
        let next_sequence = self
            .inner
            .state
            .next_output_sequence
            .checked_add(chunk_count)
            .ok_or_else(|| operator_error(context.operator_id(), "output sequence overflowed"))?;
        for batch in batches {
            out.emit(0, batch)?;
        }
        self.inner.state.next_output_sequence = next_sequence;
        Ok(())
    }

    fn emit_columnar(
        &mut self,
        input: &RecordBatch,
        context: &SyncContext<'_>,
        out: &mut Emitter,
    ) -> Result<()> {
        let record = if let Some(partition) = self.inner.single_utf8_partition_column() {
            columnar::eval_partitioned_slice(
                input.clone(),
                partition,
                &self.inner.compiled,
                self.inner.output_schema(),
                context.operator_id(),
            )?
        } else {
            columnar::build_record(
                input,
                &self.inner.compiled,
                self.inner.output_schema(),
                context.operator_id(),
            )?
        };
        self.emit_record(&record, context, out)
    }

    fn emit_columnar_prefix(
        &mut self,
        watermark: EventTime,
        context: &SyncContext<'_>,
        out: &mut Emitter,
    ) -> Result<()> {
        let node_id = context.operator_id();
        let (to_emit, full_closed, partial_tail) =
            self.inner.plan_closed_columnar_prefix(watermark, node_id)?;
        if to_emit.is_empty() {
            return Ok(());
        }
        for record in &to_emit {
            self.emit_columnar(record, context, out)?;
        }
        self.inner
            .commit_closed_columnar_prefix(full_closed, partial_tail, node_id)
    }

    fn emit_groups(
        &mut self,
        groups: &Groups,
        context: &SyncContext<'_>,
        out: &mut Emitter,
    ) -> Result<()> {
        if groups.is_empty() {
            return Ok(());
        }
        let record = build_grouped_record(
            groups,
            &self.inner.compiled,
            self.inner.output_schema(),
            context.operator_id(),
        )?;
        self.emit_record(&record, context, out)
    }

    fn emit_watermark_closing(
        &mut self,
        watermark: EventTime,
        context: &SyncContext<'_>,
        out: &mut Emitter,
    ) -> Result<()> {
        if !self.inner.state.pending_columnar.is_empty() {
            return self.emit_columnar_prefix(watermark, context, out);
        }
        let closing = self
            .inner
            .take_closing_groups(watermark.as_micros(), context.operator_id())?;
        if let Err(error) = self.emit_groups(&closing, context, out) {
            self.inner.restore_groups(closing);
            return Err(error);
        }
        Ok(())
    }

    fn watermark(
        &mut self,
        watermark: EventTime,
        context: &SyncContext<'_>,
        out: &mut Emitter,
    ) -> Result<()> {
        context.check_cancelled()?;
        self.observe(context)?;
        if self
            .inner
            .state
            .last_input_watermark
            .is_some_and(|previous| watermark <= previous)
        {
            return Err(operator_error(
                context.operator_id(),
                "input watermark did not advance strictly",
            ));
        }
        self.emit_watermark_closing(watermark, context, out)?;
        self.install_identity(context);
        self.inner.state.last_input_watermark = Some(watermark);
        Ok(())
    }

    fn emit_pending_columnar_end(
        &mut self,
        context: &SyncContext<'_>,
        out: &mut Emitter,
    ) -> Result<()> {
        let records: Vec<RecordBatch> = self
            .inner
            .state
            .pending_columnar
            .iter()
            .map(|chunk| chunk.record.clone())
            .collect();
        for record in &records {
            self.emit_columnar(record, context, out)?;
        }
        self.inner.state.pending_columnar.clear();
        self.inner.state.charge = StateCharge::default();
        self.install_identity(context);
        self.inner.state.ended = true;
        Ok(())
    }

    fn end(&mut self, context: &SyncContext<'_>, out: &mut Emitter) -> Result<()> {
        context.check_cancelled()?;
        self.observe(context)?;
        if self.inner.state.ended {
            return Ok(());
        }
        if !self.inner.state.pending_columnar.is_empty() {
            return self.emit_pending_columnar_end(context, out);
        }
        let groups = std::mem::take(&mut self.inner.state.groups);
        let identity_groups = std::mem::take(&mut self.inner.state.identity_groups);
        let charge = std::mem::take(&mut self.inner.state.charge);
        if let Err(error) = self.emit_groups(&groups, context, out) {
            self.inner.state.groups = groups;
            self.inner.state.identity_groups = identity_groups;
            self.inner.state.charge = charge;
            return Err(error);
        }
        self.install_identity(context);
        self.inner.state.ended = true;
        Ok(())
    }
}

impl OperatorMetadata for SyncCrossSectionOperator {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn input_ports(&self) -> &[Port] {
        self.inner.input_ports()
    }

    fn output_ports(&self) -> &[Port] {
        self.inner.output_ports()
    }

    fn configuration(&self) -> JsonMap {
        self.inner.configuration()
    }

    fn udf_references(&self) -> Vec<UdfReference> {
        self.inner.udf_references()
    }
}

#[async_trait]
impl SyncStreamOperator for SyncCrossSectionOperator {
    async fn prepare(&mut self, context: &PrepareContext<'_>) -> Result<()> {
        context.check_cancelled()
    }

    fn on_data(
        &mut self,
        ingress: usize,
        batch: Batch,
        context: &mut SyncContext<'_>,
        _out: &mut Emitter,
    ) -> Result<()> {
        if ingress != 0 {
            return Err(operator_error(
                context.operator_id(),
                &format!("unknown ingress index {ingress}; expected 0 (\"input\")"),
            ));
        }
        self.data(&batch, context)
    }

    fn on_watermark(
        &mut self,
        watermark: EventTime,
        context: &mut SyncContext<'_>,
        out: &mut Emitter,
    ) -> Result<()> {
        self.watermark(watermark, context, out)
    }

    fn on_end(&mut self, context: &mut SyncContext<'_>, out: &mut Emitter) -> Result<()> {
        self.end(context, out)
    }

    fn checkpoint(&mut self, epoch: Epoch) -> Result<OperatorStateSnapshot> {
        StreamOperator::checkpoint(&mut self.inner, epoch)
    }

    fn restore(&mut self, snapshot: &OperatorStateSnapshot) -> Result<()> {
        StreamOperator::restore(&mut self.inner, snapshot)
    }

    fn reset(&mut self) -> Result<()> {
        StreamOperator::reset(&mut self.inner)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{BTreeMap, BTreeSet},
        sync::Arc,
    };

    use datafusion::arrow::{
        array::{Float64Array, StringArray, TimestampMicrosecondArray, UInt64Array},
        datatypes::{DataType, Field, Schema, TimeUnit},
        record_batch::RecordBatch,
    };

    use super::*;
    use crate::{
        BatchMetadata, CancellationToken, CrossSectionGroupingSpec, CrossSectionOutputSpec,
        CrossSectionSpec, CrossSectionValuePolicy, EdgeBudget, LateErrorScope,
        operator::LateMetricSink,
        runtime::streaming::{OperatorEdgeSender, edge_channel},
    };

    struct RecordingLateSink(parking_lot::Mutex<LateMetricDelta>);

    impl LateMetricSink for RecordingLateSink {
        fn record(&self, delta: LateMetricDelta) -> Result<()> {
            let mut guard = self.0.lock();
            *guard = accumulate_late_metrics(*guard, delta)?;
            Ok(())
        }

        fn prepare(
            self: Arc<Self>,
            delta: LateMetricDelta,
        ) -> Result<crate::operator::PreparedLateMetrics> {
            let next = accumulate_late_metrics(*self.0.lock(), delta)?;
            Ok(crate::operator::PreparedLateMetrics::new(move || {
                *self.0.lock() = next;
            }))
        }

        fn prepare_restore(
            self: Arc<Self>,
            totals: LateMetricDelta,
        ) -> Result<crate::operator::PreparedLateMetrics> {
            Ok(crate::operator::PreparedLateMetrics::new(move || {
                *self.0.lock() = totals;
            }))
        }
    }

    fn test_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                false,
            ),
            Field::new("entity", DataType::Utf8, false),
            Field::new("seq", DataType::UInt64, false),
            Field::new("price", DataType::Float64, true),
        ]))
    }

    fn test_spec(late_policy: LatePolicySpec, allowed_lateness_micros: u64) -> CrossSectionSpec {
        CrossSectionSpec {
            configuration_version: crate::CROSS_SECTION_CONFIGURATION_VERSION,
            state_layout_version: crate::CROSS_SECTION_STATE_LAYOUT_VERSION,
            event_time: "ts".into(),
            entity_by: vec!["entity".into()],
            partition_by: Vec::new(),
            sequence_by: vec!["seq".into()],
            grouping: CrossSectionGroupingSpec::ExactTime,
            outputs: vec![CrossSectionOutputSpec::Demean {
                primitive_version: 1,
                input: "price".into(),
                output: "price_demean".into(),
                min_samples: 1,
            }],
            allowed_lateness_micros,
            late_policy,
            value_policy: CrossSectionValuePolicy::NanExcludePreserveV1,
        }
    }

    fn make_batch(rows: &[(i64, &str, u64, f64)]) -> Batch {
        let record = RecordBatch::try_new(
            test_schema(),
            vec![
                Arc::new(
                    TimestampMicrosecondArray::from(rows.iter().map(|r| r.0).collect::<Vec<_>>())
                        .with_timezone("UTC"),
                ),
                Arc::new(StringArray::from(
                    rows.iter().map(|r| r.1).collect::<Vec<_>>(),
                )),
                Arc::new(UInt64Array::from(
                    rows.iter().map(|r| r.2).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    rows.iter().map(|r| r.3).collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap();
        Batch::table(vec![record], BatchMetadata::default()).unwrap()
    }

    fn make_sync_harness(
        node_id: &str,
        op: &SyncCrossSectionOperator,
        sink: Arc<RecordingLateSink>,
    ) -> (SyncContext<'static>, Emitter) {
        let job = StreamJobContext::new(
            1,
            "0".repeat(64),
            BTreeMap::new(),
            None,
            CancellationToken::new(),
        );
        let cx = SyncContext::new(&job, Arc::from(node_id), EdgeBudget::default(), sink);
        let (sender, _rx) = edge_channel("out", EdgeBudget::default()).unwrap();
        let output_ports = BTreeMap::from([("output".into(), op.output_ports()[0].clone())]);
        let routes = BTreeMap::from([("output".into(), vec![OperatorEdgeSender::from(sender)])]);
        let emitter = Emitter::new(Arc::from(node_id), &output_ports, routes, &BTreeSet::new());
        (cx, emitter)
    }

    #[test]
    fn sync_cross_section_supports_checkpoint_restore_drop_late_and_rollback() {
        let sink = Arc::new(RecordingLateSink(parking_lot::Mutex::new(
            LateMetricDelta::default(),
        )));
        let spec = test_spec(LatePolicySpec::Drop { metrics_version: 1 }, 0);
        let mut sync_op = CrossSectionOperator::new("cs", test_schema(), spec.clone())
            .unwrap()
            .into_sync();
        let (mut cx, mut emitter) = make_sync_harness("cs", &sync_op, sink.clone());

        sync_op
            .on_data(
                0,
                make_batch(&[(10, "a", 1, 10.0), (10, "b", 2, 20.0)]),
                &mut cx,
                &mut emitter,
            )
            .unwrap();
        assert!(
            sync_op
                .on_data(0, make_batch(&[(10, "a", 1, 99.0)]), &mut cx, &mut emitter)
                .is_err()
        );

        let snapshot = sync_op.checkpoint(Epoch::INITIAL).unwrap();
        let mut restored = CrossSectionOperator::new("cs", test_schema(), spec)
            .unwrap()
            .into_sync();
        restored.restore(&snapshot).unwrap();
        restored
            .on_watermark(EventTime::from_micros(10), &mut cx, &mut emitter)
            .unwrap();
        let closed = emitter.pop().expect("emitted closed group");
        let demean = closed
            .message
            .as_data()
            .unwrap()
            .table_payload()
            .unwrap()
            .batches()[0]
            .column(4)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!(demean.values(), &[-5.0, 5.0]);

        cx.set_input_watermark(Some(EventTime::from_micros(10)));
        restored
            .on_data(0, make_batch(&[(5, "c", 3, 1.0)]), &mut cx, &mut emitter)
            .unwrap();
        assert_eq!(sink.0.lock().late_rows, 1);
        assert_eq!(sink.0.lock().affected_batches, 1);
        restored.on_end(&mut cx, &mut emitter).unwrap();
        assert!(emitter.pop().is_none());
    }

    #[test]
    fn sync_cross_section_buffers_advancing_and_boundary_chunks_with_watermark_drain() {
        let sink = Arc::new(RecordingLateSink(parking_lot::Mutex::new(
            LateMetricDelta::default(),
        )));
        let spec = test_spec(
            LatePolicySpec::Error {
                scope: LateErrorScope::Envelope,
            },
            0,
        );
        let mut sync_op = CrossSectionOperator::new("cs_deque", test_schema(), spec)
            .unwrap()
            .into_sync();
        let (mut cx, mut emitter) = make_sync_harness("cs_deque", &sync_op, sink);

        // Advancing timestamps push O(1) chunks; equal-timestamp tail joins boundary only.
        sync_op
            .on_data(
                0,
                make_batch(&[(10, "a", 1, 10.0), (10, "b", 2, 20.0)]),
                &mut cx,
                &mut emitter,
            )
            .unwrap();
        sync_op
            .on_data(0, make_batch(&[(20, "a", 3, 30.0)]), &mut cx, &mut emitter)
            .unwrap();
        sync_op
            .on_data(
                0,
                make_batch(&[(20, "b", 4, 50.0), (30, "a", 5, 100.0)]),
                &mut cx,
                &mut emitter,
            )
            .unwrap();
        assert_eq!(sync_op.inner.state.pending_columnar.len(), 2);

        sync_op
            .on_watermark(EventTime::from_micros(20), &mut cx, &mut emitter)
            .unwrap();
        assert_eq!(sync_op.inner.state.pending_columnar.len(), 1);
        let mut values = Vec::new();
        while let Some(msg) = emitter.pop() {
            let batch = msg.message.as_data().unwrap().table_payload().unwrap();
            for rec in batch.batches() {
                let col = rec
                    .column(4)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap();
                values.extend(col.values().iter().copied());
            }
        }
        assert_eq!(values, vec![-5.0, 5.0, -10.0, 10.0]);

        sync_op.on_end(&mut cx, &mut emitter).unwrap();
        assert!(sync_op.inner.state.pending_columnar.is_empty());
        let tail = emitter.pop().expect("emitted trailing group");
        let tail_demean = tail
            .message
            .as_data()
            .unwrap()
            .table_payload()
            .unwrap()
            .batches()[0]
            .column(4)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!(tail_demean.values(), &[0.0]);
    }

    #[test]
    fn sync_cross_section_rejects_side_output_and_invalid_ingress() {
        let side_op = CrossSectionOperator::new(
            "cs_side",
            test_schema(),
            test_spec(
                LatePolicySpec::SideOutput {
                    metrics_version: 1,
                    schema_version: 1,
                },
                0,
            ),
        )
        .unwrap();
        assert!(!side_op.supports_sync());

        let sink = Arc::new(RecordingLateSink(parking_lot::Mutex::new(
            LateMetricDelta::default(),
        )));
        let mut err_op = CrossSectionOperator::new(
            "cs_err",
            test_schema(),
            test_spec(
                LatePolicySpec::Error {
                    scope: LateErrorScope::Envelope,
                },
                5,
            ),
        )
        .unwrap()
        .into_sync();
        let (mut cx, mut emitter) = make_sync_harness("cs_err", &err_op, sink);
        assert!(
            err_op
                .on_data(1, make_batch(&[(10, "a", 1, 1.0)]), &mut cx, &mut emitter)
                .is_err()
        );
    }
}
