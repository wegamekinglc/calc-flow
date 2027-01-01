use super::super::history::History;
use super::super::sql::{ipc, metadata};
use super::{BoundedOrderOperator, SequenceFrontier, SortSpec, owned};
use crate::{
    Batch, CalcFlowError, DataFusionConfig, EventTime, JsonMap, OperatorMetadata,
    OperatorStateSnapshot, Result, StateSegment,
};
use datafusion::{
    arrow::{ipc::reader::FileReader, record_batch::RecordBatch},
    execution::memory_pool::MemoryPool,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, io::Cursor, sync::Arc};

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Identity {
    configuration: String,
    input_schema: String,
    output_schema: String,
    datafusion: String,
    arrow: String,
    runtime_config: DataFusionConfig,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    state_kind: String,
    state_layout: u32,
    accounting_version: u32,
    ingress_policy: String,
    spec: SortSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    analytic: Option<crate::operator::over::Declaration>,
    columns: Vec<String>,
    by: Vec<super::SortKey>,
    fetch: Option<u64>,
    identity: Identity,
    accepted_rows: usize,
    retained_rows: usize,
    closed: bool,
    last_watermark: Option<EventTime>,
    output_sequence: u64,
    data_sha256: String,
    metadata_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    late_metrics: Option<crate::operator::stream::LateMetricDelta>,
}

const HISTORY: History = History("bounded_order_v1");

fn mismatch(message: impl std::fmt::Display) -> CalcFlowError {
    HISTORY.mismatch(message)
}
fn digest(value: &impl Serialize) -> Result<String> {
    Ok(hex::encode(Sha256::digest(
        serde_json::to_vec(value).map_err(mismatch)?,
    )))
}
fn schema_digest(schema: &datafusion::arrow::datatypes::SchemaRef) -> String {
    let mut tracker = datafusion::arrow::ipc::writer::DictionaryTracker::new(false);
    let encoded = datafusion::arrow::ipc::convert::IpcSchemaEncoder::new()
        .with_dictionary_tracker(&mut tracker)
        .schema_to_fb(schema);
    hex::encode(Sha256::digest(encoded.finished_data()))
}
fn inline(control: &StateSegment, layout: u32, kind: &str) -> JsonMap {
    BTreeMap::from([
        ("state_kind".into(), json!(kind)),
        ("state_layout".into(), json!(layout)),
        ("accounting_version".into(), json!(1)),
        ("ingress_policy".into(), json!("copy_visible_v2")),
        ("control_sha256".into(), json!(control.sha256())),
    ])
}

impl BoundedOrderOperator {
    fn identity(&self) -> Result<Identity> {
        Ok(Identity {
            configuration: digest(&self.configuration())?,
            input_schema: schema_digest(self.input[0].schema().unwrap()),
            output_schema: schema_digest(self.output[0].schema().unwrap()),
            datafusion: datafusion::DATAFUSION_VERSION.into(),
            arrow: datafusion::arrow::ARROW_VERSION.into(),
            runtime_config: self.config,
        })
    }
    fn descriptor_bound(&self) -> Result<usize> {
        self.input.iter().chain(&self.output).try_fold(
            owned::add(
                16_384 + self.metric_storage() * 4,
                self.analytic
                    .as_ref()
                    .map(crate::operator::over::declaration_bound)
                    .transpose()?
                    .unwrap_or(0),
            )?,
            |n, p| {
                owned::add(
                    n,
                    owned::mul(owned::schema_quote(p.schema().unwrap())?, 32)?,
                )
            },
        )
    }
    pub(super) fn capture(&mut self) -> Result<OperatorStateSnapshot> {
        self.capture_checked(&|| Ok(()))
    }
    pub(super) fn capture_checked(
        &mut self,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<OperatorStateSnapshot> {
        check()?;
        self.ensure_stream()?;
        let state = self.stream.as_ref().unwrap();
        if let Some(capture) = &state.capture {
            return Ok(capture.clone());
        }
        let snapshot = self.capture_fresh(check)?;
        check()?;
        self.stream.as_mut().unwrap().capture = Some(snapshot.clone());
        Ok(snapshot)
    }
    fn capture_fresh(&self, check: &dyn Fn() -> Result<()>) -> Result<OperatorStateSnapshot> {
        let state = self.stream.as_ref().unwrap();
        let pool: Arc<dyn MemoryPool> = state.pool.clone();
        let control_lease = owned::reserve(
            &pool,
            self.descriptor_bound()?,
            "checkpoint control/identity",
        )?;
        let history = owned::combine(
            &state.history,
            self.input[0].schema().unwrap(),
            &self.columns,
            &pool,
            check,
        )?;
        let data = encode_data(&history.batch, &pool, check)?;
        let meta = encode_metadata(&history.batch, &pool, check)?;
        let control = self.encode_control(
            &data.segment,
            &meta.segment,
            history.batch.num_rows(),
            control_lease,
            check,
        )?;
        let snapshot = OperatorStateSnapshot {
            inline_metadata: inline(&control, self.spec.state_layout(), self.state_kind()),
            segments: BTreeMap::from([
                ("control".into(), control),
                ("data".into(), data.segment.clone()),
                ("metadata".into(), meta.segment.clone()),
            ]),
        };
        Ok(snapshot)
    }

    fn encode_control(
        &self,
        data: &StateSegment,
        meta: &StateSegment,
        rows: usize,
        lease: datafusion::execution::memory_pool::MemoryReservation,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<StateSegment> {
        let state = self.stream.as_ref().unwrap();
        let control = Control {
            state_kind: self.state_kind().into(),
            state_layout: self.spec.state_layout(),
            accounting_version: 1,
            ingress_policy: "copy_visible_v2".into(),
            spec: self.spec.clone(),
            analytic: self.analytic.clone(),
            columns: self.columns.clone(),
            by: self.by.clone(),
            fetch: self.fetch,
            identity: self.identity()?,
            accepted_rows: state.accepted,
            retained_rows: rows,
            closed: state.closed,
            last_watermark: state.watermark,
            output_sequence: u64::from(state.closed),
            data_sha256: data.sha256().into(),
            metadata_sha256: meta.sha256().into(),
            late_metrics: (self.spec.state_layout() == 2).then_some(state.metrics),
        };
        let bytes = serde_json::to_vec(&control).map_err(mismatch)?;
        if owned::add(bytes.capacity(), 256)? > lease.size() {
            return Err(mismatch("control exceeded prepaid bound"));
        }
        Ok(StateSegment::new_controlled(bytes, &mut || check())?.with_owner(Arc::new(lease)))
    }
    pub(super) fn restore_capture(&mut self, snapshot: &OperatorStateSnapshot) -> Result<()> {
        self.restore_capture_checked(snapshot, &|| Ok(()))
    }
    pub(super) fn restore_capture_checked(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        self.restore_with_metrics(snapshot, check, None)
    }
    pub(super) fn restore_with_context(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        context: &crate::StreamOperatorContext<'_>,
    ) -> Result<()> {
        self.restore_with_metrics(snapshot, &|| context.check_cancelled(), Some(context))
    }
    fn restore_with_metrics(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        check: &dyn Fn() -> Result<()>,
        context: Option<&crate::StreamOperatorContext<'_>>,
    ) -> Result<()> {
        check()?;
        let candidate = self.prepare_restore(snapshot, check)?;
        let staged = match (candidate.control.late_metrics, context) {
            (Some(totals), Some(context)) => Some(context.prepare_restored_window_metrics(totals)?),
            _ => None,
        };
        check()?;
        self.install_restore(candidate);
        if let Some(staged) = staged {
            staged.commit();
        }
        Ok(())
    }
    fn prepare_restore(
        &mut self,
        snapshot: &OperatorStateSnapshot,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<RestoreCandidate> {
        let segment = validate_snapshot(snapshot, self.spec.state_layout(), self.state_kind())?;
        self.ensure_stream()?;
        let pool: Arc<dyn MemoryPool> = self.pool.clone();
        let (control, scratch) = self.read_control(segment, &pool)?;
        let (data, meta) = history_segments(snapshot, &control)?;
        let owned = self.decode_history(data, meta, &control, &pool, check)?;
        let capture = copy_capture(snapshot, &pool, check)?;
        let (history, history_lease) = restored_history(owned, control.closed, &pool)?;
        Ok(RestoreCandidate {
            control,
            history,
            capture,
            history_lease,
            _scratch: scratch,
        })
    }
    fn read_control(
        &self,
        segment: &StateSegment,
        pool: &Arc<dyn MemoryPool>,
    ) -> Result<(
        Control,
        datafusion::execution::memory_pool::MemoryReservation,
    )> {
        let bytes = owned::add(
            self.descriptor_bound()?,
            owned::mul(segment.bytes().len(), 32)?,
        )?;
        let scratch = owned::reserve(pool, bytes, "restore control/identity")?;
        let control: Control = serde_json::from_slice(segment.bytes()).map_err(mismatch)?;
        self.validate_control(&control)?;
        Ok((control, scratch))
    }
    fn install_restore(&mut self, candidate: RestoreCandidate) {
        let state = self.stream.as_mut().unwrap();
        state.history = candidate.history;
        state.history_lease = candidate.history_lease;
        state.accepted = candidate.control.accepted_rows;
        // The checkpoint contains no arrival-order proof.
        state.sequence_frontier = SequenceFrontier::Disabled;
        state.closed = candidate.control.closed;
        state.watermark = candidate.control.last_watermark;
        state.capture = Some(candidate.capture);
        state.metrics = candidate.control.late_metrics.unwrap_or_default();
    }
    fn decode_history(
        &self,
        data: &StateSegment,
        meta: &StateSegment,
        control: &Control,
        pool: &Arc<dyn MemoryPool>,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<owned::OwnedBatch> {
        check()?;
        HISTORY.validate_ipc(data.bytes(), control.retained_rows, self.columns.len())?;
        let _decode = decode_lease(data, control, pool, self.columns.len())?;
        let (raw, _metadata) =
            decode_raw(data, meta, self.input[0].schema().unwrap(), pool, check)?;
        if raw.num_rows() != control.retained_rows {
            return Err(mismatch("history row count mismatch"));
        }
        let history = owned::normalize(&raw, &self.columns, pool, None, check)?;
        self.validate_sequence(&history, pool, check)?;
        Ok(history)
    }
    fn validate_control(&self, control: &Control) -> Result<()> {
        validate_header(control, self.spec.state_layout(), self.state_kind())?;
        self.validate_identity(control)?;
        validate_cut(control)?;
        self.validate_metrics(control)
    }
    fn validate_identity(&self, control: &Control) -> Result<()> {
        if control.analytic != self.analytic
            || control.spec != self.spec
            || control.columns != self.columns
            || control.by != self.by
            || control.fetch != self.fetch
            || control.identity != self.identity()?
        {
            return Err(mismatch("configuration/schema/engine identity mismatch"));
        }
        Ok(())
    }
    fn validate_metrics(&self, control: &Control) -> Result<()> {
        match (self.spec.state_layout(), control.late_metrics) {
            (1, None) => Ok(()),
            (2, Some(metrics)) => {
                HISTORY.validate_metrics(metrics, control.closed)?;
                validate_metric_cut(control, metrics)
            }
            _ => Err(mismatch("late policy/metrics layout mismatch")),
        }
    }
}

fn restored_history(
    owned: owned::OwnedBatch,
    closed: bool,
    pool: &Arc<dyn MemoryPool>,
) -> Result<(
    Vec<Arc<owned::OwnedBatch>>,
    Option<datafusion::execution::memory_pool::MemoryReservation>,
)> {
    if closed {
        return Ok((vec![], None));
    }
    let lease = owned::reserve(pool, 64, "restored history container")?;
    Ok((vec![Arc::new(owned)], Some(lease)))
}

struct RestoreCandidate {
    control: Control,
    history: Vec<Arc<owned::OwnedBatch>>,
    capture: OperatorStateSnapshot,
    history_lease: Option<datafusion::execution::memory_pool::MemoryReservation>,
    _scratch: datafusion::execution::memory_pool::MemoryReservation,
}
fn segment<'a>(snapshot: &'a OperatorStateSnapshot, name: &str) -> Result<&'a StateSegment> {
    snapshot
        .segments
        .get(name)
        .ok_or_else(|| mismatch(format!("missing {name} segment")))
}
fn encode_data(
    batch: &Batch,
    pool: &Arc<dyn MemoryPool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<Arc<ipc::SqlInputSegment>> {
    ipc::encode(batch, owned::reserve(pool, 0, "checkpoint IPC")?, check)
}
fn encode_metadata(
    batch: &Batch,
    pool: &Arc<dyn MemoryPool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<Arc<metadata::SqlMetadata>> {
    let lease = metadata::reserve_with(
        batch.metadata(),
        "bounded_order checkpoint metadata",
        owned::reserve(pool, 0, "checkpoint metadata")?,
    )?;
    metadata::encode(batch.metadata(), lease, check)
}
fn validate_snapshot<'a>(
    snapshot: &'a OperatorStateSnapshot,
    layout: u32,
    kind: &str,
) -> Result<&'a StateSegment> {
    let control = segment(snapshot, "control")?;
    if snapshot.segments.len() != 3 || snapshot.inline_metadata != inline(control, layout, kind) {
        return Err(mismatch(
            "policy/state/layout/accounting/control identity mismatch",
        ));
    }
    Ok(control)
}
fn history_segments<'a>(
    snapshot: &'a OperatorStateSnapshot,
    control: &Control,
) -> Result<(&'a StateSegment, &'a StateSegment)> {
    let data = segment(snapshot, "data")?;
    let meta = segment(snapshot, "metadata")?;
    if data.sha256() != control.data_sha256 || meta.sha256() != control.metadata_sha256 {
        return Err(mismatch("segment digest mismatch"));
    }
    Ok((data, meta))
}
fn copy_capture(
    snapshot: &OperatorStateSnapshot,
    pool: &Arc<dyn MemoryPool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<OperatorStateSnapshot> {
    let bytes = capture_bound(snapshot)?;
    let lease = Arc::new(owned::reserve(pool, bytes, "restored live captures")?);
    let segments = snapshot
        .segments
        .iter()
        .map(|(name, segment)| {
            check()?;
            let copy = StateSegment::new_controlled(segment.bytes().to_vec(), &mut || check())?
                .with_owner(lease.clone());
            if copy.sha256() != segment.sha256() {
                return Err(mismatch("copied capture digest mismatch"));
            }
            Ok((name.clone(), copy))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    Ok(OperatorStateSnapshot {
        inline_metadata: snapshot.inline_metadata.clone(),
        segments,
    })
}
fn capture_bound(snapshot: &OperatorStateSnapshot) -> Result<usize> {
    snapshot.segments.values().try_fold(4096, |n, s| {
        owned::add(
            n,
            owned::add(
                s.retained_buffer_bytes()
                    .ok_or_else(|| mismatch("capture capacity overflow"))?,
                256,
            )?,
        )
    })
}
fn decode_lease(
    data: &StateSegment,
    control: &Control,
    pool: &Arc<dyn MemoryPool>,
    columns: usize,
) -> Result<datafusion::execution::memory_pool::MemoryReservation> {
    let bytes = owned::add(
        owned::mul(data.bytes().len(), 32)?,
        owned::mul(control.retained_rows, owned::mul(columns, 256)?)?,
    )?;
    owned::reserve(pool, bytes, "restore IPC decode")
}
fn decode_raw(
    data: &StateSegment,
    meta: &StateSegment,
    schema: &datafusion::arrow::datatypes::SchemaRef,
    pool: &Arc<dyn MemoryPool>,
    check: &dyn Fn() -> Result<()>,
) -> Result<(Batch, Arc<metadata::SqlMetadata>)> {
    let reader = FileReader::try_new(Cursor::new(data.bytes()), None).map_err(mismatch)?;
    if reader.schema() != *schema {
        return Err(mismatch("history schema mismatch"));
    }
    let mut records = reader
        .map(|r| {
            check()?;
            r.map_err(mismatch)
        })
        .collect::<Result<Vec<_>>>()?;
    if records.is_empty() {
        records.push(RecordBatch::new_empty(schema.clone()));
    }
    let (metadata, lease) = decode_metadata(meta, pool)?;
    Ok((Batch::table(records, metadata)?, lease))
}
fn decode_metadata(
    meta: &StateSegment,
    pool: &Arc<dyn MemoryPool>,
) -> Result<(crate::BatchMetadata, Arc<metadata::SqlMetadata>)> {
    metadata::decode_with(
        meta,
        "bounded_order restore metadata",
        owned::reserve(pool, 0, "restore metadata")?,
    )
}
fn validate_header(c: &Control, layout: u32, kind: &str) -> Result<()> {
    if c.state_kind != kind
        || c.state_layout != layout
        || c.accounting_version != 1
        || c.ingress_policy != "copy_visible_v2"
    {
        return Err(mismatch("configuration/policy/layout/accounting mismatch"));
    }
    Ok(())
}
fn validate_cut(c: &Control) -> Result<()> {
    validate_window_cut(c)?;
    let expected = if c.closed { 0 } else { c.accepted_rows };
    if c.accepted_rows as u64 > c.spec.state_budget().max_rows()
        || c.output_sequence != u64::from(c.closed)
        || c.retained_rows != expected
    {
        return Err(mismatch("accepted/retained/closed/sequence mismatch"));
    }
    Ok(())
}
fn validate_window_cut(c: &Control) -> Result<()> {
    if let super::SortHistory::ClosedWindow { end_micros, .. } = c.spec.history()
        && !c.closed
        && c.last_watermark
            .is_some_and(|w| w.as_micros() >= *end_micros)
    {
        return Err(mismatch("open window has a closing watermark"));
    }
    Ok(())
}
fn validate_metric_cut(c: &Control, m: crate::operator::stream::LateMetricDelta) -> Result<()> {
    if m.late_rows == 0 {
        return Ok(());
    }
    let super::SortHistory::ClosedWindow {
        start_micros,
        end_micros,
        ..
    } = c.spec.history()
    else {
        return Err(mismatch("late totals without window"));
    };
    let w = c
        .last_watermark
        .filter(|w| w.as_micros() >= *end_micros)
        .ok_or_else(|| mismatch("late totals without closing watermark"))?;
    let maximum =
        u64::try_from(i128::from(w.as_micros()) - i128::from(*start_micros)).map_err(mismatch)?;
    if m.max_lateness_micros.is_some_and(|n| n > maximum) {
        return Err(mismatch("late total exceeds time domain"));
    }
    Ok(())
}
