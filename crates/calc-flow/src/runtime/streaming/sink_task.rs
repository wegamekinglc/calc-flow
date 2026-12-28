use std::{
    cell::Cell,
    collections::BTreeMap,
    future::Future,
    io::{self, Write},
    panic::{self, AssertUnwindSafe},
    sync::{Arc, Once},
    time::Duration,
};

use futures::FutureExt;
use parking_lot::Mutex;
use tokio::sync::{mpsc, watch};

use super::{
    EdgeReceiver, EnvelopeCost, StreamMessage, StreamMessageKind,
    channel::TryRecvOutcome,
    context::{StreamTaskContext, wait_for_task_gate},
    failure::panic_message,
    job::ValidatedOrdinarySink,
    metrics::SinkMetricsHandle,
    supervisor::{TaskFailureSignal, TaskId, TaskSupervisor},
};
use crate::{
    CalcFlowError, CancellationToken, Epoch, JsonMap, Result, SinkDeliveryManifest,
    SinkManifestEntry, canonical_json,
};

const MAX_SINK_PRECOMMIT_BYTES: usize = 64 * 1024;
const SINK_CLOSE_TIMEOUT: Duration = Duration::from_secs(5);
const SINK_RECOVERY_TIMEOUT: Duration = Duration::from_mins(10);

#[derive(Clone, Copy)]
enum LifecycleWaitError {
    Cancelled,
    TimedOut,
}

async fn await_lifecycle<F: Future>(
    future: F,
    timeout: Duration,
    cancellation: Option<&CancellationToken>,
) -> std::result::Result<F::Output, LifecycleWaitError> {
    if let Some(cancellation) = cancellation {
        tokio::select! {
            biased;
            () = cancellation.cancelled() => Err(LifecycleWaitError::Cancelled),
            result = tokio::time::timeout(timeout, future) =>
                result.map_err(|_| LifecycleWaitError::TimedOut),
        }
    } else {
        tokio::time::timeout(timeout, future)
            .await
            .map_err(|_| LifecycleWaitError::TimedOut)
    }
}

async fn await_checkpoint_command(
    commands: &mut mpsc::Receiver<SinkCheckpointCommand>,
    timeout: Duration,
    cancellation: &CancellationToken,
) -> std::result::Result<Option<SinkCheckpointCommand>, LifecycleWaitError> {
    tokio::select! {
        biased;
        command = commands.recv() => Ok(command),
        () = cancellation.cancelled() => Err(LifecycleWaitError::Cancelled),
        () = tokio::time::sleep(timeout) => Err(LifecycleWaitError::TimedOut),
    }
}

async fn await_prepared_checkpoint_command(
    commands: &mut mpsc::Receiver<SinkCheckpointCommand>,
    timeout: Duration,
) -> Option<SinkCheckpointCommand> {
    tokio::time::timeout(timeout, commands.recv())
        .await
        .ok()
        .flatten()
}

fn lifecycle_error(phase: &str, reason: LifecycleWaitError, job_id: u64) -> CalcFlowError {
    match reason {
        LifecycleWaitError::Cancelled => CalcFlowError::Cancelled {
            run_id: job_id.to_string(),
        },
        LifecycleWaitError::TimedOut => CalcFlowError::Internal {
            message: format!("sink {phase} timed out"),
        },
    }
}

thread_local! {
    static REDACT_SENSITIVE_SINK_PANIC: Cell<bool> = const { Cell::new(false) };
}

static INSTALL_SENSITIVE_SINK_PANIC_HOOK: Once = Once::new();

fn install_sensitive_sink_panic_hook() {
    // Keep one permanent delegating hook. Swapping a process-global hook around
    // each connector call would suppress unrelated panics on concurrent tasks.
    INSTALL_SENSITIVE_SINK_PANIC_HOOK.call_once(|| {
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |panic| {
            let redact = REDACT_SENSITIVE_SINK_PANIC
                .try_with(Cell::get)
                .unwrap_or(false);
            if redact {
                write_redacted_sensitive_sink_panic(panic);
            } else {
                previous(panic);
            }
        }));
    });
}

fn write_redacted_sensitive_sink_panic(panic: &panic::PanicHookInfo<'_>) {
    let mut stderr = io::stderr().lock();
    if let Some(location) = panic.location() {
        let _ = writeln!(
            stderr,
            "transactional sink panicked at {}:{}:{} (payload redacted)",
            location.file(),
            location.line(),
            location.column()
        );
    } else {
        let _ = writeln!(
            stderr,
            "transactional sink panicked at an unknown location (payload redacted)"
        );
    }
}

struct SensitiveSinkPanicGuard {
    previous: bool,
}

impl SensitiveSinkPanicGuard {
    fn enter() -> Self {
        let previous = REDACT_SENSITIVE_SINK_PANIC.with(|redact| redact.replace(true));
        Self { previous }
    }
}

impl Drop for SensitiveSinkPanicGuard {
    fn drop(&mut self) {
        REDACT_SENSITIVE_SINK_PANIC.with(|redact| redact.set(self.previous));
    }
}

async fn catch_sensitive_sink_unwind<F>(future: F) -> std::thread::Result<F::Output>
where
    F: Future,
{
    install_sensitive_sink_panic_hook();
    let future = AssertUnwindSafe(future).catch_unwind();
    futures::pin_mut!(future);
    futures::future::poll_fn(|context| {
        // Tokio may move the future between worker threads, so scope each poll
        // instead of relying on a task-wide thread-local value.
        let _guard = SensitiveSinkPanicGuard::enter();
        future.as_mut().poll(context)
    })
    .await
}

pub(crate) struct SinkCheckpointAck {
    pub(crate) output_id: String,
    pub(crate) epoch: Epoch,
    pub(crate) sinks: BTreeMap<String, SinkManifestEntry>,
    pub(crate) captured_segments: BTreeMap<String, BTreeMap<String, Vec<u8>>>,
    pub(crate) reservations: Vec<crate::state::v4::V4CaptureReservation>,
}

struct PreparedSinkCheckpoint {
    entries: BTreeMap<String, SinkManifestEntry>,
    captured_segments: BTreeMap<String, BTreeMap<String, Vec<u8>>>,
    reservations: Vec<crate::state::v4::V4CaptureReservation>,
}

impl PreparedSinkCheckpoint {
    fn empty() -> Self {
        Self {
            entries: BTreeMap::new(),
            captured_segments: BTreeMap::new(),
            reservations: Vec::new(),
        }
    }
}

fn prepared_checkpoint_ack(
    output_id: &str,
    epoch: Epoch,
    prepared: &mut PreparedSinkCheckpoint,
) -> SinkCheckpointAck {
    SinkCheckpointAck {
        output_id: output_id.into(),
        epoch,
        sinks: prepared.entries.clone(),
        captured_segments: std::mem::take(&mut prepared.captured_segments),
        reservations: prepared.reservations.clone(),
    }
}

pub(crate) struct SinkFinalizeAck {
    pub(crate) output_id: String,
    pub(crate) epoch: Epoch,
}

pub(crate) enum SinkCheckpointCommand {
    ManifestDurable(Epoch),
    Preserve(Epoch),
    Terminal(Epoch),
    TerminalManifestDurable(Epoch),
    Abort(Epoch),
}

pub(crate) struct SinkCheckpointPort {
    pub(crate) initial_epoch: Epoch,
    pub(crate) acks: mpsc::Sender<SinkCheckpointAck>,
    pub(crate) commands: mpsc::Receiver<SinkCheckpointCommand>,
    pub(crate) finalizations: mpsc::Sender<SinkFinalizeAck>,
    pub(crate) terminal_ready: Option<mpsc::Sender<String>>,
    pub(crate) transaction: Option<Arc<crate::state::ManifestTransaction>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SinkFailurePhase {
    Write,
    Checkpoint,
    Close,
}

#[derive(Debug)]
pub(crate) struct SinkTaskFailure {
    pub(crate) output_id: String,
    pub(crate) sink_id: String,
    pub(crate) phase: SinkFailurePhase,
    pub(crate) error: CalcFlowError,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct SinkProgressSnapshot {
    pub(crate) delivered_batches: u64,
    pub(crate) delivered_rows: u64,
    pub(crate) delivered_bytes: u64,
    pub(crate) ended: bool,
}

#[derive(Default)]
struct SinkProgressState {
    snapshot: SinkProgressSnapshot,
    failures: Vec<SinkTaskFailure>,
}

#[derive(Clone, Default)]
pub(crate) struct SinkProgress(Arc<Mutex<SinkProgressState>>);

impl SinkProgress {
    pub(crate) fn snapshot(&self) -> SinkProgressSnapshot {
        self.0.lock().snapshot.clone()
    }

    pub(crate) fn take_failures(&self) -> Vec<SinkTaskFailure> {
        std::mem::take(&mut self.0.lock().failures)
    }

    pub(crate) fn checkpoint_failure_sink_id(&self) -> Option<String> {
        self.0
            .lock()
            .failures
            .iter()
            .find(|failure| failure.phase == SinkFailurePhase::Checkpoint)
            .map(|failure| failure.sink_id.clone())
    }

    fn record_delivery(&self, rows: usize, bytes: usize) -> Result<()> {
        let mut state = self.0.lock();
        let (batches, rows, bytes) = next_delivery_totals(&state.snapshot, rows, bytes)?;
        state.snapshot.delivered_batches = batches;
        state.snapshot.delivered_rows = rows;
        state.snapshot.delivered_bytes = bytes;
        Ok(())
    }

    fn record_failure(&self, failure: SinkTaskFailure) {
        self.0.lock().failures.push(failure);
    }

    fn mark_ended(&self) {
        self.0.lock().snapshot.ended = true;
    }
}

fn next_delivery_totals(
    snapshot: &SinkProgressSnapshot,
    rows: usize,
    bytes: usize,
) -> Result<(u64, u64, u64)> {
    let rows = delivery_increment(rows, "delivered_rows")?;
    let bytes = delivery_increment(bytes, "delivered_bytes")?;
    Ok((
        next_delivery_counter(snapshot.delivered_batches, 1, "delivered_batches")?,
        next_delivery_counter(snapshot.delivered_rows, rows, "delivered_rows")?,
        next_delivery_counter(snapshot.delivered_bytes, bytes, "delivered_bytes")?,
    ))
}

fn delivery_increment(value: usize, counter: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| counter_overflow(counter))
}

fn next_delivery_counter(current: u64, increment: u64, counter: &str) -> Result<u64> {
    current
        .checked_add(increment)
        .ok_or_else(|| counter_overflow(counter))
}

fn counter_overflow(counter: &str) -> CalcFlowError {
    CalcFlowError::Internal {
        message: format!("sink {counter} counter overflowed"),
    }
}

#[derive(Default)]
pub(super) struct SinkEpochOwner {
    abortable_epoch: Option<Epoch>,
}

#[cfg(test)]
pub(super) type SinkCommitFaultHook = Arc<dyn Fn() -> Result<()> + Send + Sync>;

impl SinkEpochOwner {
    fn begin(&mut self, epoch: Epoch) {
        self.abortable_epoch = Some(epoch);
    }

    fn preserve(&mut self, epoch: Epoch) {
        self.settle(epoch);
    }

    fn settle(&mut self, epoch: Epoch) {
        if self.abortable_epoch == Some(epoch) {
            self.abortable_epoch = None;
        }
    }

    const fn abortable_epoch(&self) -> Option<Epoch> {
        self.abortable_epoch
    }
}

pub(crate) struct SinkTaskInputs {
    pub(crate) output_id: String,
    pub(crate) pipeline_name: Option<String>,
    pub(crate) sinks: Vec<ValidatedOrdinarySink>,
    pub(crate) sink_metrics: Vec<SinkMetricsHandle>,
    pub(crate) input: EdgeReceiver,
    pub(crate) context: StreamTaskContext,
    pub(crate) progress: SinkProgress,
    pub(crate) data_gate: watch::Receiver<bool>,
    pub(crate) launch_cancel: CancellationToken,
    pub(crate) lifecycle_timeout: Duration,
    pub(crate) checkpoint: Option<SinkCheckpointPort>,
    pub(super) epoch_owner: SinkEpochOwner,
    #[cfg(test)]
    pub(super) sink_commit_fault: Option<SinkCommitFaultHook>,
}

pub(crate) fn spawn_sink_task(supervisor: &mut TaskSupervisor, inputs: SinkTaskInputs) -> TaskId {
    assert_eq!(
        inputs.sinks.len(),
        inputs.sink_metrics.len(),
        "sink task must supply one metrics handle per sink"
    );
    let task_name = format!("sink:{}", inputs.output_id);
    supervisor.spawn_with_failure_signal(task_name, move |failure_signal| async move {
        run_sink_task(inputs, failure_signal).await
    })
}

async fn run_sink_task(
    mut inputs: SinkTaskInputs,
    failure_signal: TaskFailureSignal,
) -> Result<()> {
    let closed_message = format!(
        "sink {:?} data gate closed before release",
        inputs.output_id
    );
    if !wait_for_task_gate(
        &mut inputs.data_gate,
        &inputs.launch_cancel,
        inputs.context.job().cancellation(),
        &closed_message,
    )
    .await?
    {
        let close_failed = close_all(&mut inputs, &failure_signal).await;
        return if close_failed {
            failure_signal.cancel_siblings();
            Err(task_failed(&inputs.output_id))
        } else {
            Ok(())
        };
    }
    if let Some(epoch) = inputs
        .checkpoint
        .as_ref()
        .map(|checkpoint| checkpoint.initial_epoch)
    {
        inputs.epoch_owner.begin(epoch);
    }
    if let Err((sink_id, error)) =
        begin_checkpoint_epoch(&mut inputs, failure_signal.task_id()).await
    {
        record_sink_failure(&inputs, sink_id, SinkFailurePhase::Checkpoint, error);
        if let Some(epoch) = inputs
            .checkpoint
            .as_ref()
            .map(|checkpoint| checkpoint.initial_epoch)
            && let Err(abort_error) = abort_and_settle(
                &mut inputs,
                epoch,
                &PreparedSinkCheckpoint::empty(),
                failure_signal.task_id(),
            )
            .await
        {
            record_sink_failure(
                &inputs,
                inputs.output_id.clone(),
                SinkFailurePhase::Checkpoint,
                abort_error,
            );
        }
        failure_signal.cancel_siblings();
        let _ = close_all(&mut inputs, &failure_signal).await;
        return Err(task_failed(&inputs.output_id));
    }
    let mut failed = run_sink_loop(&mut inputs, &failure_signal).await;
    if let Some(epoch) = inputs.epoch_owner.abortable_epoch()
        && let Err(abort_error) = abort_and_settle(
            &mut inputs,
            epoch,
            &PreparedSinkCheckpoint::empty(),
            failure_signal.task_id(),
        )
        .await
    {
        record_sink_failure(
            &inputs,
            inputs.output_id.clone(),
            SinkFailurePhase::Checkpoint,
            abort_error,
        );
        failed = true;
    }
    let close_failed = close_all(&mut inputs, &failure_signal).await;
    if failed || close_failed {
        failure_signal.cancel_siblings();
        Err(task_failed(&inputs.output_id))
    } else {
        Ok(())
    }
}

fn task_failed(output_id: &str) -> CalcFlowError {
    CalcFlowError::Internal {
        message: format!(
            "ordinary sink task {output_id:?} failed; inspect its private failure records"
        ),
    }
}

async fn run_sink_loop(inputs: &mut SinkTaskInputs, failure_signal: &TaskFailureSignal) -> bool {
    loop {
        match next_sink_step(inputs, failure_signal.task_id()).await {
            SinkLoopStep::Continue => {}
            SinkLoopStep::Complete | SinkLoopStep::Cancelled => return false,
            SinkLoopStep::Failed { sink_id, error } => {
                record_sink_failure(inputs, sink_id, SinkFailurePhase::Write, error);
                failure_signal.cancel_siblings();
                return true;
            }
            SinkLoopStep::CheckpointFailed { sink_id, error } => {
                record_sink_failure(inputs, sink_id, SinkFailurePhase::Checkpoint, error);
                failure_signal.cancel_siblings();
                return true;
            }
        }
    }
}

enum SinkLoopStep {
    Continue,
    Complete,
    Cancelled,
    Failed {
        sink_id: String,
        error: CalcFlowError,
    },
    CheckpointFailed {
        sink_id: String,
        error: CalcFlowError,
    },
}

async fn next_sink_step(inputs: &mut SinkTaskInputs, task_id: TaskId) -> SinkLoopStep {
    match receive_sink_message(inputs).await {
        Ok(Some(message)) => process_sink_message(inputs, message, task_id).await,
        Ok(None) => SinkLoopStep::Cancelled,
        Err(error) => SinkLoopStep::Failed {
            sink_id: inputs.output_id.clone(),
            error,
        },
    }
}

async fn receive_sink_message(inputs: &mut SinkTaskInputs) -> Result<Option<StreamMessage>> {
    let cancellation = inputs.context.job().cancellation();
    if cancellation.is_cancelled() {
        return Ok(None);
    }
    let received = match inputs.input.try_recv_nonblocking()? {
        TryRecvOutcome::Message(message) => Some(message),
        TryRecvOutcome::Closed => None,
        TryRecvOutcome::Empty => tokio::select! {
            biased;
            () = cancellation.cancelled() => return Ok(None),
            result = inputs.input.recv() => result?,
        },
    };
    match received {
        Some(message) => Ok(Some(message)),
        None if cancellation.is_cancelled() => Ok(None),
        None => Err(CalcFlowError::EdgeClosed {
            edge: inputs.input.edge().into(),
        }),
    }
}

async fn process_sink_message(
    inputs: &mut SinkTaskInputs,
    message: StreamMessage,
    task_id: TaskId,
) -> SinkLoopStep {
    match message.kind() {
        StreamMessageKind::Data => deliver_data(inputs, &message, task_id).await,
        StreamMessageKind::Watermark | StreamMessageKind::Idle => SinkLoopStep::Continue,
        StreamMessageKind::EndOfInput => {
            inputs.progress.mark_ended();
            process_terminal_checkpoint(inputs, task_id).await
        }
        StreamMessageKind::Barrier => process_checkpoint_barrier(inputs, &message, task_id).await,
    }
}

async fn deliver_data(
    inputs: &mut SinkTaskInputs,
    message: &StreamMessage,
    task_id: TaskId,
) -> SinkLoopStep {
    let batch = message.as_data().expect("data kind always has a batch");
    let cost = match EnvelopeCost::of_message(message) {
        Ok(cost) => cost,
        Err(error) => {
            return SinkLoopStep::Failed {
                sink_id: inputs.output_id.clone(),
                error,
            };
        }
    };
    for (sink, metrics) in inputs.sinks.iter_mut().zip(&inputs.sink_metrics) {
        match write_sink(
            sink,
            batch,
            cost,
            metrics,
            inputs.context.job().cancellation(),
            task_id,
        )
        .await
        {
            Ok(true) => {}
            Ok(false) => return SinkLoopStep::Cancelled,
            Err(error) => {
                return SinkLoopStep::Failed {
                    sink_id: sink.sink_id.to_string(),
                    error,
                };
            }
        }
    }
    match inputs.progress.record_delivery(cost.rows(), cost.bytes()) {
        Ok(()) => SinkLoopStep::Continue,
        Err(error) => SinkLoopStep::Failed {
            sink_id: inputs.output_id.clone(),
            error,
        },
    }
}

async fn write_sink(
    sink: &mut ValidatedOrdinarySink,
    batch: &crate::Batch,
    cost: EnvelopeCost,
    metrics: &SinkMetricsHandle,
    cancellation: &CancellationToken,
    task_id: TaskId,
) -> Result<bool> {
    let timer = metrics.timer();
    let result = tokio::select! {
        biased;
        () = cancellation.cancelled() => return Ok(false),
        result = AssertUnwindSafe(sink.binding.write(batch)).catch_unwind() => result,
    };
    match result {
        Ok(result) => result?,
        Err(payload) => {
            return Err(CalcFlowError::TaskPanicked {
                task_id: task_id.as_u64(),
                message: panic_message(payload.as_ref()),
            });
        }
    }
    metrics.record_delivery(cost, &timer)?;
    Ok(true)
}

fn record_sink_failure(
    inputs: &SinkTaskInputs,
    sink_id: String,
    phase: SinkFailurePhase,
    error: CalcFlowError,
) {
    inputs.progress.record_failure(SinkTaskFailure {
        output_id: inputs.output_id.clone(),
        sink_id,
        phase,
        error,
    });
}

async fn begin_checkpoint_epoch(
    inputs: &mut SinkTaskInputs,
    task_id: TaskId,
) -> std::result::Result<(), (String, CalcFlowError)> {
    let Some(checkpoint) = &inputs.checkpoint else {
        return Ok(());
    };
    let epoch = checkpoint.initial_epoch;
    let cancellation = inputs.context.job().cancellation().clone();
    let job_id = inputs.context.job().job_id();
    for sink in &mut inputs.sinks {
        if sink.binding.is_ordinary() {
            continue;
        }
        let result = await_lifecycle(
            AssertUnwindSafe(sink.binding.begin_epoch(epoch)).catch_unwind(),
            inputs.lifecycle_timeout,
            Some(&cancellation),
        )
        .await;
        match result {
            Ok(Ok(Ok(()))) => {}
            Ok(Ok(Err(error))) => return Err((sink.sink_id.to_string(), error)),
            Ok(Err(payload)) => {
                return Err((
                    sink.sink_id.to_string(),
                    CalcFlowError::TaskPanicked {
                        task_id: task_id.as_u64(),
                        message: panic_message(payload.as_ref()),
                    },
                ));
            }
            Err(reason) => {
                return Err((
                    sink.sink_id.to_string(),
                    lifecycle_error("begin_epoch", reason, job_id),
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn is_ordinary_sink_output(sinks: &[ValidatedOrdinarySink]) -> bool {
    sinks.iter().all(|sink| sink.binding.is_ordinary())
}

async fn process_checkpoint_barrier(
    inputs: &mut SinkTaskInputs,
    message: &StreamMessage,
    task_id: TaskId,
) -> SinkLoopStep {
    let Some(expected_epoch) = inputs
        .checkpoint
        .as_ref()
        .map(|checkpoint| checkpoint.initial_epoch)
    else {
        return SinkLoopStep::CheckpointFailed {
            sink_id: inputs.output_id.clone(),
            error: CalcFlowError::InvalidArgument {
                field: format!("sinks.{}", inputs.output_id),
                message: "barrier delivery is unavailable before M5".into(),
            },
        };
    };
    let epoch = message
        .as_barrier()
        .expect("barrier kind always carries an epoch");
    if epoch != expected_epoch {
        return SinkLoopStep::CheckpointFailed {
            sink_id: inputs.output_id.clone(),
            error: CalcFlowError::CheckpointMismatch {
                message: format!(
                    "sink output {:?} expected epoch {} but received {}",
                    inputs.output_id,
                    expected_epoch.as_u64(),
                    epoch.as_u64()
                ),
            },
        };
    }
    let mut prepared = match pre_commit_all(inputs, epoch, task_id).await {
        Ok(prepared) => prepared,
        Err((sink_id, error, prepared)) => {
            if let Err(error) = abort_and_settle(inputs, epoch, &prepared, task_id).await {
                return SinkLoopStep::CheckpointFailed { sink_id, error };
            }
            return if matches!(&error, CalcFlowError::Cancelled { .. })
                && inputs.context.job().cancellation().is_cancelled()
            {
                SinkLoopStep::Cancelled
            } else {
                SinkLoopStep::CheckpointFailed { sink_id, error }
            };
        }
    };
    let ack = prepared_checkpoint_ack(&inputs.output_id, epoch, &mut prepared);
    let checkpoint = inputs
        .checkpoint
        .as_mut()
        .expect("checkpoint-enabled sink retains its port");
    let cancellation = inputs.context.job().cancellation().clone();
    let sent = await_lifecycle(
        checkpoint.acks.send(ack),
        inputs.lifecycle_timeout,
        Some(&cancellation),
    )
    .await;
    if !matches!(sent, Ok(Ok(()))) {
        if let Err(error) = abort_and_settle(inputs, epoch, &prepared, task_id).await {
            return SinkLoopStep::CheckpointFailed {
                sink_id: inputs.output_id.clone(),
                error,
            };
        }
        return checkpoint_send_failure(inputs, "ack", &sent);
    }
    if is_ordinary_sink_output(&inputs.sinks) {
        // Ordinary outputs have no prepared connector work. The coordinator
        // settles this barrier after publication while the sink keeps draining.
        return begin_next_checkpoint(inputs, epoch, task_id).await;
    }
    // Once the acknowledgement is sent, only the coordinator can establish
    // whether this prepared transaction is abortable or must be preserved.
    // Cancellation must not close the command channel before that decision.
    let command =
        await_prepared_checkpoint_command(&mut checkpoint.commands, inputs.lifecycle_timeout).await;
    apply_checkpoint_command(inputs, epoch, &prepared, command, task_id, false).await
}

#[allow(
    clippy::too_many_lines,
    reason = "terminal checkpoint keeps ready, prepare, and durable command ordering in one lifecycle"
)]
async fn process_terminal_checkpoint(inputs: &mut SinkTaskInputs, task_id: TaskId) -> SinkLoopStep {
    let Some(ready) = inputs
        .checkpoint
        .as_ref()
        .and_then(|checkpoint| checkpoint.terminal_ready.clone())
    else {
        return SinkLoopStep::Complete;
    };
    let cancellation = inputs.context.job().cancellation().clone();
    let ready_sent = await_lifecycle(
        ready.send(inputs.output_id.clone()),
        inputs.lifecycle_timeout,
        Some(&cancellation),
    )
    .await;
    if !matches!(ready_sent, Ok(Ok(()))) {
        return checkpoint_send_failure(inputs, "terminal readiness", &ready_sent);
    }
    let command = {
        let checkpoint = inputs
            .checkpoint
            .as_mut()
            .expect("terminal sink retains its checkpoint port");
        await_checkpoint_command(
            &mut checkpoint.commands,
            inputs.lifecycle_timeout,
            &cancellation,
        )
        .await
    };
    let Some(SinkCheckpointCommand::Terminal(epoch)) = command.ok().flatten() else {
        if cancellation.is_cancelled() {
            return SinkLoopStep::Cancelled;
        }
        return SinkLoopStep::CheckpointFailed {
            sink_id: inputs.output_id.clone(),
            error: checkpoint_channel_closed(&inputs.output_id),
        };
    };
    if inputs
        .checkpoint
        .as_ref()
        .is_none_or(|checkpoint| checkpoint.initial_epoch != epoch)
    {
        return SinkLoopStep::CheckpointFailed {
            sink_id: inputs.output_id.clone(),
            error: CalcFlowError::CheckpointMismatch {
                message: format!(
                    "sink output {:?} received an unexpected terminal epoch {}",
                    inputs.output_id,
                    epoch.as_u64()
                ),
            },
        };
    }
    let mut prepared = match pre_commit_all(inputs, epoch, task_id).await {
        Ok(prepared) => prepared,
        Err((sink_id, error, prepared)) => {
            if let Err(error) = abort_and_settle(inputs, epoch, &prepared, task_id).await {
                return SinkLoopStep::CheckpointFailed { sink_id, error };
            }
            return if matches!(&error, CalcFlowError::Cancelled { .. })
                && inputs.context.job().cancellation().is_cancelled()
            {
                SinkLoopStep::Cancelled
            } else {
                SinkLoopStep::CheckpointFailed { sink_id, error }
            };
        }
    };
    let ack = prepared_checkpoint_ack(&inputs.output_id, epoch, &mut prepared);
    let sent = {
        let checkpoint = inputs
            .checkpoint
            .as_mut()
            .expect("terminal sink retains its checkpoint port");
        await_lifecycle(
            checkpoint.acks.send(ack),
            inputs.lifecycle_timeout,
            Some(&cancellation),
        )
        .await
    };
    if !matches!(sent, Ok(Ok(()))) {
        if let Err(error) = abort_and_settle(inputs, epoch, &prepared, task_id).await {
            return SinkLoopStep::CheckpointFailed {
                sink_id: inputs.output_id.clone(),
                error,
            };
        }
        return checkpoint_send_failure(inputs, "ack", &sent);
    }
    let command = {
        let checkpoint = inputs
            .checkpoint
            .as_mut()
            .expect("terminal sink retains its checkpoint port");
        await_prepared_checkpoint_command(&mut checkpoint.commands, inputs.lifecycle_timeout).await
    };
    apply_checkpoint_command(inputs, epoch, &prepared, command, task_id, true).await
}

fn checkpoint_send_failure<T>(
    inputs: &SinkTaskInputs,
    phase: &str,
    result: &std::result::Result<std::result::Result<(), T>, LifecycleWaitError>,
) -> SinkLoopStep {
    if matches!(result, Err(LifecycleWaitError::Cancelled)) {
        return SinkLoopStep::Cancelled;
    }
    SinkLoopStep::CheckpointFailed {
        sink_id: inputs.output_id.clone(),
        error: CalcFlowError::Internal {
            message: format!("sink {phase} delivery timed out or its channel closed"),
        },
    }
}

async fn apply_checkpoint_command(
    inputs: &mut SinkTaskInputs,
    epoch: Epoch,
    prepared: &PreparedSinkCheckpoint,
    command: Option<SinkCheckpointCommand>,
    task_id: TaskId,
    terminal: bool,
) -> SinkLoopStep {
    let Some(command) = command else {
        return unknown_checkpoint_command(inputs, epoch);
    };
    if sink_command_epoch(&command) != epoch {
        return fail_checkpoint_command(inputs, epoch, prepared, task_id).await;
    }
    match command {
        SinkCheckpointCommand::ManifestDurable(_) => {
            inputs.epoch_owner.preserve(epoch);
            finalize_if_terminal_mode(inputs, epoch, prepared, task_id, terminal, false).await
        }
        SinkCheckpointCommand::TerminalManifestDurable(_) => {
            inputs.epoch_owner.preserve(epoch);
            finalize_if_terminal_mode(inputs, epoch, prepared, task_id, terminal, true).await
        }
        SinkCheckpointCommand::Abort(_) => {
            if let Err(error) = abort_and_settle(inputs, epoch, prepared, task_id).await {
                return SinkLoopStep::CheckpointFailed {
                    sink_id: inputs.output_id.clone(),
                    error,
                };
            }
            if inputs.context.job().cancellation().is_cancelled() {
                SinkLoopStep::Cancelled
            } else {
                SinkLoopStep::CheckpointFailed {
                    sink_id: inputs.output_id.clone(),
                    error: CalcFlowError::Internal {
                        message: format!("checkpoint epoch {} was aborted", epoch.as_u64()),
                    },
                }
            }
        }
        SinkCheckpointCommand::Preserve(_) => {
            inputs.epoch_owner.preserve(epoch);
            preserve_checkpoint(terminal)
        }
        SinkCheckpointCommand::Terminal(_) => {
            fail_checkpoint_command(inputs, epoch, prepared, task_id).await
        }
    }
}

fn unknown_checkpoint_command(inputs: &mut SinkTaskInputs, epoch: Epoch) -> SinkLoopStep {
    inputs.epoch_owner.preserve(epoch);
    SinkLoopStep::CheckpointFailed {
        sink_id: inputs.output_id.clone(),
        error: CalcFlowError::RecoveryRequired {
            pipeline_name: inputs
                .pipeline_name
                .clone()
                .expect("prepared sink command requires a checkpoint pipeline identity"),
            message: format!(
                "prepared sink command for epoch {} was not received; resolve durable manifest status before resuming",
                epoch.as_u64()
            ),
        },
    }
}

async fn finalize_if_terminal_mode(
    inputs: &mut SinkTaskInputs,
    epoch: Epoch,
    prepared: &PreparedSinkCheckpoint,
    task_id: TaskId,
    terminal: bool,
    expected_terminal: bool,
) -> SinkLoopStep {
    if terminal == expected_terminal {
        finalize_checkpoint(inputs, epoch, prepared, task_id, terminal).await
    } else {
        fail_preserved_checkpoint_command(inputs, epoch)
    }
}

fn preserve_checkpoint(terminal: bool) -> SinkLoopStep {
    if terminal {
        SinkLoopStep::Complete
    } else {
        SinkLoopStep::Cancelled
    }
}

const fn sink_command_epoch(command: &SinkCheckpointCommand) -> Epoch {
    match command {
        SinkCheckpointCommand::ManifestDurable(epoch)
        | SinkCheckpointCommand::Preserve(epoch)
        | SinkCheckpointCommand::Terminal(epoch)
        | SinkCheckpointCommand::TerminalManifestDurable(epoch)
        | SinkCheckpointCommand::Abort(epoch) => *epoch,
    }
}

async fn fail_checkpoint_command(
    inputs: &mut SinkTaskInputs,
    epoch: Epoch,
    prepared: &PreparedSinkCheckpoint,
    task_id: TaskId,
) -> SinkLoopStep {
    if let Err(error) = abort_and_settle(inputs, epoch, prepared, task_id).await {
        return SinkLoopStep::CheckpointFailed {
            sink_id: inputs.output_id.clone(),
            error,
        };
    }
    SinkLoopStep::CheckpointFailed {
        sink_id: inputs.output_id.clone(),
        error: CalcFlowError::CheckpointMismatch {
            message: format!(
                "sink output {:?} received an out-of-phase command",
                inputs.output_id
            ),
        },
    }
}

fn fail_preserved_checkpoint_command(inputs: &SinkTaskInputs, epoch: Epoch) -> SinkLoopStep {
    SinkLoopStep::CheckpointFailed {
        sink_id: inputs.output_id.clone(),
        error: CalcFlowError::CheckpointMismatch {
            message: format!(
                "sink output {:?} received an out-of-phase durable command for epoch {}",
                inputs.output_id,
                epoch.as_u64()
            ),
        },
    }
}

async fn finalize_checkpoint(
    inputs: &mut SinkTaskInputs,
    epoch: Epoch,
    prepared: &PreparedSinkCheckpoint,
    task_id: TaskId,
    terminal: bool,
) -> SinkLoopStep {
    if let Err(step) = commit_checkpoint_sinks(inputs, epoch, prepared, task_id).await {
        return step;
    }
    if let Err(step) = send_checkpoint_finalization(inputs, epoch).await {
        return step;
    }
    if terminal {
        return SinkLoopStep::Complete;
    }
    if inputs.context.job().cancellation().is_cancelled() {
        return SinkLoopStep::Cancelled;
    }
    begin_next_checkpoint(inputs, epoch, task_id).await
}

async fn commit_checkpoint_sinks(
    inputs: &mut SinkTaskInputs,
    epoch: Epoch,
    prepared: &PreparedSinkCheckpoint,
    task_id: TaskId,
) -> std::result::Result<(), SinkLoopStep> {
    commit_all(inputs, epoch, prepared, task_id)
        .await
        .map_err(|(sink_id, error)| {
            if inputs.context.job().cancellation().is_cancelled()
                && matches!(&error, CalcFlowError::Cancelled { .. })
            {
                SinkLoopStep::Cancelled
            } else {
                SinkLoopStep::CheckpointFailed {
                    error: durable_commit_recovery_required(inputs, &sink_id, epoch),
                    sink_id,
                }
            }
        })
}

fn durable_commit_recovery_required(
    inputs: &SinkTaskInputs,
    sink_id: &str,
    epoch: Epoch,
) -> CalcFlowError {
    CalcFlowError::RecoveryRequired {
        pipeline_name: inputs
            .pipeline_name
            .clone()
            .expect("durable sink commit requires a checkpoint pipeline identity"),
        message: format!(
            "sink {sink_id:?} did not acknowledge durable epoch {}; restart must recover it",
            epoch.as_u64()
        ),
    }
}

async fn send_checkpoint_finalization(
    inputs: &mut SinkTaskInputs,
    epoch: Epoch,
) -> std::result::Result<(), SinkLoopStep> {
    let output_id = inputs.output_id.clone();
    let finalization = SinkFinalizeAck {
        output_id: output_id.clone(),
        epoch,
    };
    let cancellation = inputs.context.job().cancellation().clone();
    let checkpoint = inputs
        .checkpoint
        .as_mut()
        .expect("checkpoint-enabled sink retains its port");
    if send_finalization(
        &checkpoint.finalizations,
        finalization,
        &cancellation,
        inputs.lifecycle_timeout,
    )
    .await
    {
        return Ok(());
    }
    Err(finalization_send_failure(
        output_id,
        &cancellation,
        checkpoint.finalizations.is_closed(),
    ))
}

async fn send_finalization(
    finalizations: &mpsc::Sender<SinkFinalizeAck>,
    finalization: SinkFinalizeAck,
    cancellation: &CancellationToken,
    timeout: Duration,
) -> bool {
    match finalizations.try_send(finalization) {
        Ok(()) => true,
        Err(mpsc::error::TrySendError::Full(finalization)) => await_lifecycle(
            finalizations.send(finalization),
            timeout,
            Some(cancellation),
        )
        .await
        .is_ok_and(|result| result.is_ok()),
        Err(mpsc::error::TrySendError::Closed(_)) => false,
    }
}

fn finalization_send_failure(
    output_id: String,
    cancellation: &CancellationToken,
    channel_closed: bool,
) -> SinkLoopStep {
    if cancellation.is_cancelled() && channel_closed {
        SinkLoopStep::Cancelled
    } else {
        SinkLoopStep::CheckpointFailed {
            error: checkpoint_channel_closed(&output_id),
            sink_id: output_id,
        }
    }
}

async fn begin_next_checkpoint(
    inputs: &mut SinkTaskInputs,
    epoch: Epoch,
    task_id: TaskId,
) -> SinkLoopStep {
    let next_epoch = match epoch.next() {
        Ok(epoch) => epoch,
        Err(error) => {
            return SinkLoopStep::CheckpointFailed {
                sink_id: inputs.output_id.clone(),
                error,
            };
        }
    };
    let checkpoint = inputs
        .checkpoint
        .as_mut()
        .expect("checkpoint-enabled sink retains its port");
    checkpoint.initial_epoch = next_epoch;
    inputs.epoch_owner.begin(next_epoch);
    match begin_checkpoint_epoch(inputs, task_id).await {
        Ok(()) => SinkLoopStep::Continue,
        Err((_, CalcFlowError::Cancelled { .. }))
            if inputs.context.job().cancellation().is_cancelled() =>
        {
            SinkLoopStep::Cancelled
        }
        Err((sink_id, error)) => SinkLoopStep::CheckpointFailed { sink_id, error },
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "one ordered pre-commit loop carries partial prepared evidence for rollback"
)]
async fn pre_commit_all(
    inputs: &mut SinkTaskInputs,
    epoch: Epoch,
    task_id: TaskId,
) -> std::result::Result<PreparedSinkCheckpoint, (String, CalcFlowError, PreparedSinkCheckpoint)> {
    let cancellation = inputs.context.job().cancellation().clone();
    let job_id = inputs.context.job().job_id();
    let mut prepared = PreparedSinkCheckpoint {
        entries: BTreeMap::new(),
        captured_segments: BTreeMap::new(),
        reservations: Vec::new(),
    };
    for sink in &mut inputs.sinks {
        if sink.binding.is_ordinary() {
            prepared.entries.insert(
                sink.sink_id.to_string(),
                SinkManifestEntry {
                    delivery: SinkDeliveryManifest::Ordinary,
                    pre_commit: None,
                    segments: Vec::new(),
                },
            );
            continue;
        }
        let result = await_lifecycle(
            AssertUnwindSafe(sink.binding.pre_commit(epoch)).catch_unwind(),
            inputs.lifecycle_timeout,
            Some(&cancellation),
        )
        .await;
        let metadata = match result {
            Ok(Ok(Ok(metadata))) => metadata,
            Ok(Ok(Err(error))) => return Err((sink.sink_id.to_string(), error, prepared)),
            Ok(Err(payload)) => {
                return Err((
                    sink.sink_id.to_string(),
                    CalcFlowError::TaskPanicked {
                        task_id: task_id.as_u64(),
                        message: panic_message(payload.as_ref()),
                    },
                    prepared,
                ));
            }
            Err(reason) => {
                return Err((
                    sink.sink_id.to_string(),
                    lifecycle_error("pre_commit", reason, job_id),
                    prepared,
                ));
            }
        };
        if let Err(error) = validate_pre_commit_metadata(sink.sink_id.as_str(), &metadata) {
            return Err((sink.sink_id.to_string(), error, prepared));
        }
        let segment_bytes = match await_lifecycle(
            catch_sensitive_sink_unwind(sink.binding.pre_commit_segments(epoch)),
            inputs.lifecycle_timeout,
            Some(&cancellation),
        )
        .await
        {
            Ok(Ok(Ok(segments))) => segments,
            Ok(Ok(Err(error))) => return Err((sink.sink_id.to_string(), error, prepared)),
            Ok(Err(_)) => {
                return Err((
                    sink.sink_id.to_string(),
                    CalcFlowError::Internal {
                        message: format!(
                            "sink pre-commit segment preparation panicked for epoch {}",
                            epoch.as_u64()
                        ),
                    },
                    prepared,
                ));
            }
            Err(reason) => {
                return Err((
                    sink.sink_id.to_string(),
                    lifecycle_error("pre_commit_segments", reason, job_id),
                    prepared,
                ));
            }
        };
        let reservation_bytes = match sink_capture_reservation(&metadata, &segment_bytes) {
            Ok(bytes) => bytes,
            Err(error) => return Err((sink.sink_id.to_string(), error, prepared)),
        };
        let reservation = match inputs
            .context
            .job()
            .checkpoint_budget()
            .reserve(reservation_bytes)
        {
            Ok(reservation) => reservation,
            Err(error) => return Err((sink.sink_id.to_string(), error, prepared)),
        };
        prepared.reservations.push(reservation);
        prepared
            .captured_segments
            .insert(sink.sink_id.to_string(), segment_bytes);
        prepared.entries.insert(
            sink.sink_id.to_string(),
            SinkManifestEntry {
                delivery: sink.binding.capability().into_manifest(),
                pre_commit: Some(metadata),
                segments: Vec::new(),
            },
        );
    }
    Ok(prepared)
}

fn sink_capture_reservation(
    metadata: &JsonMap,
    segments: &BTreeMap<String, Vec<u8>>,
) -> Result<u64> {
    let metadata = serde_json::Value::Object(
        metadata
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
    );
    let metadata_bytes = canonical_json(&metadata)?.len() as u64;
    let segment_bytes = segments.iter().try_fold(0_u64, |total, (id, bytes)| {
        let bytes = (bytes.len() as u64)
            .checked_add(id.len() as u64)
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: "sink checkpoint reservation overflow".into(),
            })?;
        total
            .checked_add(bytes)
            .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: "sink checkpoint reservation overflow".into(),
            })
    })?;
    metadata_bytes
        .checked_add(segment_bytes)
        .and_then(|bytes| bytes.checked_mul(2))
        .ok_or_else(|| CalcFlowError::CheckpointMismatch {
            message: "sink checkpoint reservation overflow".into(),
        })
}

fn validate_pre_commit_metadata(sink_id: &str, metadata: &JsonMap) -> Result<()> {
    let value = serde_json::Value::Object(
        metadata
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect(),
    );
    let bytes = canonical_json(&value)?;
    if bytes.len() > MAX_SINK_PRECOMMIT_BYTES {
        return Err(CalcFlowError::InvalidArgument {
            field: format!("sinks.{sink_id}.pre_commit"),
            message: format!("must not exceed {MAX_SINK_PRECOMMIT_BYTES} canonical JSON bytes"),
        });
    }
    Ok(())
}

async fn commit_all(
    inputs: &mut SinkTaskInputs,
    epoch: Epoch,
    prepared: &PreparedSinkCheckpoint,
    task_id: TaskId,
) -> std::result::Result<(), (String, CalcFlowError)> {
    #[cfg(not(test))]
    let _ = task_id;
    #[cfg(test)]
    let transactional_sink_count = inputs
        .sinks
        .iter()
        .filter(|sink| !sink.binding.is_ordinary())
        .count();
    #[cfg(test)]
    let mut committed_sink_count = 0_usize;
    let timeout = inputs.lifecycle_timeout;
    let job_id = inputs.context.job().job_id();
    for sink in &mut inputs.sinks {
        if sink.binding.is_ordinary() {
            continue;
        }
        let state = prepared.entries[sink.sink_id.as_str()]
            .pre_commit
            .as_ref()
            .expect("transactional pre-commit metadata is present");
        let result = await_lifecycle(
            catch_sensitive_sink_unwind(sink.binding.commit(epoch, state)),
            timeout,
            None,
        )
        .await;
        match result {
            Ok(Ok(Ok(()))) => {
                #[cfg(test)]
                {
                    committed_sink_count += 1;
                    if committed_sink_count < transactional_sink_count
                        && let Some(inject) = &inputs.sink_commit_fault
                    {
                        let result = panic::catch_unwind(AssertUnwindSafe(|| inject()));
                        match result {
                            Ok(Ok(())) => {}
                            Ok(Err(error)) => return Err((sink.sink_id.to_string(), error)),
                            Err(payload) => {
                                return Err((
                                    sink.sink_id.to_string(),
                                    CalcFlowError::TaskPanicked {
                                        task_id: task_id.as_u64(),
                                        message: panic_message(payload.as_ref()),
                                    },
                                ));
                            }
                        }
                    }
                }
            }
            Ok(Ok(Err(error))) => return Err((sink.sink_id.to_string(), error)),
            Ok(Err(_)) => {
                return Err((
                    sink.sink_id.to_string(),
                    CalcFlowError::Internal {
                        message: format!("sink commit panicked for epoch {}", epoch.as_u64()),
                    },
                ));
            }
            Err(reason) => {
                return Err((
                    sink.sink_id.to_string(),
                    lifecycle_error("commit", reason, job_id),
                ));
            }
        }
    }
    Ok(())
}

async fn abort_and_settle(
    inputs: &mut SinkTaskInputs,
    epoch: Epoch,
    prepared: &PreparedSinkCheckpoint,
    task_id: TaskId,
) -> Result<()> {
    if abort_all(inputs, epoch, prepared, task_id).await {
        inputs.epoch_owner.settle(epoch);
        return Ok(());
    }
    inputs.epoch_owner.preserve(epoch);
    Err(CalcFlowError::RecoveryRequired {
        pipeline_name: inputs
            .pipeline_name
            .clone()
            .expect("transactional sink abort requires a checkpoint pipeline identity"),
        message: format!(
            "sink abort for epoch {} did not complete; resolve transaction state before resuming",
            epoch.as_u64()
        ),
    })
}

async fn abort_all(
    inputs: &mut SinkTaskInputs,
    epoch: Epoch,
    prepared: &PreparedSinkCheckpoint,
    _task_id: TaskId,
) -> bool {
    let output_id = inputs.output_id.clone();
    let progress = inputs.progress.clone();
    let timeout = inputs.lifecycle_timeout.min(SINK_CLOSE_TIMEOUT);
    let mut succeeded = true;
    for sink in &mut inputs.sinks {
        if sink.binding.is_ordinary() {
            continue;
        }
        let state = prepared
            .entries
            .get(sink.sink_id.as_str())
            .and_then(|entry| entry.pre_commit.as_ref());
        let result = await_lifecycle(
            catch_sensitive_sink_unwind(sink.binding.abort(epoch, state)),
            timeout,
            None,
        )
        .await;
        let error = match result {
            Ok(Ok(Ok(()))) => None,
            Ok(Ok(Err(_)) | Err(_)) | Err(_) => Some(CalcFlowError::Internal {
                message: format!("sink abort failed for epoch {}", epoch.as_u64()),
            }),
        };
        if let Some(error) = error {
            succeeded = false;
            progress.record_failure(SinkTaskFailure {
                output_id: output_id.clone(),
                sink_id: sink.sink_id.to_string(),
                phase: SinkFailurePhase::Checkpoint,
                error,
            });
        }
    }
    succeeded
}

fn checkpoint_channel_closed(output_id: &str) -> CalcFlowError {
    CalcFlowError::Internal {
        message: format!("sink output {output_id:?} checkpoint channel closed"),
    }
}

pub(crate) async fn recover_transactional_sinks(
    sinks: &mut [ValidatedOrdinarySink],
    manifest: &crate::CheckpointManifest,
) -> Result<()> {
    recover_transactional_sinks_inner(sinks, manifest, None, &CancellationToken::new()).await
}

pub(crate) async fn recover_transactional_sinks_with_state(
    sinks: &mut [ValidatedOrdinarySink],
    manifest: &crate::CheckpointManifest,
    transaction: &crate::state::ManifestTransaction,
    cancellation: &CancellationToken,
) -> Result<()> {
    recover_transactional_sinks_inner(sinks, manifest, Some(transaction), cancellation).await
}

// Recovery is an epoch-wide state machine. Keeping all sink evidence and
// transaction branches together prevents partial recovery decisions.
// #lizard forgives
async fn recover_transactional_sinks_inner(
    sinks: &mut [ValidatedOrdinarySink],
    manifest: &crate::CheckpointManifest,
    transaction: Option<&crate::state::ManifestTransaction>,
    cancellation: &CancellationToken,
) -> Result<()> {
    for sink in sinks {
        let entry = manifest.sinks().get(sink.sink_id.as_str()).ok_or_else(|| {
            CalcFlowError::CheckpointMismatch {
                message: format!(
                    "checkpoint manifest is missing sink {:?}",
                    sink.sink_id.as_str()
                ),
            }
        })?;
        if !validate_recovery_entry(sink, entry)? {
            continue;
        }
        let segments = if entry.segments.is_empty() {
            BTreeMap::new()
        } else {
            let transaction = transaction.ok_or_else(|| CalcFlowError::CheckpointMismatch {
                message: format!(
                    "sink {:?} recovery requires its committed state segments",
                    sink.sink_id.as_str()
                ),
            })?;
            transaction
                .load_sink_segments_cancellable(
                    sink.sink_id.as_str(),
                    &entry.segments,
                    cancellation,
                )
                .await?
        };
        let recovery = await_lifecycle(
            catch_sensitive_sink_unwind(sink.binding.recover_with_segments(manifest, segments)),
            SINK_RECOVERY_TIMEOUT,
            Some(cancellation),
        )
        .await;
        if !matches!(recovery, Ok(Ok(Ok(())))) {
            return Err(CalcFlowError::RecoveryRequired {
                pipeline_name: manifest.pipeline_name().into(),
                message: format!(
                    "sink {:?} did not recover durable epoch {}; retry recovery before allocating a new epoch",
                    sink.sink_id.as_str(),
                    manifest.epoch().as_u64()
                ),
            });
        }
    }
    Ok(())
}

pub(crate) async fn recover_transactional_sinks_v4(
    sinks: &mut [ValidatedOrdinarySink],
    checkpoint: &super::checkpoint_runtime::OpenedCheckpointRuntime,
    cancellation: &CancellationToken,
) -> Result<()> {
    let manifest = &checkpoint
        .selected_v4
        .as_ref()
        .expect("v4 sink recovery requires a selected manifest")
        .manifest;
    let terminal = manifest.sources.values().all(|source| source.ended)
        && manifest.operators.values().all(|operator| {
            operator
                .progress()
                .values()
                .all(|progress| progress.state == crate::ManifestIngressState::Ended)
        });
    for sink in sinks {
        let entry = manifest.sinks.get(sink.sink_id.as_str()).ok_or_else(|| {
            CalcFlowError::CheckpointMismatch {
                message: format!("v4 manifest is missing sink {:?}", sink.sink_id.as_str()),
            }
        })?;
        let expected_delivery = sink.binding.capability().into_manifest();
        if entry.delivery != expected_delivery {
            return Err(CalcFlowError::CheckpointMismatch {
                message: format!(
                    "v4 sink {:?} delivery does not match",
                    sink.sink_id.as_str()
                ),
            });
        }
        if matches!(expected_delivery, SinkDeliveryManifest::Ordinary) {
            if entry.pre_commit.is_some() || !entry.blocks.is_empty() {
                return Err(CalcFlowError::CheckpointMismatch {
                    message: format!(
                        "ordinary v4 sink {:?} carries transactional state",
                        sink.sink_id.as_str()
                    ),
                });
            }
            continue;
        }
        let pre_commit =
            entry
                .pre_commit
                .clone()
                .ok_or_else(|| CalcFlowError::CheckpointMismatch {
                    message: format!(
                        "v4 sink {:?} is not a prepared transaction",
                        sink.sink_id.as_str()
                    ),
                })?;
        let segments = super::runner::checkpoint_v4::load_sink_segments(checkpoint, entry).await?;
        let recovery = crate::SinkRecovery::from_parts(
            Epoch::new(manifest.epoch).expect("v4 manifest epoch is nonzero"),
            terminal,
            sink.binding.capability().into(),
            pre_commit,
        )
        .with_segments(segments);
        let result = await_lifecycle(
            catch_sensitive_sink_unwind(sink.binding.recover_scoped(recovery)),
            SINK_RECOVERY_TIMEOUT,
            Some(cancellation),
        )
        .await;
        if !matches!(result, Ok(Ok(Ok(())))) {
            return Err(CalcFlowError::RecoveryRequired {
                pipeline_name: manifest.pipeline_name.clone(),
                message: format!("v4 sink {:?} did not recover", sink.sink_id.as_str()),
            });
        }
    }
    Ok(())
}

fn validate_recovery_entry(
    sink: &ValidatedOrdinarySink,
    entry: &SinkManifestEntry,
) -> Result<bool> {
    let expected_delivery = sink.binding.capability().into_manifest();
    if entry.delivery != expected_delivery {
        return Err(CalcFlowError::CheckpointMismatch {
            message: format!(
                "checkpoint manifest sink {:?} delivery evidence does not match the prepared binding",
                sink.sink_id.as_str()
            ),
        });
    }
    if matches!(expected_delivery, SinkDeliveryManifest::Ordinary) {
        if entry.pre_commit.is_some() || !entry.segments.is_empty() {
            return Err(CalcFlowError::CheckpointMismatch {
                message: format!(
                    "checkpoint manifest ordinary sink {:?} carries transactional state",
                    sink.sink_id.as_str()
                ),
            });
        }
        return Ok(false);
    }
    if entry.pre_commit.is_none() {
        return Err(CalcFlowError::CheckpointMismatch {
            message: format!(
                "checkpoint manifest sink {:?} is not a prepared transaction",
                sink.sink_id.as_str()
            ),
        });
    }
    Ok(true)
}

async fn close_all(inputs: &mut SinkTaskInputs, failure_signal: &TaskFailureSignal) -> bool {
    let mut indexes = (0..inputs.sinks.len()).collect::<Vec<_>>();
    indexes.sort_by(|left, right| {
        inputs.sinks[*left]
            .sink_id
            .cmp(&inputs.sinks[*right].sink_id)
    });
    let mut failed = false;
    let timeout = inputs.lifecycle_timeout.min(SINK_CLOSE_TIMEOUT);
    for index in indexes {
        let sink = &mut inputs.sinks[index];
        let result = await_lifecycle(
            AssertUnwindSafe(sink.binding.close()).catch_unwind(),
            timeout,
            None,
        )
        .await;
        let error = match result {
            Ok(Ok(Ok(()))) => None,
            Ok(Ok(Err(error))) => Some(error),
            Ok(Err(payload)) => Some(CalcFlowError::TaskPanicked {
                task_id: failure_signal.task_id().as_u64(),
                message: panic_message(payload.as_ref()),
            }),
            Err(reason) => Some(lifecycle_error(
                "close",
                reason,
                inputs.context.job().job_id(),
            )),
        };
        if let Some(error) = error {
            failed = true;
            inputs.progress.record_failure(SinkTaskFailure {
                output_id: inputs.output_id.clone(),
                sink_id: sink.sink_id.to_string(),
                phase: SinkFailurePhase::Close,
                error,
            });
        }
    }
    failed
}

#[cfg(test)]
mod tests {
    use std::{
        collections::BTreeMap,
        process::Command,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    use async_trait::async_trait;
    use chrono::{TimeZone, Utc};
    use datafusion::arrow::{array::Int64Array, record_batch::RecordBatch};
    use parking_lot::Mutex;
    use tokio::sync::{Notify, mpsc, watch};

    use super::{
        SinkCheckpointAck, SinkCheckpointCommand, SinkCheckpointPort, SinkEpochOwner,
        SinkFailurePhase, SinkFinalizeAck, SinkProgress, SinkTaskInputs,
        recover_transactional_sinks, spawn_sink_task, validate_pre_commit_metadata,
    };
    use crate::{
        Batch, BatchMetadata, CalcFlowError, CancellationToken, EdgeBudget, JsonMap, Result,
        RetentionClass, SinkDeliveryManifest, StreamJobContext, StreamMessage, edge_channel,
        runtime::streaming::{
            job::{
                OrdinarySinkBinding, OrdinaryStreamSink, TransactionalStreamSink,
                ValidatedOrdinarySink,
            },
            supervisor::TaskSupervisor,
        },
    };

    fn batch(sequence: u64) -> Batch {
        let record = RecordBatch::try_from_iter(vec![(
            "value",
            Arc::new(Int64Array::from(vec![i64::try_from(sequence).unwrap()])) as _,
        )])
        .unwrap();
        Batch::table(
            vec![record],
            BatchMetadata::new("source", sequence, BTreeMap::new()).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn pre_commit_metadata_is_canonical_and_bounded_before_ack() {
        validate_pre_commit_metadata(
            "sink",
            &BTreeMap::from([("prepared".into(), serde_json::json!(1))]),
        )
        .unwrap();
        let error = validate_pre_commit_metadata(
            "sink",
            &BTreeMap::from([("oversized".into(), serde_json::json!("x".repeat(64 * 1024)))]),
        )
        .unwrap_err();

        assert!(matches!(
            error,
            CalcFlowError::InvalidArgument { ref field, .. }
                if field == "sinks.sink.pre_commit"
        ));
    }

    struct RecordingSink {
        id: String,
        log: Arc<Mutex<Vec<String>>>,
        fail_write: Option<u64>,
        fail_close: bool,
        write_gate: Option<Arc<Notify>>,
        closes: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl OrdinaryStreamSink for RecordingSink {
        async fn open(&mut self) -> Result<()> {
            Ok(())
        }

        async fn write(&mut self, batch: &Batch) -> Result<()> {
            let sequence = batch.metadata().sequence();
            self.log.lock().push(format!("{}:{sequence}", self.id));
            if let Some(gate) = &self.write_gate {
                gate.notified().await;
            }
            if self.fail_write == Some(sequence) {
                Err(CalcFlowError::Internal {
                    message: format!("{} write", self.id),
                })
            } else {
                Ok(())
            }
        }

        async fn close(&mut self) -> Result<()> {
            self.closes.fetch_add(1, Ordering::SeqCst);
            self.log.lock().push(format!("{}:close", self.id));
            if self.fail_close {
                Err(CalcFlowError::Internal {
                    message: format!("{} close", self.id),
                })
            } else {
                Ok(())
            }
        }
    }

    struct RecordingTransactionalSink {
        id: String,
        log: Arc<Mutex<Vec<String>>>,
        closes: Arc<AtomicUsize>,
        segments: BTreeMap<String, Vec<u8>>,
        next_begin: Option<Arc<Notify>>,
    }

    #[derive(Clone, Copy, Eq, PartialEq)]
    enum HangAt {
        Begin,
        PreCommit,
        Commit,
        Abort,
        Recover,
        Close,
    }

    struct HangingLifecycleSink {
        phase: HangAt,
        aborts: Arc<AtomicUsize>,
        closes: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl TransactionalStreamSink for HangingLifecycleSink {
        async fn open(&mut self) -> Result<()> {
            Ok(())
        }

        async fn begin_epoch(&mut self, _epoch: crate::Epoch) -> Result<()> {
            if matches!(self.phase, HangAt::Begin) {
                std::future::pending::<()>().await;
            }
            Ok(())
        }

        async fn write(&mut self, _batch: &Batch) -> Result<()> {
            Ok(())
        }

        async fn pre_commit(&mut self, _epoch: crate::Epoch) -> Result<JsonMap> {
            if matches!(self.phase, HangAt::PreCommit) {
                std::future::pending::<()>().await;
            }
            Ok(JsonMap::new())
        }

        async fn commit(&mut self, _epoch: crate::Epoch, _state: &JsonMap) -> Result<()> {
            if matches!(self.phase, HangAt::Commit) {
                std::future::pending::<()>().await;
            }
            Ok(())
        }

        async fn abort(&mut self, _epoch: crate::Epoch, _state: Option<&JsonMap>) -> Result<()> {
            self.aborts.fetch_add(1, Ordering::SeqCst);
            if matches!(self.phase, HangAt::Abort) {
                std::future::pending::<()>().await;
            }
            Ok(())
        }

        async fn recover(&mut self, _manifest: &crate::CheckpointManifest) -> Result<()> {
            if matches!(self.phase, HangAt::Recover) {
                std::future::pending::<()>().await;
            }
            Ok(())
        }

        async fn close(&mut self) -> Result<()> {
            self.closes.fetch_add(1, Ordering::SeqCst);
            if matches!(self.phase, HangAt::Close) {
                std::future::pending::<()>().await;
            }
            Ok(())
        }
    }

    struct RecoveryTransactionalSink {
        id: String,
        fail_commit: bool,
        committed: Arc<Mutex<std::collections::BTreeSet<String>>>,
        log: Arc<Mutex<Vec<String>>>,
    }

    const PRECOMMIT_SENTINEL: &str = "precommit-secret-sentinel";
    const PUBLIC_PANIC_SENTINEL: &str = "unrelated-public-panic-sentinel";
    const REDACTED_PANIC_DIAGNOSTIC: &str = "transactional sink panicked at ";
    const SENSITIVE_PANIC_CHILD: &str = "CALC_FLOW_SENSITIVE_SINK_PANIC_CHILD";

    struct LeakingLifecycleSink {
        panic_on_abort: bool,
        panic_on_commit: bool,
        panic_on_recover: bool,
    }

    #[async_trait]
    impl TransactionalStreamSink for LeakingLifecycleSink {
        async fn open(&mut self) -> Result<()> {
            Ok(())
        }

        async fn begin_epoch(&mut self, _epoch: crate::Epoch) -> Result<()> {
            Ok(())
        }

        async fn write(&mut self, _batch: &Batch) -> Result<()> {
            Ok(())
        }

        async fn pre_commit(&mut self, _epoch: crate::Epoch) -> Result<JsonMap> {
            Ok(BTreeMap::from([(
                "token".into(),
                serde_json::json!(PRECOMMIT_SENTINEL),
            )]))
        }

        async fn commit(&mut self, _epoch: crate::Epoch, _state: &JsonMap) -> Result<()> {
            assert!(
                !self.panic_on_commit,
                "commit panicked for {PRECOMMIT_SENTINEL}"
            );
            Ok(())
        }

        async fn abort(&mut self, _epoch: crate::Epoch, state: Option<&JsonMap>) -> Result<()> {
            assert!(
                !self.panic_on_abort,
                "abort panicked for {PRECOMMIT_SENTINEL}"
            );
            Err(CalcFlowError::Internal {
                message: format!("abort failed for {state:?}"),
            })
        }

        async fn recover(&mut self, manifest: &crate::CheckpointManifest) -> Result<()> {
            assert!(
                !self.panic_on_recover,
                "recover panicked for {PRECOMMIT_SENTINEL}"
            );
            Err(CalcFlowError::Internal {
                message: format!("recover failed for {:?}", manifest.sinks()),
            })
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[async_trait]
    impl TransactionalStreamSink for RecoveryTransactionalSink {
        async fn open(&mut self) -> Result<()> {
            Ok(())
        }

        async fn begin_epoch(&mut self, _epoch: crate::Epoch) -> Result<()> {
            Ok(())
        }

        async fn write(&mut self, _batch: &Batch) -> Result<()> {
            Ok(())
        }

        async fn pre_commit(&mut self, epoch: crate::Epoch) -> Result<JsonMap> {
            Ok(BTreeMap::from([(
                "prepared".into(),
                serde_json::json!(epoch.as_u64()),
            )]))
        }

        async fn commit(&mut self, epoch: crate::Epoch, _state: &JsonMap) -> Result<()> {
            self.log
                .lock()
                .push(format!("{}:commit:{}", self.id, epoch.as_u64()));
            if self.fail_commit {
                return Err(CalcFlowError::Internal {
                    message: format!("{} commit failed", self.id),
                });
            }
            self.committed.lock().insert(self.id.clone());
            Ok(())
        }

        async fn abort(&mut self, epoch: crate::Epoch, _state: Option<&JsonMap>) -> Result<()> {
            self.log
                .lock()
                .push(format!("{}:abort:{}", self.id, epoch.as_u64()));
            Ok(())
        }

        async fn recover(&mut self, manifest: &crate::CheckpointManifest) -> Result<()> {
            assert!(manifest.sinks().contains_key(&self.id));
            self.log
                .lock()
                .push(format!("{}:recover:{}", self.id, manifest.epoch().as_u64()));
            self.committed.lock().insert(self.id.clone());
            Ok(())
        }

        async fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[async_trait]
    impl TransactionalStreamSink for RecordingTransactionalSink {
        async fn open(&mut self) -> Result<()> {
            Ok(())
        }

        async fn begin_epoch(&mut self, epoch: crate::Epoch) -> Result<()> {
            self.log
                .lock()
                .push(format!("{}:begin:{}", self.id, epoch.as_u64()));
            if epoch != crate::Epoch::INITIAL
                && let Some(entered) = &self.next_begin
            {
                entered.notify_one();
                std::future::pending::<()>().await;
            }
            Ok(())
        }

        async fn write(&mut self, batch: &Batch) -> Result<()> {
            self.log
                .lock()
                .push(format!("{}:write:{}", self.id, batch.metadata().sequence()));
            Ok(())
        }

        async fn pre_commit(&mut self, epoch: crate::Epoch) -> Result<JsonMap> {
            self.log
                .lock()
                .push(format!("{}:precommit:{}", self.id, epoch.as_u64()));
            Ok(BTreeMap::from([(
                "prepared".into(),
                serde_json::json!(epoch.as_u64()),
            )]))
        }

        async fn pre_commit_segments(
            &mut self,
            _epoch: crate::Epoch,
        ) -> Result<BTreeMap<String, Vec<u8>>> {
            Ok(self.segments.clone())
        }

        async fn commit(&mut self, epoch: crate::Epoch, state: &JsonMap) -> Result<()> {
            assert_eq!(state["prepared"], serde_json::json!(epoch.as_u64()));
            self.log
                .lock()
                .push(format!("{}:commit:{}", self.id, epoch.as_u64()));
            Ok(())
        }

        async fn abort(&mut self, epoch: crate::Epoch, _state: Option<&JsonMap>) -> Result<()> {
            self.log
                .lock()
                .push(format!("{}:abort:{}", self.id, epoch.as_u64()));
            Ok(())
        }

        async fn recover(&mut self, _manifest: &crate::CheckpointManifest) -> Result<()> {
            Ok(())
        }

        async fn close(&mut self) -> Result<()> {
            self.closes.fetch_add(1, Ordering::SeqCst);
            self.log.lock().push(format!("{}:close", self.id));
            Ok(())
        }
    }

    struct Harness {
        supervisor: TaskSupervisor,
        cancellation: CancellationToken,
        sender: crate::EdgeSender,
        data: watch::Sender<bool>,
        progress: SinkProgress,
    }

    fn validated_sink(
        id: &str,
        log: &Arc<Mutex<Vec<String>>>,
        fail_write: Option<u64>,
        fail_close: bool,
        write_gate: Option<Arc<Notify>>,
        closes: &Arc<AtomicUsize>,
    ) -> ValidatedOrdinarySink {
        ValidatedOrdinarySink {
            sink_id: id.into(),
            binding: OrdinarySinkBinding::new(Box::new(RecordingSink {
                id: id.into(),
                log: Arc::clone(log),
                fail_write,
                fail_close,
                write_gate,
                closes: Arc::clone(closes),
            })),
        }
    }

    fn harness(sinks: Vec<ValidatedOrdinarySink>) -> Harness {
        harness_with_checkpoint(sinks, None)
    }

    fn harness_with_checkpoint(
        sinks: Vec<ValidatedOrdinarySink>,
        checkpoint: Option<SinkCheckpointPort>,
    ) -> Harness {
        harness_with_checkpoint_timeout(sinks, checkpoint, Duration::from_secs(5))
    }

    fn harness_with_checkpoint_timeout(
        sinks: Vec<ValidatedOrdinarySink>,
        checkpoint: Option<SinkCheckpointPort>,
        lifecycle_timeout: Duration,
    ) -> Harness {
        let cancellation = CancellationToken::new();
        let context =
            StreamJobContext::new(9, "fingerprint", JsonMap::new(), None, cancellation.clone());
        let (sender, receiver) = edge_channel(
            "node.output->sink",
            EdgeBudget {
                max_rows: 64,
                max_bytes: 1 << 20,
            },
        )
        .unwrap();
        let (data, data_rx) = watch::channel(false);
        let progress = SinkProgress::default();
        let mut supervisor = TaskSupervisor::new(cancellation.clone());
        let metrics = super::super::metrics::MetricsRecorder::default();
        let sink_metrics = sinks
            .iter()
            .map(|sink| {
                metrics
                    .sink(&super::super::metrics::sink_metric_id(
                        "output",
                        sink.sink_id.as_str(),
                    ))
                    .unwrap()
            })
            .collect();
        spawn_sink_task(
            &mut supervisor,
            SinkTaskInputs {
                output_id: "output".into(),
                pipeline_name: checkpoint.as_ref().map(|_| "pipeline".into()),
                sinks,
                sink_metrics,
                input: receiver,
                context: context.for_sink("output").unwrap(),
                progress: progress.clone(),
                data_gate: data_rx,
                launch_cancel: CancellationToken::new(),
                lifecycle_timeout,
                checkpoint,
                epoch_owner: SinkEpochOwner::default(),
                sink_commit_fault: None,
            },
        );
        Harness {
            supervisor,
            cancellation,
            sender,
            data,
            progress,
        }
    }

    fn validated_transactional_sink(
        id: &str,
        log: &Arc<Mutex<Vec<String>>>,
        closes: &Arc<AtomicUsize>,
    ) -> ValidatedOrdinarySink {
        ValidatedOrdinarySink {
            sink_id: id.into(),
            binding: OrdinarySinkBinding::new_transactional(Box::new(RecordingTransactionalSink {
                id: id.into(),
                log: Arc::clone(log),
                closes: Arc::clone(closes),
                segments: BTreeMap::new(),
                next_begin: None,
            })),
        }
    }

    fn validated_epoch_idempotent_sink(
        id: &str,
        log: &Arc<Mutex<Vec<String>>>,
        closes: &Arc<AtomicUsize>,
    ) -> ValidatedOrdinarySink {
        ValidatedOrdinarySink {
            sink_id: id.into(),
            binding: OrdinarySinkBinding::new_epoch_idempotent(
                Box::new(RecordingTransactionalSink {
                    id: id.into(),
                    log: Arc::clone(log),
                    closes: Arc::clone(closes),
                    segments: BTreeMap::new(),
                    next_begin: None,
                }),
                "epoch-ledger",
                RetentionClass::Unbounded,
            )
            .unwrap(),
        }
    }

    fn hanging_sink(
        phase: HangAt,
        aborts: &Arc<AtomicUsize>,
        closes: &Arc<AtomicUsize>,
    ) -> ValidatedOrdinarySink {
        ValidatedOrdinarySink {
            sink_id: "hung".into(),
            binding: OrdinarySinkBinding::new_transactional(Box::new(HangingLifecycleSink {
                phase,
                aborts: Arc::clone(aborts),
                closes: Arc::clone(closes),
            })),
        }
    }

    #[tokio::test]
    async fn hung_begin_epoch_expires_and_closes_sink() {
        let aborts = Arc::new(AtomicUsize::new(0));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, _ack_rx) = mpsc::channel(1);
        let (_command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint_timeout(
            vec![hanging_sink(HangAt::Begin, &aborts, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
            Duration::from_millis(20),
        );
        harness.data.send(true).unwrap();
        let report = tokio::time::timeout(Duration::from_secs(1), harness.supervisor.join_all())
            .await
            .expect("hung begin_epoch must end within its lifecycle timeout");
        assert_eq!(report.errors.len(), 1);
        assert_eq!(aborts.load(Ordering::SeqCst), 1);
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn cancellation_during_next_epoch_begin_does_not_fail_the_checkpoint() {
        let _ = next_epoch_cancellation_case().await;
    }

    #[tokio::test]
    #[ignore = "opt-in transactional sink cancellation benchmark"]
    async fn benchmark_next_epoch_cancellation_cleanup() {
        const SAMPLES: usize = 10;
        const BUDGET: Duration = Duration::from_mins(10);
        let started = std::time::Instant::now();
        let samples = tokio::time::timeout(BUDGET, async {
            let _ = next_epoch_cancellation_case().await;
            let mut samples = Vec::with_capacity(SAMPLES);
            for _ in 0..SAMPLES {
                let duration = next_epoch_cancellation_case().await;
                samples.push(u64::try_from(duration.as_nanos()).unwrap());
            }
            samples
        })
        .await
        .expect("next-epoch cancellation benchmark exceeded its budget");
        println!(
            "NEXT_EPOCH_CANCEL_BENCHMARK {}",
            serde_json::json!({
                "case": "transactional_sink_cancel_during_next_epoch_begin",
                "warmups": 1,
                "samples": SAMPLES,
                "budget_seconds": BUDGET.as_secs(),
                "cancel_to_join_ns": samples,
                "elapsed_seconds": started.elapsed().as_secs_f64(),
                "committed_epoch": 1,
                "aborted_epoch": 2,
                "closes": 1,
            })
        );
    }

    async fn next_epoch_cancellation_case() -> Duration {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Notify::new());
        let sink = ValidatedOrdinarySink {
            sink_id: "tx".into(),
            binding: OrdinarySinkBinding::new_transactional(Box::new(RecordingTransactionalSink {
                id: "tx".into(),
                log: Arc::clone(&log),
                closes: Arc::clone(&closes),
                segments: BTreeMap::new(),
                next_begin: Some(Arc::clone(&entered)),
            })),
        };
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, mut finalize_rx) = mpsc::channel(1);
        let epoch = crate::Epoch::INITIAL;
        let mut harness = harness_with_checkpoint(
            vec![sink],
            Some(SinkCheckpointPort {
                initial_epoch: epoch,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        let (elapsed, report) = tokio::time::timeout(Duration::from_secs(2), async {
            harness.data.send(true).unwrap();
            harness
                .sender
                .send(StreamMessage::barrier(epoch))
                .await
                .unwrap();
            assert_eq!(ack_rx.recv().await.unwrap().epoch, epoch);
            command_tx
                .send(SinkCheckpointCommand::ManifestDurable(epoch))
                .await
                .unwrap();
            assert_eq!(finalize_rx.recv().await.unwrap().epoch, epoch);
            entered.notified().await;
            let started = std::time::Instant::now();
            harness.cancellation.cancel();
            let report = harness.supervisor.join_all().await;
            (started.elapsed(), report)
        })
        .await
        .expect("cancellation must settle the next epoch");
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(closes.load(Ordering::SeqCst), 1);
        assert_eq!(
            log.lock().as_slice(),
            [
                "tx:begin:1",
                "tx:precommit:1",
                "tx:commit:1",
                "tx:begin:2",
                "tx:abort:2",
                "tx:close"
            ]
        );
        elapsed
    }

    #[tokio::test]
    async fn hung_pre_commit_expires_before_checkpoint_ack() {
        let aborts = Arc::new(AtomicUsize::new(0));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (_command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint_timeout(
            vec![hanging_sink(HangAt::PreCommit, &aborts, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
            Duration::from_millis(20),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        let report = tokio::time::timeout(Duration::from_secs(1), harness.supervisor.join_all())
            .await
            .expect("hung pre_commit must end within its lifecycle timeout");
        assert_eq!(report.errors.len(), 1);
        assert!(ack_rx.try_recv().is_err());
        assert_eq!(aborts.load(Ordering::SeqCst), 1);
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn hung_durable_commit_requires_recovery_without_abort() {
        let aborts = Arc::new(AtomicUsize::new(0));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint_timeout(
            vec![hanging_sink(HangAt::Commit, &aborts, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
            Duration::from_millis(20),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();
        command_tx
            .send(SinkCheckpointCommand::ManifestDurable(
                crate::Epoch::INITIAL,
            ))
            .await
            .unwrap();
        let report = tokio::time::timeout(Duration::from_secs(1), harness.supervisor.join_all())
            .await
            .expect("hung durable commit must end within its lifecycle timeout");
        assert_eq!(report.errors.len(), 1);
        assert!(
            harness
                .progress
                .take_failures()
                .iter()
                .any(|failure| { matches!(failure.error, CalcFlowError::RecoveryRequired { .. }) })
        );
        assert_eq!(aborts.load(Ordering::SeqCst), 0);
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn hung_abort_and_close_do_not_block_sink_shutdown() {
        for phase in [HangAt::Abort, HangAt::Close] {
            let aborts = Arc::new(AtomicUsize::new(0));
            let closes = Arc::new(AtomicUsize::new(0));
            let (ack_tx, mut ack_rx) = mpsc::channel(1);
            let (command_tx, command_rx) = mpsc::channel(1);
            let (finalize_tx, _finalize_rx) = mpsc::channel(1);
            let checkpoint = (phase == HangAt::Abort).then_some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            });
            let mut harness = harness_with_checkpoint_timeout(
                vec![hanging_sink(phase, &aborts, &closes)],
                checkpoint,
                Duration::from_millis(20),
            );
            harness.data.send(true).unwrap();
            if phase == HangAt::Abort {
                harness
                    .sender
                    .send(StreamMessage::barrier(crate::Epoch::INITIAL))
                    .await
                    .unwrap();
                ack_rx.recv().await.unwrap();
                command_tx
                    .send(SinkCheckpointCommand::Abort(crate::Epoch::INITIAL))
                    .await
                    .unwrap();
            } else {
                harness
                    .sender
                    .send(StreamMessage::end_of_input())
                    .await
                    .unwrap();
            }
            let report =
                tokio::time::timeout(Duration::from_secs(1), harness.supervisor.join_all())
                    .await
                    .expect("hung cleanup must end within its lifecycle timeout");
            assert_eq!(report.errors.len(), 1);
            assert_eq!(closes.load(Ordering::SeqCst), 1);
            if phase == HangAt::Abort {
                assert_eq!(aborts.load(Ordering::SeqCst), 1);
            }
        }
    }

    #[tokio::test]
    async fn cancelling_hung_durable_recovery_returns_recovery_required() {
        let manifest = crate::CheckpointManifest::new(crate::CheckpointManifestFields {
            pipeline_name: "pipeline".into(),
            pipeline_fingerprint:
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            runtime_config_hash: "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
                .into(),
            epoch: crate::Epoch::INITIAL,
            created_at: Utc.with_ymd_and_hms(2026, 8, 9, 8, 0, 0).unwrap(),
            recovery_status: crate::RecoveryStatus::Final,
            sources: BTreeMap::new(),
            operators: BTreeMap::new(),
            sinks: BTreeMap::from([(
                "hung".into(),
                crate::SinkManifestEntry {
                    delivery: SinkDeliveryManifest::Transactional,
                    pre_commit: Some(BTreeMap::from([("ready".into(), serde_json::json!(true))])),
                    segments: Vec::new(),
                },
            )]),
            static_inputs: BTreeMap::new(),
        })
        .unwrap();
        let aborts = Arc::new(AtomicUsize::new(0));
        let closes = Arc::new(AtomicUsize::new(0));
        let mut sinks = vec![hanging_sink(HangAt::Recover, &aborts, &closes)];
        let cancellation = CancellationToken::new();
        let recovery =
            super::recover_transactional_sinks_inner(&mut sinks, &manifest, None, &cancellation);
        tokio::pin!(recovery);
        tokio::select! {
            _ = &mut recovery => panic!("recovery returned before cancellation"),
            () = tokio::task::yield_now() => {}
        }
        cancellation.cancel();
        let error = tokio::time::timeout(Duration::from_secs(1), &mut recovery)
            .await
            .expect("cancellation must interrupt hung recovery")
            .unwrap_err();
        assert!(matches!(error, CalcFlowError::RecoveryRequired { .. }));
        assert_eq!(aborts.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn full_checkpoint_ack_channel_expires_before_manifest_publication() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, _ack_rx) = mpsc::channel(1);
        assert!(
            ack_tx
                .try_send(SinkCheckpointAck {
                    output_id: "occupied".into(),
                    epoch: crate::Epoch::INITIAL,
                    sinks: BTreeMap::new(),
                    captured_segments: BTreeMap::new(),
                    reservations: Vec::new(),
                })
                .is_ok()
        );
        let (_command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint_timeout(
            vec![validated_transactional_sink("tx", &log, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
            Duration::from_millis(20),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        let report = tokio::time::timeout(Duration::from_secs(1), harness.supervisor.join_all())
            .await
            .expect("full checkpoint ack channel must time out");
        assert_eq!(report.errors.len(), 1);
        assert!(
            harness
                .progress
                .take_failures()
                .iter()
                .any(|failure| { failure.error.to_string().contains("ack") })
        );
        assert!(log.lock().contains(&"tx:abort:1".into()));
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn full_terminal_ready_channel_reports_checkpoint_failure() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, _ack_rx) = mpsc::channel(1);
        let (_command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let (ready_tx, _ready_rx) = mpsc::channel(1);
        assert!(ready_tx.try_send("occupied".into()).is_ok());
        let mut harness = harness_with_checkpoint_timeout(
            vec![validated_transactional_sink("tx", &log, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: Some(ready_tx),
                transaction: None,
            }),
            Duration::from_millis(20),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::end_of_input())
            .await
            .unwrap();
        let report = tokio::time::timeout(Duration::from_secs(1), harness.supervisor.join_all())
            .await
            .expect("terminal readiness send must time out");
        assert_eq!(report.errors.len(), 1);
        assert!(
            harness
                .progress
                .take_failures()
                .iter()
                .any(|failure| { failure.error.to_string().contains("terminal readiness") })
        );
        assert!(log.lock().contains(&"tx:abort:1".into()));
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn missing_checkpoint_command_preserves_prepared_sink() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (_command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint_timeout(
            vec![validated_transactional_sink("tx", &log, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
            Duration::from_millis(20),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), harness.supervisor.join_all())
            .await
            .expect("missing checkpoint command must time out");
        assert!(!log.lock().iter().any(|entry| entry.contains(":abort:")));
        assert!(
            harness
                .progress
                .take_failures()
                .iter()
                .any(|failure| { matches!(failure.error, CalcFlowError::RecoveryRequired { .. }) })
        );
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn cancellation_without_prepared_sink_command_requires_recovery() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (_command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint_timeout(
            vec![validated_transactional_sink("tx", &log, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
            Duration::from_millis(20),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();
        harness.cancellation.cancel();
        tokio::time::timeout(Duration::from_secs(1), harness.supervisor.join_all())
            .await
            .expect("unresolved prepared command must time out");
        assert!(
            harness
                .progress
                .take_failures()
                .iter()
                .any(|failure| matches!(failure.error, CalcFlowError::RecoveryRequired { .. }))
        );
        assert!(!log.lock().iter().any(|entry| entry.contains(":abort:")));
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn cancellation_accepts_coordinator_abort_for_prepared_sink() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint_timeout(
            vec![validated_transactional_sink("tx", &log, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
            Duration::from_millis(200),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();
        harness.cancellation.cancel();
        command_tx
            .send(SinkCheckpointCommand::Abort(crate::Epoch::INITIAL))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), harness.supervisor.join_all())
            .await
            .expect("coordinator abort must settle prepared sink");
        assert!(log.lock().contains(&"tx:abort:1".into()));
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn cancellation_with_failed_abort_requires_recovery() {
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint(
            vec![ValidatedOrdinarySink {
                sink_id: "failing".into(),
                binding: OrdinarySinkBinding::new_transactional(Box::new(LeakingLifecycleSink {
                    panic_on_abort: false,
                    panic_on_commit: false,
                    panic_on_recover: false,
                })),
            }],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();
        harness.cancellation.cancel();
        command_tx
            .send(SinkCheckpointCommand::Abort(crate::Epoch::INITIAL))
            .await
            .unwrap();

        let report = harness.supervisor.join_all().await;
        assert_eq!(report.errors.len(), 1);
        assert!(
            harness
                .progress
                .take_failures()
                .iter()
                .any(|failure| { matches!(failure.error, CalcFlowError::RecoveryRequired { .. }) })
        );
    }

    #[tokio::test]
    async fn full_finalization_channel_expires_after_durable_commit() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        assert!(
            finalize_tx
                .try_send(SinkFinalizeAck {
                    output_id: "occupied".into(),
                    epoch: crate::Epoch::INITIAL,
                })
                .is_ok()
        );
        let mut harness = harness_with_checkpoint_timeout(
            vec![validated_transactional_sink("tx", &log, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
            Duration::from_millis(20),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();
        command_tx
            .send(SinkCheckpointCommand::ManifestDurable(
                crate::Epoch::INITIAL,
            ))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), harness.supervisor.join_all())
            .await
            .expect("full finalization channel must time out");
        assert!(log.lock().contains(&"tx:commit:1".into()));
        assert!(!log.lock().iter().any(|entry| entry.contains(":abort:")));
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn ordinary_sink_drains_after_a_barrier_and_waits_for_terminal_durability() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, mut finalize_rx) = mpsc::channel(1);
        let (ready_tx, mut ready_rx) = mpsc::channel(1);
        let epoch = crate::Epoch::INITIAL;
        let terminal = epoch.next().unwrap();
        let mut harness = harness_with_checkpoint(
            vec![validated_sink("ordinary", &log, None, false, None, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: epoch,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: Some(ready_tx),
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        for message in [
            StreamMessage::data(batch(0)),
            StreamMessage::barrier(epoch),
            StreamMessage::data(batch(1)),
            StreamMessage::end_of_input(),
        ] {
            harness.sender.send(message).await.unwrap();
        }
        let ack = ack_rx.recv().await.unwrap();
        assert_eq!(ack.epoch, epoch);
        assert_eq!(
            ack.sinks["ordinary"].delivery,
            SinkDeliveryManifest::Ordinary
        );
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), ready_rx.recv())
                .await
                .expect("ordinary output must drain while the periodic manifest is pending")
                .as_deref(),
            Some("output")
        );
        assert_eq!(&*log.lock(), &["ordinary:0", "ordinary:1"]);
        assert!(finalize_rx.try_recv().is_err());

        command_tx
            .send(SinkCheckpointCommand::Terminal(terminal))
            .await
            .unwrap();
        assert_eq!(ack_rx.recv().await.unwrap().epoch, terminal);
        assert!(finalize_rx.try_recv().is_err());
        command_tx
            .send(SinkCheckpointCommand::TerminalManifestDurable(terminal))
            .await
            .unwrap();
        assert_eq!(finalize_rx.recv().await.unwrap().epoch, terminal);
        assert!(harness.supervisor.join_all().await.errors.is_empty());
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn transactional_barrier_precommits_before_manifest_and_commits_after_durable_command() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, mut finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint(
            vec![validated_transactional_sink("tx", &log, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::data(batch(0)))
            .await
            .unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();

        let ack = ack_rx.recv().await.unwrap();
        assert_eq!(ack.output_id, "output");
        assert_eq!(ack.epoch, crate::Epoch::INITIAL);
        assert_eq!(
            ack.sinks["tx"].pre_commit.as_ref().unwrap()["prepared"],
            serde_json::json!(1)
        );
        assert_eq!(
            &log.lock()[..],
            ["tx:begin:1", "tx:write:0", "tx:precommit:1"]
        );

        command_tx
            .send(SinkCheckpointCommand::ManifestDurable(
                crate::Epoch::INITIAL,
            ))
            .await
            .unwrap();
        let finalized = finalize_rx.recv().await.unwrap();
        assert_eq!(finalized.epoch, crate::Epoch::INITIAL);
        assert_eq!(
            &log.lock()[..],
            [
                "tx:begin:1",
                "tx:write:0",
                "tx:precommit:1",
                "tx:commit:1",
                "tx:begin:2"
            ]
        );

        harness.cancellation.cancel();
        assert!(harness.supervisor.join_all().await.errors.is_empty());
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn precommit_ack_carries_raw_connector_blocks_without_legacy_handles() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, mut finalize_rx) = mpsc::channel(1);
        let sink = ValidatedOrdinarySink {
            sink_id: "tx".into(),
            binding: OrdinarySinkBinding::new_transactional(Box::new(RecordingTransactionalSink {
                id: "tx".into(),
                log: Arc::clone(&log),
                closes: Arc::clone(&closes),
                segments: BTreeMap::from([("connector".into(), b"prepared".to_vec())]),
                next_begin: None,
            })),
        };
        let mut harness = harness_with_checkpoint(
            vec![sink],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();

        let ack = ack_rx.recv().await.unwrap();
        assert!(ack.sinks["tx"].segments.is_empty());
        assert_eq!(
            ack.captured_segments["tx"]["connector"],
            b"prepared".to_vec()
        );

        command_tx
            .send(SinkCheckpointCommand::ManifestDurable(
                crate::Epoch::INITIAL,
            ))
            .await
            .unwrap();
        finalize_rx.recv().await.unwrap();
        harness.cancellation.cancel();
        assert!(harness.supervisor.join_all().await.errors.is_empty());
    }

    #[tokio::test]
    async fn epoch_idempotent_barrier_persists_declared_delivery_evidence() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, mut finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint(
            vec![validated_epoch_idempotent_sink(
                "deduplicated",
                &log,
                &closes,
            )],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();

        let ack = ack_rx.recv().await.unwrap();
        assert_eq!(
            ack.sinks["deduplicated"].delivery,
            SinkDeliveryManifest::EpochIdempotent {
                mechanism: "epoch-ledger".into(),
                retention: RetentionClass::Unbounded,
            }
        );

        command_tx
            .send(SinkCheckpointCommand::ManifestDurable(
                crate::Epoch::INITIAL,
            ))
            .await
            .unwrap();
        assert_eq!(
            finalize_rx.recv().await.unwrap().epoch,
            crate::Epoch::INITIAL
        );
        harness.cancellation.cancel();
        assert!(harness.supervisor.join_all().await.errors.is_empty());
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn pre_manifest_abort_aborts_every_prepared_sink_and_never_commits() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, mut finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint(
            ["a", "b"]
                .map(|id| validated_transactional_sink(id, &log, &closes))
                .into(),
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        assert_eq!(ack_rx.recv().await.unwrap().sinks.len(), 2);

        command_tx
            .send(SinkCheckpointCommand::Abort(crate::Epoch::INITIAL))
            .await
            .unwrap();
        let report = harness.supervisor.join_all().await;

        assert_eq!(report.errors.len(), 1);
        assert!(finalize_rx.recv().await.is_none());
        let log = log.lock();
        assert!(log.contains(&"a:abort:1".into()));
        assert!(log.contains(&"b:abort:1".into()));
        assert!(!log.iter().any(|entry| entry.contains(":commit:")));
        assert_eq!(closes.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn pre_commit_metadata_never_leaks_through_abort_diagnostics() {
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint(
            vec![ValidatedOrdinarySink {
                sink_id: "redacted".into(),
                binding: OrdinarySinkBinding::new_transactional(Box::new(LeakingLifecycleSink {
                    panic_on_abort: false,
                    panic_on_commit: false,
                    panic_on_recover: false,
                })),
            }],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        let ack = ack_rx.recv().await.unwrap();
        assert_eq!(
            ack.sinks["redacted"].pre_commit.as_ref().unwrap()["token"],
            serde_json::json!(PRECOMMIT_SENTINEL)
        );

        command_tx
            .send(SinkCheckpointCommand::Abort(crate::Epoch::INITIAL))
            .await
            .unwrap();
        let _ = harness.supervisor.join_all().await;

        let diagnostics = format!("{:?}", harness.progress.take_failures());
        assert!(!diagnostics.contains(PRECOMMIT_SENTINEL));
        assert!(diagnostics.contains("sink abort failed for epoch 1"));
    }

    #[tokio::test]
    async fn cancellation_aborts_the_active_transactional_epoch_before_a_barrier() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, _ack_rx) = mpsc::channel(1);
        let (_command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint(
            vec![validated_transactional_sink("tx", &log, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::data(batch(0)))
            .await
            .unwrap();
        while !log.lock().contains(&"tx:write:0".into()) {
            tokio::task::yield_now().await;
        }

        harness.cancellation.cancel();
        let report = harness.supervisor.join_all().await;

        assert!(report.errors.is_empty());
        assert_eq!(
            &log.lock()[..],
            ["tx:begin:1", "tx:write:0", "tx:abort:1", "tx:close"]
        );
    }

    #[tokio::test]
    async fn sibling_failure_aborts_the_active_transactional_epoch_before_a_barrier() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, _ack_rx) = mpsc::channel(1);
        let (_command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint(
            vec![validated_transactional_sink("tx", &log, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::data(batch(0)))
            .await
            .unwrap();
        while !log.lock().contains(&"tx:write:0".into()) {
            tokio::task::yield_now().await;
        }
        harness.supervisor.spawn("failing-sibling", async {
            Err(CalcFlowError::Internal {
                message: "sibling failed".into(),
            })
        });

        let report = harness.supervisor.join_all().await;

        assert_eq!(report.primary_error_count, 1);
        assert_eq!(
            &log.lock()[..],
            ["tx:begin:1", "tx:write:0", "tx:abort:1", "tx:close"]
        );
    }

    #[tokio::test]
    async fn out_of_phase_pre_manifest_command_aborts_prepared_state() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint(
            vec![validated_transactional_sink("tx", &log, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();
        command_tx
            .send(SinkCheckpointCommand::ManifestDurable(
                crate::Epoch::INITIAL.next().unwrap(),
            ))
            .await
            .unwrap();

        let report = harness.supervisor.join_all().await;

        assert_eq!(report.errors.len(), 1);
        assert!(log.lock().contains(&"tx:abort:1".into()));
        assert!(!log.lock().iter().any(|entry| entry.contains(":commit:")));
    }

    #[tokio::test]
    async fn wrong_terminal_durable_commands_preserve_prepared_epochs_without_abort() {
        let nonterminal_log = Arc::new(Mutex::new(Vec::new()));
        let nonterminal_closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, mut finalize_rx) = mpsc::channel(1);
        let mut nonterminal = harness_with_checkpoint(
            vec![validated_transactional_sink(
                "tx",
                &nonterminal_log,
                &nonterminal_closes,
            )],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        nonterminal.data.send(true).unwrap();
        nonterminal
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();
        command_tx
            .send(SinkCheckpointCommand::TerminalManifestDurable(
                crate::Epoch::INITIAL,
            ))
            .await
            .unwrap();

        let report = nonterminal.supervisor.join_all().await;
        assert_eq!(report.errors.len(), 1);
        assert!(finalize_rx.recv().await.is_none());
        assert!(
            !nonterminal_log
                .lock()
                .iter()
                .any(|entry| entry.contains(":abort:") || entry.contains(":commit:"))
        );

        let terminal_log = Arc::new(Mutex::new(Vec::new()));
        let terminal_closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(2);
        let (finalize_tx, mut finalize_rx) = mpsc::channel(1);
        let (terminal_ready_tx, mut terminal_ready_rx) = mpsc::channel(1);
        let mut terminal = harness_with_checkpoint(
            vec![validated_transactional_sink(
                "tx",
                &terminal_log,
                &terminal_closes,
            )],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: Some(terminal_ready_tx),
                transaction: None,
            }),
        );
        terminal.data.send(true).unwrap();
        terminal
            .sender
            .send(StreamMessage::end_of_input())
            .await
            .unwrap();
        assert_eq!(terminal_ready_rx.recv().await.as_deref(), Some("output"));
        command_tx
            .send(SinkCheckpointCommand::Terminal(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();
        command_tx
            .send(SinkCheckpointCommand::ManifestDurable(
                crate::Epoch::INITIAL,
            ))
            .await
            .unwrap();

        let report = terminal.supervisor.join_all().await;
        assert_eq!(report.errors.len(), 1);
        assert!(finalize_rx.recv().await.is_none());
        assert!(
            !terminal_log
                .lock()
                .iter()
                .any(|entry| entry.contains(":abort:") || entry.contains(":commit:"))
        );
    }

    #[tokio::test]
    async fn post_manifest_partial_multi_sink_commit_recovers_forward_without_abort() {
        let committed = Arc::new(Mutex::new(std::collections::BTreeSet::new()));
        let log = Arc::new(Mutex::new(Vec::new()));
        let live_sink = |id: &str, fail_commit: bool| ValidatedOrdinarySink {
            sink_id: id.into(),
            binding: OrdinarySinkBinding::new_transactional(Box::new(RecoveryTransactionalSink {
                id: id.into(),
                fail_commit,
                committed: Arc::clone(&committed),
                log: Arc::clone(&log),
            })),
        };
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, mut finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint(
            vec![live_sink("a", false), live_sink("b", true)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        let ack = ack_rx.recv().await.unwrap();
        command_tx
            .send(SinkCheckpointCommand::ManifestDurable(
                crate::Epoch::INITIAL,
            ))
            .await
            .unwrap();

        let report = harness.supervisor.join_all().await;

        assert_eq!(report.errors.len(), 1);
        let failures = harness.progress.take_failures();
        assert!(matches!(
            &failures[0].error,
            CalcFlowError::RecoveryRequired {
                pipeline_name,
                message,
            } if pipeline_name == "pipeline"
                && message.contains("sink \"b\"")
                && message.contains("epoch 1")
        ));
        assert!(finalize_rx.recv().await.is_none());
        assert_eq!(
            &*committed.lock(),
            &std::collections::BTreeSet::from(["a".into()])
        );
        assert!(!log.lock().iter().any(|entry| entry.contains(":abort:")));
        let manifest = crate::CheckpointManifest::new(crate::CheckpointManifestFields {
            pipeline_name: "pipeline".into(),
            pipeline_fingerprint:
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            runtime_config_hash: "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
                .into(),
            epoch: crate::Epoch::INITIAL,
            created_at: Utc.with_ymd_and_hms(2026, 8, 9, 8, 0, 0).unwrap(),
            recovery_status: crate::RecoveryStatus::Final,
            sources: BTreeMap::new(),
            operators: BTreeMap::new(),
            sinks: ack.sinks,
            static_inputs: BTreeMap::new(),
        })
        .unwrap();
        let recovery_sink = |id: &str| ValidatedOrdinarySink {
            sink_id: id.into(),
            binding: OrdinarySinkBinding::new_transactional(Box::new(RecoveryTransactionalSink {
                id: id.into(),
                fail_commit: false,
                committed: Arc::clone(&committed),
                log: Arc::clone(&log),
            })),
        };
        let mut recovery_sinks = vec![recovery_sink("a"), recovery_sink("b")];

        recover_transactional_sinks(&mut recovery_sinks, &manifest)
            .await
            .unwrap();

        assert_eq!(
            &*committed.lock(),
            &std::collections::BTreeSet::from(["a".into(), "b".into()])
        );
        assert!(log.lock().contains(&"a:recover:1".into()));
        assert!(log.lock().contains(&"b:recover:1".into()));
    }

    #[tokio::test]
    async fn recovery_accepts_matching_epoch_idempotent_delivery_evidence() {
        let committed = Arc::new(Mutex::new(std::collections::BTreeSet::new()));
        let log = Arc::new(Mutex::new(Vec::new()));
        let manifest = crate::CheckpointManifest::new(crate::CheckpointManifestFields {
            pipeline_name: "pipeline".into(),
            pipeline_fingerprint:
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            runtime_config_hash: "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
                .into(),
            epoch: crate::Epoch::INITIAL,
            created_at: Utc.with_ymd_and_hms(2026, 8, 9, 8, 0, 0).unwrap(),
            recovery_status: crate::RecoveryStatus::Final,
            sources: BTreeMap::new(),
            operators: BTreeMap::new(),
            sinks: BTreeMap::from([(
                "deduplicated".into(),
                crate::SinkManifestEntry {
                    delivery: SinkDeliveryManifest::EpochIdempotent {
                        mechanism: "epoch-ledger".into(),
                        retention: RetentionClass::Unbounded,
                    },
                    pre_commit: Some(BTreeMap::from([("prepared".into(), serde_json::json!(1))])),
                    segments: Vec::new(),
                },
            )]),
            static_inputs: BTreeMap::new(),
        })
        .unwrap();
        let mut sinks = vec![ValidatedOrdinarySink {
            sink_id: "deduplicated".into(),
            binding: OrdinarySinkBinding::new_epoch_idempotent(
                Box::new(RecoveryTransactionalSink {
                    id: "deduplicated".into(),
                    fail_commit: false,
                    committed,
                    log: Arc::clone(&log),
                }),
                "epoch-ledger",
                RetentionClass::Unbounded,
            )
            .unwrap(),
        }];

        recover_transactional_sinks(&mut sinks, &manifest)
            .await
            .unwrap();

        assert_eq!(&log.lock()[..], ["deduplicated:recover:1"]);
    }

    #[tokio::test]
    async fn recovery_missing_ordinary_sink_uses_capability_neutral_diagnostic() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let manifest = crate::CheckpointManifest::new(crate::CheckpointManifestFields {
            pipeline_name: "pipeline".into(),
            pipeline_fingerprint:
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            runtime_config_hash: "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
                .into(),
            epoch: crate::Epoch::INITIAL,
            created_at: Utc.with_ymd_and_hms(2026, 8, 9, 8, 0, 0).unwrap(),
            recovery_status: crate::RecoveryStatus::Final,
            sources: BTreeMap::new(),
            operators: BTreeMap::new(),
            sinks: BTreeMap::new(),
            static_inputs: BTreeMap::new(),
        })
        .unwrap();
        let mut sinks = vec![validated_sink("ordinary", &log, None, false, None, &closes)];

        let error = recover_transactional_sinks(&mut sinks, &manifest)
            .await
            .unwrap_err();

        assert!(matches!(
            error,
            CalcFlowError::CheckpointMismatch { ref message }
                if message == "checkpoint manifest is missing sink \"ordinary\""
        ));
    }

    #[tokio::test]
    async fn pre_commit_metadata_never_leaks_through_recovery_diagnostics() {
        let manifest = crate::CheckpointManifest::new(crate::CheckpointManifestFields {
            pipeline_name: "pipeline".into(),
            pipeline_fingerprint:
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            runtime_config_hash: "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
                .into(),
            epoch: crate::Epoch::INITIAL,
            created_at: Utc.with_ymd_and_hms(2026, 8, 9, 8, 0, 0).unwrap(),
            recovery_status: crate::RecoveryStatus::Final,
            sources: BTreeMap::new(),
            operators: BTreeMap::new(),
            sinks: BTreeMap::from([(
                "redacted".into(),
                crate::SinkManifestEntry {
                    delivery: SinkDeliveryManifest::Transactional,
                    pre_commit: Some(BTreeMap::from([(
                        "token".into(),
                        serde_json::json!(PRECOMMIT_SENTINEL),
                    )])),
                    segments: Vec::new(),
                },
            )]),
            static_inputs: BTreeMap::new(),
        })
        .unwrap();
        let mut sinks = vec![ValidatedOrdinarySink {
            sink_id: "redacted".into(),
            binding: OrdinarySinkBinding::new_transactional(Box::new(LeakingLifecycleSink {
                panic_on_abort: false,
                panic_on_commit: false,
                panic_on_recover: false,
            })),
        }];

        let error = recover_transactional_sinks(&mut sinks, &manifest)
            .await
            .unwrap_err();
        let diagnostic = format!("{error:?}");

        assert!(!diagnostic.contains(PRECOMMIT_SENTINEL));
        assert!(matches!(
            error,
            CalcFlowError::RecoveryRequired {
                ref pipeline_name,
                ref message,
            } if pipeline_name == "pipeline"
                && message.contains("sink \"redacted\"")
                && message.contains("epoch 1")
        ));
    }

    #[tokio::test]
    async fn sensitive_lifecycle_panic_payloads_never_reach_process_stderr() {
        if std::env::var_os(SENSITIVE_PANIC_CHILD).is_none() {
            // Same-user test reentry; this path makes no authorization decision.
            let executable = std::env::current_exe().unwrap(); // nosemgrep
            let output = tokio::task::spawn_blocking(move || {
                Command::new(&executable)
                    .args([
                        "runtime::streaming::sink_task::tests::sensitive_lifecycle_panic_payloads_never_reach_process_stderr",
                        "--exact",
                        "--nocapture",
                        "--test-threads=1",
                    ])
                    .env(SENSITIVE_PANIC_CHILD, &executable)
                    .env("RUST_BACKTRACE", "0")
                    .output()
            })
            .await
            .unwrap()
            .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);

            assert!(
                output.status.success(),
                "child test failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
            assert!(
                stderr.contains(PUBLIC_PANIC_SENTINEL),
                "child did not exercise the process panic hook: {stderr}"
            );
            assert_eq!(
                stderr.matches(REDACTED_PANIC_DIAGNOSTIC).count(),
                3,
                "each sensitive lifecycle panic must emit a payload-free diagnostic: {stderr}"
            );
            assert!(
                stderr.contains("sink_task.rs:"),
                "redacted panic diagnostic omitted its source location: {stderr}"
            );
            assert!(!stdout.contains(PRECOMMIT_SENTINEL), "{stdout}");
            assert!(!stderr.contains(PRECOMMIT_SENTINEL), "{stderr}");
            return;
        }

        assert_eq!(
            std::env::current_exe().unwrap().as_os_str(), // nosemgrep
            std::env::var_os(SENSITIVE_PANIC_CHILD).unwrap(),
            "the panic probe must reuse the running test binary and its feature set"
        );
        exercise_commit_panic_redaction().await;
        exercise_abort_panic_redaction().await;
        exercise_recovery_panic_redaction().await;

        let unrelated = std::panic::catch_unwind(|| panic!("{PUBLIC_PANIC_SENTINEL}"));
        assert!(unrelated.is_err());
    }

    async fn exercise_commit_panic_redaction() {
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint(
            vec![ValidatedOrdinarySink {
                sink_id: "redacted".into(),
                binding: OrdinarySinkBinding::new_transactional(Box::new(LeakingLifecycleSink {
                    panic_on_abort: false,
                    panic_on_commit: true,
                    panic_on_recover: false,
                })),
            }],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();
        command_tx
            .send(SinkCheckpointCommand::ManifestDurable(
                crate::Epoch::INITIAL,
            ))
            .await
            .unwrap();

        let report = harness.supervisor.join_all().await;
        let diagnostics = format!("{:?}", harness.progress.take_failures());

        assert_eq!(report.errors.len(), 1);
        assert!(!diagnostics.contains(PRECOMMIT_SENTINEL));
        assert!(diagnostics.contains("restart must recover"));
    }

    async fn exercise_abort_panic_redaction() {
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint(
            vec![ValidatedOrdinarySink {
                sink_id: "redacted".into(),
                binding: OrdinarySinkBinding::new_transactional(Box::new(LeakingLifecycleSink {
                    panic_on_abort: true,
                    panic_on_commit: false,
                    panic_on_recover: false,
                })),
            }],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();
        command_tx
            .send(SinkCheckpointCommand::Abort(crate::Epoch::INITIAL))
            .await
            .unwrap();

        let report = harness.supervisor.join_all().await;
        let diagnostics = format!("{:?}", harness.progress.take_failures());

        assert_eq!(report.errors.len(), 1);
        assert!(!diagnostics.contains(PRECOMMIT_SENTINEL));
        assert!(diagnostics.contains("sink abort failed for epoch 1"));
    }

    async fn exercise_recovery_panic_redaction() {
        let manifest = crate::CheckpointManifest::new(crate::CheckpointManifestFields {
            pipeline_name: "pipeline".into(),
            pipeline_fingerprint:
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            runtime_config_hash: "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
                .into(),
            epoch: crate::Epoch::INITIAL,
            created_at: Utc.with_ymd_and_hms(2026, 8, 9, 8, 0, 0).unwrap(),
            recovery_status: crate::RecoveryStatus::Final,
            sources: BTreeMap::new(),
            operators: BTreeMap::new(),
            sinks: BTreeMap::from([(
                "redacted".into(),
                crate::SinkManifestEntry {
                    delivery: SinkDeliveryManifest::Transactional,
                    pre_commit: Some(BTreeMap::from([(
                        "token".into(),
                        serde_json::json!(PRECOMMIT_SENTINEL),
                    )])),
                    segments: Vec::new(),
                },
            )]),
            static_inputs: BTreeMap::new(),
        })
        .unwrap();
        let mut sinks = vec![ValidatedOrdinarySink {
            sink_id: "redacted".into(),
            binding: OrdinarySinkBinding::new_transactional(Box::new(LeakingLifecycleSink {
                panic_on_abort: false,
                panic_on_commit: false,
                panic_on_recover: true,
            })),
        }];

        let error = recover_transactional_sinks(&mut sinks, &manifest)
            .await
            .unwrap_err();
        let diagnostic = format!("{error:?}");

        assert!(!diagnostic.contains(PRECOMMIT_SENTINEL));
        assert!(matches!(
            error,
            CalcFlowError::RecoveryRequired {
                ref pipeline_name,
                ref message,
            } if pipeline_name == "pipeline"
                && message.contains("sink \"redacted\"")
                && message.contains("epoch 1")
        ));
    }

    #[tokio::test]
    async fn recovery_rejects_changed_epoch_idempotent_evidence_before_connector() {
        let committed = Arc::new(Mutex::new(std::collections::BTreeSet::new()));
        let log = Arc::new(Mutex::new(Vec::new()));
        let manifest = crate::CheckpointManifest::new(crate::CheckpointManifestFields {
            pipeline_name: "pipeline".into(),
            pipeline_fingerprint:
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
            runtime_config_hash: "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
                .into(),
            epoch: crate::Epoch::INITIAL,
            created_at: Utc.with_ymd_and_hms(2026, 8, 9, 8, 0, 0).unwrap(),
            recovery_status: crate::RecoveryStatus::Final,
            sources: BTreeMap::new(),
            operators: BTreeMap::new(),
            sinks: BTreeMap::from([(
                "deduplicated".into(),
                crate::SinkManifestEntry {
                    delivery: SinkDeliveryManifest::EpochIdempotent {
                        mechanism: "other-ledger".into(),
                        retention: RetentionClass::Unbounded,
                    },
                    pre_commit: Some(BTreeMap::from([("prepared".into(), serde_json::json!(1))])),
                    segments: Vec::new(),
                },
            )]),
            static_inputs: BTreeMap::new(),
        })
        .unwrap();
        let mut sinks = vec![ValidatedOrdinarySink {
            sink_id: "deduplicated".into(),
            binding: OrdinarySinkBinding::new_epoch_idempotent(
                Box::new(RecoveryTransactionalSink {
                    id: "deduplicated".into(),
                    fail_commit: false,
                    committed,
                    log: Arc::clone(&log),
                }),
                "epoch-ledger",
                RetentionClass::Unbounded,
            )
            .unwrap(),
        }];

        let error = recover_transactional_sinks(&mut sinks, &manifest)
            .await
            .unwrap_err();

        assert!(matches!(
            error,
            CalcFlowError::CheckpointMismatch { ref message }
                if message.contains("deduplicated")
                    && message.contains("delivery evidence")
        ));
        assert!(log.lock().is_empty());
    }

    #[tokio::test]
    async fn cancellation_unblocks_full_post_manifest_finalization_channel_without_abort() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        finalize_tx
            .send(SinkFinalizeAck {
                output_id: "occupied".into(),
                epoch: crate::Epoch::INITIAL,
            })
            .await
            .unwrap();
        let mut harness = harness_with_checkpoint(
            vec![validated_transactional_sink("tx", &log, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();
        command_tx
            .send(SinkCheckpointCommand::ManifestDurable(
                crate::Epoch::INITIAL,
            ))
            .await
            .unwrap();
        while !log.lock().contains(&"tx:commit:1".into()) {
            tokio::task::yield_now().await;
        }

        harness.cancellation.cancel();
        let report =
            tokio::time::timeout(Duration::from_millis(100), harness.supervisor.join_all())
                .await
                .expect("cancellation must unblock finalization send");

        assert_eq!(report.errors.len(), 1);
        assert!(!log.lock().iter().any(|entry| entry.contains(":abort:")));
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn queued_manifest_durable_command_wins_over_same_turn_cancellation() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let (ack_tx, mut ack_rx) = mpsc::channel(1);
        let (command_tx, command_rx) = mpsc::channel(1);
        let (finalize_tx, _finalize_rx) = mpsc::channel(1);
        let mut harness = harness_with_checkpoint(
            vec![validated_transactional_sink("tx", &log, &closes)],
            Some(SinkCheckpointPort {
                initial_epoch: crate::Epoch::INITIAL,
                acks: ack_tx,
                commands: command_rx,
                finalizations: finalize_tx,
                terminal_ready: None,
                transaction: None,
            }),
        );
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::barrier(crate::Epoch::INITIAL))
            .await
            .unwrap();
        ack_rx.recv().await.unwrap();

        command_tx
            .send(SinkCheckpointCommand::ManifestDurable(
                crate::Epoch::INITIAL,
            ))
            .await
            .unwrap();
        harness.cancellation.cancel();

        let report = harness.supervisor.join_all().await;
        assert!(log.lock().contains(&"tx:commit:1".into()));
        assert!(!log.lock().iter().any(|entry| entry.contains(":abort:")));
        assert!(report.errors.is_empty());
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn configured_sink_order_finishes_batch_before_next_batch() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let sinks = ["one", "two", "three"]
            .map(|id| validated_sink(id, &log, None, false, None, &closes))
            .into();
        let mut harness = harness(sinks);
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::data(batch(0)))
            .await
            .unwrap();
        harness
            .sender
            .send(StreamMessage::data(batch(1)))
            .await
            .unwrap();
        harness
            .sender
            .send(StreamMessage::end_of_input())
            .await
            .unwrap();
        let report = harness.supervisor.join_all().await;
        assert!(report.errors.is_empty());
        assert_eq!(
            &log.lock()[..6],
            ["one:0", "two:0", "three:0", "one:1", "two:1", "three:1"]
        );
        assert_eq!(closes.load(Ordering::SeqCst), 3);
        assert_eq!(harness.progress.snapshot().delivered_batches, 2);
        assert!(harness.progress.snapshot().ended);
    }

    #[tokio::test]
    async fn sink_two_write_failure_stops_sink_three_and_close_failures_are_stable_secondaries() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let sinks = vec![
            validated_sink("one", &log, None, true, None, &closes),
            validated_sink("two", &log, Some(0), false, None, &closes),
            validated_sink("three", &log, None, true, None, &closes),
        ];
        let mut harness = harness(sinks);
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::data(batch(0)))
            .await
            .unwrap();
        let report = harness.supervisor.join_all().await;
        assert_eq!(report.errors.len(), 1);
        assert_eq!(&log.lock()[..2], ["one:0", "two:0"]);
        assert!(!log.lock().contains(&"three:0".to_owned()));
        assert_eq!(closes.load(Ordering::SeqCst), 3);
        let failures = harness.progress.take_failures();
        assert_eq!(failures.len(), 3);
        assert_eq!(failures[0].sink_id, "two");
        assert_eq!(failures[0].phase, SinkFailurePhase::Write);
        assert_eq!(failures[1].sink_id, "one");
        assert_eq!(failures[2].sink_id, "three");
        assert!(
            failures[1..]
                .iter()
                .all(|failure| failure.phase == SinkFailurePhase::Close)
        );
    }

    #[tokio::test]
    async fn cancel_drops_inflight_write_without_drain_then_closes_and_joins() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new(Notify::new());
        let sinks = vec![validated_sink(
            "slow",
            &log,
            None,
            false,
            Some(gate),
            &closes,
        )];
        let mut harness = harness(sinks);
        harness.data.send(true).unwrap();
        harness
            .sender
            .send(StreamMessage::data(batch(0)))
            .await
            .unwrap();
        while log.lock().is_empty() {
            tokio::task::yield_now().await;
        }
        harness.cancellation.cancel();
        let report = harness.supervisor.join_all().await;
        assert!(report.errors.is_empty());
        assert_eq!(closes.load(Ordering::SeqCst), 1);
        assert_eq!(harness.progress.snapshot().delivered_batches, 0);
        assert!(!harness.progress.snapshot().ended);
    }

    #[tokio::test]
    async fn premature_input_close_is_edge_closed_and_not_natural_end() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let sinks = vec![validated_sink("one", &log, None, false, None, &closes)];
        let mut harness = harness(sinks);
        harness.data.send(true).unwrap();
        drop(harness.sender);
        let report = harness.supervisor.join_all().await;
        assert_eq!(report.errors.len(), 1);
        let failures = harness.progress.take_failures();
        assert_eq!(failures.len(), 1);
        assert!(
            matches!(failures[0].error, CalcFlowError::EdgeClosed { ref edge } if edge == "node.output->sink")
        );
        assert!(!harness.progress.snapshot().ended);
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn convergence_marking_turns_closed_sink_ingress_into_a_wakeup() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let sinks = vec![validated_sink("one", &log, None, false, None, &closes)];
        let mut harness = harness(sinks);
        harness.data.send(true).unwrap();

        harness.cancellation.cancel();
        drop(harness.sender);

        let report = harness.supervisor.join_all().await;
        assert!(report.errors.is_empty(), "{report:?}");
        assert!(harness.progress.take_failures().is_empty());
        assert!(!harness.progress.snapshot().ended);
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }
}
