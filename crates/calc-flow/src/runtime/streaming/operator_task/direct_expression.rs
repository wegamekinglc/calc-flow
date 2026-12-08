//! One task drives a proved, synchronous Expression chain with owned handoffs.

use std::{
    future::Future,
    panic::{AssertUnwindSafe, catch_unwind},
};

use futures::future::try_join_all;

use super::{
    AggregateInput, CalcFlowError, EnvelopeCost, OperatorBarrierAlignment, OperatorInputProgress,
    OperatorTaskInputs, PreparedLogicalTask, Result, StreamMessage, StreamMessageKind, TaskId,
    TaskSupervisor, acknowledge_entry, complete_terminal_checkpoint, contain_task_panic, control,
    dispatch_or_cancel, finish_sync_outputs, normalize_cancelled_result, panic_message,
    prepare_operator_for_entry, receive_operator_message, sync_adapter, wait_for_task_gate,
};
use crate::operator::SyncExpressionOperator;

const INGRESS: &str = "input";
const ENTRY_GATE_CLOSED: &str = "operator launch gate closed before release";

pub(in crate::runtime::streaming) fn register(
    supervisor: &mut TaskSupervisor,
    members: Vec<(
        OperatorTaskInputs,
        PreparedLogicalTask,
        SyncExpressionOperator,
    )>,
) {
    let (inputs, tasks): (Vec<_>, Vec<_>) = members
        .into_iter()
        .map(|(mut inputs, task, expression)| {
            sync_adapter::install_expression(&mut inputs, expression);
            (inputs, task)
        })
        .unzip();
    supervisor.spawn_direct_group(tasks, move |ids| Box::pin(run(inputs, ids)));
}

struct Failure {
    index: usize,
    error: CalcFlowError,
}

#[derive(Clone, Copy)]
struct Identity {
    index: usize,
    id: TaskId,
}

impl Identity {
    const fn failure(self, error: CalcFlowError) -> Failure {
        Failure {
            index: self.index,
            error,
        }
    }

    async fn run<T>(self, operation: impl Future<Output = Result<T>>) -> LaneResult<T> {
        contain_task_panic(self.id, operation)
            .await
            .and_then(std::convert::identity)
            .map_err(|error| self.failure(error))
    }
}

type LaneResult<T> = std::result::Result<T, Failure>;
type Handoff = (StreamMessage, EnvelopeCost);

struct Stage<'a> {
    inputs: &'a mut OperatorTaskInputs,
    progress: OperatorInputProgress,
    alignment: OperatorBarrierAlignment,
    identity: Identity,
}

async fn run(
    mut inputs: Vec<OperatorTaskInputs>,
    ids: Vec<TaskId>,
) -> (Vec<Result<()>>, Vec<OperatorTaskInputs>) {
    let mut results: Vec<_> = (0..inputs.len()).map(|_| Ok(())).collect();
    if let Err(failure) = drive(&mut inputs, &ids).await {
        results[failure.index] =
            normalize_cancelled_result(&inputs[failure.index], Err(failure.error));
    }
    (results, inputs)
}

async fn drive(inputs: &mut [OperatorTaskInputs], ids: &[TaskId]) -> LaneResult<()> {
    let Some(mut stages) = enter(inputs, ids).await? else {
        return Ok(());
    };
    if !stages[0].wait_for_data().await? {
        return Ok(());
    }
    drive_messages(&mut stages).await
}

async fn drive_messages(stages: &mut [Stage<'_>]) -> LaneResult<()> {
    loop {
        let head = &mut stages[0];
        let received = head
            .identity
            .run(receive_operator_message(head.inputs, &head.alignment, None))
            .await?;
        let Some((_, message)) = received else {
            return Ok(());
        };
        match message.kind() {
            StreamMessageKind::Data | StreamMessageKind::Watermark => {
                propagate_hot(stages, message).await?;
            }
            StreamMessageKind::Idle | StreamMessageKind::Barrier => {
                propagate_control(stages, message).await?;
            }
            StreamMessageKind::EndOfInput => {
                propagate_control(stages, message).await?;
                return finish_terminal(stages).await;
            }
        }
        tokio::task::consume_budget().await;
    }
}

async fn enter<'a>(
    inputs: &'a mut [OperatorTaskInputs],
    ids: &[TaskId],
) -> LaneResult<Option<Vec<Stage<'a>>>> {
    let mut stages = Vec::with_capacity(inputs.len());
    for (index, (inputs, &id)) in inputs.iter_mut().zip(ids).enumerate() {
        let identity = Identity { index, id };
        let entered = wait_for_task_gate(
            &mut inputs.entry_gate,
            &inputs.launch_cancel,
            inputs.context.job().cancellation(),
            ENTRY_GATE_CLOSED,
        )
        .await
        .map_err(|error| identity.failure(error))?;
        if !entered {
            return Ok(None);
        }
        let prepared = contain_task_panic(id, prepare_operator_for_entry(inputs, id, None))
            .await
            .and_then(std::convert::identity);
        let Some(progress) =
            acknowledge_entry(inputs, prepared).map_err(|error| identity.failure(error))?
        else {
            // The job owner selects entry failures after collecting every node ACK.
            continue;
        };
        inputs.context.bind_task_id(id);
        let alignment = OperatorBarrierAlignment::with_expected_epoch(
            inputs.restore.as_ref().map(|value| value.next_epoch),
        );
        stages.push(Stage {
            inputs,
            progress,
            alignment,
            identity,
        });
    }
    Ok((stages.len() == ids.len()).then_some(stages))
}

async fn propagate_hot(stages: &mut [Stage<'_>], message: StreamMessage) -> LaneResult<()> {
    let cost =
        EnvelopeCost::of_message(&message).map_err(|error| stages[0].identity.failure(error))?;
    let mut handoff = (message, cost);
    for index in 1..stages.len() {
        let (upstream, downstream) = stages.split_at_mut(index);
        let producer = &mut upstream[index - 1];
        producer.dispatch_hot(handoff)?;
        let Some(next) = downstream[0].take_from(producer.inputs)? else {
            return Ok(());
        };
        handoff = next;
    }
    stages
        .last_mut()
        .expect("a proved nonempty chain")
        .dispatch_async(handoff.0)
        .await
}

async fn propagate_control(stages: &mut [Stage<'_>], message: StreamMessage) -> LaneResult<()> {
    stages[0].dispatch_control(message).await?;
    for index in 1..stages.len() {
        let (upstream, downstream) = stages.split_at_mut(index);
        let upstream = &mut upstream[index - 1];
        let downstream = &mut downstream[0];
        while let Some((message, _)) = downstream.take_from(upstream.inputs)? {
            downstream.dispatch_control(message).await?;
        }
    }
    Ok(())
}

async fn finish_terminal(stages: &mut [Stage<'_>]) -> LaneResult<()> {
    if stages[0].inputs.context.job().cancellation().is_cancelled() {
        return Ok(());
    }
    for stage in &*stages {
        if !stage.inputs.ingresses[INGRESS].saw_explicit_eof {
            return Err(stage.identity.failure(CalcFlowError::Internal {
                message: "direct Expression did not forward end-of-input".into(),
            }));
        }
    }
    try_join_all(stages.iter_mut().map(|stage| {
        stage.identity.run(complete_terminal_checkpoint(
            stage.inputs,
            &stage.progress,
            stage.alignment.completed_epoch,
        ))
    }))
    .await?;
    Ok(())
}

impl Stage<'_> {
    async fn wait_for_data(&mut self) -> LaneResult<bool> {
        wait_for_task_gate(
            &mut self.inputs.data_gate,
            &self.inputs.launch_cancel,
            self.inputs.context.job().cancellation(),
            ENTRY_GATE_CLOSED,
        )
        .await
        .map_err(|error| self.identity.failure(error))
    }

    fn take_from(&self, upstream: &mut OperatorTaskInputs) -> LaneResult<Option<Handoff>> {
        if self.inputs.context.job().cancellation().is_cancelled() {
            return Ok(None);
        }
        sync_adapter::direct_sender(upstream)
            .take()
            .map_err(|error| self.identity.failure(error))
    }

    fn dispatch_hot(&mut self, handoff: Handoff) -> LaneResult<()> {
        let result =
            catch_unwind(AssertUnwindSafe(|| self.run_hot(handoff))).map_err(|payload| {
                self.identity.failure(CalcFlowError::TaskPanicked {
                    task_id: self.identity.id.as_u64(),
                    message: panic_message(payload.as_ref()),
                })
            })?;
        result.map_err(|error| self.identity.failure(error))
    }

    fn run_hot(&mut self, (message, cost): Handoff) -> Result<()> {
        if let Some(watermark) = message.as_watermark() {
            let transition = control::evaluate_progress(
                &mut self.progress,
                INGRESS,
                AggregateInput::Watermark(watermark),
            )?;
            sync_adapter::watermark_direct(
                self.inputs,
                transition,
                &mut self.progress.output_frontier,
            )?;
            #[cfg(feature = "benchmark-internals")]
            self.inputs
                .context
                .job()
                .dispatch_trace()
                .complete_watermark(&self.inputs.node_id, watermark.as_micros());
        } else {
            let watermark = control::evaluate_data(&mut self.progress, INGRESS)?;
            let batch = message
                .into_data()
                .expect("hot data carries an Arrow batch");
            sync_adapter::data_direct(self.inputs, batch, cost, watermark)?;
        }
        Ok(())
    }

    async fn dispatch_async(&mut self, message: StreamMessage) -> LaneResult<()> {
        self.identity
            .run(dispatch_or_cancel(
                self.inputs,
                INGRESS,
                message,
                &mut self.progress,
                &mut self.alignment,
            ))
            .await
    }

    async fn dispatch_control(&mut self, message: StreamMessage) -> LaneResult<()> {
        let eof = message.is_end_of_input();
        self.dispatch_async(message).await?;
        if eof && !self.inputs.context.job().cancellation().is_cancelled() {
            self.identity
                .run(finish_sync_outputs(self.inputs, &self.progress))
                .await?;
        }
        Ok(())
    }
}
