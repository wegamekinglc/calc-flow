//! Async runner adapter for prepared synchronous operators.

use std::sync::Arc;

use smallvec::SmallVec;

use super::{
    EnvelopeCost, OperatorEdgeSender, OperatorTaskInputs, control, send_emission_with_cost,
};
use crate::{
    EventTime, IngressProgressSnapshot, Result, StreamMessage,
    operator::{
        PreparedExpression, SyncExpressionOperator,
        rolling_metrics::RollingMetricsRecorder,
        sync_operator::{Emitter, PrepareContext, SyncContext, SyncNode, SyncStreamOperator},
    },
    pipeline::CompiledStreamOperator,
    runtime::streaming::progress::aggregate::ProgressEmissionKind,
};

pub(super) fn is_sync(operator: &CompiledStreamOperator) -> bool {
    matches!(
        operator,
        CompiledStreamOperator::SyncArraySequence(_)
            | CompiledStreamOperator::SyncExpression(_)
            | CompiledStreamOperator::SyncRolling(_)
            | CompiledStreamOperator::SyncUnion(_)
            | CompiledStreamOperator::SyncCrossSection(_)
    )
}

pub(super) async fn prepare(inputs: &mut OperatorTaskInputs) -> Result<()> {
    if !matches!(
        &inputs.operator,
        CompiledStreamOperator::Expression(_)
            | CompiledStreamOperator::NativeSequence(_)
            | CompiledStreamOperator::Rolling(_)
            | CompiledStreamOperator::Union(_)
            | CompiledStreamOperator::CrossSection(_)
    ) {
        return Ok(());
    }
    let owned = std::mem::replace(&mut inputs.operator, CompiledStreamOperator::CheckpointLoan);
    match owned {
        CompiledStreamOperator::Expression(operator) => {
            let prepared = operator
                .prepare_sync(&PrepareContext::new(inputs.context.job()))
                .await?;
            install_prepared_expression(inputs, prepared);
        }
        CompiledStreamOperator::NativeSequence(operator) => {
            inputs.operator = CompiledStreamOperator::SyncArraySequence(Box::new(make_sync_node(
                inputs, operator,
            )));
        }
        CompiledStreamOperator::Rolling(operator) => prepare_rolling(inputs, operator),
        CompiledStreamOperator::Union(operator) => prepare_union(inputs, operator),
        CompiledStreamOperator::CrossSection(operator) => prepare_cross_section(inputs, operator),
        _ => unreachable!(
            "sync preparation only accepts Expression, NativeSequence, Rolling, Union or CrossSection"
        ),
    }
    Ok(())
}

fn ingress_max_rows(inputs: &OperatorTaskInputs) -> Option<usize> {
    inputs
        .ingresses
        .values()
        .next()
        .and_then(|ingress| ingress.receiver.as_ref())
        .and_then(crate::runtime::streaming::local_edge::OperatorEdgeReceiver::budget)
        .map(|budget| budget.max_rows)
}

fn prepare_rolling(inputs: &mut OperatorTaskInputs, operator: crate::RollingOperator) {
    let max_ingress_rows = inputs
        .checkpoint
        .is_none()
        .then(|| ingress_max_rows(inputs))
        .flatten();
    let use_owned_lanes =
        operator.prefers_owned_numeric_lanes(inputs.context.job(), max_ingress_rows);
    if operator.supports_sync() && !use_owned_lanes {
        inputs.operator = CompiledStreamOperator::SyncRolling(Box::new(make_sync_node(
            inputs,
            operator.into_sync(),
        )));
    } else {
        inputs.operator = CompiledStreamOperator::Rolling(operator);
    }
}

fn prepare_union(inputs: &mut OperatorTaskInputs, operator: crate::UnionOperator) {
    match operator.try_into_sync(inputs.ingresses.keys()) {
        Ok(sync_union) => {
            inputs.operator =
                CompiledStreamOperator::SyncUnion(Box::new(make_sync_node(inputs, sync_union)));
        }
        Err(operator) => {
            inputs.operator = CompiledStreamOperator::Union(operator);
        }
    }
}

fn prepare_cross_section(inputs: &mut OperatorTaskInputs, operator: crate::CrossSectionOperator) {
    if operator.supports_sync() && !operator.prefers_parallel_columnar(inputs.context.job()) {
        inputs.operator = CompiledStreamOperator::SyncCrossSection(Box::new(make_sync_node(
            inputs,
            operator.into_sync(),
        )));
    } else {
        inputs.operator = CompiledStreamOperator::CrossSection(operator);
    }
}
pub(super) fn install_prepared_expression(
    inputs: &mut OperatorTaskInputs,
    prepared: PreparedExpression,
) {
    match prepared {
        PreparedExpression::Async(operator) => {
            inputs.operator = CompiledStreamOperator::Expression(operator);
        }
        PreparedExpression::Sync(operator) => install_expression(inputs, operator),
    }
}

pub(super) fn install_expression(
    inputs: &mut OperatorTaskInputs,
    expression: SyncExpressionOperator,
) {
    inputs.operator =
        CompiledStreamOperator::SyncExpression(Box::new(make_sync_node(inputs, expression)));
}

fn make_sync_node<O: SyncStreamOperator>(
    inputs: &mut OperatorTaskInputs,
    operator: O,
) -> SyncNode<O> {
    for (index, ingress) in inputs.ingresses.values_mut().enumerate() {
        ingress.sync_ingress_index = index;
    }
    let node_id: Arc<str> = Arc::from(inputs.node_id.as_str());
    let output_budget = inputs.progress.output_budget(&inputs.outputs);
    let late_metrics: Arc<dyn crate::operator::LateMetricSink> = Arc::new(inputs.progress.clone());
    let context = SyncContext::new(
        inputs.context.job(),
        Arc::clone(&node_id),
        output_budget,
        late_metrics,
    );
    let emitter = Emitter::new(
        node_id,
        &inputs.output_ports,
        std::mem::take(&mut inputs.outputs),
        &inputs.late_output_ports,
    );
    SyncNode::new(operator, context, emitter)
}

pub(super) async fn data(
    inputs: &mut OperatorTaskInputs,
    ingress: usize,
    batch: crate::Batch,
    input_watermark: Option<EventTime>,
    rolling: Option<RollingMetricsRecorder>,
) -> Result<()> {
    // Only the async driver can await the job pool. Session and direct
    // callbacks keep their caller-thread execution contract.
    if let CompiledStreamOperator::SyncExpression(node) = &mut inputs.operator {
        let parallel_out = if node.operator().has_native_expression() {
            node.operator()
                .try_execute_native_parallel(&batch, inputs.context.job())
                .await?
        } else if let Some(program) = node.operator().compiled_expression() {
            program
                .try_parallel(
                    &batch,
                    &inputs.node_id,
                    inputs.context.job(),
                    inputs.context.task_id(),
                )
                .await?
        } else {
            None
        };
        if let Some(output) = parallel_out {
            node.context_mut().set_input_watermark(input_watermark);
            node.context_mut().check_cancelled()?;
            node.emitter_mut().emit(0, output)?;
        } else {
            data_callback(inputs, ingress, batch, input_watermark, rolling.clone())?;
        }
    } else {
        data_callback(inputs, ingress, batch, input_watermark, rolling.clone())?;
    }
    flush(inputs, rolling.as_ref()).await
}

fn data_callback(
    inputs: &mut OperatorTaskInputs,
    ingress: usize,
    batch: crate::Batch,
    input_watermark: Option<EventTime>,
    rolling: Option<RollingMetricsRecorder>,
) -> Result<()> {
    let result = {
        let mut node = node_mut(&mut inputs.operator);
        node.context_mut().set_input_watermark(input_watermark);
        node.context_mut().set_rolling_metrics(rolling);
        node.on_data(ingress, batch)
    };
    if result.is_err() {
        node_mut(&mut inputs.operator).emitter_mut().clear();
    }
    result
}

pub(super) fn data_direct(
    inputs: &mut OperatorTaskInputs,
    batch: crate::Batch,
    cost: EnvelopeCost,
    watermark: Option<EventTime>,
) -> Result<()> {
    inputs.metrics.record_input(cost)?;
    inputs.progress.record_input()?;
    let timer = inputs.metrics.timer();
    let result =
        data_callback(inputs, 0, batch, watermark, None).and_then(|()| flush_direct(inputs));
    inputs
        .progress
        .observe_datafusion_runtime(inputs.operator.datafusion_runtime_initialized());
    result?;
    inputs
        .metrics
        .record_data_completion(&timer, &inputs.progress.snapshot())
}

pub(super) fn watermark_direct(
    inputs: &mut OperatorTaskInputs,
    transition: control::ProgressTransition,
    output_frontier: &mut Option<EventTime>,
) -> Result<()> {
    inputs
        .progress
        .observe_datafusion_runtime(inputs.operator.datafusion_runtime_initialized());
    apply_direct_watermarks(inputs, transition.emissions, transition.previous_watermark)?;
    let frontier = control::advancing_output_frontier(
        &inputs.operator,
        true,
        transition.aggregate_input_frontier,
        &transition.ingress_progress,
        *output_frontier,
    )?;
    if let Some(frontier) = frontier {
        let message = StreamMessage::watermark(frontier);
        let cost = EnvelopeCost::of_message(&message)?;
        accept_direct(inputs, message, cost)?;
        *output_frontier = Some(frontier);
    }
    Ok(())
}

fn apply_direct_watermarks(
    inputs: &mut OperatorTaskInputs,
    emissions: SmallVec<[ProgressEmissionKind; 2]>,
    mut previous: Option<EventTime>,
) -> Result<()> {
    for emission in emissions {
        if let ProgressEmissionKind::Watermark(watermark) = emission {
            let timer = inputs.metrics.timer();
            let mut node = node_mut(&mut inputs.operator);
            node.context_mut().set_input_watermark(previous);
            node.on_watermark(watermark)?;
            flush_direct(inputs)?;
            inputs.metrics.record_watermark(&timer)?;
            previous = Some(watermark);
        }
    }
    Ok(())
}

fn flush_direct(inputs: &mut OperatorTaskInputs) -> Result<()> {
    while let Some(emission) = node_mut(&mut inputs.operator).emitter_mut().pop() {
        accept_direct(inputs, emission.message, emission.cost)?;
        inputs.metrics.record_output(emission.cost)?;
        inputs.progress.record_output()?;
    }
    Ok(())
}

fn accept_direct(
    inputs: &mut OperatorTaskInputs,
    message: StreamMessage,
    cost: EnvelopeCost,
) -> Result<()> {
    let job = inputs.context.job();
    if job.cancellation().is_cancelled() {
        return Err(crate::CalcFlowError::Cancelled {
            run_id: job.job_id().to_string(),
        });
    }
    direct_sender(inputs).handoff(message, cost)
}

pub(super) fn direct_sender(
    inputs: &mut OperatorTaskInputs,
) -> &mut super::super::local_edge::DirectEdgeSender {
    let CompiledStreamOperator::SyncExpression(node) = &mut inputs.operator else {
        unreachable!("the direct chain only installs prepared expressions");
    };
    match node.emitter_mut().outputs_mut() {
        [output] => match output.senders.as_mut_slice() {
            [OperatorEdgeSender::Direct(sender)] => sender,
            _ => unreachable!("the direct chain proved a single direct route"),
        },
        _ => unreachable!("the direct chain proved a single output"),
    }
}

pub(super) async fn progress(
    inputs: &mut OperatorTaskInputs,
    emissions: SmallVec<[ProgressEmissionKind; 2]>,
    mut previous_watermark: Option<EventTime>,
    ingress_progress: IngressProgressSnapshot,
    aggregate_input_frontier: Option<EventTime>,
    output_frontier: &mut Option<EventTime>,
) -> Result<()> {
    inputs
        .progress
        .observe_datafusion_runtime(inputs.operator.datafusion_runtime_initialized());
    let mut emit_idle = false;
    for emission in emissions {
        emit_idle |= runner_emission(inputs, emission, &mut previous_watermark).await?;
    }
    forward_runner_progress(
        inputs,
        aggregate_input_frontier,
        &ingress_progress,
        output_frontier,
        emit_idle,
    )
    .await
}

async fn forward_runner_progress(
    inputs: &mut OperatorTaskInputs,
    aggregate_input_frontier: Option<EventTime>,
    ingress_progress: &IngressProgressSnapshot,
    output_frontier: &mut Option<EventTime>,
    emit_idle: bool,
) -> Result<()> {
    let has_non_late_output = node_mut(&mut inputs.operator)
        .emitter()
        .has_non_late_output();
    if let Some(candidate) = control::advancing_output_frontier(
        &inputs.operator,
        has_non_late_output,
        aggregate_input_frontier,
        ingress_progress,
        *output_frontier,
    )? {
        forward_control(inputs, StreamMessage::watermark(candidate)).await?;
        *output_frontier = Some(candidate);
    }
    if emit_idle && !inputs.operator.suppresses_output_idle() {
        forward_control(inputs, StreamMessage::idle()).await?;
    }
    Ok(())
}

async fn runner_emission(
    inputs: &mut OperatorTaskInputs,
    emission: ProgressEmissionKind,
    previous_watermark: &mut Option<EventTime>,
) -> Result<bool> {
    match emission {
        ProgressEmissionKind::Watermark(watermark) => {
            watermark_callback(inputs, watermark, *previous_watermark).await?;
            *previous_watermark = Some(watermark);
            Ok(false)
        }
        ProgressEmissionKind::Idle => Ok(true),
        ProgressEmissionKind::EndOfInput => Ok(false),
    }
}

async fn watermark_callback(
    inputs: &mut OperatorTaskInputs,
    watermark: EventTime,
    input_watermark: Option<EventTime>,
) -> Result<()> {
    let processing_timer = inputs.metrics.timer();
    let callback = inputs.progress.begin_rolling(
        crate::operator::rolling_metrics::RollingCallback::Watermark,
        inputs.context.job().cancellation(),
    );
    let rolling = callback
        .as_ref()
        .map(|callback| callback.recorder().clone());
    let result = {
        let mut node = node_mut(&mut inputs.operator);
        node.context_mut().set_input_watermark(input_watermark);
        node.context_mut().set_rolling_metrics(rolling.clone());
        node.on_watermark(watermark)
    };
    let result = match result {
        Ok(()) => flush(inputs, rolling.as_ref()).await,
        Err(error) => {
            node_mut(&mut inputs.operator).emitter_mut().clear();
            Err(error)
        }
    };
    if let Some(callback) = callback {
        callback.complete(&result);
    }
    result?;
    inputs.metrics.record_watermark(&processing_timer)
}

pub(super) async fn end(
    inputs: &mut OperatorTaskInputs,
    input_watermark: Option<EventTime>,
    rolling: Option<RollingMetricsRecorder>,
) -> Result<()> {
    let result = {
        let mut node = node_mut(&mut inputs.operator);
        node.context_mut().set_input_watermark(input_watermark);
        node.context_mut().set_rolling_metrics(rolling.clone());
        node.on_end()
    };
    match result {
        Ok(()) => flush(inputs, rolling.as_ref()).await,
        Err(error) => {
            node_mut(&mut inputs.operator).emitter_mut().clear();
            Err(error)
        }
    }
}

async fn flush(
    inputs: &mut OperatorTaskInputs,
    observation: Option<&RollingMetricsRecorder>,
) -> Result<()> {
    let OperatorTaskInputs {
        operator,
        context,
        metrics,
        progress,
        ..
    } = inputs;
    loop {
        let Some(emission) = node_mut(operator).emitter_mut().pop() else {
            return Ok(());
        };
        let mut node = node_mut(operator);
        let output = node
            .emitter_mut()
            .output_mut(emission.port)
            .expect("validated emission port");
        let cost = emission.cost;
        send_emission_with_cost(
            &mut output.senders,
            emission.message,
            cost,
            context.job().cancellation(),
            context.job().job_id(),
            observation,
        )
        .await?;
        metrics.record_output(emission.cost)?;
        progress.record_output()?;
    }
}

pub(super) async fn forward_control(
    inputs: &mut OperatorTaskInputs,
    message: StreamMessage,
) -> Result<()> {
    let OperatorTaskInputs {
        operator, context, ..
    } = inputs;
    let cost = EnvelopeCost::of_message(&message)?;
    let cancellation = context.job().cancellation();
    let job_id = context.job().job_id();
    let mut node = node_mut(operator);
    let outputs = node.emitter_mut().outputs_mut();
    let last_eligible = outputs
        .iter()
        .rposition(|output| control::forwards_control(output.late, &message));
    let Some(last_index) = last_eligible else {
        return Ok(());
    };
    for output in &mut outputs[..last_index] {
        if control::forwards_control(output.late, &message) {
            send_emission_with_cost(
                &mut output.senders,
                message.clone(),
                cost,
                cancellation,
                job_id,
                None,
            )
            .await?;
        }
    }
    send_emission_with_cost(
        &mut outputs[last_index].senders,
        message,
        cost,
        cancellation,
        job_id,
        None,
    )
    .await
}

fn begin_session_metrics(
    inputs: &mut OperatorTaskInputs,
    message: &StreamMessage,
) -> Result<Option<crate::runtime::streaming::metrics::MetricsTimer>> {
    if !inputs.metrics.is_recording() {
        return Ok(None);
    }
    let cost = EnvelopeCost::of_message(message)?;
    inputs.metrics.record_input(cost)?;
    inputs.progress.record_input()?;
    Ok(Some(inputs.metrics.timer()))
}

pub(super) fn data_session(
    inputs: &mut OperatorTaskInputs,
    ingress: usize,
    message: &StreamMessage,
    input_watermark: Option<EventTime>,
) -> Result<()> {
    let batch = message
        .as_data()
        .expect("session data message carries a batch")
        .clone();
    let timer = begin_session_metrics(inputs, message)?;
    let callback = inputs.progress.begin_rolling(
        crate::operator::rolling_metrics::RollingCallback::Data,
        inputs.context.job().cancellation(),
    );
    if let Some(callback) = &callback {
        callback.recorder().add(
            crate::operator::rolling_metrics::RollingWork::InputRows,
            batch.num_rows(),
        );
    }
    let rolling = callback
        .as_ref()
        .map(|callback| callback.recorder().clone());
    let result = data_callback(inputs, ingress, batch, input_watermark, rolling)
        .and_then(|()| flush_session(inputs));
    if let Some(callback) = callback {
        callback.complete(&result);
    }
    if timer.is_some() {
        inputs
            .progress
            .observe_datafusion_runtime(inputs.operator.datafusion_runtime_initialized());
    }
    result?;
    if let Some(timer) = timer {
        inputs
            .metrics
            .record_data_completion(&timer, &inputs.progress.snapshot())?;
    }
    Ok(())
}

pub(super) fn progress_session(
    inputs: &mut OperatorTaskInputs,
    emissions: SmallVec<[ProgressEmissionKind; 2]>,
    mut previous_watermark: Option<EventTime>,
    ingress_progress: &IngressProgressSnapshot,
    aggregate_input_frontier: Option<EventTime>,
    output_frontier: &mut Option<EventTime>,
) -> Result<()> {
    inputs
        .progress
        .observe_datafusion_runtime(inputs.operator.datafusion_runtime_initialized());
    let mut emit_idle = false;
    for emission in emissions {
        emit_idle |= session_emission(inputs, emission, &mut previous_watermark)?;
    }
    forward_session_progress(
        inputs,
        aggregate_input_frontier,
        ingress_progress,
        output_frontier,
        emit_idle,
    )
}

fn forward_session_progress(
    inputs: &mut OperatorTaskInputs,
    aggregate_input_frontier: Option<EventTime>,
    ingress_progress: &IngressProgressSnapshot,
    output_frontier: &mut Option<EventTime>,
    emit_idle: bool,
) -> Result<()> {
    let has_non_late_output = node_mut(&mut inputs.operator)
        .emitter()
        .has_non_late_output();
    if let Some(candidate) = control::advancing_output_frontier(
        &inputs.operator,
        has_non_late_output,
        aggregate_input_frontier,
        ingress_progress,
        *output_frontier,
    )? {
        forward_control_session(inputs, &StreamMessage::watermark(candidate))?;
        *output_frontier = Some(candidate);
    }
    if emit_idle && !inputs.operator.suppresses_output_idle() {
        forward_control_session(inputs, &StreamMessage::idle())?;
    }
    Ok(())
}

fn session_emission(
    inputs: &mut OperatorTaskInputs,
    emission: ProgressEmissionKind,
    previous_watermark: &mut Option<EventTime>,
) -> Result<bool> {
    match emission {
        ProgressEmissionKind::Watermark(watermark) => {
            watermark_session(inputs, watermark, *previous_watermark)?;
            *previous_watermark = Some(watermark);
            Ok(false)
        }
        ProgressEmissionKind::Idle => Ok(true),
        ProgressEmissionKind::EndOfInput => Ok(false),
    }
}

fn watermark_session(
    inputs: &mut OperatorTaskInputs,
    watermark: EventTime,
    input_watermark: Option<EventTime>,
) -> Result<()> {
    let timer = inputs
        .metrics
        .is_recording()
        .then(|| inputs.metrics.timer());
    let callback = inputs.progress.begin_rolling(
        crate::operator::rolling_metrics::RollingCallback::Watermark,
        inputs.context.job().cancellation(),
    );
    let rolling = callback
        .as_ref()
        .map(|callback| callback.recorder().clone());
    let result = {
        let mut node = node_mut(&mut inputs.operator);
        node.context_mut().set_input_watermark(input_watermark);
        node.context_mut().set_rolling_metrics(rolling);
        node.on_watermark(watermark)
    }
    .and_then(|()| flush_session(inputs));
    if let Some(callback) = callback {
        callback.complete(&result);
    }
    result?;
    if let Some(timer) = timer {
        inputs.metrics.record_watermark(&timer)?;
    }
    Ok(())
}

pub(super) fn end_session(
    inputs: &mut OperatorTaskInputs,
    input_watermark: Option<EventTime>,
) -> Result<()> {
    inputs.progress.record_on_end()?;
    let callback = inputs.progress.begin_rolling(
        crate::operator::rolling_metrics::RollingCallback::End,
        inputs.context.job().cancellation(),
    );
    let rolling = callback
        .as_ref()
        .map(|callback| callback.recorder().clone());
    let result = {
        let mut node = node_mut(&mut inputs.operator);
        node.context_mut().set_input_watermark(input_watermark);
        node.context_mut().set_rolling_metrics(rolling);
        node.on_end()
    }
    .and_then(|()| flush_session(inputs));
    if let Some(callback) = callback {
        callback.complete(&result);
    }
    result?;
    forward_control_session(inputs, &StreamMessage::end_of_input())?;
    inputs.progress.mark_ended();
    Ok(())
}

fn flush_session(inputs: &mut OperatorTaskInputs) -> Result<()> {
    let OperatorTaskInputs {
        operator,
        metrics,
        progress,
        ..
    } = inputs;
    let recording = metrics.is_recording();
    loop {
        let Some(emission) = node_mut(operator).emitter_mut().pop() else {
            return Ok(());
        };
        let mut node = node_mut(operator);
        let output = node
            .emitter_mut()
            .output_mut(emission.port)
            .expect("validated session emission port");
        let Some((last, rest)) = output.senders.split_last_mut() else {
            return Err(crate::CalcFlowError::Internal {
                message: "validated session emission lost its routes".into(),
            });
        };
        for sender in rest {
            sender.send_session(emission.message.clone(), &emission.cost)?;
        }
        last.send_session(emission.message, &emission.cost)?;
        if recording {
            metrics.record_output(emission.cost)?;
            progress.record_output()?;
        }
    }
}

pub(super) fn all_outputs_session(operator: &CompiledStreamOperator) -> bool {
    let emitter = match operator {
        CompiledStreamOperator::SyncArraySequence(node) => node.emitter(),
        CompiledStreamOperator::SyncExpression(node) => node.emitter(),
        CompiledStreamOperator::SyncRolling(node) => node.emitter(),
        CompiledStreamOperator::SyncUnion(node) => node.emitter(),
        CompiledStreamOperator::SyncCrossSection(node) => node.emitter(),
        _ => return false,
    };
    emitter.outputs().iter().all(|output| {
        output
            .senders
            .iter()
            .all(|sender| matches!(sender, OperatorEdgeSender::Session(_)))
    })
}

fn forward_control_session(inputs: &mut OperatorTaskInputs, message: &StreamMessage) -> Result<()> {
    let cost = EnvelopeCost::of_message(message)?;
    for output in node_mut(&mut inputs.operator).emitter_mut().outputs_mut() {
        if !control::forwards_control(output.late, message) {
            continue;
        }
        for sender in &mut output.senders {
            sender.send_session(message.clone(), &cost)?;
        }
    }
    Ok(())
}

pub(super) fn recycle(operator: &mut CompiledStreamOperator, batch: crate::Batch) {
    if let CompiledStreamOperator::SyncArraySequence(node) = operator {
        node.recycle(batch);
    } else if let CompiledStreamOperator::SyncExpression(node) = operator {
        node.recycle(batch);
    } else if let CompiledStreamOperator::SyncRolling(node) = operator {
        node.recycle(batch);
    }
}

enum SyncOperatorNodeRef<'a> {
    ArraySequence(&'a mut SyncNode<crate::array::NativeStreamOperator>),
    Expression(&'a mut SyncNode<SyncExpressionOperator>),
    Rolling(&'a mut SyncNode<crate::operator::rolling::sync::SyncRollingOperator>),
    Union(&'a mut SyncNode<crate::operator::union::SyncUnionOperator>),
    CrossSection(&'a mut SyncNode<crate::operator::cross_section::sync::SyncCrossSectionOperator>),
}

impl SyncOperatorNodeRef<'_> {
    fn context_mut(&mut self) -> &mut SyncContext<'static> {
        match self {
            Self::ArraySequence(node) => node.context_mut(),
            Self::Expression(node) => node.context_mut(),
            Self::Rolling(node) => node.context_mut(),
            Self::Union(node) => node.context_mut(),
            Self::CrossSection(node) => node.context_mut(),
        }
    }

    fn emitter(&self) -> &Emitter {
        match self {
            Self::ArraySequence(node) => node.emitter(),
            Self::Expression(node) => node.emitter(),
            Self::Rolling(node) => node.emitter(),
            Self::Union(node) => node.emitter(),
            Self::CrossSection(node) => node.emitter(),
        }
    }

    fn emitter_mut(&mut self) -> &mut Emitter {
        match self {
            Self::ArraySequence(node) => node.emitter_mut(),
            Self::Expression(node) => node.emitter_mut(),
            Self::Rolling(node) => node.emitter_mut(),
            Self::Union(node) => node.emitter_mut(),
            Self::CrossSection(node) => node.emitter_mut(),
        }
    }

    fn on_data(&mut self, ingress: usize, batch: crate::Batch) -> Result<()> {
        match self {
            Self::ArraySequence(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_data(ingress, batch, context, emitter)
            }
            Self::Expression(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_data(ingress, batch, context, emitter)
            }
            Self::Rolling(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_data(ingress, batch, context, emitter)
            }
            Self::Union(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_data(ingress, batch, context, emitter)
            }
            Self::CrossSection(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_data(ingress, batch, context, emitter)
            }
        }
    }

    fn on_watermark(&mut self, watermark: EventTime) -> Result<()> {
        match self {
            Self::ArraySequence(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_watermark(watermark, context, emitter)
            }
            Self::Expression(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_watermark(watermark, context, emitter)
            }
            Self::Rolling(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_watermark(watermark, context, emitter)
            }
            Self::Union(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_watermark(watermark, context, emitter)
            }
            Self::CrossSection(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_watermark(watermark, context, emitter)
            }
        }
    }

    fn on_end(&mut self) -> Result<()> {
        match self {
            Self::ArraySequence(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_end(context, emitter)
            }
            Self::Expression(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_end(context, emitter)
            }
            Self::Rolling(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_end(context, emitter)
            }
            Self::Union(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_end(context, emitter)
            }
            Self::CrossSection(node) => {
                let (operator, context, emitter) = node.parts_mut();
                operator.on_end(context, emitter)
            }
        }
    }
}

fn node_mut(operator: &mut CompiledStreamOperator) -> SyncOperatorNodeRef<'_> {
    match operator {
        CompiledStreamOperator::SyncArraySequence(node) => SyncOperatorNodeRef::ArraySequence(node),
        CompiledStreamOperator::SyncExpression(node) => SyncOperatorNodeRef::Expression(node),
        CompiledStreamOperator::SyncRolling(node) => SyncOperatorNodeRef::Rolling(node),
        CompiledStreamOperator::SyncUnion(node) => SyncOperatorNodeRef::Union(node),
        CompiledStreamOperator::SyncCrossSection(node) => SyncOperatorNodeRef::CrossSection(node),
        _ => unreachable!("sync adapter called for an async operator"),
    }
}
