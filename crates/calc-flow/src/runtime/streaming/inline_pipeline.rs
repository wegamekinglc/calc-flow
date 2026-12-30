use super::{
    operator_task::caller_driven::{CallerDrivenOperator, drain_one_sync_node},
    supervisor::PreparedLogicalTask,
};
use crate::Result;

pub(in crate::runtime::streaming) type SharedInlinePipeline = Box<InlinePipeline>;

pub(in crate::runtime::streaming) struct InlinePipeline {
    nodes: Vec<CallerDrivenOperator>,
    reservations: Vec<PreparedLogicalTask>,
    sync_prefix: usize,
}

impl InlinePipeline {
    #[allow(
        clippy::unnecessary_box_returns,
        reason = "boxed inline pipeline keeps SourceTaskInputs small on the stack"
    )]
    pub(in crate::runtime::streaming) fn new_shared(
        nodes: Vec<CallerDrivenOperator>,
        reservations: Vec<PreparedLogicalTask>,
        _allow_async: bool,
    ) -> SharedInlinePipeline {
        let sync_prefix = nodes
            .iter()
            .take_while(|node| node.is_sync() && node.is_sync_session_only())
            .count();
        Box::new(Self {
            nodes,
            reservations,
            sync_prefix,
        })
    }

    pub(in crate::runtime::streaming) async fn drain(&mut self) -> Result<()> {
        if self.nodes.iter().any(|node| !node.data_gate_open()) {
            return Ok(());
        }
        for index in 0..self.sync_prefix {
            if let Err(error) = drain_one_sync_node(&mut self.nodes, index) {
                return Err(self.fail_node(index, error).await);
            }
        }
        for index in self.sync_prefix..self.nodes.len() {
            if let Err(error) = self.nodes[index].drain().await {
                return Err(self.fail_node(index, error).await);
            }
        }
        Ok(())
    }

    async fn fail_node(
        &mut self,
        index: usize,
        error: crate::CalcFlowError,
    ) -> crate::CalcFlowError {
        if matches!(error, crate::CalcFlowError::Cancelled { .. }) {
            return error;
        }
        let source_error = crate::CalcFlowError::Operator {
            node_id: self.nodes[index].node_id().to_owned(),
            message: error.to_string(),
        };
        self.reservations.remove(index).fail(error).await;
        source_error
    }
}
