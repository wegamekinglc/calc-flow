//! Physical output columns composed with retained payload layouts.

#[cfg(test)]
use std::ops::Range;
use std::sync::Arc;

#[cfg(test)]
use datafusion::arrow::{
    array::ArrayRef,
    record_batch::{RecordBatch, RecordBatchOptions},
};

use super::{HotProjection, StreamJoinOperator, operator_error};
#[cfg(test)]
use super::{materialization::JoinOutput, output_gather};
use crate::{BatchKind, Port, Result};
use datafusion::arrow::datatypes::SchemaRef;

#[cfg(test)]
pub(super) mod tests;

pub(super) enum HotOutputPacking {
    PerMorsel,
    TerminalHot,
}

impl StreamJoinOperator {
    pub(crate) fn hot_projection_supported(&self) -> bool {
        super::hot::projection_kind(self).is_some()
    }

    pub(crate) fn set_hot_projection(
        &mut self,
        projection: HotProjection,
        schema: SchemaRef,
    ) -> Result<()> {
        self.output_ports[0] =
            Port::with_schema_ref("output", BatchKind::Table, true, Some(schema))?;
        self.output_columns = None;
        self.hot_projection = Some(projection);
        self.hot_output_packing = HotOutputPacking::PerMorsel;
        Ok(())
    }

    pub(crate) fn set_terminal_hot_output_packing(&mut self, terminal: bool) {
        self.hot_output_packing = if terminal
            && self.hot_projection.is_some()
            && matches!(
                super::hot::projection_kind(self),
                Some(super::hot::HotKind::Equi | super::hot::HotKind::Band)
            ) {
            HotOutputPacking::TerminalHot
        } else {
            HotOutputPacking::PerMorsel
        };
    }

    pub(crate) const fn terminal_hot_output_packing(&self) -> bool {
        matches!(self.hot_output_packing, HotOutputPacking::TerminalHot)
    }

    /// Installs physical columns after logical validation; admission keeps its
    /// complete input schemas and frozen V1 logical charges.
    pub(crate) fn set_output_projection(&mut self, columns: Vec<usize>) -> Result<()> {
        let output = self.projection_port(&columns)?;
        #[cfg(test)]
        {
            let layout = super::state_projection::Layout::new(self, &columns)?;
            if layout.is_some() {
                self.validate_fresh_projection()?;
            }
            let physical = if let Some(layout) = &layout {
                layout.output_columns(&columns, self.input_schema(0).fields().len())
            } else {
                columns
            };
            self.rebind_checkpoint_layout(layout.as_ref())?;
            self.output_ports[0] = output;
            self.output_columns = Some(physical.into());
            self.payload_projection = layout.map(Arc::new);
            Ok(())
        }
        #[cfg(not(test))]
        {
            self.output_ports[0] = output;
            self.output_columns = Some(columns.into());
            Ok(())
        }
    }

    fn projection_port(&self, columns: &[usize]) -> Result<Port> {
        let schema = self
            .logical_output_schema
            .project(columns)
            .map_err(|error| {
                operator_error(&self.name, &format!("output projection failed: {error}"))
            })?;
        Port::with_schema_ref("output", BatchKind::Table, true, Some(Arc::new(schema)))
    }

    #[cfg(test)]
    pub(super) fn validate_fresh_projection(&self) -> Result<()> {
        if self.state.next_left_row_id != 0
            || self.state.next_right_row_id != 0
            || self.state.last_checkpoint_epoch.is_some()
            || self.state.ended
        {
            return Err(operator_error(
                &self.name,
                "retained projection requires a fresh Join",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn materialize(output: &JoinOutput<'_>, range: Range<usize>) -> Result<RecordBatch> {
    let selected = output.matched.slice(range);
    let matched: &dyn super::matches::Matches = &selected;
    if matched.is_empty() {
        return Ok(RecordBatch::new_empty(Arc::clone(output.schema)));
    }
    let columns = if output.schema.fields().is_empty() {
        Vec::new()
    } else {
        gather_columns(output, matched)?
    };
    RecordBatch::try_new_with_options(
        Arc::clone(output.schema),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(matched.len())),
    )
    .map_err(|error| {
        operator_error(
            output.operator_id,
            &format!("output projection failed: {error}"),
        )
    })
}

#[cfg(test)]
fn gather_columns(
    output: &JoinOutput<'_>,
    matched: &dyn super::matches::Matches,
) -> Result<Vec<ArrayRef>> {
    let left_width = output.records(&matched.pair(0)).0.num_columns();
    let mut cursor = output.admitted.cursor();
    let mut retained = output.opposite.cursor();
    let incoming =
        output_gather::SideGather::new(matched.iter().map(|pair| cursor.payload(pair.pos)));
    let opposite = output_gather::SideGather::new(
        matched
            .iter()
            .map(|pair| retained.payload(pair.opposite_index)),
    );
    let (left_gather, right_gather) = if output.incoming_is_left {
        (incoming, opposite)
    } else {
        (opposite, incoming)
    };
    output
        .schema
        .fields()
        .iter()
        .enumerate()
        .map(|(ordinal, field)| {
            let index = output.logical_column(ordinal);
            let (gather, payload_index) = if index < left_width {
                (left_gather.as_ref(), index)
            } else {
                (right_gather.as_ref(), index - left_width)
            };
            output_gather::column(gather, payload_index, field.data_type())
        })
        .collect()
}
