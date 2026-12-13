//! Compute a Float64 scale followed by an offset without a temporary array.

use std::sync::Arc;

use datafusion::{
    arrow::{
        array::{ArrayRef, AsArray, Float64Array},
        datatypes::{DataType, Float64Type, Schema, SchemaRef},
        record_batch::RecordBatch,
    },
    common::{Result, ScalarValue},
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, Column, Literal},
        projection::Projector,
    },
};

pub(super) struct ScaledProjection {
    schema: SchemaRef,
    columns: Vec<OutputColumn>,
}

enum OutputColumn {
    Input(usize),
    Scaled {
        index: usize,
        factor: f64,
        offset: f64,
    },
}

impl ScaledProjection {
    pub(super) fn try_new(projector: &Projector, input: &Schema) -> Option<Self> {
        let columns = projector
            .projection()
            .iter()
            .map(|item| OutputColumn::from_expr(item.expr.as_ref(), input))
            .collect::<Option<Vec<_>>>()?;
        columns
            .iter()
            .any(|column| matches!(column, OutputColumn::Scaled { .. }))
            .then(|| Self {
                schema: Arc::clone(projector.output_schema()),
                columns,
            })
    }

    pub(super) fn project(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let arrays = self
            .columns
            .iter()
            .map(|column| column.evaluate(batch))
            .collect();
        Ok(RecordBatch::try_new(Arc::clone(&self.schema), arrays)?)
    }
}

impl OutputColumn {
    fn from_expr(expr: &dyn PhysicalExpr, input: &Schema) -> Option<Self> {
        if let Some(column) = expr.downcast_ref::<Column>() {
            return Some(Self::Input(column.index()));
        }
        let (product, offset) = with_literal(expr, Operator::Plus)?;
        let (source, factor) = with_literal(product, Operator::Multiply)?;
        let index = source.downcast_ref::<Column>()?.index();
        (input.field(index).data_type() == &DataType::Float64).then_some(Self::Scaled {
            index,
            factor,
            offset,
        })
    }

    fn evaluate(&self, batch: &RecordBatch) -> ArrayRef {
        match *self {
            Self::Input(index) => Arc::clone(batch.column(index)),
            Self::Scaled {
                index,
                factor,
                offset,
            } => {
                let source = batch.column(index).as_primitive::<Float64Type>();
                // Preserve the rounding of the two original operations.
                let output: Float64Array = source.unary(|value| value * factor + offset);
                Arc::new(output)
            }
        }
    }
}

fn with_literal(expr: &dyn PhysicalExpr, op: Operator) -> Option<(&dyn PhysicalExpr, f64)> {
    let binary = expr.downcast_ref::<BinaryExpr>()?;
    if *binary.op() != op {
        return None;
    }
    let ScalarValue::Float64(Some(value)) = binary.right().downcast_ref::<Literal>()?.value()
    else {
        return None;
    };
    Some((binary.left().as_ref(), *value))
}
