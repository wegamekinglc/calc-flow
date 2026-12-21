//! Compute a Float64 scale followed by an offset without a temporary array.

use std::{ops::Range, sync::Arc};

use datafusion::{
    arrow::{
        array::{Array, ArrayRef, AsArray, Float64Array},
        buffer::ScalarBuffer,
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

#[derive(Clone)]
pub(super) struct ScaledProjection {
    schema: SchemaRef,
    columns: Vec<OutputColumn>,
}

#[derive(Clone, Copy)]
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

    pub(super) fn compose_leading_columns(&self, indices: &[usize]) -> Option<Self> {
        let columns = self
            .columns
            .iter()
            .map(|column| column.remap(indices))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            schema: Arc::clone(&self.schema),
            columns,
        })
    }

    pub(super) fn scaled_column_count(&self) -> usize {
        self.columns
            .iter()
            .filter(|column| matches!(column, OutputColumn::Scaled { .. }))
            .count()
    }

    pub(super) fn project(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        self.project_slice(batch, 0..batch.num_rows())
    }

    pub(super) fn project_slice(
        &self,
        batch: &RecordBatch,
        range: Range<usize>,
    ) -> Result<RecordBatch> {
        let arrays = self
            .columns
            .iter()
            .map(|column| column.evaluate_slice(batch, &range))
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

    fn remap(self, indices: &[usize]) -> Option<Self> {
        match self {
            Self::Input(index) => Some(Self::Input(*indices.get(index)?)),
            Self::Scaled {
                index,
                factor,
                offset,
            } => Some(Self::Scaled {
                index: *indices.get(index)?,
                factor,
                offset,
            }),
        }
    }

    fn evaluate_slice(&self, batch: &RecordBatch, range: &Range<usize>) -> ArrayRef {
        match *self {
            Self::Input(index) => {
                let col = batch.column(index);
                if range.start == 0 && range.end == batch.num_rows() {
                    Arc::clone(col)
                } else {
                    col.slice(range.start, range.len())
                }
            }
            Self::Scaled {
                index,
                factor,
                offset,
            } => eval_scaled_slice(
                batch.column(index).as_primitive::<Float64Type>(),
                range,
                factor,
                offset,
            ),
        }
    }
}

fn eval_scaled_slice(
    source: &Float64Array,
    range: &Range<usize>,
    factor: f64,
    offset: f64,
) -> ArrayRef {
    // Preserve the exact IEEE-754 rounding of the two original operations.
    let values = &source.values()[range.clone()];
    let out: Vec<f64> = values
        .iter()
        .map(|&value| value * factor + offset)
        .collect();
    let nulls = source
        .nulls()
        .map(|nulls| nulls.slice(range.start, range.len()));
    Arc::new(Float64Array::new(ScalarBuffer::from(out), nulls))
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
