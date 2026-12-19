//! Evaluate a compiled predicate or select rows directly for masked `UInt64` equality.

use std::sync::Arc;

use datafusion::{
    arrow::{
        array::{Array, ArrayRef, BooleanArray},
        buffer::BooleanBuffer,
        datatypes::{DataType, Schema},
        record_batch::RecordBatch,
    },
    common::{Result, ScalarValue, cast::as_uint64_array},
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, Column, Literal},
    },
};

use super::selection;

#[derive(Clone)]
pub(super) enum Predicate {
    General(Arc<dyn PhysicalExpr>),
    MaskedEq {
        index: usize,
        mask: u64,
        expected: u64,
    },
}

impl Predicate {
    pub(super) fn new(expr: &Arc<dyn PhysicalExpr>, input: &Schema) -> Self {
        Self::masked_eq(expr.as_ref(), input).unwrap_or_else(|| Self::General(Arc::clone(expr)))
    }

    fn masked_eq(expr: &dyn PhysicalExpr, input: &Schema) -> Option<Self> {
        let (masked, expected) = with_literal(expr, Operator::Eq)?;
        let (column, mask) = with_literal(masked, Operator::BitwiseAnd)?;
        let index = column.downcast_ref::<Column>()?.index();
        (input.fields().get(index)?.data_type() == &DataType::UInt64).then_some(Self::MaskedEq {
            index,
            mask,
            expected,
        })
    }

    // Only total, row-independent comparisons have a fixed scratch bound.
    // A general physical expression could allocate, fail or depend on batch size.
    pub(super) fn can_split(&self) -> bool {
        let Self::General(expr) = self else {
            return true;
        };
        let Some(binary) = expr.downcast_ref::<BinaryExpr>() else {
            return false;
        };
        if !matches!(
            binary.op(),
            Operator::Eq
                | Operator::NotEq
                | Operator::Lt
                | Operator::LtEq
                | Operator::Gt
                | Operator::GtEq
        ) {
            return false;
        }
        let left = binary.left().as_ref();
        let right = binary.right().as_ref();
        [(left, right), (right, left)]
            .iter()
            .any(|(column, scalar)| {
                column.downcast_ref::<Column>().is_some()
                    && scalar.downcast_ref::<Literal>().is_some_and(|literal| {
                        matches!(
                            literal.value(),
                            ScalarValue::UInt64(Some(_))
                                | ScalarValue::Int64(Some(_))
                                | ScalarValue::Float64(Some(_))
                        )
                    })
            })
    }

    pub(super) fn try_masked_pair(
        &self,
        record: &RecordBatch,
        output: selection::PairOutput<'_>,
    ) -> Result<Option<RecordBatch>> {
        let Self::MaskedEq {
            index,
            mask,
            expected,
        } = self
        else {
            return Ok(None);
        };
        if record.num_rows() < selection::MIN_PAIR_ROWS || !selection::supports_pair(record) {
            return Ok(None);
        }
        let values = as_uint64_array(record.column(*index))?.values();
        Ok(Some(selection::filter_masked_pair(
            record, values, *mask, *expected, output,
        )?))
    }

    pub(super) fn evaluate(&self, record: &RecordBatch) -> Result<ArrayRef> {
        match self {
            Self::General(expr) => expr.evaluate(record)?.into_array(record.num_rows()),
            Self::MaskedEq {
                index,
                mask,
                expected,
            } => {
                let column = as_uint64_array(record.column(*index))?;
                let values = column.values();
                let bits =
                    BooleanBuffer::collect_bool(values.len(), |i| values[i] & *mask == *expected);
                Ok(Arc::new(BooleanArray::new(bits, column.nulls().cloned())))
            }
        }
    }
}

// Both equality and bitwise AND commute, including when the column is nullable.
fn with_literal(expr: &dyn PhysicalExpr, op: Operator) -> Option<(&dyn PhysicalExpr, u64)> {
    let binary = expr.downcast_ref::<BinaryExpr>()?;
    if *binary.op() != op {
        return None;
    }
    let (left, right) = (binary.left().as_ref(), binary.right().as_ref());
    [(left, right), (right, left)]
        .into_iter()
        .find_map(|(other, literal)| {
            let ScalarValue::UInt64(Some(value)) = literal.downcast_ref::<Literal>()?.value()
            else {
                return None;
            };
            Some((other, *value))
        })
}
