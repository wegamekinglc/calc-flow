//! Share bound arithmetic across outputs without allocating a chunk per intermediate.

use std::{ops::Range, sync::Arc};

use datafusion::arrow::{
    array::{Array, ArrayRef, Float64Array},
    record_batch::RecordBatch,
};

use super::{
    eval::f64_col,
    ir::{BinArith, FloatExpr, OutputCol},
};

// At most 16 KiB of intermediate values per active chunk. Bound the linear
// search for duplicate expressions independently of the projection width.
const WIDTH: usize = 64;
const MAX_VALUES: usize = 32;
const MAX_OUTPUTS: usize = 8;
type Tile = [f64; WIDTH];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    Input(usize),
    Literal(u64),
    Binary(BinArith, usize, usize),
    ScaledProduct(usize, usize, u64),
}

#[derive(Default)]
pub(super) struct MultiOutput {
    values: Vec<Value>,
    // Distinct result slots and the (projection position, result index) mapping.
    results: Vec<usize>,
    outputs: Vec<(usize, usize)>,
}

impl MultiOutput {
    pub(super) fn bind(cols: &[OutputCol], lanes: usize) -> Option<Self> {
        if cols.len() < 2 {
            return None;
        }
        let mut plan = Self::default();
        let mut steps = 0;
        for (position, col) in cols.iter().enumerate() {
            let OutputCol::Float(expr) = col else {
                continue;
            };
            steps += plan.add_output(position, expr);
            if plan.outputs.len() == MAX_OUTPUTS {
                break;
            }
        }
        // In one lane, copying inputs into tiles only pays off when we can
        // reuse a computed value. Repeated input columns alone do not count.
        let admitted = plan.outputs.len() >= 2 && (lanes > 1 || plan.distinct_steps() < steps);
        admitted.then_some(plan)
    }

    fn add_output(&mut self, position: usize, expr: &FloatExpr) -> usize {
        let start = self.values.len();
        let Some((slot, steps)) = self.output(expr) else {
            self.values.truncate(start);
            return 0;
        };
        let index = self
            .results
            .iter()
            .position(|&id| id == slot)
            .unwrap_or_else(|| {
                self.results.push(slot);
                self.results.len() - 1
            });
        self.outputs.push((position, index));
        steps
    }

    fn distinct_steps(&self) -> usize {
        self.values
            .iter()
            .filter(|v| matches!(v, Value::Binary(..) | Value::ScaledProduct(..)))
            .count()
    }

    fn intern(&mut self, value: Value) -> Option<usize> {
        if let Some(slot) = self.values.iter().position(|&v| v == value) {
            return Some(slot);
        }
        if self.values.len() == MAX_VALUES {
            return None;
        }
        self.values.push(value);
        Some(self.values.len() - 1)
    }

    fn output(&mut self, expr: &FloatExpr) -> Option<(usize, usize)> {
        let FloatExpr::Binary { op, left, right } = expr else {
            return None;
        };
        if let Some(slot) = self.scaled_product(*op, left, right) {
            return Some((slot, 1));
        }
        // Leave simple column operations and affine chains to the existing
        // single-output loops. A larger tree has at least three binary nodes.
        if !matches!(left.as_ref(), FloatExpr::Binary { .. })
            && !matches!(right.as_ref(), FloatExpr::Binary { .. })
        {
            return None;
        }
        let (slot, ops) = self.lower(expr)?;
        (ops >= 3).then_some((slot, ops))
    }

    fn scaled_product(
        &mut self,
        op: BinArith,
        left: &FloatExpr,
        right: &FloatExpr,
    ) -> Option<usize> {
        let (
            BinArith::Div,
            FloatExpr::Binary {
                op: BinArith::Mul,
                left: a,
                right: b,
            },
            FloatExpr::Lit(divisor),
        ) = (op, left, right)
        else {
            return None;
        };
        let (FloatExpr::Col(x), FloatExpr::Col(y)) = (a.as_ref(), b.as_ref()) else {
            return None;
        };
        let a = self.intern(Value::Input(*x))?;
        let b = self.intern(Value::Input(*y))?;
        self.intern(Value::ScaledProduct(a, b, divisor.to_bits()))
    }

    fn lower(&mut self, expr: &FloatExpr) -> Option<(usize, usize)> {
        let (value, ops) = match expr {
            FloatExpr::Col(i) => (Value::Input(*i), 0),
            // Preserve the sign of zero and the exact floating-point representation.
            FloatExpr::Lit(x) => (Value::Literal(x.to_bits()), 0),
            FloatExpr::Binary { op, left, right } => {
                let (a, lhs) = self.lower(left)?;
                let (b, rhs) = self.lower(right)?;
                (Value::Binary(*op, a, b), lhs + rhs + 1)
            }
            _ => return None,
        };
        Some((self.intern(value)?, ops))
    }

    fn prepare_inputs<'a>(
        &self,
        batch: &'a RecordBatch,
        range: &Range<usize>,
        tiles: &mut [Tile],
    ) -> Option<Vec<(usize, &'a [f64])>> {
        let mut inputs = Vec::new();
        for (slot, &value) in self.values.iter().enumerate() {
            match value {
                Value::Input(i) => {
                    let column = f64_col(batch, i);
                    if column.null_count() != 0 {
                        return None;
                    }
                    inputs.push((slot, &column.values()[range.clone()]));
                }
                Value::Literal(bits) => tiles[slot].fill(f64::from_bits(bits)),
                _ => {}
            }
        }
        Some(inputs)
    }

    pub(super) fn evaluate(
        &self,
        batch: &RecordBatch,
        range: &Range<usize>,
    ) -> Option<Vec<(usize, ArrayRef)>> {
        if range.len() < WIDTH {
            return None;
        }
        let mut tiles = vec![[0.0; WIDTH]; self.values.len()];
        let inputs = self.prepare_inputs(batch, range, &mut tiles)?;
        let mut buffers: Vec<_> = self
            .results
            .iter()
            .map(|_| Vec::with_capacity(range.len()))
            .collect();
        for start in (0..range.len()).step_by(WIDTH) {
            let len = WIDTH.min(range.len() - start);
            for &(slot, input) in &inputs {
                tiles[slot][..len].copy_from_slice(&input[start..start + len]);
            }
            for (slot, &value) in self.values.iter().enumerate() {
                let (read, write) = tiles.split_at_mut(slot);
                value.evaluate_into(read, &mut write[0], len);
            }
            for (&slot, buffer) in self.results.iter().zip(&mut buffers) {
                buffer.extend_from_slice(&tiles[slot][..len]);
            }
        }
        let arrays: Vec<ArrayRef> = buffers
            .into_iter()
            .map(|buf| Arc::new(Float64Array::from(buf)) as ArrayRef)
            .collect();
        Some(
            self.outputs
                .iter()
                .map(|&(pos, id)| (pos, Arc::clone(&arrays[id])))
                .collect(),
        )
    }
}

impl Value {
    #[inline]
    fn evaluate_into(self, read: &[Tile], dst: &mut Tile, len: usize) {
        match self {
            Self::Binary(op, a, b) => apply_binary(op, dst, &read[a], &read[b], len),
            Self::ScaledProduct(a, b, bits) => {
                let scale = f64::from_bits(bits);
                apply(dst, &read[a], &read[b], len, |x, y| x * y / scale);
            }
            Self::Input(_) | Self::Literal(_) => {}
        }
    }
}

#[inline]
fn apply_binary(op: BinArith, dst: &mut Tile, x: &Tile, y: &Tile, len: usize) {
    match op {
        BinArith::Add => apply(dst, x, y, len, |a, b| a + b),
        BinArith::Sub => apply(dst, x, y, len, |a, b| a - b),
        BinArith::Mul => apply(dst, x, y, len, |a, b| a * b),
        BinArith::Div => apply(dst, x, y, len, |a, b| a / b),
    }
}

#[inline]
fn apply(dst: &mut Tile, x: &Tile, y: &Tile, len: usize, op: impl Fn(f64, f64) -> f64) {
    for i in 0..len {
        dst[i] = op(x[i], y[i]);
    }
}
