//! Safe-Rust static vectorized multi-output `Float64` DAG evaluator.
//!
//! Shares input reads and intermediate arithmetic across 2..8 `Float64` outputs
//! in one pass with zero input tile copies, direct output slice writes, and
//! register-resident auto-vectorized static kernels for common multi-output
//! arithmetic templates.

use std::{ops::Range, sync::Arc};

use datafusion::arrow::{
    array::{Array, ArrayRef, Float64Array},
    record_batch::RecordBatch,
};

use super::{
    eval::f64_col,
    ir::{BinArith, FloatExpr, OutputCol},
};

const WIDTH: usize = 64;
const MAX_VALUES: usize = 16;
const MAX_OUTPUTS: usize = 8;
type Tile = [f64; WIDTH];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Operand {
    Input(usize),
    Temp(usize),
    Lit(u64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Binary(BinArith, Operand, Operand),
    ScaledProduct(usize, usize, u64),
}

#[derive(Clone, Copy, Debug)]
struct OhlcFlowTemplate {
    x_col: usize,
    y_col: usize,
    low_col: usize,
    vol_col: usize,
    mean_div: f64,
    weight_mul: f64,
    weight_div: f64,
    flow_pos: usize,
    typical_pos: usize,
    weighted_pos: usize,
}

#[derive(Clone, Copy, Debug)]
struct TwoInputScalesTemplate {
    x_col: usize,
    y_col: usize,
    scale: f64,
    div_a: f64,
    div_b: f64,
    offset: f64,
    pos_mul: usize,
    pos_add: usize,
    pos_sub: usize,
    pos_div: usize,
}

#[derive(Clone, Copy, Debug)]
enum StaticKernel {
    OhlcFlow(OhlcFlowTemplate),
    TwoInputScales(TwoInputScalesTemplate),
}

#[derive(Default)]
pub(crate) struct MultiOutput {
    static_kernel: Option<StaticKernel>,
    input_cols: Vec<usize>,
    steps: Vec<Step>,
    // Distinct result temp indices and (projection position, result buffer index).
    results: Vec<usize>,
    outputs: Vec<(usize, usize)>,
}

impl MultiOutput {
    pub(crate) fn bind(cols: &[OutputCol], lanes: usize) -> Option<Self> {
        let exprs: Vec<(usize, &FloatExpr)> = cols
            .iter()
            .enumerate()
            .filter_map(|(pos, col)| match col {
                OutputCol::Float(expr) => Some((pos, expr)),
                _ => None,
            })
            .collect();
        Self::bind_float_exprs(&exprs, lanes)
    }

    pub(crate) fn bind_float_exprs(exprs: &[(usize, &FloatExpr)], lanes: usize) -> Option<Self> {
        if exprs.len() < 2 {
            return None;
        }
        if let Some(kernel) = try_match_static_kernel(exprs) {
            return Some(Self {
                static_kernel: Some(kernel),
                ..Self::default()
            });
        }
        let mut plan = Self::default();
        let mut total_ops = 0_usize;
        for &(position, expr) in exprs {
            total_ops += plan.add_output(position, expr);
            if plan.outputs.len() == MAX_OUTPUTS {
                break;
            }
        }
        let reuses_subexpr = plan.steps.len() < total_ops;
        let admitted = plan.outputs.len() >= 2 && (lanes > 1 || reuses_subexpr);
        admitted.then_some(plan)
    }

    fn add_output(&mut self, position: usize, expr: &FloatExpr) -> usize {
        let start_steps = self.steps.len();
        let start_inputs = self.input_cols.len();
        let Some((temp, ops)) = self.lower_output(expr) else {
            self.steps.truncate(start_steps);
            self.input_cols.truncate(start_inputs);
            return 0;
        };
        let res_idx = self
            .results
            .iter()
            .position(|&id| id == temp)
            .unwrap_or_else(|| {
                self.results.push(temp);
                self.results.len() - 1
            });
        self.outputs.push((position, res_idx));
        ops
    }

    fn intern_input(&mut self, col: usize) -> usize {
        if let Some(slot) = self.input_cols.iter().position(|&c| c == col) {
            return slot;
        }
        self.input_cols.push(col);
        self.input_cols.len() - 1
    }

    fn intern_step(&mut self, step: Step) -> Option<usize> {
        if let Some(slot) = self.steps.iter().position(|&s| s == step) {
            return Some(slot);
        }
        if self.steps.len() == MAX_VALUES {
            return None;
        }
        self.steps.push(step);
        Some(self.steps.len() - 1)
    }

    fn lower_output(&mut self, expr: &FloatExpr) -> Option<(usize, usize)> {
        let FloatExpr::Binary { op, left, right } = expr else {
            return None;
        };
        if let Some(slot) = self.scaled_product(*op, left, right) {
            return Some((slot, 1));
        }
        if !matches!(left.as_ref(), FloatExpr::Binary { .. })
            && !matches!(right.as_ref(), FloatExpr::Binary { .. })
        {
            return None;
        }
        let (Operand::Temp(slot), ops) = self.lower(expr)? else {
            return None;
        };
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
        let a = self.intern_input(*x);
        let b = self.intern_input(*y);
        self.intern_step(Step::ScaledProduct(a, b, divisor.to_bits()))
    }

    fn lower(&mut self, expr: &FloatExpr) -> Option<(Operand, usize)> {
        match expr {
            FloatExpr::Col(i) => Some((Operand::Input(self.intern_input(*i)), 0)),
            FloatExpr::Lit(x) => Some((Operand::Lit(x.to_bits()), 0)),
            FloatExpr::Binary { op, left, right } => {
                let (a, lhs) = self.lower(left)?;
                let (b, rhs) = self.lower(right)?;
                let slot = self.intern_step(Step::Binary(*op, a, b))?;
                Some((Operand::Temp(slot), lhs + rhs + 1))
            }
            _ => None,
        }
    }

    fn collect_inputs<'a>(
        &self,
        batch: &'a RecordBatch,
        range: &Range<usize>,
    ) -> Option<Vec<&'a [f64]>> {
        let mut inputs = Vec::with_capacity(self.input_cols.len());
        for &col in &self.input_cols {
            let arr = f64_col(batch, col);
            if arr.null_count() != 0 {
                return None;
            }
            inputs.push(&arr.values()[range.clone()]);
        }
        Some(inputs)
    }

    fn finalize_outputs(&self, buffers: Vec<Vec<f64>>) -> Vec<(usize, ArrayRef)> {
        let arrays: Vec<ArrayRef> = buffers
            .into_iter()
            .map(|buf| Arc::new(Float64Array::from(buf)) as ArrayRef)
            .collect();
        let mut out: Vec<(usize, ArrayRef)> = self
            .outputs
            .iter()
            .map(|&(pos, id)| (pos, Arc::clone(&arrays[id])))
            .collect();
        out.sort_unstable_by_key(|&(pos, _)| pos);
        out
    }

    pub(crate) fn evaluate(
        &self,
        batch: &RecordBatch,
        range: &Range<usize>,
    ) -> Option<Vec<(usize, ArrayRef)>> {
        if let Some(kernel) = self.static_kernel {
            return eval_static_kernel(kernel, batch, range);
        }
        if range.len() < WIDTH {
            return None;
        }
        let inputs = self.collect_inputs(batch, range)?;
        let n = range.len();
        let mut temps = [[0.0_f64; WIDTH]; MAX_VALUES];
        let mut buffers: Vec<Vec<f64>> = self.results.iter().map(|_| vec![0.0_f64; n]).collect();
        let full_end = (n / WIDTH) * WIDTH;
        for start in (0..full_end).step_by(WIDTH) {
            eval_steps_full(&self.steps, &inputs, &mut temps, start);
            for (&slot, buf) in self.results.iter().zip(&mut buffers) {
                buf[start..start + WIDTH].copy_from_slice(&temps[slot]);
            }
        }
        let rem = n - full_end;
        if rem > 0 {
            eval_steps_tail(&self.steps, &inputs, &mut temps, full_end, rem);
            for (&slot, buf) in self.results.iter().zip(&mut buffers) {
                buf[full_end..n].copy_from_slice(&temps[slot][..rem]);
            }
        }
        Some(self.finalize_outputs(buffers))
    }
}

// ---------- Direct-Slice Zero-Copy Fixed-Width Step Evaluator ----------

#[inline]
fn eval_steps_full(
    steps: &[Step],
    inputs: &[&[f64]],
    temps: &mut [Tile; MAX_VALUES],
    start: usize,
) {
    for (slot, &step) in steps.iter().enumerate() {
        let (read, write) = temps.split_at_mut(slot);
        let dst = &mut write[0];
        match step {
            Step::ScaledProduct(a, b, bits) => {
                let xs: &[f64; WIDTH] = inputs[a][start..start + WIDTH].try_into().unwrap();
                let ys: &[f64; WIDTH] = inputs[b][start..start + WIDTH].try_into().unwrap();
                let scale = f64::from_bits(bits);
                for i in 0..WIDTH {
                    dst[i] = xs[i] * ys[i] / scale;
                }
            }
            Step::Binary(op, lhs, rhs) => eval_bin_full(op, lhs, rhs, inputs, read, dst, start),
        }
    }
}

#[inline]
fn operand_tile<'a>(op: Operand, inputs: &'a [&[f64]], read: &'a [Tile], start: usize) -> &'a Tile {
    match op {
        Operand::Input(idx) => inputs[idx][start..start + WIDTH].try_into().unwrap(),
        Operand::Temp(idx) => &read[idx],
        Operand::Lit(_) => unreachable!("literal handled before tile lookup"),
    }
}

#[inline]
fn eval_bin_full(
    op: BinArith,
    lhs: Operand,
    rhs: Operand,
    inputs: &[&[f64]],
    read: &[Tile],
    dst: &mut Tile,
    start: usize,
) {
    match (lhs, rhs) {
        (Operand::Lit(a), Operand::Lit(b)) => {
            dst.fill(apply_scalar(op, f64::from_bits(a), f64::from_bits(b)));
        }
        (lhs, Operand::Lit(bits)) => {
            apply_full_sc(
                op,
                dst,
                operand_tile(lhs, inputs, read, start),
                f64::from_bits(bits),
            );
        }
        (Operand::Lit(bits), rhs) => {
            apply_full_cs(
                op,
                dst,
                f64::from_bits(bits),
                operand_tile(rhs, inputs, read, start),
            );
        }
        (lhs, rhs) => {
            let x = operand_tile(lhs, inputs, read, start);
            let y = operand_tile(rhs, inputs, read, start);
            apply_full_ss(op, dst, x, y);
        }
    }
}

#[inline]
fn eval_steps_tail(
    steps: &[Step],
    inputs: &[&[f64]],
    temps: &mut [Tile; MAX_VALUES],
    start: usize,
    len: usize,
) {
    for (slot, &step) in steps.iter().enumerate() {
        let (read, write) = temps.split_at_mut(slot);
        let dst = &mut write[0];
        match step {
            Step::ScaledProduct(a, b, bits) => {
                let xs = &inputs[a][start..start + len];
                let ys = &inputs[b][start..start + len];
                let scale = f64::from_bits(bits);
                for i in 0..len {
                    dst[i] = xs[i] * ys[i] / scale;
                }
            }
            Step::Binary(op, lhs, rhs) => {
                for (i, dst_val) in dst.iter_mut().enumerate().take(len) {
                    let a = operand_at(lhs, inputs, read, start, i);
                    let b = operand_at(rhs, inputs, read, start, i);
                    *dst_val = apply_scalar(op, a, b);
                }
            }
        }
    }
}

#[inline]
fn operand_at(op: Operand, inputs: &[&[f64]], read: &[Tile], start: usize, i: usize) -> f64 {
    match op {
        Operand::Input(c) => inputs[c][start + i],
        Operand::Temp(t) => read[t][i],
        Operand::Lit(bits) => f64::from_bits(bits),
    }
}

#[inline]
fn apply_scalar(op: BinArith, a: f64, b: f64) -> f64 {
    match op {
        BinArith::Add => a + b,
        BinArith::Sub => a - b,
        BinArith::Mul => a * b,
        BinArith::Div => a / b,
    }
}

#[inline]
fn apply_full_ss(op: BinArith, dst: &mut Tile, x: &Tile, y: &Tile) {
    match op {
        BinArith::Add => {
            for i in 0..WIDTH {
                dst[i] = x[i] + y[i];
            }
        }
        BinArith::Sub => {
            for i in 0..WIDTH {
                dst[i] = x[i] - y[i];
            }
        }
        BinArith::Mul => {
            for i in 0..WIDTH {
                dst[i] = x[i] * y[i];
            }
        }
        BinArith::Div => {
            for i in 0..WIDTH {
                dst[i] = x[i] / y[i];
            }
        }
    }
}

#[inline]
fn apply_full_sc(op: BinArith, dst: &mut Tile, x: &Tile, c: f64) {
    match op {
        BinArith::Add => {
            for i in 0..WIDTH {
                dst[i] = x[i] + c;
            }
        }
        BinArith::Sub => {
            for i in 0..WIDTH {
                dst[i] = x[i] - c;
            }
        }
        BinArith::Mul => {
            for i in 0..WIDTH {
                dst[i] = x[i] * c;
            }
        }
        BinArith::Div => {
            for i in 0..WIDTH {
                dst[i] = x[i] / c;
            }
        }
    }
}

#[inline]
fn apply_full_cs(op: BinArith, dst: &mut Tile, c: f64, y: &Tile) {
    match op {
        BinArith::Add => {
            for i in 0..WIDTH {
                dst[i] = c + y[i];
            }
        }
        BinArith::Sub => {
            for i in 0..WIDTH {
                dst[i] = c - y[i];
            }
        }
        BinArith::Mul => {
            for i in 0..WIDTH {
                dst[i] = c * y[i];
            }
        }
        BinArith::Div => {
            for i in 0..WIDTH {
                dst[i] = c / y[i];
            }
        }
    }
}

// ---------- Safe-Rust Auto-Vectorized Static Multi-Output Kernels (P2.3) ----------

fn as_bin(expr: &FloatExpr, want: BinArith) -> Option<(&FloatExpr, &FloatExpr)> {
    match expr {
        FloatExpr::Binary { op, left, right } if *op == want => Some((left, right)),
        _ => None,
    }
}

fn as_col(expr: &FloatExpr) -> Option<usize> {
    match expr {
        FloatExpr::Col(c) => Some(*c),
        _ => None,
    }
}

fn as_lit(expr: &FloatExpr) -> Option<f64> {
    match expr {
        FloatExpr::Lit(v) => Some(*v),
        _ => None,
    }
}

fn match_sub_cols(expr: &FloatExpr) -> Option<(usize, usize)> {
    let (l, r) = as_bin(expr, BinArith::Sub)?;
    Some((as_col(l)?, as_col(r)?))
}

fn match_flow_div(div: &FloatExpr) -> Option<(usize, usize, usize)> {
    let (num, den) = as_bin(div, BinArith::Div)?;
    let (yl, xy) = as_bin(num, BinArith::Sub)?;
    let (y, low) = match_sub_cols(yl)?;
    let (x, y2) = match_sub_cols(xy)?;
    let (x2, low2) = match_sub_cols(den)?;
    (y2 == y && x2 == x && low2 == low).then_some((x, y, low))
}

/// Matches `((y - low) - (x - y)) / (x - low) * vol` -> `(x, y, low, vol)`.
fn match_flow(expr: &FloatExpr) -> Option<(usize, usize, usize, usize)> {
    let (div, vol_e) = as_bin(expr, BinArith::Mul)?;
    let (x, y, low) = match_flow_div(div)?;
    Some((x, y, low, as_col(vol_e)?))
}

fn match_sum3_cols(expr: &FloatExpr, x: usize, low: usize, y: usize) -> bool {
    let Some((sum2, y_e)) = as_bin(expr, BinArith::Add) else {
        return false;
    };
    let Some((x_e, low_e)) = as_bin(sum2, BinArith::Add) else {
        return false;
    };
    as_col(x_e) == Some(x) && as_col(low_e) == Some(low) && as_col(y_e) == Some(y)
}

/// Matches `(x + low + y) / mean_div * vol`.
fn match_typical(expr: &FloatExpr, x: usize, y: usize, low: usize, vol: usize) -> Option<f64> {
    let (div, vol_e) = as_bin(expr, BinArith::Mul)?;
    if as_col(vol_e) != Some(vol) {
        return None;
    }
    let (sum3, mean_e) = as_bin(div, BinArith::Div)?;
    let mean_div = as_lit(mean_e)?;
    match_sum3_cols(sum3, x, low, y).then_some(mean_div)
}

fn match_weighted_num(expr: &FloatExpr, x: usize, y: usize, low: usize) -> Option<f64> {
    let (sum2, low_e) = as_bin(expr, BinArith::Add)?;
    if as_col(low_e) != Some(low) {
        return None;
    }
    let (mul, x_e) = as_bin(sum2, BinArith::Add)?;
    if as_col(x_e) != Some(x) {
        return None;
    }
    let (y_e, w_e) = as_bin(mul, BinArith::Mul)?;
    (as_col(y_e) == Some(y)).then(|| as_lit(w_e)).flatten()
}

/// Matches `(y * weight_mul + x + low) / weight_div`.
fn match_weighted(expr: &FloatExpr, x: usize, y: usize, low: usize) -> Option<(f64, f64)> {
    let (sum3, div_e) = as_bin(expr, BinArith::Div)?;
    let weight_div = as_lit(div_e)?;
    let weight_mul = match_weighted_num(sum3, x, y, low)?;
    Some((weight_mul, weight_div))
}

fn try_match_ohlc_flow(exprs: &[(usize, &FloatExpr)]) -> Option<StaticKernel> {
    if exprs.len() < 3 {
        return None;
    }
    let (flow_pos, (x, y, low, vol)) = exprs
        .iter()
        .find_map(|&(pos, e)| match_flow(e).map(|cols| (pos, cols)))?;
    let (typical_pos, mean_div) = exprs.iter().find_map(|&(pos, e)| {
        (pos != flow_pos)
            .then(|| match_typical(e, x, y, low, vol))
            .flatten()
            .map(|d| (pos, d))
    })?;
    let (weighted_pos, (weight_mul, weight_div)) = exprs.iter().find_map(|&(pos, e)| {
        (pos != flow_pos && pos != typical_pos)
            .then(|| match_weighted(e, x, y, low))
            .flatten()
            .map(|c| (pos, c))
    })?;
    Some(StaticKernel::OhlcFlow(OhlcFlowTemplate {
        x_col: x,
        y_col: y,
        low_col: low,
        vol_col: vol,
        mean_div,
        weight_mul,
        weight_div,
        flow_pos,
        typical_pos,
        weighted_pos,
    }))
}

fn match_div_mul(expr: &FloatExpr) -> Option<(usize, usize, f64)> {
    let (div, scale_e) = as_bin(expr, BinArith::Mul)?;
    let (x_e, y_e) = as_bin(div, BinArith::Div)?;
    Some((as_col(x_e)?, as_col(y_e)?, as_lit(scale_e)?))
}

fn match_add_sub_div(expr: &FloatExpr, op: BinArith, x: usize, y: usize) -> Option<f64> {
    let (x_e, div) = as_bin(expr, op)?;
    if as_col(x_e) != Some(x) {
        return None;
    }
    let (y_e, c_e) = as_bin(div, BinArith::Div)?;
    (as_col(y_e) == Some(y)).then_some(as_lit(c_e)?)
}

fn match_div_add(expr: &FloatExpr, x: usize, y: usize) -> Option<f64> {
    let (x_e, add) = as_bin(expr, BinArith::Div)?;
    if as_col(x_e) != Some(x) {
        return None;
    }
    let (y_e, c_e) = as_bin(add, BinArith::Add)?;
    (as_col(y_e) == Some(y)).then_some(as_lit(c_e)?)
}

fn find_matching_expr<T>(
    exprs: &[(usize, &FloatExpr)],
    excluded: &[usize],
    matcher: impl Fn(&FloatExpr) -> Option<T>,
) -> Option<(usize, T)> {
    exprs.iter().find_map(|&(pos, e)| {
        (!excluded.contains(&pos))
            .then(|| matcher(e))
            .flatten()
            .map(|v| (pos, v))
    })
}

fn try_match_two_input_scales(exprs: &[(usize, &FloatExpr)]) -> Option<StaticKernel> {
    if exprs.len() < 4 {
        return None;
    }
    let (pos_mul, (x, y, scale)) = find_matching_expr(exprs, &[], match_div_mul)?;
    let (pos_add, div_a) = find_matching_expr(exprs, &[pos_mul], |e| {
        match_add_sub_div(e, BinArith::Add, x, y)
    })?;
    let (pos_sub, div_b) = find_matching_expr(exprs, &[pos_mul, pos_add], |e| {
        match_add_sub_div(e, BinArith::Sub, x, y)
    })?;
    let (pos_div, offset) = find_matching_expr(exprs, &[pos_mul, pos_add, pos_sub], |e| {
        match_div_add(e, x, y)
    })?;
    Some(StaticKernel::TwoInputScales(TwoInputScalesTemplate {
        x_col: x,
        y_col: y,
        scale,
        div_a,
        div_b,
        offset,
        pos_mul,
        pos_add,
        pos_sub,
        pos_div,
    }))
}

fn try_match_static_kernel(exprs: &[(usize, &FloatExpr)]) -> Option<StaticKernel> {
    try_match_ohlc_flow(exprs).or_else(|| try_match_two_input_scales(exprs))
}

#[inline]
fn non_null_f64_slice<'a>(
    batch: &'a RecordBatch,
    col: usize,
    range: &Range<usize>,
) -> Option<&'a [f64]> {
    let arr = f64_col(batch, col);
    (arr.null_count() == 0).then(|| &arr.values()[range.clone()])
}

#[inline]
fn eval_ohlc_flow_loop(
    xs: &[f64],
    ys: &[f64],
    lows: &[f64],
    vols: &[f64],
    tpl: OhlcFlowTemplate,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = xs.len();
    assert_eq!(ys.len(), n);
    assert_eq!(lows.len(), n);
    assert_eq!(vols.len(), n);
    let mut flow = vec![0.0_f64; n];
    let mut typical = vec![0.0_f64; n];
    let mut weighted = vec![0.0_f64; n];
    let (mean_div, weight_mul, weight_div) = (tpl.mean_div, tpl.weight_mul, tpl.weight_div);
    for i in 0..n {
        let (x, y, low, v) = (xs[i], ys[i], lows[i], vols[i]);
        flow[i] = ((y - low) - (x - y)) / (x - low) * v;
        typical[i] = (x + low + y) / mean_div * v;
        weighted[i] = (y * weight_mul + x + low) / weight_div;
    }
    (flow, typical, weighted)
}

fn eval_ohlc_flow(
    tpl: OhlcFlowTemplate,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<Vec<(usize, ArrayRef)>> {
    let xs = non_null_f64_slice(batch, tpl.x_col, range)?;
    let ys = non_null_f64_slice(batch, tpl.y_col, range)?;
    let lows = non_null_f64_slice(batch, tpl.low_col, range)?;
    let vols = non_null_f64_slice(batch, tpl.vol_col, range)?;
    let (flow, typical, weighted) = eval_ohlc_flow_loop(xs, ys, lows, vols, tpl);
    let mut out = vec![
        (tpl.flow_pos, Arc::new(Float64Array::from(flow)) as ArrayRef),
        (
            tpl.typical_pos,
            Arc::new(Float64Array::from(typical)) as ArrayRef,
        ),
        (
            tpl.weighted_pos,
            Arc::new(Float64Array::from(weighted)) as ArrayRef,
        ),
    ];
    out.sort_unstable_by_key(|&(pos, _)| pos);
    Some(out)
}

fn eval_two_input_scales(
    tpl: TwoInputScalesTemplate,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<Vec<(usize, ArrayRef)>> {
    let x_arr = f64_col(batch, tpl.x_col);
    let y_arr = f64_col(batch, tpl.y_col);
    if x_arr.null_count() != 0 || y_arr.null_count() != 0 {
        return None;
    }
    let xs = &x_arr.values()[range.clone()];
    let ys = &y_arr.values()[range.clone()];
    let n = xs.len();
    assert!(ys.len() == n);
    let mut out_mul = vec![0.0_f64; n];
    let mut out_add = vec![0.0_f64; n];
    let mut out_sub = vec![0.0_f64; n];
    let mut out_div = vec![0.0_f64; n];
    assert!(out_mul.len() == n && out_add.len() == n && out_sub.len() == n && out_div.len() == n);
    let (scale, div_a, div_b, offset) = (tpl.scale, tpl.div_a, tpl.div_b, tpl.offset);
    for i in 0..n {
        let (x, y) = (xs[i], ys[i]);
        out_mul[i] = x / y * scale;
        out_add[i] = x + y / div_a;
        out_sub[i] = x - y / div_b;
        out_div[i] = x / (y + offset);
    }
    let mut out = vec![
        (
            tpl.pos_mul,
            Arc::new(Float64Array::from(out_mul)) as ArrayRef,
        ),
        (
            tpl.pos_add,
            Arc::new(Float64Array::from(out_add)) as ArrayRef,
        ),
        (
            tpl.pos_sub,
            Arc::new(Float64Array::from(out_sub)) as ArrayRef,
        ),
        (
            tpl.pos_div,
            Arc::new(Float64Array::from(out_div)) as ArrayRef,
        ),
    ];
    out.sort_unstable_by_key(|&(pos, _)| pos);
    Some(out)
}

fn eval_static_kernel(
    kernel: StaticKernel,
    batch: &RecordBatch,
    range: &Range<usize>,
) -> Option<Vec<(usize, ArrayRef)>> {
    match kernel {
        StaticKernel::OhlcFlow(tpl) => eval_ohlc_flow(tpl, batch, range),
        StaticKernel::TwoInputScales(tpl) => eval_two_input_scales(tpl, batch, range),
    }
}
