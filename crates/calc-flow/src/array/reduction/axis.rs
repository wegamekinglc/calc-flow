use std::cmp::Ordering;

use datafusion::arrow::{
    array::ArrowNativeTypeOp,
    buffer::{BooleanBuffer, Buffer, NullBuffer},
};

use super::{Reduction, ReductionOptions, dispersion, exact::ExactSum};
use crate::{
    Result,
    array::{
        ArrayDType, ArrayExecutionOptions, ArrayView, NativeArray, control, elementwise, invalid,
    },
};

type Check<'a> = &'a mut dyn FnMut() -> Result<()>;

#[cfg(test)]
pub(super) static FAST_EXACT_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(super) static FAST_EXTREMA_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(super) static FAST_DISPERSION_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(in crate::array) fn reduce_unchecked(
    input: ArrayView<'_>,
    operation: Reduction,
    options: ReductionOptions,
    execution: &ArrayExecutionOptions,
) -> Result<NativeArray> {
    if let Some(fast) = try_dense_fast(input, operation, options, execution, None) {
        return fast;
    }
    reduce_checked(input, operation, options, execution, &mut || Ok(()))
}

pub(in crate::array) fn reduce_checked(
    input: ArrayView<'_>,
    operation: Reduction,
    options: ReductionOptions,
    execution: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    check()?;
    if let Some(fast) = try_dense_fast(input, operation, options, execution, Some(check)) {
        return fast;
    }
    reduce_fallback(input, operation, options, execution, check)
}

fn reduce_fallback(
    input: ArrayView<'_>,
    operation: Reduction,
    options: ReductionOptions,
    execution: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    validate_dtype(input.dtype())?;
    let plan = Lanes::new(input, options)?;
    match operation {
        Reduction::Sum | Reduction::Mean => {
            execute::<Exact, f64>(input, plan, options, operation, execution, check, |index| {
                input.number64(index)
            })
        }
        Reduction::Min | Reduction::Max => {
            extremes(input, plan, options, operation, execution, check)
        }
        Reduction::Variance { .. } | Reduction::Stddev { .. } => {
            let read = |lane, work: &mut usize, check: Check<'_>| {
                dispersion::collect(
                    plan.indices(lane).map(|index| input.number64(index)),
                    options.skip_nulls(),
                    operation,
                    work,
                    check,
                )
            };
            execute_lanes::<f64>(input, plan, options, operation, execution, check, read)
        }
    }
}

fn eligible_dense_fast(
    input: ArrayView<'_>,
    operation: Reduction,
) -> Option<crate::array::FloatValues<'_>> {
    if input.has_nulls() {
        return None;
    }
    if matches!(
        operation,
        Reduction::Variance { ddof } | Reduction::Stddev { ddof } if ddof > 1
    ) {
        return None;
    }
    input.packed_float()
}

fn try_dense_fast(
    input: ArrayView<'_>,
    operation: Reduction,
    options: ReductionOptions,
    execution: &ArrayExecutionOptions,
    check: Option<Check<'_>>,
) -> Option<Result<NativeArray>> {
    let packed = eligible_dense_fast(input, operation)?;
    let plan = match Lanes::new(input, options) {
        Ok(plan) => plan,
        Err(err) => return Some(Err(err)),
    };
    let min_samples = operation.ddof().map_or(1, |d| usize::from(d) + 1);
    if plan.count == 0 || plan.len < min_samples {
        return None;
    }
    Some(run_dense_fast_admitted(
        input, packed, plan, operation, options, execution, check,
    ))
}

fn run_dense_fast_admitted(
    input: ArrayView<'_>,
    packed: crate::array::FloatValues<'_>,
    plan: Lanes,
    operation: Reduction,
    options: ReductionOptions,
    execution: &ArrayExecutionOptions,
    check: Option<Check<'_>>,
) -> Result<NativeArray> {
    let (count, bytes, predicted_scratch) =
        super::reduction_requirements(input.dtype(), input.shape(), false, operation, options)?;
    let scratch = scratch_bytes(plan, false, predicted_scratch);
    execution.validate_allocation(count, bytes, scratch)?;
    match operation {
        Reduction::Sum | Reduction::Mean => {
            super::exact_fast::reduce_dense_exact(packed, plan, operation, check)
        }
        Reduction::Min | Reduction::Max => {
            super::extrema_fast::reduce_dense_extrema(packed, plan, operation, check)
        }
        Reduction::Variance { .. } | Reduction::Stddev { .. } => {
            super::dispersion_fast::reduce_dense_dispersion(packed, plan, operation, check)
        }
    }
}

fn validate_dtype(dtype: ArrayDType) -> Result<()> {
    if dtype.is_float() {
        Ok(())
    } else {
        Err(invalid("input.dtype", "reductions require floating values"))
    }
}

// The flag may be conservative; it never proves that a nonempty lane is null.
pub(super) fn descriptor_requirements(
    dtype: ArrayDType,
    shape: &[usize],
    nullable: bool,
    operation: Reduction,
    options: ReductionOptions,
) -> Result<(usize, usize, usize)> {
    validate_dtype(dtype)?;
    let plan = Lanes::from_shape(shape, options)?;
    let output = output_dtype(dtype, operation);
    let minimum = minimum_samples(operation)?;
    let scratch = descriptor_scratch(plan, operation, minimum);
    let bytes = elementwise::required_shape_bytes(
        output,
        plan.count,
        plan.rank,
        nullable || plan.len < minimum,
    )?;
    Ok((plan.count, bytes, scratch))
}

fn output_dtype(input: ArrayDType, operation: Reduction) -> ArrayDType {
    match operation {
        Reduction::Sum
        | Reduction::Mean
        | Reduction::Variance { .. }
        | Reduction::Stddev { .. } => ArrayDType::Float64,
        Reduction::Min | Reduction::Max => input,
    }
}

fn minimum_samples(operation: Reduction) -> Result<usize> {
    match operation.ddof() {
        None | Some(0) => Ok(1),
        Some(1) => Ok(2),
        Some(_) => Err(invalid("options.ddof", "expected 0 or 1")),
    }
}

fn descriptor_scratch(plan: Lanes, operation: Reduction, minimum: usize) -> usize {
    if plan.count == 0 || plan.len < minimum {
        return 0;
    }
    match operation {
        Reduction::Sum | Reduction::Mean => Exact::SCRATCH,
        Reduction::Min | Reduction::Max => Extremum::<f64>::SCRATCH,
        Reduction::Variance { .. } | Reduction::Stddev { .. } => dispersion::SCRATCH_BYTES,
    }
}

fn lane_mode(operation: Reduction) -> bool {
    matches!(operation, Reduction::Mean | Reduction::Max)
}

#[derive(Clone, Copy)]
pub(super) struct Lanes {
    pub(super) shape: [usize; 2],
    pub(super) rank: usize,
    pub(super) count: usize,
    pub(super) len: usize,
    pub(super) stride: usize,
    pub(super) base_stride: usize,
}

impl Lanes {
    fn new(input: ArrayView<'_>, options: ReductionOptions) -> Result<Self> {
        Self::from_shape(input.shape(), options)
    }
    fn from_shape(input: &[usize], options: ReductionOptions) -> Result<Self> {
        let elements = crate::array::shape_elements(input)?;
        if options.axis().is_some_and(|axis| axis >= input.len()) {
            return Err(invalid(
                "options.axis",
                "axis must be smaller than input rank",
            ));
        }
        let (shape, rank) = output_shape(input, options);
        let count = crate::array::shape_elements(&shape[..rank])?;
        let (len, stride, base_stride) = lane_layout(input, elements, options.axis());
        Ok(Self {
            shape,
            rank,
            count,
            len,
            stride,
            base_stride,
        })
    }
    fn covers_input(self, input: ArrayView<'_>) -> bool {
        self.count == 1 && self.len == input.len()
    }
    fn all_invalid(self, input: ArrayView<'_>, skip_nulls: bool, minimum: usize) -> bool {
        let valid = input.len() - input.null_count();
        self.len < minimum
            || valid < minimum
            || (self.covers_input(input) && !skip_nulls && input.has_nulls())
    }

    fn indices(self, lane: usize) -> impl Iterator<Item = usize> + Clone {
        let base = lane * self.base_stride;
        (0..self.len).map(move |position| base + position * self.stride)
    }
}

fn output_shape(input: &[usize], options: ReductionOptions) -> ([usize; 2], usize) {
    let Some(axis) = options.axis() else {
        return ([1; 2], if options.keepdims() { input.len() } else { 0 });
    };
    let mut shape = [0; 2];
    let mut rank = 0;
    for (index, extent) in input.iter().enumerate() {
        if index != axis {
            shape[rank] = *extent;
            rank += 1;
        } else if options.keepdims() {
            shape[rank] = 1;
            rank += 1;
        }
    }
    (shape, rank)
}

fn lane_layout(input: &[usize], elements: usize, axis: Option<usize>) -> (usize, usize, usize) {
    match axis {
        Some(0) if input.len() == 2 => (input[0], input[1], 1),
        Some(1) => (input[1], 1, input[1]),
        _ => (elements, 1, 0),
    }
}

trait State<T> {
    const SCRATCH: usize;
    fn new(mode: bool) -> Self;
    fn push(&mut self, value: T) -> Result<()>;
    fn result(self) -> Option<T>;
}

struct Exact {
    total: ExactSum,
    average: bool,
}
impl State<f64> for Exact {
    const SCRATCH: usize = ExactSum::scratch_bytes();
    fn new(average: bool) -> Self {
        Self {
            total: ExactSum::new(),
            average,
        }
    }
    fn push(&mut self, value: f64) -> Result<()> {
        self.total
            .push(value)
            .map_err(|_| invalid("input.elements", "valid element count overflowed usize"))
    }
    fn result(self) -> Option<f64> {
        if self.average {
            self.total.mean()
        } else {
            self.total.sum()
        }
    }
}

struct Extremum<T> {
    selected: Option<T>,
    order: Ordering,
}
impl<T: ArrowNativeTypeOp> State<T> for Extremum<T> {
    const SCRATCH: usize = 0;
    fn new(maximum: bool) -> Self {
        Self {
            selected: None,
            order: if maximum {
                Ordering::Greater
            } else {
                Ordering::Less
            },
        }
    }
    fn push(&mut self, value: T) -> Result<()> {
        if self
            .selected
            .is_none_or(|current| value.compare(current) == self.order)
        {
            self.selected = Some(value);
        }
        Ok(())
    }
    fn result(self) -> Option<T> {
        self.selected
    }
}

trait Output: Copy + Default {
    fn wrap(
        values: Vec<Self>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<NativeArray>;
}
impl Output for f64 {
    fn wrap(
        values: Vec<Self>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<NativeArray> {
        NativeArray::from_f64(values, shape, validity)
    }
}
impl Output for f32 {
    fn wrap(
        values: Vec<Self>,
        shape: Vec<usize>,
        validity: Option<NullBuffer>,
    ) -> Result<NativeArray> {
        NativeArray::from_f32(values, shape, validity)
    }
}

fn extremes(
    input: ArrayView<'_>,
    plan: Lanes,
    options: ReductionOptions,
    operation: Reduction,
    execution: &ArrayExecutionOptions,
    check: Check<'_>,
) -> Result<NativeArray> {
    match input.dtype() {
        ArrayDType::Float32 => execute::<Extremum<f32>, f32>(
            input,
            plan,
            options,
            operation,
            execution,
            check,
            |index| input.number32(index),
        ),
        ArrayDType::Float64 => execute::<Extremum<f64>, f64>(
            input,
            plan,
            options,
            operation,
            execution,
            check,
            |index| input.number64(index),
        ),
        ArrayDType::Boolean | ArrayDType::Int32 => {
            unreachable!("nonfloating reductions were rejected")
        }
    }
}

fn execute<S: State<O>, O: Output>(
    input: ArrayView<'_>,
    plan: Lanes,
    options: ReductionOptions,
    operation: Reduction,
    execution: &ArrayExecutionOptions,
    check: Check<'_>,
    read_value: impl Fn(usize) -> Option<O>,
) -> Result<NativeArray> {
    let mode = lane_mode(operation);
    let read = |lane, work: &mut usize, check: Check<'_>| {
        collect::<S, O>(
            plan.indices(lane).map(&read_value),
            options.skip_nulls(),
            mode,
            work,
            check,
        )
    };
    execute_lanes::<O>(input, plan, options, operation, execution, check, read)
}

fn execute_lanes<O: Output>(
    input: ArrayView<'_>,
    plan: Lanes,
    options: ReductionOptions,
    operation: Reduction,
    execution: &ArrayExecutionOptions,
    check: Check<'_>,
    mut read: impl FnMut(usize, &mut usize, Check<'_>) -> Result<Option<O>>,
) -> Result<NativeArray> {
    let invalid = plan.all_invalid(input, options.skip_nulls(), minimum_samples(operation)?);
    let nullable = nullable_output(input, plan, invalid);
    let (count, bytes, predicted_scratch) =
        super::reduction_requirements(input.dtype(), input.shape(), nullable, operation, options)?;
    let scratch = scratch_bytes(plan, invalid, predicted_scratch);
    execution.validate_allocation(count, bytes, scratch)?;
    let mut output = Vec::with_capacity(count);
    let mut validity = Validity::new(count, nullable);
    let mut work = 0;
    for lane in 0..count {
        control::checkpoint(lane, check)?;
        let value = if invalid {
            None
        } else {
            read(lane, &mut work, check)?
        };
        output.push(value.unwrap_or_default());
        validity.record(lane, value.is_some());
    }
    control::finish(
        O::wrap(output, plan.shape[..plan.rank].to_vec(), validity.finish()),
        check,
    )
}

fn nullable_output(input: ArrayView<'_>, plan: Lanes, invalid: bool) -> bool {
    invalid || (!plan.covers_input(input) && input.has_nulls())
}

fn scratch_bytes(plan: Lanes, invalid: bool, predicted: usize) -> usize {
    if invalid || plan.count == 0 {
        0
    } else {
        predicted
    }
}

fn collect<S: State<T>, T>(
    values: impl Iterator<Item = Option<T>>,
    skip_nulls: bool,
    mode: bool,
    work: &mut usize,
    check: Check<'_>,
) -> Result<Option<T>> {
    let mut state = S::new(mode);
    let mut has_null = false;
    for value in values {
        control::step(work, check)?;
        if let Some(value) = value {
            state.push(value)?;
        } else {
            has_null = true;
        }
    }
    if has_null && !skip_nulls {
        Ok(None)
    } else {
        Ok(state.result())
    }
}

struct Validity {
    bits: Option<Vec<u8>>,
    len: usize,
    all_valid: bool,
}
impl Validity {
    fn new(len: usize, nullable: bool) -> Self {
        Self {
            bits: nullable.then(|| vec![0; len.div_ceil(8)]),
            len,
            all_valid: true,
        }
    }
    fn record(&mut self, index: usize, valid: bool) {
        self.all_valid &= valid;
        if valid && let Some(bits) = &mut self.bits {
            bits[index / 8] |= 1 << (index % 8);
        }
    }
    fn finish(self) -> Option<NullBuffer> {
        if self.all_valid {
            None
        } else {
            self.bits.map(|bits| {
                NullBuffer::new(BooleanBuffer::new(Buffer::from_vec(bits), 0, self.len))
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use datafusion::arrow::array::AsArray;
    use datafusion::arrow::datatypes::Float64Type;

    use super::*;
    use crate::array::{FloatView, reduce, sum};

    #[test]
    fn dense_exact_sum_and_axis_reductions_use_fast_superaccumulator_bit_exact() {
        let exec = ArrayExecutionOptions::default();
        let len = 140_000_usize;
        let mut values: Vec<f64> = (0..len)
            .map(|i| (f64::from(u32::try_from(i % 97).unwrap()) - 48.0) * 0.125 + 16.0)
            .collect();
        values[10] = 1e308;
        values[11] = 1.0;
        values[len - 5] = -1e308;

        let mut expected = ExactSum::new();
        for &v in &values {
            expected.push(v).unwrap();
        }
        let before = FAST_EXACT_HITS.load(Ordering::SeqCst);
        let actual = sum(
            FloatView::from_f64(&values),
            ReductionOptions::default(),
            &exec,
        )
        .unwrap();
        let after = FAST_EXACT_HITS.load(Ordering::SeqCst);
        assert!(after > before, "expected fast exact sum path to execute");
        let got = actual.as_arrow().as_primitive::<Float64Type>().value(0);
        assert_eq!(got.to_bits(), expected.sum().unwrap().to_bits());

        let rows = 64_usize;
        let cols = 73_usize;
        let mat: Vec<f64> = (0..rows * cols)
            .map(|i| (f64::from(u32::try_from(i % 29).unwrap()) - 14.0) * 0.25)
            .collect();
        let arr = NativeArray::from_f64(mat.clone(), vec![rows, cols], None).unwrap();
        let row_means = reduce(
            arr.view(),
            Reduction::Mean,
            ReductionOptions::default().with_axis(Some(1)),
            &exec,
        )
        .unwrap();
        let row_vals = row_means.as_arrow().as_primitive::<Float64Type>().values();
        for r in 0..rows {
            let mut ref_sum = ExactSum::new();
            for c in 0..cols {
                ref_sum.push(mat[r * cols + c]).unwrap();
            }
            assert_eq!(row_vals[r].to_bits(), ref_sum.mean().unwrap().to_bits());
        }

        let col_sums = reduce(
            arr.view(),
            Reduction::Sum,
            ReductionOptions::default().with_axis(Some(0)),
            &exec,
        )
        .unwrap();
        let col_vals = col_sums.as_arrow().as_primitive::<Float64Type>().values();
        for c in 0..cols {
            let mut ref_sum = ExactSum::new();
            for r in 0..rows {
                ref_sum.push(mat[r * cols + c]).unwrap();
            }
            assert_eq!(col_vals[c].to_bits(), ref_sum.sum().unwrap().to_bits());
        }

        let f32_vals = vec![f32::MAX, f32::from_bits(1), -f32::MAX];
        let f32_sum = sum(
            FloatView::from_f32(&f32_vals),
            ReductionOptions::default(),
            &exec,
        )
        .unwrap();
        assert_eq!(
            f32_sum
                .as_arrow()
                .as_primitive::<Float64Type>()
                .value(0)
                .to_bits(),
            f64::from(f32::from_bits(1)).to_bits()
        );
    }

    fn assert_f64_bits_match(actual: &NativeArray, expected: &NativeArray) {
        let a = actual.as_arrow().as_primitive::<Float64Type>().values();
        let b = expected.as_arrow().as_primitive::<Float64Type>().values();
        assert_eq!(
            a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    fn verify_f64_reduction(
        view: ArrayView<'_>,
        op: Reduction,
        opts: ReductionOptions,
        exec: &ArrayExecutionOptions,
    ) {
        let actual = reduce_unchecked(view, op, opts, exec).unwrap();
        let checked = reduce_checked(view, op, opts, exec, &mut || Ok(())).unwrap();
        let expected = reduce_fallback(view, op, opts, exec, &mut || Ok(())).unwrap();
        assert_f64_bits_match(&actual, &expected);
        assert_f64_bits_match(&checked, &expected);
    }

    fn verify_f32_extrema(
        view: ArrayView<'_>,
        op: Reduction,
        opts: ReductionOptions,
        exec: &ArrayExecutionOptions,
    ) {
        use datafusion::arrow::datatypes::Float32Type;

        let actual = reduce_unchecked(view, op, opts, exec).unwrap();
        let checked = reduce_checked(view, op, opts, exec, &mut || Ok(())).unwrap();
        let expected = reduce_fallback(view, op, opts, exec, &mut || Ok(())).unwrap();
        let b = expected.as_arrow().as_primitive::<Float32Type>().values();
        let expected_bits: Vec<u32> = b.iter().map(|v| v.to_bits()).collect();
        for candidate in [&actual, &checked] {
            let a = candidate.as_arrow().as_primitive::<Float32Type>().values();
            let actual_bits: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
            assert_eq!(actual_bits, expected_bits);
        }
    }

    #[test]
    fn dense_extrema_fast_path_matches_fallback_bit_exact() {
        let exec = ArrayExecutionOptions::default();
        let len = 140_000_usize;
        let mut values: Vec<f64> = (0..len)
            .map(|i| (f64::from(u32::try_from(i % 97).unwrap()) - 48.0) * 0.125 + 16.0)
            .collect();
        values[0] = -0.0;
        values[1] = 0.0;
        let arr = NativeArray::from_f64(values, vec![len], None).unwrap();

        let ext_before = FAST_EXTREMA_HITS.load(Ordering::SeqCst);
        for op in [Reduction::Min, Reduction::Max] {
            verify_f64_reduction(arr.view(), op, ReductionOptions::default(), &exec);
        }
        assert!(
            FAST_EXTREMA_HITS.load(Ordering::SeqCst) > ext_before,
            "expected fast extrema path to execute"
        );

        let f32_vals: Vec<f32> = (0..70_000)
            .map(|i| f32::from(u16::try_from(i % 251).unwrap()) * 0.25 - 30.0)
            .collect();
        let f32_arr = NativeArray::from_f32(f32_vals, vec![200, 350], None).unwrap();
        for axis in [None, Some(0), Some(1)] {
            let opts = ReductionOptions::default().with_axis(axis);
            for op in [Reduction::Min, Reduction::Max] {
                verify_f32_extrema(f32_arr.view(), op, opts, &exec);
            }
        }
    }

    #[test]
    fn dense_dispersion_fast_path_matches_fallback_bit_exact() {
        let exec = ArrayExecutionOptions::default();
        let len = 140_000_usize;
        let values: Vec<f64> = (0..len)
            .map(|i| (f64::from(u32::try_from(i % 97).unwrap()) - 48.0) * 0.125 + 16.0)
            .collect();
        let arr = NativeArray::from_f64(values, vec![len], None).unwrap();

        let disp_before = FAST_DISPERSION_HITS.load(Ordering::SeqCst);
        for op in [
            Reduction::Variance { ddof: 0 },
            Reduction::Variance { ddof: 1 },
            Reduction::Stddev { ddof: 0 },
            Reduction::Stddev { ddof: 1 },
        ] {
            verify_f64_reduction(arr.view(), op, ReductionOptions::default(), &exec);
        }
        assert!(
            FAST_DISPERSION_HITS.load(Ordering::SeqCst) > disp_before,
            "expected fast dispersion path to execute"
        );

        let rows = 64_usize;
        let cols = 73_usize;
        let mut mat: Vec<f64> = (0..rows * cols)
            .map(|i| (f64::from(u32::try_from(i % 29).unwrap()) - 14.0) * 0.25)
            .collect();
        mat[0..cols].fill(7.0);
        mat[cols] = f64::INFINITY;
        let mat_arr = NativeArray::from_f64(mat, vec![rows, cols], None).unwrap();
        let f32_mat: Vec<f32> = (0..rows * cols)
            .map(|i| f32::from(u16::try_from(i % 29).unwrap()) * 0.25 - 3.0)
            .collect();
        let f32_arr = NativeArray::from_f32(f32_mat, vec![rows, cols], None).unwrap();
        for target in [&mat_arr, &f32_arr] {
            for axis in [None, Some(0), Some(1)] {
                let opts = ReductionOptions::default().with_axis(axis);
                verify_f64_reduction(target.view(), Reduction::Variance { ddof: 1 }, opts, &exec);
                verify_f64_reduction(target.view(), Reduction::Stddev { ddof: 0 }, opts, &exec);
            }
        }
    }

    #[test]
    fn parallel_checked_reductions_and_shifted_dispersion_match_fallback_bit_exact() {
        let exec = ArrayExecutionOptions::default();

        // Large shifted values with non-trivial offset correction and extreme scale.
        let shifted: Vec<f64> = (0..100_000_usize)
            .map(|i| 1.0e9 + f64::from(u32::try_from(i % 97).unwrap()) * 0.001)
            .collect();
        let shifted_arr = NativeArray::from_f64(shifted, vec![100_000], None).unwrap();
        for op in [
            Reduction::Sum,
            Reduction::Mean,
            Reduction::Min,
            Reduction::Max,
            Reduction::Variance { ddof: 1 },
            Reduction::Stddev { ddof: 0 },
        ] {
            verify_f64_reduction(shifted_arr.view(), op, ReductionOptions::default(), &exec);
        }

        // Large 2D matrix (> MIN_PARALLEL_LEN = 65_536) exercising parallel checked axis=0/1.
        let (rows, cols) = (260_usize, 300_usize);
        let mat: Vec<f64> = (0..rows * cols)
            .map(|i| (f64::from(u32::try_from(i % 73).unwrap()) - 36.0) * 0.125 + 4.0)
            .collect();
        let mat_arr = NativeArray::from_f64(mat, vec![rows, cols], None).unwrap();
        for axis in [Some(0), Some(1)] {
            let opts = ReductionOptions::default().with_axis(axis);
            for op in [
                Reduction::Sum,
                Reduction::Mean,
                Reduction::Min,
                Reduction::Max,
                Reduction::Variance { ddof: 1 },
                Reduction::Stddev { ddof: 1 },
            ] {
                verify_f64_reduction(mat_arr.view(), op, opts, &exec);
            }
        }

        // Non-finite offset branch (lo - mean overflows to infinity -> scale = max(|lo|, |hi|)).
        let mut extreme = vec![1.0e308_f64; 70_000];
        for v in extreme.iter_mut().step_by(2) {
            *v = -1.0e308;
        }
        let ext_arr = NativeArray::from_f64(extreme, vec![70_000], None).unwrap();
        verify_f64_reduction(
            ext_arr.view(),
            Reduction::Stddev { ddof: 1 },
            ReductionOptions::default(),
            &exec,
        );

        // Parallel checked reduction cancels cleanly between checks.
        let mut calls = 0_usize;
        let err = reduce_checked(
            shifted_arr.view(),
            Reduction::Stddev { ddof: 1 },
            ReductionOptions::default(),
            &exec,
            &mut || {
                calls += 1;
                if calls == 3 {
                    Err(crate::CalcFlowError::Cancelled {
                        run_id: "s19".into(),
                    })
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
        assert!(matches!(err, crate::CalcFlowError::Cancelled { .. }));
    }
}
