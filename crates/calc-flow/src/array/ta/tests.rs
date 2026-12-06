use datafusion::arrow::{
    array::{Float64Array, cast::AsArray},
    datatypes::{Float64Type, Int32Type},
};

use super::*;

fn input(values: Vec<f64>) -> NativeArray {
    let len = values.len();
    NativeArray::from_f64(values, vec![len], None).unwrap()
}

fn values(output: &NativeArray) -> Vec<Option<f64>> {
    output
        .as_arrow()
        .as_primitive::<Float64Type>()
        .iter()
        .collect()
}

fn integers(output: &NativeArray) -> Vec<Option<i32>> {
    output
        .as_arrow()
        .as_primitive::<Int32Type>()
        .iter()
        .collect()
}

#[test]
fn bop_accepts_short_inputs_and_retains_tiny_positive_price_ranges() {
    let plan = Bop::new(ArrayExecutionOptions::default());
    let open = input(vec![0.0, 2.0, 0.0]);
    let high = input(vec![1e-100, 1.0, 0.0]);
    let low = input(vec![0.0, 2.0, 0.0]);
    let close = input(vec![5e-101, 3.0, 42.0]);
    let result = plan.run(&open, &high, &low, &close).unwrap();
    assert_eq!(values(&result), [Some(0.5), Some(0.0), Some(0.0)]);

    let empty = input(Vec::new());
    let result = plan.run(&empty, &empty, &empty, &empty).unwrap();
    assert_eq!(result.shape(), [0]);
    assert_eq!(result.dtype(), ArrayDType::Float64);
}

#[test]
fn sma_keeps_initialized_values_aligned_and_handles_an_entirely_null_output() {
    let execution = ArrayExecutionOptions::default();
    let plan = Sma::new(3, execution).unwrap();
    let array = input(vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(plan.lookback(), 2);
    assert_eq!(
        values(&plan.run(&array).unwrap()),
        [None, None, Some(2.0), Some(3.0)]
    );
    let long = Sma::new(100_000, execution).unwrap();
    assert_eq!(values(&long.run(&array).unwrap()), [None; 4]);
}

#[test]
fn bbands_uses_one_bitmap_and_charges_all_three_results() {
    let array = input(vec![1.0, 2.0, 3.0, 4.0]);
    let required = 3 * (4 * size_of::<f64>() + size_of::<usize>()) + 1;
    let limits = ArrayExecutionOptions::default()
        .with_max_elements(12)
        .with_max_allocation_bytes(required);
    let plan = Bbands::new(2, 1.0, 3.0, limits).unwrap();
    assert_eq!(plan.lookback(), 1);
    let outputs = plan.run(&array).unwrap();
    let arrays = [
        outputs.real_upper_band,
        outputs.real_middle_band,
        outputs.real_lower_band,
    ];
    assert_eq!(values(&arrays[0]), [None, Some(2.0), Some(3.0), Some(4.0)]);
    assert_eq!(values(&arrays[1]), [None, Some(1.5), Some(2.5), Some(3.5)]);
    assert_eq!(values(&arrays[2]), [None, Some(0.0), Some(1.0), Some(2.0)]);
    let mut masks = arrays.iter().map(|array| {
        let mask = array.as_arrow().nulls().unwrap();
        (mask.buffer().as_ptr(), mask.offset())
    });
    let first_mask = masks.next().unwrap();
    assert!(masks.all(|mask| mask == first_mask));

    let low_limit = limits.with_max_allocation_bytes(required - 1);
    let early = Bbands::new(2, 1.0, 3.0, low_limit).unwrap();
    assert!(early.run(&array).is_err_and(|error| matches!(
        error,
        CalcFlowError::InvalidArgument { field, .. } if field == "outputs.output.bytes"
    )));
}

#[test]
fn bbands_bounds_worst_case_rebuild_work_before_running_the_kernel() {
    let period = 10_000;
    let prefix = period - 1;
    let admitted = prefix + (MAX_BBANDS_WINDOW_VISITS - prefix) / (3 * period);
    preflight_bbands_work(admitted, prefix).unwrap();
    preflight_bbands_work(prefix, prefix).unwrap();
    let plan = Bbands::new(10_000, 2.0, 2.0, ArrayExecutionOptions::default()).unwrap();
    let large = input(vec![0.0; admitted + 1]);
    assert!(plan.run(&large).is_err_and(|error| matches!(
        error,
        CalcFlowError::InvalidArgument { field, .. } if field == "options.bbands.work"
    )));
}

#[test]
fn prepared_indicators_reject_invalid_parameters_and_report_bad_row() {
    let limits = ArrayExecutionOptions::default();
    assert!(Sma::new(0, limits).is_err());
    assert!(Sma::new(100_001, limits).is_err());
    assert!(Bbands::new(1, 1.0, 3.0, limits).is_err());
    assert!(Bbands::new(2, f64::NAN, 3.0, limits).is_err());
    assert!(Bbands::new(2, 1.0, Core::REAL_DEFAULT, limits).is_err());

    let plan = Sma::new(2, limits).unwrap();
    let nullable = NativeArray::from_arrow(
        std::sync::Arc::new(Float64Array::from(vec![Some(1.0), None])),
        vec![2],
    )
    .unwrap();
    assert!(plan.run(&nullable).is_err_and(|error| matches!(
        error,
        CalcFlowError::InvalidArgument { field, .. } if field == "inputs.real[1]"
    )));
    assert!(
        plan.run(&input(vec![f64::INFINITY]))
            .is_err_and(|error| matches!(
                error,
                CalcFlowError::InvalidArgument { field, .. } if field == "inputs.real[0]"
            ))
    );
    assert!(preflight(Core::INDEX_MAX + 2, 0, 1, &limits).is_err());
}

#[test]
fn minmaxindex_picks_the_latest_equal_extreme_and_can_reject_large_windows() {
    let limits = ArrayExecutionOptions::default();
    let plan = MinMaxIndex::new(3, limits).unwrap();
    let prices = input(vec![4.0, -1.0, -1.0, 3.0, 3.0, 0.0]);
    let outputs = plan.run(&prices).unwrap();
    assert_eq!(
        integers(&outputs.min_idx),
        [None, None, Some(2), Some(2), Some(2), Some(5)]
    );
    assert_eq!(
        integers(&outputs.max_idx),
        [None, None, Some(0), Some(3), Some(4), Some(4)]
    );
    let plan = MinMaxIndex::new(10_000, limits).unwrap();
    let large = input(vec![0.0; 15_000]);
    assert!(plan.run(&large).is_err_and(|error| matches!(
        error,
        CalcFlowError::InvalidArgument { field, .. } if field == "options.minmaxindex.work"
    )));
}

#[test]
fn cdlengulfing_keeps_signed_pattern_scores() {
    let plan = CdlEngulfing::new(ArrayExecutionOptions::default()).unwrap();
    let open = input(vec![10.0, 10.0, 7.0, 15.0, 11.0, 12.0, 10.0]);
    let high = input(vec![16.0; 7]);
    let low = input(vec![5.0; 7]);
    let close = input(vec![11.0, 8.0, 14.0, 6.0, 12.0, 10.0, 14.0]);
    let scores = plan.run(&open, &high, &low, &close).unwrap();
    assert_eq!(plan.lookback(), 2);
    assert_eq!(
        integers(&scores),
        [
            None,
            None,
            Some(100),
            Some(-100),
            Some(0),
            Some(-80),
            Some(80)
        ]
    );
}

#[test]
fn adaptive_byte_rejection_precedes_row_sized_allocations() {
    let rows = 1024;
    let prices = input(vec![1.0; rows]);
    let periods = input(
        (0..rows)
            .map(|i| f64::from(2 + u16::try_from(i % 28).unwrap()))
            .collect(),
    );
    let column = rows * size_of::<f64>() + size_of::<usize>();
    let bitmap = rows.div_ceil(8);
    let limits = ArrayExecutionOptions::default();
    let mavp = Mavp::new(
        2,
        30,
        limits.with_max_allocation_bytes(column + bitmap + 16_036 - 1),
    )
    .unwrap();
    let stochastic = StochRsi::new(
        14,
        5,
        3,
        limits.with_max_allocation_bytes(2 * column + bitmap + 16_128 - 1),
    )
    .unwrap();
    let stats = allocation_counter::measure(|| {
        for error in [
            mavp.run(&prices, &periods).unwrap_err(),
            stochastic.run(&prices).unwrap_err(),
        ] {
            assert!(
                matches!(error, CalcFlowError::InvalidArgument { field, .. } if field == "scratch.bytes")
            );
        }
    });
    assert!(
        stats.bytes_total < 1024,
        "expected only error payloads, observed {stats:?}"
    );
}
