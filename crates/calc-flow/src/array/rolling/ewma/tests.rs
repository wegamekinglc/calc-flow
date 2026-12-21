use crate::array::rolling::next_ewma;

#[test]
fn test_ewma_transition_checks_count_without_advancing_missing_samples() {
    assert!(next_ewma(u64::MAX, 7.0, Some(8.0), 0.5, false).is_none());
    let (count, value) = next_ewma(u64::MAX, -0.0, None, 0.5, false).unwrap();
    assert_eq!(count, u64::MAX);
    assert_eq!(value.to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn test_ewma_transition_preserves_seeding_and_span_one_bits() {
    let (count, value) = next_ewma(0, 0.0, Some(-0.0), 0.5, false).unwrap();
    assert_eq!(count, 1);
    assert_eq!(value.to_bits(), (-0.0_f64).to_bits());
    let (_, value) = next_ewma(1, f64::INFINITY, Some(2.0), 1.0, false).unwrap();
    assert_eq!(value.to_bits(), 2.0_f64.to_bits());
}

#[test]
fn test_shared_cumulative_transition_keeps_overflow_repair_and_infinity_rules() {
    let (_, mean) = next_ewma(1, 1.0e308, Some(-1.0e308), 0.0, true).unwrap();
    assert_eq!(mean.to_bits(), 0.0_f64.to_bits());
    let (_, mean) = next_ewma(1, f64::INFINITY, Some(3.0), 0.0, true).unwrap();
    assert_eq!(mean.to_bits(), f64::INFINITY.to_bits());
    let (_, mean) = next_ewma(1, 3.0, Some(f64::INFINITY), 0.0, true).unwrap();
    assert_eq!(mean.to_bits(), f64::INFINITY.to_bits());
    let (_, mean) = next_ewma(1, f64::INFINITY, Some(f64::NEG_INFINITY), 0.0, true).unwrap();
    assert!(mean.is_nan());
}

#[test]
fn dense_ewma_matches_scalar_kernel_bits_across_min_periods_and_infinities() {
    use datafusion::arrow::array::{Array, AsArray};
    use datafusion::arrow::datatypes::Float64Type;

    use super::{EwmaKernel, EwmaOptions, ewma};
    use crate::array::{ArrayExecutionOptions, FloatView};

    let len = 12_345_usize;
    let base: Vec<f64> = (0..len)
        .map(|i| f64::from(u32::try_from(i % 97).unwrap()) * 0.125 + 16.0)
        .collect();
    let mut with_inf = base.clone();
    with_inf[4_500] = f64::INFINITY;
    with_inf[5_000] = f64::NEG_INFINITY;
    let mut with_nan = base.clone();
    with_nan[5_500] = f64::NAN;
    with_nan[5_501] = f64::NAN;

    let exec = ArrayExecutionOptions::default();
    for values in [&base, &with_inf, &with_nan] {
        for min_periods in [1_u64, 10, 5_000] {
            let options = EwmaOptions::new(7)
                .unwrap()
                .with_min_periods(min_periods)
                .unwrap();
            let actual = ewma(FloatView::from_f64(values), options, &exec).unwrap();
            let arr = actual.as_arrow().as_primitive::<Float64Type>();
            let alpha = 2.0 / 8.0;
            let mut kernel = EwmaKernel::default();
            for (i, &sample) in values.iter().enumerate() {
                let expected = kernel
                    .push((!sample.is_nan()).then_some(sample), alpha, min_periods)
                    .unwrap();
                assert_eq!(arr.is_valid(i), expected.is_some(), "valid row={i}");
                if let Some(exp) = expected {
                    if exp.is_nan() {
                        assert!(arr.value(i).is_nan(), "nan row={i}");
                    } else {
                        assert_eq!(arr.value(i).to_bits(), exp.to_bits(), "bits row={i}");
                    }
                }
            }
        }
    }
}
