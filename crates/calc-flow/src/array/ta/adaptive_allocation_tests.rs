//! Measure only the pinned kernel calls; inputs and aligned output buffers are caller-owned.
use std::hint::black_box;

use ta_lib::{Core, MAType};

#[test]
fn mavp_sma_scratch_matches_the_observed_effective_period_span() {
    let core = Core::new();
    let prices = [8.0; 1024];
    let mixed =
        std::array::from_fn::<_, 1024, _>(|i| f64::from(2 + u16::try_from(i % 28).unwrap()));
    for (periods, max, rows, allocations, bytes) in [
        (&mixed, 30, 1024, 4, 16_036),
        (&[3.0; 1024], 30, 1024, 1, 3_980),
        (&mixed, 30, 30, 1, 4),
        (&mixed, 30, 29, 0, 0),
        (&mixed, 2, 1024, 1, 4_092),
    ] {
        let mut output = [0.0; 1024];
        let stats = allocation_counter::measure(|| {
            let range = core
                .mavp(
                    0,
                    rows - 1,
                    &prices,
                    periods,
                    2,
                    max,
                    MAType::SMA,
                    &mut output,
                )
                .unwrap();
            black_box((&output, range));
        });
        assert_eq!(
            (stats.count_total, stats.count_max),
            (allocations, allocations)
        );
        assert_eq!((stats.bytes_total, stats.bytes_max), (bytes, bytes));
    }
}

#[test]
fn stochrsi_sma_scratch_includes_simultaneous_rsi_and_stochf_vectors() {
    let core = Core::new();
    let prices = [8.0; 1024];
    for (rows, fast_k, fast_d, allocations, bytes) in [
        (1024, 5, 3, 2, 16_128),
        (21, 5, 3, 2, 80),
        (20, 5, 3, 0, 0),
        (15, 1, 1, 2, 16),
    ] {
        let mut k = [0.0; 1024];
        let mut d = [0.0; 1024];
        let stats = allocation_counter::measure(|| {
            let range = core
                .stochrsi(
                    0,
                    rows - 1,
                    &prices,
                    14,
                    fast_k,
                    fast_d,
                    MAType::SMA,
                    &mut k,
                    &mut d,
                )
                .unwrap();
            black_box((&k, &d, range));
        });
        assert_eq!(
            (stats.count_total, stats.count_max),
            (allocations, allocations)
        );
        assert_eq!((stats.bytes_total, stats.bytes_max), (bytes, bytes));
    }
}
