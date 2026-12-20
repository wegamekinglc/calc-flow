// One-off comparison of the two selection.rs snapshots in this experiment.
#![forbid(unsafe_code)]
#![allow(dead_code)]

mod after;
mod before;
mod buffers;
mod runtime {
    pub(crate) mod streaming {
        pub(crate) mod morsel_pool {
            pub(crate) use crate::buffers::FilterBuffers;
        }
    }
}

use std::{fs, hint::black_box, sync::Arc, time::Instant};

use buffers::FilterBuffers;
use datafusion::arrow::{
    array::{ArrayRef, BooleanArray, Float64Array, UInt64Array},
    compute::filter_record_batch,
    record_batch::RecordBatch,
};

fn measure(label: &str, round: usize) {
    let mut values = (0..250_048_u64).collect::<Vec<_>>();
    if label == "mixed" {
        let mut seed = 20261219_u64;
        for i in (1..values.len()).rev() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            values.swap(i, (seed >> 32) as usize % (i + 1));
        }
    }
    let batch = RecordBatch::try_from_iter([
        (
            "sequence",
            Arc::new(UInt64Array::from(values.clone())) as ArrayRef,
        ),
        (
            "price",
            Arc::new(Float64Array::from_iter_values((0..250_048).map(f64::from))) as ArrayRef,
        ),
    ])
    .unwrap();
    let mask = values
        .iter()
        .map(|v| Some(v % 4 == 0))
        .collect::<BooleanArray>();
    let expected = filter_record_batch(&batch, &mask).unwrap();
    assert_eq!(expected.num_rows(), 62_512);
    let (a, b) = (FilterBuffers::default(), FilterBuffers::default());
    let values = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .values()
        .as_ref();
    for i in 0..=50 {
        for j in 0..2 {
            let side = (i + round + j + 1) % 2;
            let (mask, target) = (black_box(3), black_box(0));
            let now = Instant::now();
            let output = if side == 0 {
                before::filter_masked_pair(
                    &batch,
                    values,
                    mask,
                    target,
                    before::PairOutput::Block(Some(&a)),
                )
            } else {
                after::filter_masked_pair(
                    &batch,
                    values,
                    mask,
                    target,
                    after::PairOutput::Block(Some(&b)),
                )
            }
            .unwrap();
            let ns = now.elapsed().as_nanos();
            assert_eq!(output, expected);
            drop(output);
            println!("{label} {round} {i} {side} {ns}");
        }
        let status = fs::read_to_string("/proc/self/status").unwrap();
        let peak = status.lines().find(|l| l.starts_with("VmHWM:")).unwrap();
        assert!(
            peak.split_whitespace()
                .nth(1)
                .unwrap()
                .parse::<usize>()
                .unwrap()
                <= 24 << 20
        );
        if i == 50 {
            eprintln!("{label} {round} {peak}");
        }
    }
}

fn main() {
    let round: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    measure("mixed", round);
}
