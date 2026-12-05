use std::{env, fs, hint::black_box, path::Path};

use allocation_counter::measure;
use calc_flow::{
    CalcFlowError,
    array::{ArrayExecutionOptions, NativeArray, ta::Supertrend},
};

fn vector(path: &Path, name: &str) -> NativeArray {
    let values: Vec<_> = fs::read(path.join(format!("{name}.f64")))
        .unwrap()
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    let shape = vec![values.len()];
    NativeArray::from_f64(values, shape, None).unwrap()
}

fn main() {
    let fixture = env::args_os().nth(1).unwrap();
    let [high, low, close] = ["High", "Low", "Close"].map(|name| vector(Path::new(&fixture), name));
    let n = high.len();
    let execution = ArrayExecutionOptions::default().with_max_elements(2 * n);
    let bytes = n * (size_of::<f64>() + size_of::<i32>()) + 2 * size_of::<usize>() + n.div_ceil(8);
    let ok = Supertrend::new(10, 3.0, execution.with_max_allocation_bytes(bytes)).unwrap();
    let too_small =
        Supertrend::new(10, 3.0, execution.with_max_allocation_bytes(bytes - 1)).unwrap();
    let verified = ok.run(&high, &low, &close).unwrap();
    assert_eq!(
        verified.supertrend.estimated_bytes() + verified.trend.estimated_bytes() - n.div_ceil(8),
        bytes
    );
    assert!(matches!(
        too_small.run(&high, &low, &close),
        Err(CalcFlowError::InvalidArgument { field, .. }) if field == "outputs.output.bytes"
    ));
    drop(verified);
    let alloc = measure(|| {
        drop(black_box(ok.run(&high, &low, &close).unwrap()));
    });
    println!(
        "rows={n}, result_storage_budget_bytes={bytes}, allocation_count={}, cumulative_heap_requests={}, peak_heap_bytes={}",
        alloc.count_total, alloc.bytes_total, alloc.bytes_max,
    );
}
