use std::{env, fs, hint::black_box, path::Path};

use allocation_counter::measure;
use ta_lib::Core;

fn vector(path: &Path, name: &str) -> Vec<f64> {
    fs::read(path.join(format!("{name}.f64")))
        .unwrap()
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn main() {
    let fixture = env::args_os().nth(1).unwrap();
    let [high, low, close] = ["High", "Low", "Close"].map(|name| vector(Path::new(&fixture), name));
    let n = high.len();
    let core = Core::new();
    println!("rows {n}");
    for (period, multiplier) in [(10, 3.0), (2, 1.0), (21, 0.0)] {
        let mut line = vec![0.0; n];
        let mut trend = vec![0; n];
        let alloc = measure(|| {
            let result = core
                .supertrend(
                    0,
                    n - 1,
                    &high,
                    &low,
                    &close,
                    period,
                    multiplier,
                    &mut line,
                    &mut trend,
                )
                .unwrap();
            black_box(result);
        });
        let p = usize::try_from(period).unwrap();
        assert!(
            trend[..n - p]
                .iter()
                .all(|&direction| matches!(direction, -1 | 1))
        );
        println!(
            "{period} {multiplier} {} {} {}",
            alloc.count_total, alloc.bytes_total, alloc.bytes_max
        );
    }
}
