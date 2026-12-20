/// Drive a fixed paired comparison in the archived library.
pub fn checkpoint_block(counted: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    use std::io::{BufRead, Write};
    let case = std::env::var("JOIN_CASE").unwrap();
    let values: ArrayRef = if case == "nullable" {
        Arc::new(
            datafusion::arrow::array::TimestampMicrosecondArray::from_iter(
                (0..32768).map(|row| (row % 11 != 0).then_some(row)),
            )
            .with_timezone("UTC"),
        )
    } else {
        Arc::new(UInt64Array::from_iter_values(0..32768))
    };
    let input = values.slice(5, 16384);
    let expected = input.slice(7, 8192);
    for line in std::io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let (mut elapsed, mut peak, mut total) = (0, 0, 0);
        for _ in 0..calls.max(1) {
            let mut result = None;
            let mut run = || {
                result = Some({
                    let mut result = take_range(&input, 7, 8192).unwrap();
                    for _ in 1..128 {
                        result = std::hint::black_box(
                            take_range(std::hint::black_box(&input), 7, 8192).unwrap(),
                        );
                    }
                    result
                });
            };
            if calls == 0 {
                (peak, total) = counted(&mut run);
            } else {
                let started = std::time::Instant::now();
                run();
                elapsed += started.elapsed().as_nanos();
            }
            let output = result.unwrap();
            assert_eq!(output.as_ref(), expected.as_ref());
            assert!(output.get_buffer_memory_size() < 70000);
        }
        println!("{elapsed} {peak} {total} {case} checked");
        std::io::stdout().flush().unwrap();
    }
}
