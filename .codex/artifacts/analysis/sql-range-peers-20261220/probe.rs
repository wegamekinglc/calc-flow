/// Drive a fixed paired comparison in the archived library.
pub fn checkpoint_block(counted: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    use std::io::{BufRead, Write};
    let case = std::env::var("JOIN_CASE").unwrap();
    use std::sync::Arc;
    let kernel = SqlSumRangeKernel {
        partition_index: 0,
        event_time_index: 1,
        input_index: 2,
        preceding_micros: 1,
        fingerprint: String::new(),
    };
    let inputs = (0..32)
        .map(|index| {
            let time = if case == "peers" { 0 } else { index * 3 };
            RecordBatch::try_from_iter([
                (
                    "k",
                    Arc::new(StringArray::from(vec!["stock"; 1024])) as ArrayRef,
                ),
                (
                    "t",
                    Arc::new(TimestampMicrosecondArray::from(vec![time; 1024])) as ArrayRef,
                ),
                (
                    "v",
                    Arc::new(Float64Array::from(vec![1.0; 1024])) as ArrayRef,
                ),
            ])
            .unwrap()
        })
        .collect::<Vec<_>>();
    let empty = RecordBatch::new_empty(inputs[0].schema());
    for line in std::io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let (mut elapsed, mut peak, mut total) = (0, 0, 0);
        for _ in 0..calls.max(1) {
            let mut result = None;
            let mut run = || {
                result = Some({
                    let mut state = SqlSumRangeState::default();
                    let mut chunks = Vec::new();
                    for input in &inputs {
                        let b = kernel.update_and_fill(state, input).unwrap();
                        let super::RollingExecutionState::SqlSumRange(next) = b.state else {
                            unreachable!()
                        };
                        state = next;
                        if b.input.num_rows() != 0 {
                            chunks.push((b.input, b.columns));
                        }
                    }
                    let last = kernel.finish(state, &empty).unwrap().unwrap();
                    chunks.push((last.input, last.columns));
                    chunks
                });
            };
            if calls == 0 {
                (peak, total) = counted(&mut run);
            } else {
                let started = Instant::now();
                run();
                elapsed += started.elapsed().as_nanos();
            }
            let output = result.unwrap();
            let expected = if case == "peers" { 32768.0 } else { 1024.0 };
            let mut rows = 0;
            for (input, values) in output {
                let cols = kernel.columns(&input).unwrap();
                let sums = values[0].as_any().downcast_ref::<Float64Array>().unwrap();
                assert_eq!(input.num_rows(), sums.len());
                for i in 0..sums.len() {
                    assert_eq!(sums.value(i), expected);
                    assert_eq!(
                        cols.times.value(i),
                        if case == "peers" {
                            0
                        } else {
                            3 * (rows / 1024)
                        }
                    );
                    assert_eq!(cols.entities.value(i), "stock");
                    rows += 1;
                }
            }
            assert_eq!(rows, 32768);
        }
        println!("{elapsed} {peak} {total} {case} checked");
        std::io::stdout().flush().unwrap();
    }
}
