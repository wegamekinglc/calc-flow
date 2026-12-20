/// Drive a fixed paired comparison in the archived library.
pub fn checkpoint_block(counted: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    use std::io::{BufRead, Write};
    let case = std::env::var("JOIN_CASE").unwrap();
    use crate::runtime::streaming::morsel_pool::{MorselPool, MorselPoolConfig};
    use datafusion::arrow::array::{Int64Array, StringArray};
    let runtime = crate::DataFusionRuntime::new(crate::DataFusionConfig::default()).unwrap();
    let pool = MorselPool::new(
        "rank",
        MorselPoolConfig {
            workers: 1,
            max_morsels: 2,
            max_rows: 100_000,
            max_bytes: 1 << 28,
            inline_rows: 100_000,
        },
    )
    .unwrap();
    let client = pool.client();
    let parts: Vec<_> = (0..4)
        .map(|part| {
            let start = part * 8192;
            let keys =
                Int64Array::from_iter_values((start..start + 8192).map(|i| i % 8192 * 4 + part));
            let payload = StringArray::from_iter_values(
                keys.values().iter().map(|i| format!("symbol-{i:032}")),
            );
            RecordBatch::try_from_iter([
                (
                    "score",
                    Arc::new(keys) as datafusion::arrow::array::ArrayRef,
                ),
                (
                    "symbol",
                    Arc::new(payload) as datafusion::arrow::array::ArrayRef,
                ),
            ])
            .unwrap()
        })
        .collect();
    let order = OutputOrder {
        keys: vec![Key {
            expression: Arc::new(super::Column::new("score", 0)),
            options: SortOptions {
                descending: true,
                nulls_first: false,
            },
        }],
        skip: 3,
        fetch: Some(16),
    };
    let work = || SortWork {
        schema: parts[0].schema(),
        records: parts.clone(),
        keys: order.keys.clone(),
        skip: order.skip,
        fetch: order.fetch,
        name: "rank".into(),
        credit: order
            .reserve_sort(&parts, &runtime.incremental_reservation("rank"), "rank")
            .unwrap(),
    };
    let cost = MorselCost {
        rows: 32768,
        scratch_bytes: 0,
        output_bytes: 1 << 25,
    };
    for line in std::io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let (mut elapsed, mut peak, mut total) = (0, 0, 0);
        for _ in 0..calls.max(1) {
            let mut result = None;
            let mut run = || {
                result = Some({ client.execute(work(), cost, SortWork::run).unwrap() });
            };
            if calls == 0 {
                (peak, total) = counted(&mut run);
            } else {
                let started = std::time::Instant::now();
                run();
                elapsed += started.elapsed().as_nanos();
            }
            let output = result.unwrap();
            let record = &output.records[0];
            assert_eq!(record.num_rows(), 16);
            let scores = record
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let labels = record
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for row in 0..16 {
                let key = 32764 - row as i64;
                assert_eq!(scores.value(row), key);
                assert_eq!(labels.value(row), format!("symbol-{key:032}"));
            }
        }
        println!("{elapsed} {peak} {total} {case} checked");
        std::io::stdout().flush().unwrap();
    }
}
