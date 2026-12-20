/// Drive a fixed paired comparison in the archived library.
pub fn checkpoint_block(counted: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    use std::io::{BufRead, Write};
    let case = std::env::var("JOIN_CASE").unwrap();
    use datafusion::arrow::array::{ArrayRef, Int64Array};
    use std::sync::Arc;
    let mut op = SqlOperator::new(
        "retain",
        "SELECT SUM(abs(value)) FROM events WHERE value IS NOT NULL",
        vec!["events".into()],
        vec![],
    )
    .unwrap();
    op.stream_state.runtime().unwrap();
    let row = |i: i64| {
        RecordBatch::try_from_iter([("value", Arc::new(Int64Array::from(vec![i])) as ArrayRef)])
            .unwrap()
    };
    let prepare = |records| PreparedRetention {
        batch: Batch::table(records, BatchMetadata::default()).unwrap(),
        plans: None,
        backing_reservation: None,
        projection: None,
        _reservation: None,
    };
    let seeded = prepare((0..2048).map(row).collect());
    op.retained = Some(op.accumulate(&seeded).unwrap());
    let more = case == "append";
    let next = prepare(vec![row(2048).slice(0, usize::from(more))]);
    let runtime = op.retention_runtime().unwrap();
    for line in std::io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let (mut elapsed, mut peak, mut total) = (0, 0, 0);
        for _ in 0..calls.max(1) {
            let mut result = None;
            let mut run = || {
                result = Some({
                    let history = op.accumulate(&next).unwrap();
                    let materialized = history.materialize(runtime, "retain").unwrap();
                    (history, materialized)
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
            let (history, materialized) = output;
            let records = materialized.batch.table_payload().unwrap().batches();
            assert_eq!(history.rows, 2048 + u64::from(more));
            assert_eq!(records.len(), history.rows as usize);
            for (i, record) in records.iter().enumerate() {
                assert_eq!(
                    record
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .value(0),
                    i as i64
                );
            }
            assert_eq!(op.retained.as_ref().unwrap().rows, 2048);
        }
        println!("{elapsed} {peak} {total} {case} checked");
        std::io::stdout().flush().unwrap();
    }
}
