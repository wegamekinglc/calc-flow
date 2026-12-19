fn join_input(rows: i64, width: i64, value: &'static str) -> Batch {
    let keys = Arc::new(Int64Array::from_iter_values((0..rows).map(|i| i % 4096))) as ArrayRef;
    let data = Arc::new(Int64Array::from_iter_values(
        (0..rows).map(|i| if value == "factor" { 2 } else { i }),
    )) as ArrayRef;
    let mut columns = vec![
        ("symbol".to_owned(), keys),
        (value.to_owned(), data.clone()),
    ];
    columns.extend((0..14).map(|i| (format!("extra_{i}"), data.clone())));
    let record = RecordBatch::try_from_iter(columns).unwrap();
    let batches = (0..rows)
        .step_by(width as usize)
        .map(|i| record.slice(i as usize, width as usize))
        .collect();
    Batch::table(batches, BatchMetadata::default()).unwrap()
}

fn checkpoint_block(counted: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    use calc_flow::{DataFusionConfig, DataFusionRuntime};
    use std::io::BufRead;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let tables = BTreeMap::from([
        ("input".to_owned(), join_input(8192, 8192, "price")),
        ("dimension".to_owned(), join_input(4096, 2, "factor")),
    ]);
    let query = "SELECT SUM(price * factor) AS total FROM input JOIN dimension USING (symbol)";
    for line in io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let mut elapsed = 0;
        let mut cost = (0, 0);
        for _ in 0..calls.max(1) {
            let engine = DataFusionRuntime::new(DataFusionConfig::default()).unwrap();
            let mut output = None;
            let mut run = || {
                output = Some(runtime.block_on(engine.sql(query, &tables, None)).unwrap());
            };
            if calls == 0 {
                cost = counted(&mut run);
            } else {
                let start = Instant::now();
                run();
                elapsed += start.elapsed().as_nanos();
            }
            let output = output.unwrap();
            assert_eq!(output.num_rows(), 1);
            let record = &output.table_payload().unwrap().batches()[0];
            let sum = record
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            assert_eq!(sum.null_count(), 0);
            assert_eq!(sum.value(0), 8192 * 8191);
            let metrics = engine.metrics();
            assert!(
                metrics[0].physical_plan.contains("HashJoinExec"),
                "{:?}",
                metrics[0].physical_plan
            );
            assert_eq!(metrics[0].spill_bytes, 0);
        }
        println!("{elapsed} {} {} 67100672 hashjoin", cost.0, cost.1);
        io::stdout().flush().unwrap();
    }
}
