fn checkpoint_block(counted: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    use datafusion::arrow::array::StringArray;
    use std::io::BufRead;
    let case = std::env::var("JOIN_CASE").unwrap();
    let repeats = if case == "update" { 2 } else { 1 };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let keys = StringArray::from_iter_values((0..8192).map(|i| format!("merchant-{:08}", i)));
    let values = Int64Array::from_iter_values(0..8192);
    let record = RecordBatch::try_from_iter([
        ("key", Arc::new(keys.clone()) as ArrayRef),
        ("value", Arc::new(values.clone()) as ArrayRef),
    ])
    .unwrap();
    let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();
    let job = StreamJobContext::new(1, "grouped", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "aggregate", None);
    for line in io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let (mut elapsed, mut peak, mut total) = (0, 0, 0);
        let mut hash = None;
        for _ in 0..calls.max(1) {
            let mut op = SqlOperator::new(
                "aggregate",
                "SELECT key, SUM(value) AS total FROM events GROUP BY key",
                vec!["events".into()],
                vec![],
            )
            .unwrap();
            let mut out = Collector::default();
            if repeats == 2 {
                runtime
                    .block_on(op.process_data("events", batch.clone(), &context, &mut out))
                    .unwrap();
                out.snapshots.clear();
            }
            let mut push = || {
                runtime
                    .block_on(op.process_data("events", batch.clone(), &context, &mut out))
                    .unwrap()
            };
            if calls == 0 {
                (peak, total) = counted(&mut push);
            } else {
                let start = Instant::now();
                push();
                elapsed += start.elapsed().as_nanos();
            }
            assert_eq!(out.snapshots.len(), 1);
            let records = out.snapshots[0].table_payload().unwrap().batches();
            assert_eq!(records.len(), 1);
            let record = &records[0];
            assert_eq!(
                record
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap(),
                &keys
            );
            let sums = record
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            assert_eq!(sums.null_count(), 0);
            assert_eq!(sums.len(), values.len());
            assert!(
                sums.values()
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v == (i as i64) * repeats)
            );
            let digest = checkpoint_digest(&op.checkpoint(Epoch::INITIAL).unwrap());
            assert_eq!(hash.get_or_insert(digest.clone()), &digest);
        }
        println!("{elapsed} {peak} {total} {case} {}", hash.unwrap());
        io::stdout().flush().unwrap();
    }
}
