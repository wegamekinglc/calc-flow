fn checkpoint_block(counted: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    use calc_flow::{EdgeBudget, StreamMessage, edge_channel};
    use std::io::BufRead;

    let case = std::env::var("JOIN_CASE").unwrap();
    let depth = if case == "burst" { 8192 } else { 1 };
    let rows = if depth == 1 { 64 } else { 1 };
    let budget = EdgeBudget::new(8192, 1 << 20).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let record = RecordBatch::try_from_iter([(
        "value",
        Arc::new(Int64Array::from_iter_values(0..rows)) as ArrayRef,
    )])
    .unwrap();
    let batch = Batch::table(vec![record], BatchMetadata::default()).unwrap();
    let expected = batch.table_payload().unwrap().batches()[0].column(0);
    let size = batch.estimated_bytes().unwrap();
    for line in io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let mut elapsed = 0;
        let mut peak = 0;
        let mut total = 0;
        for _ in 0..calls.max(1) {
            let (mut tx, mut rx) =
                edge_channel("bench_source.output->bench_sink.input", budget).unwrap();
            let mut run = || {
                runtime.block_on(async {
                    for _ in 0..(65536 / depth) {
                        for _ in 0..depth {
                            tx.send(StreamMessage::data(batch.clone())).await.unwrap();
                        }
                        for _ in 0..depth {
                            let message = rx.recv().await.unwrap().unwrap();
                            let table = message.as_data().unwrap().table_payload().unwrap();
                            assert!(Arc::ptr_eq(expected, table.batches()[0].column(0)));
                        }
                    }
                })
            };
            if calls == 0 {
                (peak, total) = counted(&mut run);
            } else {
                let start = Instant::now();
                run();
                elapsed += start.elapsed().as_nanos();
            }
            let metrics = tx.metrics();
            assert_eq!(metrics.queue_depth, 0);
            assert_eq!(metrics.high_water_depth, depth);
            assert_eq!(metrics.high_water_bytes, depth * size);
            assert_eq!(metrics.blocked_sends, 0);
            drop(rx);
            assert_eq!(tx.metrics().charged_bytes, 0);
        }
        println!("{elapsed} {peak} {total} {case} {depth}");
        io::stdout().flush().unwrap();
    }
}
