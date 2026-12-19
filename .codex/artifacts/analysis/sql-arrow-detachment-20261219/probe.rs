fn checkpoint_block(counted: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    use std::io::BufRead;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let values = Int64Array::from_iter((0..131072_i64).map(|i| (i % 13 != 0).then_some(i - 4096)));
    let parent = RecordBatch::try_from_iter([
        ("value", Arc::new(values.clone()) as ArrayRef),
        (
            "unused",
            Arc::new(Int64Array::from_iter_values(0..131_072)) as ArrayRef,
        ),
    ])
    .unwrap();
    let records: Vec<_> = (0..128).map(|i| parent.slice(5 + i * 61, 1024)).collect();
    let expected: i64 = (0..128)
        .flat_map(|i| 5 + i * 61..5 + i * 61 + 1024)
        .filter(|&i| values.is_valid(i))
        .map(|i| values.value(i).abs())
        .sum();
    let batch = Batch::table(records, BatchMetadata::default()).unwrap();
    let fragments = batch.table_payload().unwrap().batches();
    let backing = fragments
        .iter()
        .map(|record| record.column(0).get_buffer_memory_size())
        .sum::<usize>();
    assert!(backing > 4 * batch.estimated_bytes().unwrap());
    let owners = Arc::strong_count(fragments[0].column(0));
    let job = StreamJobContext::new(1, "slices", JsonMap::new(), None, CancellationToken::new());
    let context = StreamOperatorContext::new(&job, "aggregate", None);
    for line in io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let (mut elapsed, mut peak, mut total) = (0, 0, 0);
        let mut hash = None;
        for _ in 0..calls.max(1) {
            let mut op = SqlOperator::new(
                "aggregate",
                "SELECT SUM(abs(value)) AS total FROM events WHERE value IS NOT NULL",
                vec!["events".into()],
                vec![],
            )
            .unwrap();
            let mut out = Collector::default();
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
            let sums = records[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            assert_eq!(sums.iter().collect::<Vec<_>>(), vec![Some(expected)]);
            assert_eq!(Arc::strong_count(fragments[0].column(0)), owners);
            let snapshot = op.checkpoint(Epoch::INITIAL).unwrap();
            let reader = FileReader::try_new(
                Cursor::new(snapshot.segments["input-retained"].bytes()),
                None,
            )
            .unwrap();
            assert_eq!(reader.schema().fields().len(), 1);
            assert_eq!(reader.schema().field(0).name(), "value");
            assert_eq!(reader.num_batches(), fragments.len());
            let digest = checkpoint_digest(&snapshot);
            assert_eq!(hash.get_or_insert(digest.clone()), &digest);
        }
        println!("{elapsed} {peak} {total} {expected} {}", hash.unwrap());
        io::stdout().flush().unwrap();
    }
}
