// Compiled only in the two temporary benchmark archives.
fn positions(observe: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    const PENDING: usize = 4096;
    const RETAINED: usize = 65_536;
    let case = std::env::var("ASOF_POSITIONS").unwrap();
    let capture = case == "capture";
    let skew = case == "skew" || capture;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let right = batch(RETAINED, skew, false);
    let left = batch(PENDING, skew, true);
    let job = job(CancellationToken::new());
    let cx = StreamOperatorContext::new(&job, "asof", None)
        .with_benchmark_output_budget(fixture_budget());
    let advance = progress(&job, FRONTIER, FRONTIER);
    let mut collector = Collector::new(PENDING, RETAINED, skew, true);
    for line in io::stdin().lock().lines() {
        let calls = line.unwrap().parse::<usize>().unwrap();
        let mut total = 0;
        let mut admission = 0;
        let mut first = 0.0;
        let mut checkpoint = 0;
        let mut snapshot_bytes = 0;
        let mut peak = 0;
        let mut allocated = 0;
        for _ in 0..calls.max(1) {
            let mut op = operator();
            let mut edges = EdgeCollector::new(op.output_ports().to_vec());
            collector.rows = 0;
            collector.chunks.clear();
            collector.max_bytes = 0;
            let mut push = || {
                rt.block_on(op.process_data("right", right.clone(), &cx, &mut edges))
                    .unwrap();
            };
            collector.started = Instant::now();
            if calls == 0 {
                (peak, allocated) = observe(&mut push);
            } else {
                push();
            }
            admission += collector.started.elapsed().as_nanos();
            if capture {
                let started = Instant::now();
                let snapshot = op.checkpoint(Epoch::INITIAL).unwrap();
                checkpoint += started.elapsed().as_nanos();
                let bytes = snapshot
                    .segments
                    .values()
                    .map(|s| s.bytes().len())
                    .sum::<usize>();
                assert!(bytes > 0);
                assert!(snapshot_bytes == 0 || snapshot_bytes == bytes);
                snapshot_bytes = bytes;
                if calls == 0 {
                    op = operator();
                    op.restore(&snapshot).unwrap();
                    assert_eq!(op.status().retained_right_rows, RETAINED as u64);
                }
            }
            rt.block_on(op.process_data("left", left.clone(), &cx, &mut edges))
                .unwrap();
            assert!(edges.drain("output").is_empty());
            rt.block_on(op.on_watermark(
                EventTime::from_micros(FRONTIER),
                &advance,
                &mut collector,
            ))
            .unwrap();
            total += collector.started.elapsed().as_nanos();
            first += collector.chunks[0].1;
            let status = op.status();
            assert_eq!(collector.rows, PENDING);
            assert!(
                collector
                    .chunks
                    .iter()
                    .all(|(n, _)| (1..=fixture_budget().max_rows).contains(n))
            );
            assert!(collector.max_bytes <= 64 << 20);
            assert_eq!(status.matched_rows, PENDING as u64);
            assert_eq!(status.pending_left_rows, 0);
            assert_eq!(status.retained_right_rows, collector.rights.len() as u64);
            assert_eq!(
                status.evicted_right_rows,
                (RETAINED - collector.rights.len()) as u64
            );
            assert_eq!(
                status.output_watermark_micros,
                Some(EventTime::from_micros(FRONTIER - 1))
            );
        }
        println!("{admission} {first} {total} {peak} {allocated} {checkpoint} {snapshot_bytes}");
        io::stdout().flush().unwrap();
    }
}
