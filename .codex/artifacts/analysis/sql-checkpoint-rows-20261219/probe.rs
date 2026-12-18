// Append to the maintained stream_sql_aggregate fixture instead of its main.
fn checkpoint_block(counted: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    use std::io::BufRead;
    let delta = std::env::var("JOIN_CASE").unwrap() == "delta";
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let job = StreamJobContext::new(
        1,
        "sql-aggregate",
        JsonMap::new(),
        None,
        CancellationToken::new(),
    );
    let context = StreamOperatorContext::new(&job, "aggregate", None);
    let ty = ValueType {
        bits: 0,
        precision: 0,
        scale: 0,
    };
    let rows = 16_384;
    let changed = 4096;
    let base = input_batch(0, rows, true, ty);
    let update_rows = input_batch(0, changed, true, ty);
    let mut expected = BTreeMap::new();
    update(&mut expected, 0, rows, true);
    if delta {
        update(&mut expected, 0, changed, true);
    }
    let case = Case {
        name: "checkpoint",
        rows,
        batches: 1,
        checkpoint_every: 1,
        unique_keys: true,
    };
    for line in io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let mut elapsed = 0;
        let mut peak = 0;
        let mut allocated = 0;
        let mut digest = None;
        for _ in 0..calls.max(1) {
            let mut op = operator();
            let mut collector = Collector::default();
            runtime
                .block_on(op.process_data("events", base.clone(), &context, &mut collector))
                .unwrap();
            if delta {
                runtime.block_on(capture(&mut op, &context));
                runtime
                    .block_on(op.process_data(
                        "events",
                        update_rows.clone(),
                        &context,
                        &mut collector,
                    ))
                    .unwrap();
            }
            let mut result = None;
            let mut prepare = || {
                result = Some(runtime.block_on(capture(&mut op, &context)));
            };
            if calls == 0 {
                (peak, allocated) = counted(&mut prepare);
            } else {
                let start = Instant::now();
                prepare();
                elapsed += start.elapsed().as_nanos();
            }
            let snapshot = result.unwrap();
            assert_eq!(snapshot.inline_metadata["state_layout"], 3);
            assert_eq!(snapshot.segments.len(), 4 + usize::from(delta));
            assert_checkpoint_reuse(&snapshot, &runtime.block_on(capture(&mut op, &context)));
            validate_snapshot(collector.snapshots.last().unwrap(), &expected, ty);
            let restored = validate_recovery(
                &runtime,
                case,
                &snapshot,
                &context,
                &mut expected.clone(),
                ty,
            );
            let hash = (checkpoint_digest(&snapshot), restored);
            assert_eq!(digest.get_or_insert_with(|| hash.clone()), &hash);
        }
        let (snapshot, recovery) = digest.unwrap();
        println!("{elapsed} {peak} {allocated} {snapshot} {recovery}");
        io::stdout().flush().unwrap();
    }
}
