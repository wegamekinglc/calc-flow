// Use the maintained grouped aggregate fixture and its independent recovery oracle.
fn checkpoint_block(counted: impl Fn(&mut dyn FnMut()) -> (u64, u64, i64)) {
    use std::io::BufRead;
    let workload = std::env::var("JOIN_CASE").unwrap();
    let delta = matches!(workload.as_str(), "update" | "delta");
    let checkpoint = matches!(workload.as_str(), "full" | "delta");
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
        let mut memory = (0, 0, 0);
        let mut digest = None;
        for _ in 0..calls.max(1) {
            let mut op = operator();
            let mut collector = Collector::default();
            let push = |op: &mut SqlOperator, collector: &mut Collector, batch: &Batch| {
                runtime
                    .block_on(op.process_data("events", batch.clone(), &context, collector))
                    .unwrap();
            };
            if delta {
                push(&mut op, &mut collector, &base);
                op.checkpoint(Epoch::INITIAL).unwrap();
            }
            let input = if delta { &update_rows } else { &base };
            if checkpoint {
                push(&mut op, &mut collector, input);
            }
            let mut result = None;
            let mut run = || {
                if checkpoint {
                    // The compact synchronous entry point uses prepare_checkpoint_work.
                    result = Some(op.checkpoint(Epoch::INITIAL).unwrap());
                } else {
                    push(&mut op, &mut collector, input);
                }
            };
            if calls == 0 {
                memory = counted(&mut run);
            } else {
                let start = Instant::now();
                run();
                elapsed += start.elapsed().as_nanos();
            }
            let snapshot = result.unwrap_or_else(|| op.checkpoint(Epoch::INITIAL).unwrap());
            assert_eq!(snapshot.inline_metadata["state_layout"], 3);
            assert_eq!(snapshot.segments.len(), 4 + usize::from(delta));
            assert_checkpoint_reuse(&snapshot, &op.checkpoint(Epoch::INITIAL).unwrap());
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
        let (peak, allocated, live) = memory;
        println!("{elapsed} {peak} {allocated} {live} {snapshot} {recovery}");
        io::stdout().flush().unwrap();
    }
}
