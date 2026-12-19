fn main() {
    use std::io::{self, BufRead};
    use std::time::Instant;
    let retry = std::env::var("JOIN_CASE").unwrap() == "retry";
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let dir = TempDir::new_in("target").unwrap();
    let key = StateLineageKey::new("benchmark", STATE_PIPELINE_FINGERPRINT).unwrap();
    let backend = runtime
        .block_on(LocalStateBackend::new(dir.path()))
        .unwrap();
    let lineage = runtime.block_on(backend.open_lineage(&key)).unwrap();
    let bytes = vec![0xa5; 4 * 1024 * 1024];
    let handle = benchmark_state_handle(&key, "restore", Epoch::INITIAL, "base-restore", &bytes);
    let committed = dir.path().join(handle.relative_path());
    let publish = || {
        runtime.block_on(async {
            lineage.stage_segment(&handle, &bytes).await.unwrap();
            lineage.validate_segment(&handle).await.unwrap();
            lineage.publish_segment(&handle).await.unwrap();
        })
    };
    if retry {
        publish();
    }
    for line in io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let mut ns = 0;
        for _ in 0..calls {
            let start = Instant::now();
            if retry {
                runtime.block_on(lineage.publish_segment(&handle)).unwrap();
            } else {
                publish();
            }
            ns += start.elapsed().as_nanos();
            let loaded = runtime.block_on(lineage.load_segment(&handle)).unwrap();
            assert_eq!(loaded, bytes);
            if !retry {
                std::fs::remove_file(&committed).unwrap();
            }
        }
        println!("{ns} {}", handle.sha256());
    }
}
