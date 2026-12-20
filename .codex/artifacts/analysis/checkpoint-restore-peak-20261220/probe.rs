/// Drive a fixed paired comparison in the archived library.
pub fn checkpoint_block(counted: impl Fn(&mut dyn FnMut()) -> (u64, u64)) {
    use std::io::{BufRead, Write};
    let case = std::env::var("JOIN_CASE").unwrap();
    use crate::JsonMap;
    use crate::state::v4::{JobKind, OperatorV4, V4OpaqueAdapter, V4Store, manifest_fingerprint};
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    let inline = JsonMap::from([(
        "operator-state".to_owned(),
        serde_json::json!({"partitions":[1,2,3,4],"format":"memory-probe"}),
    )]);
    let state_fingerprint = hex::encode(Sha256::digest(
        crate::canonical_json(&serde_json::to_value(&inline).unwrap())
            .unwrap()
            .as_bytes(),
    ));
    let ids: Vec<_> = (0..128).map(|i| format!("operator-{i:04}")).collect();
    let operators = ids
        .iter()
        .map(|id| {
            (
                id.clone(),
                OperatorV4::Opaque {
                    progress: BTreeMap::new(),
                    output_frontier: None,
                    state_fingerprint: state_fingerprint.clone(),
                    inline_metadata: inline.clone(),
                    blocks: Vec::new(),
                },
            )
        })
        .collect();
    let mut manifest = V4Manifest {
        format_version: 4,
        pipeline_name: "fixture".into(),
        pipeline_fingerprint: "test".into(),
        runtime_config_hash: "runtime".into(),
        epoch: 1,
        created_at: chrono::Utc::now(),
        recovery_status: "final".into(),
        job_kind: JobKind::Runner,
        recovery_fingerprint: "test".into(),
        sources: BTreeMap::new(),
        operators,
        sinks: BTreeMap::new(),
        static_inputs: BTreeMap::new(),
        manifest_fingerprint: String::new(),
    };
    manifest.manifest_fingerprint = manifest_fingerprint(&manifest).unwrap();
    let selected = SelectedRunnerV4 {
        manifest: manifest.into(),
        next_epoch: Epoch::new(2).unwrap(),
        runtime_config_changed: false,
    };
    let count = if case == "single" { 1 } else { ids.len() };
    for line in std::io::stdin().lock().lines() {
        let calls: usize = line.unwrap().parse().unwrap();
        let (mut elapsed, mut peak, mut total) = (0, 0, 0);
        for _ in 0..calls.max(1) {
            let mut result = None;
            let mut run = || {
                result = Some({
                    let worker = std::hint::black_box(selected.manifest.clone());
                    let mut store = V4Store::new("target/unused-root");
                    ids[..count]
                        .iter()
                        .map(|id| V4OpaqueAdapter::restore(&mut store, &worker, id).unwrap())
                        .collect::<Vec<_>>()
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
            assert_eq!(output.len(), count);
            for state in output {
                assert_eq!(state.inline_metadata, inline);
                assert!(state.segments.is_empty());
            }
        }
        println!("{elapsed} {peak} {total} {case} checked");
        std::io::stdout().flush().unwrap();
    }
}
