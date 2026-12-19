# Local state verification

Compare `cfa03b702361ac62a17a34d3cff35f26518b75fa` with the committed
candidate on `feature/checkpoint-file-verification`. Use the same release profile,
Rust 1.95.0, locked dependencies, 16 codegen units and LTO off. Estimate
3–10 minutes per build separately. Record both source and probe hashes.

Use the maintained m4_state_window handle and 4 MiB restore payload with
a local temporary directory on the project filesystem. Time fresh stage,
validation and publication including data and directory sync, then measure
publication of an already committed handle in a separate case. The first
case checks both staging reads and the second checks committed reuse.
Require an exact load after every call outside the timer. Use the repository
paired process driver on CPU 20, two rounds with opposite starting orders,
one warmup pair then ten alternating pairs per round. Average eight
publications or 24 retries per observation. Keep every sample. Record
process RSS including loading. Measure the verifier heap peak separately
in the focused unit test because the filesystem worker runs on another
thread. This does not measure whole-job barrier or restart latency.

Hold on regression, inconclusive paired verdict, higher block p50 or p95,
or lower throughput. No noise retries. Limit both cases including startup,
preflight, verification, restore and cleanup to 240 seconds.

```bash
d=.codex/artifacts/analysis/checkpoint-file-verification-20261219
bash "$d/build.sh" base cfa03b702361ac62a17a34d3cff35f26518b75fa
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 220s python "$d/measure.py" >target/results.jsonl
```
