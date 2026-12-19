# Local state verification

Compare `cfa03b702361ac62a17a34d3cff35f26518b75fa` with the committed
candidate on `feature/checkpoint-file-verification`. Use the same release profile,
Rust 1.95.0, locked dependencies, 16 codegen units and LTO off. Estimate
3–10 minutes per build separately. Record both source and probe hashes.

The broader revision `e078663dc98b8a584251c3e6f0cf10297047d87d` used a 16 KiB
buffer and changed retries of already committed publications. Its retry
intervals were inconclusive. Retain those samples separately. This revision
restores the baseline committed path and original 8 KiB verifier buffer.
Measure only the changed staging path through fresh publication. Do not
repeat the inconclusive comparison or pool results across revisions.

Use the maintained m4_state_window handle and 4 MiB restore payload with
a local temporary directory on the project filesystem. Time fresh stage,
validation and publication including data and directory sync.
Require an exact load after every call outside the timer. Use the repository
paired process driver on CPU 20, two rounds with opposite starting orders,
one warmup pair then ten alternating pairs per round. Average eight
publications per observation. Keep every sample. Record
process RSS including loading. Measure the verifier heap peak separately
in the focused unit test because the filesystem worker runs on another
thread. This does not measure whole-job barrier or restart latency.

Hold on regression, inconclusive paired verdict, higher block p50 or p95,
or lower throughput. No noise retries. Keep the original 240 second total limit, including the first 14.45 seconds
of sampling plus preflight. Allow 180 seconds for this narrower revision,
including startup, verification and cleanup.

```bash
d=.codex/artifacts/analysis/checkpoint-file-verification-20261219
bash "$d/build.sh" base cfa03b702361ac62a17a34d3cff35f26518b75fa
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 160s python "$d/measure.py" >target/results.jsonl
```
