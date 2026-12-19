# Stream queue memory after bursts

Compare `cfa03b702361ac62a17a34d3cff35f26518b75fa` with the measured commit on
`feature/stream-queue-footprint`. Reuse the paired checkpoint driver,
binary separation and frozen source builds. Use Rust 1.95.0 release builds,
LTO off and 16 codegen units. Estimate 3–10 minutes per build separately.
Record revision and binary hashes first.

Adapt the allocation regression table round trip to 65,536 checked
deliveries per cycle on one channel. In steady traffic send and receive
one 64-row table at a time. In bursts let 8,192 single-row messages
accumulate before draining to exercise queue capacity reuse eight times.
These cases check the shared enqueue and dequeue path and the stored
backlog. Assert unchanged Arrow identity, byte and message high-water
marks, no blocking and complete release. A separate unit test drops
the receiver with pending messages and a surviving sender. The probes
do not measure scheduler latency or concurrent waiters.

Use CPU 20, two rounds, reverse starting order, one warmup pair and ten
alternating sample pairs per round with ten cycles per observation. Keep
every sample. Use uninstrumented block p50, p95 and cycles/s, independent
caller-thread allocation peak and total, and process RSS. Hold on a
regression, inconclusive paired verdict, slower p50 or p95, or lower
throughput. No noise retries. Limit all sampling including startup,
warmup, verification and cleanup to 240 seconds.

```bash
d=.codex/artifacts/analysis/stream-queue-footprint-20261219
bash "$d/build.sh" base cfa03b702361ac62a17a34d3cff35f26518b75fa
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 220s python "$d/measure.py" >target/results.jsonl
```
