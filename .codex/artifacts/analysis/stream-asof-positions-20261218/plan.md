# Fresh stream ASOF positions

The right input currently builds one temporary vector of all row positions
before splitting them into key buckets. Derive positions from the row index
and keep the persistent payload and identity indexes, duplicate checks,
checkpoint order and conservative budget unchanged.

## Measurement plan

Compare main `e938a39296cae34cac8058dc08a926a946ed6204` with the
implementation on `feature/asof-stream-memory`. Record the two commits and
binary SHA-256 digests before timing. Allow 4–10 minutes per release build
separately. Use Rust 1.95, the same lock file and release settings, Linux
CPU 20, a single-thread Tokio runtime and no concurrent build.

Reuse the stream ASOF benchmark fixtures, oracle, watermark and job. Both
cases push 65,536 ordered right rows and 4,096 left rows into fresh state,
then settle at the same frontier. Uniform input distributes the new
positions across 32 keys. Skew input sends 90% to one key to exercise
uneven growth. Equal right timestamps require the last sequence to win.
Verify all output rows, chunk limits, retention, eviction and watermark.
Do not infer anything about restore, unordered input or a running service
from these two workloads.

Use two independent rounds per case and a fresh process per arm and
round. Capture right admission peak and cumulative allocated bytes on
a separate untimed checked call. Before collecting any observations,
split the probes into separate executables. The counting allocator can
change the cost of growing buckets even outside the measurement window.
Verify the timed executable has no allocation-counter symbols, and run
memory checks in separate processes. Warm up one pair in the timing workers. Measure ten alternating
pairs per round, reversing initial order in round two. Every observation
averages 48 calls, including validation. Time right admission, first
output and completion through the watermark. Exclude fixture and operator
construction. Report block mean p50 and p95, sustained input rate, and
process RSS and high water in KiB. Use the maintained paired median
intervals and verdict for each timing. Hold for regressions, inconclusive
comparisons or adverse p50, p95 or sustained rate. Do not add samples.
Budget 600 seconds total including workers, fixtures, memory checks,
warmup, timing, validation and cleanup.

## Replay

From the repository root with Python 3.13 and the required Rust dependencies
cached, set `CANDIDATE` to the reviewed commit. The archives and binaries
are created in fresh target subdirectories.

```bash
d=.codex/artifacts/analysis/stream-asof-positions-20261218
bash "$d/build.sh" base e938a39296cae34cac8058dc08a926a946ed6204
bash "$d/build.sh" candidate "$CANDIDATE"
PYTHONPATH=. timeout -k 4s 594s python "$d/measure.py" >target/stream-asof.jsonl
```
