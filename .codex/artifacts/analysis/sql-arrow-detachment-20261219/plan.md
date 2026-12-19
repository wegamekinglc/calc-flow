# Retained SQL slices

Compare `cfa03b702361ac62a17a34d3cff35f26518b75fa` against the committed change
on `feature/sql-arrow-detachment`. Build separately using Rust
1.95.0, the same lockfile and release options (16 codegen units, no LTO).
Estimate 3–10 minutes per build plus any queueing. Record both revisions
and executable hashes. Verify identical probe sources.

Measure one process_data call through collection for a retained SUM of
absolute values with a null filter. Use 128 overlapping, non-aligned
1,024-row views of one nullable 131,072-row Int64 parent. This exercises
projecting, detaching and querying fragmented primitive slices. Check the
sum against the original offset ranges and compare checkpoint bytes.
Variable-width and nested fallback timing remains outside this case.

Use the existing paired SQL aggregate driver on CPU 20. Each of two rounds
starts in the opposite order with one warmup pair and ten alternating
pairs, averaging 4 calls per observation. Keep every sample. In a separate
binary measure caller-thread peak and total allocations. Worker lifetime
high-water RSS includes the fixture and verification. Check every output
and compare checkpoint digests outside the timer.

Hold for a paired regression, inconclusive result, increased pooled p50
or p95, or lower throughput. No noise retries. Limit the entire comparison
including setup, preflight, warmups, verification and cleanup to 240 seconds.

```bash
d=.codex/artifacts/analysis/sql-arrow-detachment-20261219
bash "$d/build.sh" base cfa03b702361ac62a17a34d3cff35f26518b75fa
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 220s python "$d/measure.py" >target/results.jsonl
```
