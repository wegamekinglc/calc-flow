# Compact SQL checkpoint IPC buffers

Compare `65d8d09cd93aea0347e9ebcf1b567fe8f4f2d4f5` and the committed
candidate on `feature/sql-ipc-peak`. Reuse the [managed SQL export
probe](../managed-sql-export-20261219/probe.rs) unchanged. Build both
revisions in clean source directories with the same lockfile and Rust
1.95.0 release profile, LTO off, 16 codegen units. Budget 3 to 10 minutes
per build separately. Record source and binary hashes before sampling.

Use CPU 20 and the same grouped Int64 fixture with periodic null keys and
values. Only the synchronous checkpoint call is timed. The managed worker
uses the same compact capture and IPC writer. This excludes disk I/O,
barrier alignment, scheduling and end-to-end job latency.

- Full capture after 16,384 inputs exercises a two-record IPC file with
  16,222 groups and the retained buffer for its new base segment.
- Delta capture after updating the first 4,096 inputs exercises a shorter
  one-record IPC file. Check the additional group log segment.

Recreate state each call. Validate cumulative results, unchanged segment
reuse, restored results on empty and new inputs, and equal snapshot and
recovery hashes. Measure caller-thread peak, total allocated and net live
bytes separately from timing using the counted executables. Net live
includes the returned capture and changes to retained operator state.
Report process memory separately as context.

Run two rounds per case, reversing the starting order in round two. Each
round has one warmup pair and ten alternating measured pairs, 24 calls
per observation. Keep all samples and apply the repository paired verdict.
Hold on regression, inconclusive timing, higher p50 or p95, or reduced
throughput. No noise retries. Cap both cases together at 540 seconds,
including preflight, process startup, fixture work, checks and cleanup.

```bash
probe=.codex/artifacts/analysis/managed-sql-export-20261219
d=.codex/artifacts/analysis/sql-ipc-peak-20261219
bash "$probe/build.sh" base 65d8d09cd93aea0347e9ebcf1b567fe8f4f2d4f5
bash "$probe/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 510s python "$d/measure.py" >target/ipc.jsonl
```
