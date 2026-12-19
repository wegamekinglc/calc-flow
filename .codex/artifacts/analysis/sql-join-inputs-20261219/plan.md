# Fragmented SQL hash join inputs

Compare `cfa03b702361ac62a17a34d3cff35f26518b75fa` with the committed candidate
on `feature/sql-join-inputs`. Use Rust 1.95.0 release builds, LTO off
and 16 codegen units. Budget 3–10 minutes per build separately. Reuse the
SQL timing and allocation driver with identical Cargo.lock, probe sources,
recorded revisions and executable hashes.

Measure one multi-alias hash join, adapted from the maintained SQL
performance dimension workload. An 8,192-row fact batch probes 4,096
dimension keys in 2,048 two-row batches. Each input has 16 columns and
the query needs two of them. This models a fragmented, wide build input
with cheap shared Arrow slices. Time the entire SQL call including
registration, planning and execution. Use a fresh serial runtime each
call. Check the exact sum, one non-null result, HashJoinExec and no spill.
Observe caller-thread peak and total allocations in a separate process,
plus process high-water RSS. No claim about unfragmented joins, spills or
DataFusion hash bucket sizes.

Use CPU 20 with two rounds in opposite starting orders. Warm up one pair,
then run ten alternating pairs per round and average six calls per observation.
Keep every sample. Hold on a paired regression, an inconclusive verdict,
higher block p50 or p95, or lower throughput. No noise retries. Limit the
entire run including setup, verification and cleanup to 240 seconds.

```bash
d=.codex/artifacts/analysis/sql-join-inputs-20261219
bash "$d/build.sh" base cfa03b702361ac62a17a34d3cff35f26518b75fa
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. timeout -k 5s 220s python "$d/measure.py" >target/results.jsonl
```

## Projected join scans

The registration-only version at `dec590d0d69fbb00b5b158e73ab37a8142b7c729` increased
p95 by 2.30%. The projection regression test also found that a two-fragment
scan held two extra references to an unselected array. Limit the second
approach to direct joins, project before creating scan batches and avoid
the intermediate full-width batch vector. Verify output, shape, spill
and original column ownership. Reuse the original single workload, fixed
pair count, frozen baseline and statistics. No pooling or added samples.
The initial measurement took 1.57 seconds plus preflight. Limit the revised
measurement to 180 seconds including setup and cleanup within the original
240 second budget. Use a 160 second process timeout.

## Arrow child field names

Specialist review identified that the projected batch constructor rejected
a nested field alias allowed by the original input and native Arrow projection.
Check the corrected constructor on that input. Since the comparison mode
changes for every projected column, compare the fixed source once with the
frozen baseline using the original workload, probes, counts and decision
rule. The two earlier runs took 3.13 seconds of sampling plus preflight.
Keep their evidence separate. Allow 120 seconds for this final comparison
including setup and cleanup within the original 240 seconds. Use a
100-second process timeout. Do not rerun on noise.
