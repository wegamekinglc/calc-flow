# Multi-batch ASOF probe plan

Compare calc-flow at 2b866aad59430f3b83a4e34130f070042d40e1ae with
feature/asof-input-memory. The main extension produced at ff9597a5
has the identical source tree apart from the window measurement archive.
Its SHA-256 is b7430c53ed3814756c43d393462737663a31aade0d822356d0fbb5ea73b1c169.
Use release, rustc 1.95.0, benchmark-internals, no LTO, 16 codegen units.
Freeze candidate source and extension SHA-256 before starting. Allow
5 to 12 minutes for the candidate build, separate from a 600 second
total budget including preflight, setup, warmups, oracles and cleanup.

Use EngineCase with one process per arm per round, 4 threads bound to
20,22,24,26 and no detailed diagnostics during timed calls. Keep the
Arrow result through RSS sampling. Validate every result via the full
oracle, check sequence order for the generic ASOF path and verify physical
plans outside the measured region. Each round starts with a warmup pair,
then ten alternating AB and BA pairs. Reverse the initial order for the
second round. Each observation is the mean of three calls on the same
compiled graph, excluding oracle and RSS sampling. Use the maintained
paired median intervals and verdicts. Record p50, p95, sustained throughput
and RSS separately per case. Investigate adverse results for each control.
No additional samples to resolve noise. Stop on invalid output or timeout.

1. Reverse the list of 16 Arrow batches on both sides of 1M-row ASOF.
   This is the affected generic probe with output chunks spanning inputs.
2. Combine the reversed batches into one on both sides before timing to
   control for the generic one-batch case.
3. Original ordered 1M-row ASOF to check the ordered implementation.
4. Interval join with 128,000 rows and two input batches to check the
   separate caller of the existing full projection helper.

## Index refinement

Do not enable 1b61aa32. The multi-batch p95 increased from 107.70 to
108.41 ms and the ordered and interval controls were inconclusive. Keep
the original data separate. Next compare a smaller per-key right index
that reads the sequence only to break ties and retains (time, row).
Verify the right index allocation independently of left-side savings.
Repeat the same four workloads on the new code using the same input,
binary settings, warmups, three calls per observation, two rounds of
ten pairs, CPU affinity, oracle and separate 600-second total budget.
Allow 5 to 12 minutes for the new release build. Hold an inconclusive
candidate and investigate each adverse measurement.

## Replay

The [initial samples](initial.jsonl.gz) contain two independent rounds
for each input layout, including the warmup, all observations, process
high water marks and physical plan checks. Process memory is in KiB and
call durations are in nanoseconds. Per-case summaries use MiB and ms.
The first warmup call contributes the cold peak increment relative to
the RSS just before execution. The hot peak statistic is the median
per-call high water mark across the timed calls.

Build two isolated copies of the Python package on Linux. Put the matching
release library in `calc_flow/_native.so` in each copy. Use
`target/base/calc_flow` and `target/candidate/calc_flow` below the checkout
root. Keep generated extensions out of `python/calc_flow`. With the
benchmark dependencies installed and CPUs 20, 22, 24 and 26 available,
run the measurement from the repository root.

```bash
d=.codex/artifacts/analysis/asof-input-memory-20261218
PYTHONPATH=. python "$d/measure.py" > target/asof.jsonl
```
