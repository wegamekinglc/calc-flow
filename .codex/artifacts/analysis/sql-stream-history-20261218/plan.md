# Stream SQL history experiment

Compare main `2b866aad59430f3b83a4e34130f070042d40e1ae` with the change
to skip operator-private SQL history and unused snapshot templates on
`fix/sql-stream-memory`. Freeze the implementation commit and release
binary hashes before measurement. Use Rust 1.95.0, locked dependencies,
benchmark-internals, release with LTO off and 16 codegen units. Estimate
5–15 minutes for each build separately from the 600-second measurement
budget covering all fixtures, preflight, worker startup, warmup, correctness,
sampling and teardown. Stop on invalid results or timeout.

1. Replace a single one-row snapshot 8,192 times per sample with diagnostics
   enabled. This exercises plan rendering, template capture and metric storage.
2. Repeat the same workload with diagnostics disabled to isolate retention
   even without plan strings.
3. Execute 16,384 ordinary one-row stream SQL updates per sample with
   ORDER BY and LIMIT, default diagnostics. This exercises ordinary SQL
   fallback with replanning on every call. A fetch limit excludes template
   reuse. Separate tests check compiled execution and reusable templates.

Use one Tokio caller thread pinned to CPU 20, 257 cyclic one-row inputs,
an immediate draining collector and no checkpointing. Compare every returned
batch with its input, including metadata and schema. Time processing through
output consumption and verification. Record the first emission separately.
Use two fresh process pairs per case with one warmup pair and ten AB/BA
pairs per round. Reverse the starting arm in round two. Report p50, p95,
throughput and the repository paired intervals and verdict per case. Hold
any inconclusive result or adverse p50, p95 or throughput for investigation.
Measure history count, vector and plan string capacities and process memory
outside timing at warmup and after all ten samples. Capacity measurements
exclude nested allocations other than plan text. No extra samples or retries
to improve a verdict.

## Replay

Use an empty target directory in a Linux checkout with CPU 20 available.
Run from the repository root with the locked Cargo dependencies cached and
the project's Python benchmark dependencies installed. The build script
extracts both revisions separately under `target/` and adds the same local
probe to each. Its accessors configure diagnostics and inspect the private
metric vector outside timed calls. It leaves the production crate unchanged.
Each output line contains either provenance, one round, a case summary
or the elapsed time. The first emission is measured from the beginning
of each sample. The warmup includes lazy session creation.

```bash
d=.codex/artifacts/analysis/sql-stream-history-20261218
bash "$d/build.sh" base 2b866aad59430f3b83a4e34130f070042d40e1ae
bash "$d/build.sh" candidate HEAD
PYTHONPATH=. python "$d/measure.py" > target/stream-sql.jsonl
```

## Revision after the fallback regression

The initial implementation at `fa1e0e75` failed the ordinary ordered SQL
case. The paired intervals were +11.95% to +15.87% and +9.04% to +15.56%.
[These samples](rejected.jsonl) stay separate. The initial probe and plan
are available at [that revision](https://github.com/wegamekinglc/calc-flow/tree/fa1e0e75774e25e77837f49ab698eea4a70d7f76/.codex/artifacts/analysis/sql-stream-history-20261218).

For the new implementation, repeat all three original cases and their
sample counts against the same frozen main. The third case now tests
rebuilding a direct bounded sort from immutable column ordering and a
fresh scan. Also exercise two controls for that change.

4. Each of 4,096 updates sorts 32 rows with a changing value range and
   returns the lowest five. This exercises an active limit and verifies
   that stale bounds cannot discard a later input.
5. Each of 4,096 updates filters one row before a bounded sort. This guards
   ordinary fallback when the sort input requires more than a direct scan.

Use the same two rounds of ten pairs plus warmup, CPU, build configuration
and acceptance rules. Total measurement budget is 600 seconds including
both new controls. Use the same baseline sources with the revised probe.
Rebuild the baseline crate if the shared Cargo target contains another
revision. The verified rebuild took 5 minutes 15 seconds. Allow five to
twelve minutes for the new release build. Retain all samples and stop on any invalid result.

## Revision after the filtered sort regression

Keep the [second candidate's measurements](held.jsonl) separate. On
`60ca77ae` the filtered sort regressed by 7.34% at the median in each
round. The snapshot case with diagnostics disabled was inconclusive.
Replanning remained on both paths.

The next candidate limits snapshot reuse to a direct, empty memory
scan and admits a single static column comparison under a fetched
stream sort. Neither change may reuse input rows, query metrics or a
dynamic cutoff. Keep the collection and edge limits on every replacement.
Test changing inputs, tighter limits, errors, nulls, empty results,
complex predicates and fresh pruning bounds before measuring.

Compare the new revision with the same `2b866aad` binary from the second
experiment. Repeat those five cases, inputs and sample counts exactly
once with the same CPU affinity, oracle and 600-second overall measurement
budget. The filtered case now exercises the static predicate path.
Allow five to twelve minutes separately for the release build. Apply
the original per-case acceptance rules and preserve all observations.
