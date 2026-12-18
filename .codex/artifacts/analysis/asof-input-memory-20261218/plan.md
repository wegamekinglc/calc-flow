# Multi-batch ASOF probe plan

## Initial comparison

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

## Right input batches

The [index-only samples](index-only.jsonl.gz) at `96c5de54` improved
both generic cases. Ordered ASOF and interval controls were inconclusive,
so this revision was held. The next change reads the right keys, times
and sequences in place and gathers primitive values per output chunk.
Check allocation counts at initialization, verify ties across sliced
batches, and compare the current generic, ordered and interval paths.

Use the four original workloads above, now comparing updated main
`e938a39296cae34cac8058dc08a926a946ed6204` with the new candidate on
`feature/asof-input-memory`. Rebuild both extensions against the same lock
file and release settings. Allow 5–12 minutes per build separately.
Record implementation hashes and binary digests before the experiment.
Keep the same oracle, affinity, process isolation, one warmup pair and
ten alternating pairs per round, two rounds and 600-second total budget.

The previous baseline took about 99 ms per generic call, 11 ms per
ordered call and 16 ms per interval call. Fix approximately a quarter
second of engine work per baseline observation before starting. Average
three calls per generic observation, 24 for ordered and 18 for interval.
Include every timing and validate each result. Keep p95 of block means
separate from individual request latency. Do not pool the two earlier
experiments with these measurements. Hold any regression, inconclusive
case, adverse p50, p95 or sustained rate. Do not extend the run after
seeing any results.

## Replay

The [initial samples](initial.jsonl.gz) and index-only samples use
three calls for every observation. Both contain two independent rounds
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
# Run in each isolated source tree. Use a distinct target directory per
# revision or force Cargo to rebuild the workspace crates when switching.
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --locked --release -p calc-flow-python -p calc-flow --lib \
  --features calc-flow/benchmark-internals
# After installing both copies, run in the candidate tree.
d=.codex/artifacts/analysis/asof-input-memory-20261218
PYTHONPATH=. python "$d/measure.py" > target/asof.jsonl
```

## Ordered and interval allocations

The [right-batch result](right-only.jsonl.gz) on `9cd6415f` left both controls uncertain. In its
two release binaries, the shared State::next_batch body grew from 6809 to
9025 bytes. The ordered Probe::run body was 4428 bytes in both binaries.
These sizes alone cannot explain the observed timing variation. Keep the
previous evidence and hold that revision.

The next candidate on `feature/asof-input-memory` isolates generic ASOF
batch processing, removes full right projection and optional-value staging
in interval Join, trims partial output batches, and avoids the per-timestamp winner map for provably
aligned unique keys. Treat both former controls as directly changed
workloads and keep all four correctness and performance checks. Freeze
main at `9c19cdc63872b4a6e59107a4678d79a4825161c7` and record the new
implementation commit and both release binary digests before sampling.
Keep the same four inputs, CPU pinning, oracle, block lengths (3, 3, 24,
18), two independent rounds, one warmup and ten alternating pairs per
round, statistics, performance conditions and 600-second cap including
setup and cleanup. Estimate 4 to 12 minutes per release build separately.
Use the replay commands above. Do not pool any results across revisions.

## Ordered probe complexity fix

Codacy flagged the aligned-price helper on `b0824f89`. Extract the check
for a complete timestamp group and verify this new production build against
the same `9c19cdc6` baseline. Use the identical four inputs, settings,
oracle, block sizes, rounds, sample counts, statistics and hold conditions.
Use at most 370 seconds of the remaining 600-second measurement budget after
the previous 216.85-second comparison. Allow 4 to 12 minutes separately
for the release build. Report the two revisions independently.

## Interval input slices and consecutive matches

The helper build `a3bd4e7d29324e8b5fbb3624d5730f81394d6f28` remains on
hold. Its interval comparison was inconclusive. See the separate
[helper results](results.md#ordered-probe-helper).

The next implementation on `feature/asof-input-memory` removes the full left
interval projection, unneeded partition cursors and repeated work for
consecutive offsets on a dense time grid. Compare it with frozen main
`9c19cdc63872b4a6e59107a4678d79a4825161c7`. The 128,000-row interval
case exercises both left slices, the dense middle and incomplete windows
at both ends. Retain the same three 1M-row ASOF cases to guard shared
dispatch and both ASOF implementations in the final binary. Keep the same
affinity, full oracle, output checks, warmup, ten alternating pairs per
round, two independent rounds, block lengths (3, 3, 24, 18), paired rule,
and hold conditions as above. Freeze the new code revision and extension
hashes before starting. Allow 4–12 min for the release build separately.
Use one fixed comparison with a 600 s limit from setup to cleanup. Do not
retry inconclusive cases or pool earlier results.

## Dense window complexity fix

Codacy flagged the complexity of dense_window in b8e661bb. Check output
capacity and progress at the append site before looking up the aligned
window. Rebuild and compare this production change with the same 9c19cdc6
baseline using exactly the four cases, blocks, rounds, oracle, settings
and hold conditions above. Record the commit and extension hashes before
sampling. Use at most 375 s of the 600 s measurement budget remaining
after the first 210.79 s comparison. Allow 4–12 min separately for the
release build. Keep both measurements independent.
