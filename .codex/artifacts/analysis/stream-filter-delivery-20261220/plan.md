# Filter delivery study, 2026-12-20

## Allocation diagnosis

Before changing the implementation, inspect one stream case from the
[prior comparison](../stream-filter-20261219/final/README.md). The old
samples showed several consecutive increases of about 38 MiB per job
after the caller released a 40,000,000-byte result. This could be live
output, allocator retention or the oracle. Use the same 10M-row input
and the default ten-message SQL stream. Use main at
`1bc2be022341e9604e5dcdd0e5d8e7765f019509` only, no candidate.
One warmup and ten observations in one fresh process. Inspect glibc
live, free and mapped bytes before submission, after the full call and
after release. Track weak sink references. Verify ordered results for
every call. A final diagnostic collection and allocator trim take place
outside the samples. No timing conclusions from this probe.

Allow 90 seconds including startup, validation and cleanup, separately
from a cold release build estimated at 8–25 minutes. Use four pinned
CPUs 20,22,24,26, Tokio workers 4, single-thread BLAS, at least 4 GiB
free, load5 below the logical CPU count and peak RSS below 24 GiB.

## Comparison

A is the same main revision as the probe. B adds the masked prefix check
and output reservation in the submitting task. Reuse the
[paired driver](../stream-filter-20261219/final/measure.py) with
[one fixture on both sides](compare.py). No change to fixture creation,
SQL, projection, warmup, timing, or validation between A and B. Verify
both extension digests and all five shared input buffers per message.

- **stream** runs ten ordered 1M-row messages as a single 10M-row query.
  A fresh managed job retains all ten outputs until concatenation. This
  exercises reservations on an empty free list. Track ready-to-Arrow time,
  first delivery and full call separately.
- **sql** repeatedly submits a 1M-row ordered input to a running job.
  This checks existing reuse after the caller releases each table.
- **mixed** uses the same SQL and selectivity with shuffled identifiers.
  This checks the path without a repeating bitmap.
- **price** uses the same two output columns and a Float64 comparison.
  This controls for the general predicate and job-level effects.
- **polars** runs the maintained Polars streaming adapter for the 10M-row
  filter. Report this finite lazy collection and Arrow conversion separately.
  It has no per-message delivery or durable job startup.

Use two independent rounds. Start a fresh process for each side and round
with one warmup followed by 10 measured calls for stream and Polars and
50 measured messages for each running job. Alternate AB and BA. Reverse
the order of sides and cases for round two. Validate ordered Arrow results
outside timing and clear the Linux high-water counter before each sample.
Report median, p95, throughput, peak RSS, anonymous RSS after release
and the suite's paired intervals and 5% verdict. Reference ratios are
descriptive. An inconclusive result cannot establish a change.

Keep the probe resource limits, four Polars threads and the same CPU set.
Allow 480 seconds for the comparison including fixtures, validation,
warmups, sampling, statistics and cleanup. This keeps the two allocations
of wall time under 600 seconds. Stop for invalid identity, resource limits,
output differences or timeout. No sample extensions. Builds are separate.
A took 8m27s and the estimate for B is 4–25 minutes depending on host
contention.

The original masked prefix test observed five allocations instead of zero.
The reservation tests initially failed to compile because the preparation
functions did not exist. A focused test changes an interior match despite
identical endpoints and compares the output with Arrow.

B is `0a0c7632d4cf3269869c42307642465fdf1f0f8f`. Both builds use
Rust 1.95.0, the locked dependencies, release mode with 16 codegen
units, LTO off, no CPU-specific flags and benchmark internals enabled.

B took 8m31s to build. The extension SHA-256 digests before comparison are
`fd54241d91112000e761f4ee614eae5012226a68fd8a788910707cfc9858f144` for A
and `bde2f57c5eceb8bf69f2ccb0762c8c765505665be6fcb80e719397f7c40bd786` for B.
