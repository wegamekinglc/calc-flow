# Integrated stream filter measurement plan

Recorded on 2026-12-19 before sampling. Compare the main revision
`2a8818ab95fd3fae4c46ee3514d578b298202a49` (A) with
`35ed9d0814513c35f06aab3a237588a13366fe30` (B) on the same machine.
Use Rust 1.95.0, the locked dependency tree, portable release builds with LTO
off, 16 codegen units and benchmark internals. Budget 4–12 minutes per build
separately. Check each extension digest and CPU affinity in every worker.

## Coverage

Use four workloads and two external controls for the requested library
comparison. Keep all other scenarios outside this run.

- **sql** uses one managed job per round and repeated 1M-row messages.
  The ordered UInt64 sequence satisfies `sequence % 4 = 0` every fourth row.
  This exercises repeated mask words, parallel copying and output recycling.
- **mixed** uses the same SQL and permutes only sequence values with NumPy
  seed 20261219. It tests general selection with the same output count.
- **price** uses a Float64 expression `price < 112.0` with the same projected
  columns. It checks the two-column path independently of modulo lowering.
- **stream** runs the default 10M-row suite filter with ten 1M-row messages
  and a fresh managed job per sample. Compare the original fixture on A
  and aligned slices on B. Check actual input sharing. Record ready-to-Arrow,
  start-to-first-write and whole-call times independently.
- **polars** and **datafusion** use the suite's 10M-row filter adapters.
  These are descriptive references. Their plans and lifecycle costs differ
  from those of a managed job. For DataFusion SQL without ORDER BY, record
  any reordering and compare exact values after sorting by unique sequence
  outside the timer. All other cases require original output order.

## Controls and stopping rule

Use two fresh process rounds per case, one warmup per round, then 50 samples
per side for repeated messages or 10 for each 10M-row run. Alternate AB/BA,
reverse sides and case order in round two. Use the suite's paired intervals
and +5% regression rule for time. Report pooled median and p95, process
high-water RSS and anonymous RSS after release. Inspect the first measured
job and all results for schema, row count, ordering and values. Reset Linux
VmHWM before each sample. Exclude fixture preparation and oracle checks
from timing. Keep four worker threads on CPUs 20,22,24,26, single-threaded
BLAS, at least 4 GiB available RAM, load5 below the online CPU count, and
process VmHWM at most 24 GiB.

Cap the entire measurement at 600 seconds including process startup,
fixtures, checks, warmup, statistics and cleanup. Stop on invalid resources,
identity, output or timeout. Do not add samples after inspecting results.

The review regression test for padded ScalarBuffer inputs failed before the fix
with the arrow-buffer 60.2.0 typed_data assertion at immutable.rs line 333.

The accepted extension SHA-256 digests before running were
`e059deda6d5d95b6a3b0a883f8761e73b533974c44e6dfb5cf651b65f6385d5c`
for A and
`fb7ee4c63c02d99eb25220b2d8935a0d4db2d0f196e7192a06598b00c678f781`
for B. A took 4m14s to build. B took 6m53s including the wait for the
build directory. A superseded pre-review candidate took 4m49s and was
excluded from measurement.

The first fixture preflight stopped before any warmups or timed samples.
The 10M-row generator split the symbol column at 4,194,304 rows. Only
four of ten messages shared all five input buffers. A focused fragmented
symbol test failed with [17, 64128, 47] instead of [64128, 64]. Align
slices before combining fragments, leaving both extensions, workloads,
sample counts and the original 600-second measurement deadline unchanged.
The final fixture revision is `73a7852a3ff72832bfc63ecab37a9b5eb98c6b69`.
