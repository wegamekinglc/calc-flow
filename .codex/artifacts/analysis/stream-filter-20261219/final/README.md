# Streaming filter performance on 2026-12-19

On 10 million rows, the ready-to-Arrow median fell from **48.951 to
13.398 ms**. Throughput rose from 204 to 746 million input rows/s.
Median process peak RSS fell **162.14 MiB**. This comparison includes
a change to how the benchmark holds its input. Under identical 1M-row
inputs, repeated messages also took **45.1–66.5% less time** and used
**7.0–10.4% less peak RSS** across three tested filters.

Polars streaming remains faster at **9.503 ms**. On this host the ratio
of Calc Flow to Polars median time fell from **5.15× to 1.41×**.
DataFusion Python took **59.975 ms**. Both references used less peak
memory than the revised stream. The clocks measure different service
boundaries, detailed [below](#where-the-gap-came-from).

## Processing and latency

A is the main branch baseline. B includes the revised runtime and fixture.
Each 10M sample produces one complete table. Each 1M sample submits a
message to an already running job, receives a table, checks it and releases
it before the next submission. Only submission through receipt is timed.
The ordered case uses UInt64 modulo, shuffled uses the same SQL with a
permuted sequence column, and price uses a Float64 expression.

| Case           | Side | p50 ms | p95 ms | M rows/s | Output rows | Chunks |
|----------------|------|--------|--------|----------|-------------|--------|
| 10M stream     | A    | 48.951 | 54.451 | 204.3    | 2,500,000   | 40     |
| 10M stream     | B    | 13.398 | 19.348 | 746.4    | 2,500,000   | 40     |
| 1M ordered     | A    | 3.983  | 6.198  | 251.1    | 250,000     | 1      |
| 1M ordered     | B    | 1.335  | 2.135  | 749.0    | 250,000     | 4      |
| 1M shuffled    | A    | 4.231  | 6.167  | 236.4    | 250,000     | 1      |
| 1M shuffled    | B    | 1.575  | 2.638  | 635.0    | 250,000     | 4      |
| 1M price       | A    | 3.771  | 5.243  | 265.1    | 250,982     | 1      |
| 1M price       | B    | 2.069  | 3.667  | 483.3    | 250,982     | 4      |
| 10M Polars     | -    | 9.503  | 11.785 | 1052.3   | 2,500,000   | 255    |
| 10M DataFusion | -    | 59.975 | 70.000 | 166.7    | 2,500,000   | 308    |

All 680 measured samples and 20 warmups passed value and row-count checks.
Calc Flow and Polars preserved input order. DataFusion delivered a different
order in all 20 measured calls. Its SQL has no ORDER BY, so validation
sorted by unique sequence outside the timer. The 10M stream delivered
ten messages in both builds. The 10M run records only the 40 chunks
after concatenation. The separate 1M cases show four chunks per message
in B and one in A after warmup.

### Startup and first result

| 10M stream           | A p50 ms | B p50 ms | Change | Round 1 (%)    | Round 2 (%)    | Verdict      |
|----------------------|----------|----------|--------|----------------|----------------|--------------|
| Plan to ready        | 73.82    | 39.90    | -46.0% | [-74.9, +34.6] | [-52.5, -35.3] | inconclusive |
| Plan to first write  | 79.77    | 43.22    | -45.8% | [-72.7, +25.6] | [-52.4, -36.0] | inconclusive |
| Ready to first write | 4.80     | 2.93     | -39.1% | [-52.5, -26.0] | [-57.3, -37.1] | improved     |
| Complete call        | 149.84   | 77.17    | -48.5% | [-70.5, -16.0] | [-51.5, -36.5] | improved     |

These are separate medians in milliseconds. The complete call includes
planning, opening a fresh local checkpoint root, all ten messages, EOF
and shutdown. The first write ends when the first sink conversion finishes.
The first round was noisy enough that the lower plan-to-ready and
plan-to-first-write medians remain inconclusive. Ready-to-first-write
and the complete call improved in both paired rounds.

### Delivery in a running job

| Case        | Side | To sink µs | Arrow µs | Sink to caller µs |
|-------------|------|------------|----------|-------------------|
| 1M ordered  | A    | 3838.11    | 70.16    | 147.55            |
| 1M ordered  | B    | 1200.29    | 65.31    | 119.22            |
| 1M shuffled | A    | 4067.92    | 71.59    | 147.15            |
| 1M shuffled | B    | 1443.05    | 71.75    | 131.68            |
| 1M price    | A    | 3608.76    | 69.84    | 141.90            |
| 1M price    | B    | 1928.14    | 69.37    | 129.46            |

Each median is in microseconds. The last column includes the Arrow
conversion in the preceding column. The time to enter the sink includes
scheduling, processing and the Python callback handoff. Most of the
measured reduction occurs before the sink. The new path still pays
roughly 119–132 µs from sink entry to the caller for each 1M-row result.

## Process memory

| Case           | Side | Ready RSS | Peak p50 | Peak p95 | Released RSS | Released anon |
|----------------|------|-----------|----------|----------|--------------|---------------|
| 10M stream     | A    | 771.79    | 1045.05  | 1064.59  | 1006.18      | 866.90        |
| 10M stream     | B    | 645.33    | 882.92   | 911.23   | 882.92       | 745.52        |
| 1M ordered     | A    | 242.32    | 277.66   | 277.78   | 277.66       | 140.39        |
| 1M ordered     | B    | 242.54    | 248.88   | 248.96   | 248.88       | 113.51        |
| 1M shuffled    | A    | 236.92    | 267.22   | 274.81   | 267.22       | 128.07        |
| 1M shuffled    | B    | 237.01    | 243.60   | 243.69   | 243.60       | 106.52        |
| 1M price       | A    | 238.60    | 262.39   | 262.39   | 262.39       | 130.74        |
| 1M price       | B    | 238.37    | 244.04   | 244.12   | 244.04       | 113.52        |
| 10M Polars     | -    | 645.82    | 827.95   | 830.67   | 826.65       | 738.86        |
| 10M DataFusion | -    | 648.76    | 691.51   | 695.18   | 691.50       | 581.99        |

All figures are MiB. Ready RSS is the median after fixture setup across
two processes. Peak measures Linux VmHWM reset immediately before each
call and read before validation. The 10M stream peak covers the whole
job. Released RSS and anonymous RSS are medians after validation and
dropping the local result. They include allocator retention, input,
reference data and any effect of prior oracle checks. A persistent high
water mark says little about live allocations by itself.

- The 10M input carries 320,000,000 logical bytes. The original fixture
  shared **zero of five** value, offset and string buffers per message.
  B shared **all five** in every message in both rounds. At fixture
  readiness the PyArrow pool tracked 400,018,608 bytes in A and
  96,018,096 in B. This 304,000,512-byte difference is specific to
  the fixture. PyArrow excludes some allocations, including NumPy-owned
  data. It cannot be added to the RSS difference.
- With matching 1M inputs, median anonymous RSS after release fell
  26.88 MiB for ordered, 21.55 MiB for shuffled and 17.22 MiB for price.
  For B the median of the last ten messages stayed within 0.15 MiB
  of the first ten in each round. Fifty messages per round cannot
  establish long-term memory stability.
- On 10M rows B still used **54.97 MiB more** peak RSS than Polars
  and **191.40 MiB more** than DataFusion Python. Each process includes
  a different set of imported libraries, plans and allocator caches.
  These comparisons describe the adapters under this workload.

## Paired results

Change compares pooled medians. The intervals describe the median
percentage change of aligned pairs within each round. The same calculation
is shown for peak RSS as an additional diagnostic. The verdict for a
memory row applies to that metric alone.

| Case        | Metric | Change | Round 1 (%)    | Round 2 (%)    | Verdict  |
|-------------|--------|--------|----------------|----------------|----------|
| 10M stream  | ms     | -72.6% | [-79.3, -67.6] | [-78.3, -59.0] | improved |
| 10M stream  | MiB    | -15.5% | [-28.5, -12.5] | [-28.7, -12.1] | improved |
| 1M ordered  | ms     | -66.5% | [-70.9, -64.8] | [-71.6, -62.5] | improved |
| 1M ordered  | MiB    | -10.4% | [-10.4, -10.4] | [-10.4, -10.4] | improved |
| 1M shuffled | ms     | -62.8% | [-65.7, -55.5] | [-71.0, -61.1] | improved |
| 1M shuffled | MiB    | -8.8%  | [-11.4, -11.4] | [-8.8, -8.8]   | improved |
| 1M price    | ms     | -45.1% | [-54.9, -43.0] | [-47.0, -34.0] | improved |
| 1M price    | MiB    | -7.0%  | [-7.0, -7.0]   | [-7.0, -7.0]   | improved |

## Where the gap came from

The original [scheduled runs](scheduled.csv) show the problem on two occasions.
On 10M rows the [first run](https://github.com/wegamekinglc/calc-flow/actions/runs/49915656815)
took 29.96 ms for Calc Flow versus 8.63 ms for Polars. The
[second run](https://github.com/wegamekinglc/calc-flow/actions/runs/50027804606)
took 44.19 versus 12.23 ms. That is a 3.47–3.61× ratio. Going from one
to four workers barely helped the original stream implementation. These
historical jobs establish motivation only. All changes above use the new
paired comparison on a single machine.

The benchmark [stream SQL](../../../../../benchmarks/engine_stream.py)
returns `sequence` and `price AS value` where `sequence % 4 = 0`. The input
also carries time and symbol. Keeping one in four rows gives 2.5M rows and
40,000,000 bytes of result values. The three engines do different work
between receiving a table and returning the result.

- **Calc Flow** already proved that this UInt64 remainder can use a bit
  mask. The original path still materialized an integer intermediate and
  used Arrow selection machinery for both output columns. First execution
  of a SQL filter could take a different path from later inputs. A stream
  also moves data and watermarks between bounded tasks, exposes a sink
  callback and converts each message to PyArrow. Its ready clock ends at
  concatenation. Plan construction, startup and EOF are outside that clock.
- **Polars** builds a lazy plan with two of the four input columns projected.
  The [suite adapter](../../../../../benchmarks/engine_comparison.py) builds
  the frame and plan before timing, then calls the streaming collector and
  converts the result to Arrow. The timer covers a finite collection with no
  per-message Python source or sink callbacks.
- **DataFusion Python** creates a context, registers a single input partition,
  plans SQL, collects and builds a table inside the timer. The captured
  [reference plans](external-plans.txt) show a Decimal128 cast for the
  unsigned modulo and a separate filter and projection in DataFusion 55.
  Calc Flow embeds DataFusion 56. The reference exercises a different binding
  and execution plan, so the time ratio cannot isolate engine overhead.

## What changed

1. The [compiled predicate](../../../../../crates/calc-flow/src/datafusion_template/compiled/predicate.rs)
   recognizes proven masked UInt64 equality. It can generate selection
   bits without an integer array. [Pair selection](../../../../../crates/calc-flow/src/datafusion_template/compiled/selection.rs)
   shares one scan between two null-free 64-bit numeric columns, counts
   hits for exact allocation, and checks every word and the partial tail
   before using fixed-stride copying. A changed word uses the general
   selection path. Irregular matches stay in input order. Null masks and
   non-zero slice offsets are covered. A regression test also covers up
   to seven unused bytes after the last complete Arrow value.
2. Eligible SQL filters use the captured template on the first batch.
   [Parallel evaluation](../../../../../crates/calc-flow/src/datafusion_template/compiled/parallel.rs)
   requires a single eligible record with at least 262,144 rows in an
   asynchronous job. Up to four blocks run together on the job pool.
   The group limits work in flight, including out-of-order completions.
   The operator assembles results in input order and emits one logical
   message. A million rows normally produce four Arrow chunks. Small
   inputs, one worker, insufficient admission capacity and synchronous
   sessions keep serial execution. See the
   [precise admission and fallback rules](../../../../../docs/table-engine/sql-datafusion-performance.md#uint64-filter-predicates).
3. The job shares task metadata and cancellation state across one input.
   The [buffer cache](../../../../../crates/calc-flow/src/runtime/streaming/morsel_pool/buffers.rs)
   takes only released, exact-capacity vectors of 16,384–65,536 words.
   It can keep eight vectors, at most 4 MiB per eligible job. This is
   additional idle memory. Reuse requires room for a whole group and that
   reserve in the configured limit. It never reclaims a live Arrow view.
   Slow readers can still retain the original input, outputs and slices.
4. Managed startup overlaps independent state and manifest directory
   probes. Both probes hold the lease through cleanup. On Unix, the local
   state backend syncs the common parent once per open after preparing
   three children. This also affects other local state users. An already
   populated root now incurs a sync on reopen to cover interrupted setup.
   See [recovery behavior](../../../../../docs/table-engine/runtime-envelope.md#manifest-publication-and-recovery).
5. The default stream-filter fixture originally split the source into
   64,000-row chunks and then combined them into 1M-row messages. It now
   slices at the existing message boundary before combining fragments.
   A preflight caught a pre-existing string split at row 4,194,304 that
   otherwise fragmented the last six messages. This change is restricted
   to the default stream-filter fixture. Explicit batch-size variants and
   caller inputs are unchanged.

## How the implementation was selected

These earlier experiments used adjacent development builds on a previous
main revision. They explain choices. Their percentages cannot be added to
each other or applied to the final baseline.

- The first bitmap and index removal prototype reduced cumulative allocation
  for a 65,536-row modulo filter from 926,632 to 270,928 bytes, including
  262,144 bytes of result values. Selecting the pair together later removed
  six temporary allocations with a prepared mask. Those counters cover the
  local filter operation, whereas RSS includes the whole process.
- The first parallel prototype helped shuffled prices. First-batch reuse
  and reducing 16 blocks to four lowered several medians, with wide paired
  intervals. Independent startup tests on new local directories found
  40–49% lower startup medians across four cases. The results depend on
  filesystem latency.
- In a 250,048-row isolated block test, packing 64 selection bits and
  specializing verified strides lowered ordered and shuffled medians from
  218.15 to 143.76 µs and 259.24 to 202.84 µs. The stream also pays for
  scheduling and delivery.
- Recycling exact-sized output vectors lowered median anonymous RSS after
  release by 4.86–5.75 MiB against its immediate predecessor. Sharing
  submission metadata reduced short-name allocations on the calling
  thread from 88 to 72 and bytes from 13,876 to 11,161.
- A separate instrumented run found the fourth block started after the
  first completion in 74 of 100 messages. The last worker's median queue
  wait was 212 µs and the median output-to-caller delay was 197 µs. These
  observations include scheduling effects and do not establish lock contention.
- We dropped three alternatives. Rounding output capacities failed to show
  memory savings. Submitting a whole group at once added admission logic
  with inconsistent p95 effects. Three larger blocks changed ordered,
  shuffled and price medians by +0.75%, −7.05% and +3.33% respectively,
  without a conclusive timing result or lower peak RSS.

## Recommendations and limits

- For repeated messages, reuse a running job when lifecycle requirements
  permit. The revised 10M complete call still costs 77.17 ms versus
  13.40 ms after readiness. For a stateless finite scan with no need for
  stream delivery, compare the finite adapters against the actual workload.
- Align production batches with source allocation boundaries where
  possible. Consume and release results promptly. A small retained Arrow
  slice can keep a much larger parent allocation alive. Copy only at
  ownership boundaries where the retained memory warrants it.
- Prioritize queue delay and inter-task delivery next. Measure per-block
  CPU time and queue wait under concurrent jobs before changing worker
  limits. Evaluate batched delivery only where ordering, backpressure
  and checkpoint barriers can be preserved.
- The scope excludes many-job saturation, extreme selectivity, sustained
  slow consumers, restore performance, other CPUs and periodic checkpoints
  during sampling. The repeated workloads reuse immutable inputs and favor
  cache locality. The separately tested slow sink and retained slices cover
  correctness only. There is no full-suite or cross-platform speed claim.

## Verification

A 93-test Rust selection covered compiled filters, SQL plans, worker
admission, cancellation, local storage and checkpoint probes. A specialist
review then identified a trailing-byte assertion. The new unit test
reproduced it before the fix. The final Rust run covered 20 affected tests,
including that regression and both execution paths. These counts overlap.

The Python selection passed 17 cases including both external engines.
The later input-fragmentation change passed the original fixture check,
its new split-symbol variant and the historical SQL chunk control. Six
additional native delivery checks exercised retained slices, live output
sizes, changing masks and tails, first-batch execution, ordered parallel
delivery and checkpoint completion behind a slow sink. A held slice
remained unchanged while six other allocations were reused.

The accepted measurement completed in 54.8 seconds wall time. Including
the initial fixture preflight and its correction, the run took about
129 seconds of the 600-second budget, excluding builds. The minimum
available memory at sampled points was 25.15 GiB. No samples were
discarded beyond the designated warmups.

## Method and replay

[Measurement plan](plan.md) · [Replay](measure.py) · [Samples](samples.jsonl.gz) ·
[Suite statistics](stats.json)

A is main at `2a8818ab95fd3fae4c46ee3514d578b298202a49`. B is the reviewed
runtime at `35ed9d0814513c35f06aab3a237588a13366fe30` with the benchmark
fixture at `73a7852a3ff72832bfc63ecab37a9b5eb98c6b69`. The evidence
commit changes no runtime code. The driver uses B's suite adapters for
both builds. For the default 10M stream, it restores A's original fixture
on A. The other three stream workloads use identical single-record inputs
on both builds. Polars and DataFusion have their own processes and use
the same suite data generator. The external plan excerpts above come from
an earlier small schema probe with these library versions. The measured
10M DataFusion case registers batches of at most 64,000 rows in a
single input partition.

The [suite comparison](../../../../../scripts/benchmark_suite/report.py)
uses two fresh process rounds. Each round has one discarded warmup,
then ten 10M-row samples or fifty 1M-row messages per implementation.
A and B alternate order by pair. Case and side order reverse in round two.
Intervals are nonparametric intervals for the median per-pair change
with at least 95% coverage under the
[order-statistic assumptions](../../../../../scripts/benchmark_suite/statistics.py).
Reusing a job and input can introduce dependence. The suite flags a regression
only if both lower endpoints exceed +5%. Both upper endpoints below −5%
indicate improvement. An inconclusive verdict supports neither a speedup
nor equivalence. P95 is descriptive, especially for 20 observations.

All measurements ran on a shared WSL2 Linux host, Intel Core i9-13900HX,
32 logical CPUs, about 31 GiB RAM, with affinity restricted to 20,22,24,26.
The adapters use four workers or target partitions and single-threaded BLAS.
Python 3.13.18, NumPy 2.5.5, PyArrow 24.0.0, Polars 2.2.0 and DataFusion
Python 55.0.0 were used. The first line of the compressed JSONL records
the platform and both loaded extension digests. Each of the following
12 records holds one case and round with fixture measurements and samples.
Sample zero is the warmup. RSS fields use KiB. Arrow allocator counts
use bytes and cover allocations tracked by PyArrow only.

To repeat, start in a fresh checkout of this PR with the repository's dev
and benchmark Python dependencies installed. Use Rust 1.95.0 on Linux with
the indicated CPUs available and writable `/proc/self/clear_refs`. Change
the affinity in both the command and the driver for a different host.
External dependencies can also be supplied in `FILTER_REFERENCE_SITE`.
The two builds use identical flags and keep generated modules under
`target/`. Use a fresh output directory for each replay.

```bash
set -euo pipefail
export PATH="$PWD/.venv/bin:$PATH"
export PYO3_PYTHON="$PWD/.venv/bin/python3"
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=6
work="$PWD/target/filter-impl"
out="$work/pr-comparison"
export CARGO_TARGET_DIR="$work/build"
for side in base candidate; do
    ref=2a8818ab95fd3fae4c46ee3514d578b298202a49
    if [ "$side" = candidate ]; then ref=73a7852a3ff72832bfc63ecab37a9b5eb98c6b69; fi
    src="$work/$side-src"
    mkdir -p "$src" "$out/$side"
    git archive "$ref" Cargo.toml Cargo.lock README.md LICENSE crates python \
        vendor rust-toolchain.toml | tar -x -C "$src"
    (cd "$src" && cargo build --locked --release -p calc-flow-python \
        -p calc-flow --lib --features calc-flow/benchmark-internals)
    cp -R "$src/python/calc_flow" "$out/$side/"
    cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" \
        "$out/$side/calc_flow/_native.so"
done
export PYTHONPATH="$out/base:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=4 POLARS_MAX_THREADS=4 TOKIO_WORKER_THREADS=4
timeout --kill-after=5s 595s taskset --cpu-list 20,22,24,26 python \
    .codex/artifacts/analysis/stream-filter-20261219/final/measure.py
```
