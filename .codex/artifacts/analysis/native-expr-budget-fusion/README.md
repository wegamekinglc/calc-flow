# Native batch expression budgets and shared arithmetic

## Ten million rows after the single-lane fix

Four-partition `compute` and the compiled batch plan met the repository's
improvement criterion, at 1.83× and 1.85× the throughput of main.
Default `compute` remains **inconclusive**. Its median fell by 1.82%,
but its P95 rose from 115.28 to 145.62 ms. The candidate won 11 of 20
pairs at the default, 19 of 20 with four partitions and all 20 for Batch.
Both intervals for the default still allow a regression. The original
+11.43% median change came from a separate run on the earlier code. The
two runs cannot quantify the effect of the guard in isolation.

This follow-up compares main `1d1e6d549a9b35a470e9bdc9c52f8e35a389e894` with
`acd5dc0d5f0ce07362d780f2a8e8bc677e2d563a`. All three cases use the same
Arrow data and three independent expressions. They read the same columns
without repeating any arithmetic. The executor now keeps these formulas
on the per-column path in one lane. A group that reuses an arithmetic result
can still use tiles in one lane. The parallel path also admits independent
expressions. The public defaults are unchanged.

| Case             | P50 ms, base / PR | Change  | Base / PR | P95 ms, base / PR | Paired verdict |
|------------------|-------------------|---------|-----------|-------------------|----------------|
| Compute, default | 87.103 / 85.521   | -1.82%  | 1.02×     | 115.283 / 145.618 | Inconclusive   |
| Compute, 4       | 94.896 / 51.834   | -45.38% | 1.83×     | 185.255 / 85.882  | Improved       |
| Batch, 4         | 75.296 / 40.616   | -46.06% | 1.85×     | 97.367 / 50.991   | Improved       |

Each row compares versions at the same settings. Both `compute` cases
rebuild the declaration on every call and reuse a Python Runtime. A warm
call can fork a cached stateless plan. The default uses one partition.
The second case sets only `target_partitions=4`. Batch uses the reusable
compiled plan with four partitions and diagnostics disabled. The cases ran
sequentially, so their relative times cannot isolate the cost of planning
or the effect of changing the partition count.

### Paired changes and resource use

| Case             | Round 1, median [low, high] % | Round 2, median [low, high] % |
|------------------|-------------------------------|-------------------------------|
| Compute, default | -1.7% [-23.8, +29.8]          | +2.5% [-6.2, +13.5]           |
| Compute, 4       | -44.0% [-65.6, -23.0]         | -41.6% [-53.4, -28.3]         |
| Batch, 4         | -48.6% [-59.2, -36.9]         | -38.9% [-59.4, -11.0]         |

| Case             | CPU ms, base / PR | Peak MiB, base / PR | M rows/s, base / PR | Chunks |
|------------------|-------------------|---------------------|---------------------|--------|
| Compute, default | 85.30 / 85.52     | 1,001.6 / 1,002.3   | 114.81 / 116.93     | 1221   |
| Compute, 4       | 207.28 / 128.11   | 1,002.1 / 1,003.0   | 105.38 / 192.92     | 1221   |
| Batch, 4         | 182.71 / 95.92    | 1,000.2 / 1,001.1   | 132.81 / 246.21     | 1221   |

| Case             | Base first ms, R1 / R2 | PR first ms, R1 / R2 | Available GiB, start / end | Full stalls |
|------------------|------------------------|----------------------|----------------------------|-------------|
| Compute, default | 1,547.03 / 650.39      | 226.49 / 203.66      | 13.4 / 13.0                | 4.73%       |
| Compute, 4       | 103.52 / 116.63        | 187.92 / 133.67      | 13.0 / 15.4                | 0.15%       |
| Batch, 4         | 93.21 / 61.39          | 106.60 / 80.84       | 15.4 / 18.4                | 0.04%       |

The host was shared. Other builds ran during the follow-up, and the
default case saw the most system-wide memory pressure. The first
baseline call took 1.55 seconds. First calls are excluded from the paired
samples. No worker reported additional major page faults between its first
and last calls. These conditions limit conclusions about tail latency
and the size of the gains on other machines.

The [fixed plan and reproduction steps](recheck-plan.md) use the same
interleaved protocol and 5% decision rule described below. The
[follow-up observations](recheck.json.gz) include all 120 warm calls and
12 first calls. Each round records the verified common environment and
both native module hashes. All outputs passed the schema, sequence and
bitwise value checks. Every baseline worker
loaded the same native module as the five-case study. This run began on
2026-12-26 at 18:29:48 UTC on logical CPUs 6, 8, 14 and 16. It took
116.34 seconds. The candidate build took 9m 16s separately.
The new comparison does not include Chain, SCE05 or Short. The results
below for those cases describe `af023faf`. No samples were pooled across
runs.

## Original five-case comparison

The compiled three-output projection was the only case that met the
repository's improvement criterion. The candidate reduced its median CPU
time from 435 to 211 ms. Public `compute` took 11.43% longer at the median
and had an inconclusive paired result. The chain stopped falling back in
all six dispatch checks, but its P95 latency increased. These results
support separate decisions for the two changes.

The baseline is main `1d1e6d549a9b35a470e9bdc9c52f8e35a389e894`.
The measured implementation is `af023faf381550942a75c4e1c3dbae2ddeefc276`,
including P0 at `3e42cd54`. Commit `69e298bc` added the first report. Both
binaries include the same portable build settings. All times below cover
batch execution through Arrow output. There is no dynamic code generation
or streaming change in these commits.

### Warm wall time

Each row contains 20 observations per version. Negative changes mean
lower elapsed time. The ratio divides baseline P50 by candidate P50.
P95 uses linear interpolation and is descriptive at this sample size.

| Case        | P50 ms, base / PR | Change  | Base / PR | P95 ms, base / PR | Paired verdict          |
|-------------|-------------------|---------|-----------|-------------------|-------------------------|
| Chain 500k  | 6.104 / 2.280     | -62.65% | 2.68×     | 26.460 / 63.181   | Inconclusive            |
| Batch 10M   | 176.166 / 81.258  | -53.87% | 2.17×     | 939.663 / 106.434 | Improved                |
| Compute 10M | 106.799 / 119.004 | +11.43% | 0.90×     | 173.612 / 174.252 | Inconclusive            |
| SCE05 1M    | 57.204 / 33.263   | -41.85% | 1.72×     | 133.375 / 55.163  | No confirmed regression |
| Short 100k  | 0.462 / 0.458     | -0.82%  | 1.01×     | 1.446 / 0.510     | Inconclusive            |

| Case        | Base warm min–max ms | PR warm min–max ms |
|-------------|----------------------|--------------------|
| Chain 500k  | 4.425–39.738         | 1.792–104.338      |
| Batch 10M   | 106.941–2,623.749    | 66.310–107.626     |
| Compute 10M | 70.600–177.593       | 70.717–178.142     |
| SCE05 1M    | 28.444–193.014       | 22.090–76.677      |
| Short 100k  | 0.410–1.521          | 0.409–0.524        |

### Workloads and interpretation

- **Chain** uses one 500,000-row Arrow batch and three compiled expression
  stages that forward shared columns. P0 charges each stage by Arrow slice
  size. Large fixed-width slices can now stay on the fused path. Changes in
  parallelism also affect elapsed time. A 104 ms candidate observation and
  the wide first-round interval limit confidence in the timing gain.
- **Batch** reuses a compiled plan on ten million rows. The three expressions
  compute flow, typical and weighted values over four numeric columns.
  Both rounds favored the candidate. The shared machine had pronounced
  latency spikes, including a 2.62 s warm baseline observation. Treat the
  observed magnitude as host-specific.
- **Compute** uses the same rows and arithmetic. It rebuilds the declaration
  on every call and keeps one Python Runtime per worker. Warm calls can fork
  a cached stateless plan template. The default uses one partition.
  The compiled plans for Chain, Batch and SCE05 request four partitions
  and disable diagnostics. Comparing these cases cannot isolate planning
  cost. The two Compute rounds disagree on direction. A public API
  regression remains possible.
- **SCE05** returns sequence and all 20 expressions over one million rows.
  Four expressions qualified in the independent binding check. The second
  interval includes changes smaller than a 5% improvement.
- **Short** executes the existing 100,000-row `price * 2.0 + 1.0` projection
  from batch expression parity. It keeps the single-output evaluator. The
  intervals leave a possible slowdown unresolved.

These comparisons use the complete candidate against main. There is no
intermediate P0-only timing arm. No conclusion extends to the streaming
engine, checkpointing, AVX2, AVX-512 or a JIT backend.

### Paired decisions

| Case        | Round 1, median [low, high] % | Round 2, median [low, high] % |
|-------------|-------------------------------|-------------------------------|
| Chain 500k  | -58.5% [-76.3, +127.1]        | -59.0% [-64.9, -53.5]         |
| Batch 10M   | -65.3% [-86.8, -35.5]         | -55.4% [-85.0, -25.5]         |
| Compute 10M | +12.8% [-10.5, +25.9]         | -2.2% [-12.3, +7.4]           |
| SCE05 1M    | -55.3% [-65.7, -16.5]         | -20.5% [-49.8, -2.3]          |
| Short 100k  | -7.8% [-33.5, +7.9]           | -2.1% [-70.3, +11.7]          |

Each round computes `100 × (candidate / baseline − 1)` for each pair.
The [suite statistic](../../../../scripts/benchmark_suite/statistics.py)
uses the second and ninth ordered changes out of ten, giving 97.85% nominal
coverage for the median under its independent, common-median assumptions.
The median of changes need not equal the change in pooled medians.
Alternation alone cannot establish independence.

The [maintained rule](../../../../scripts/benchmark_suite/report.py)
requires both upper endpoints below −5% for improvement and both lower
endpoints above +5% for regression. Otherwise an upper endpoint above
+5% makes the result inconclusive. The remaining category is no confirmed
regression. No case was dropped, reweighted or combined into a suite score.

### CPU, memory and output

| Case        | CPU ms, base / PR | Peak MiB, base / PR | M rows/s, base / PR | Chunks |
|-------------|-------------------|---------------------|---------------------|--------|
| Chain 500k  | 9.96 / 3.85       | 220.0 / 218.2       | 81.92 / 219.34      | 62     |
| Batch 10M   | 434.69 / 210.56   | 1,001.0 / 1,001.8   | 56.76 / 123.06      | 1221   |
| Compute 10M | 106.80 / 119.00   | 1,002.4 / 1,002.2   | 93.63 / 84.03       | 1221   |
| SCE05 1M    | 140.95 / 73.39    | 576.0 / 578.6       | 17.48 / 30.06       | 123    |
| Short 100k  | 0.47 / 0.46       | 174.2 / 174.8       | 216.45 / 218.24     | 13     |

CPU is the warm median of process CPU milliseconds across threads for the
same call. Peak RSS is the highest worker process high-water mark across
the two rounds, including fixtures, references and validation. Throughput
uses row count divided by median wall time. Both versions returned the
same chunk counts for the first computed column. The RSS measurements do
not establish a physical memory saving from P0.

### First calls and host conditions

| Case        | Base first ms, R1 / R2 | PR first ms, R1 / R2 | Available GiB, start / end | Full stalls |
|-------------|------------------------|----------------------|----------------------------|-------------|
| Chain 500k  | 45.57 / 8.85           | 72.81 / 4.51         | 20.0 / 19.4                | 0.63%       |
| Batch 10M   | 5,102.64 / 683.67      | 625.26 / 319.36      | 19.4 / 17.8                | 5.12%       |
| Compute 10M | 1,304.27 / 667.30      | 457.39 / 1,414.23    | 17.8 / 22.0                | 0.82%       |
| SCE05 1M    | 52.06 / 57.35          | 65.54 / 44.84        | 22.0 / 22.1                | 0.00%       |
| Short 100k  | 0.44 / 0.52            | 0.57 / 0.46          | 22.1 / 22.0                | 0.00%       |

Each first call is timed separately after preparing the worker and fixture.
It includes the same API boundary as the warm calls. Two observations per
version cannot establish startup performance. Available memory is Linux
`MemAvailable` sampled around each whole case. Full stalls are the change in
the system-wide memory PSI `full total` counter divided by case duration.
This covers fixture construction, both rounds and teardown. Other builds
were running on this WSL2 host. Workers reported no increase in major page
faults between their first call and final warm sample, but CPU pinning does
not isolate memory traffic, frequency changes or scheduling noise.

### Correctness and execution paths

All 200 measured calls and 20 first calls passed their checks. The driver
checks row counts, column names and sequence order. Chain, Batch and Compute
also compare Arrow schema and Float64 bits with NumPy references. SCE05
checks types, nulls and values against the full SQL projection. Short uses
the batch parity validator. Both numerical tolerance checks use relative and
absolute tolerances of 1e-10. Validation is outside the call timer.

The [separate dispatch checks](dispatch.json) never use elapsed wall time
to estimate speedup. The three upstream operators each fed two expression
nodes with 500,000 rows under one and four target partitions. The checks
verified row identities, computed values and the ordered cases' output order.
The first stage's zero-duration marker and the two native plan strings
identify the fused path.

| Upstream result    | Main, 1 target | PR, 1 target | Main, 4 targets | PR, 4 targets |
|--------------------|----------------|--------------|-----------------|---------------|
| Bounded ORDER      | Retry, 1 lane  | Fused, 1     | Retry, 2 lanes  | Fused, 4      |
| OVER row number    | Retry, 1 lane  | Fused, 1     | Retry, 2 lanes  | Fused, 4      |
| Multi-key DISTINCT | Retry, 1 lane  | Fused, 1     | Retry, 2 lanes  | Fused, 4      |

The isolated binder and evaluator grouped all three arithmetic expressions
and SCE05 columns f03, f05, f14 and f20 on 8,192, 5,760 and 139 rows.
Seven rows stayed on the original path. This is formula coverage in a probe.
The timed binaries have no dispatch counters. A duplicate-output check
verified shared data buffers for both an 8,192-row chunk and a 153-row tail.
Small public API checks compared both builds bitwise for repeated Compute,
all SCE05 outputs and Short.

### Measurement record

The [fixed plan](plan.md) used one first call per worker and ten interleaved
pairs in each of two fresh-process rounds, alternating AB and BA. The run
started on 2026-12-26 at 17:50:56 UTC. The driver recorded 169.17 seconds
under a 600-second total budget. Builds were separate. Cargo reported
9m27s for main and 12m21s for the candidate with a warm dependency cache.

- The Intel Core i9-13900HX host ran x86-64 Linux under WSL2, with 32
  logical CPUs. The controller selected logical CPUs 0, 2, 4 and 10 on
  distinct physical cores after a one-second idle check.
- Both versions used Rust 1.95.0, release mode, LTO off, 16 codegen units,
  CPython 3.13.18, NumPy 2.5.2 and PyArrow 24.0.0. Each worker used four
  Tokio threads and one thread each for OMP, OpenBLAS and MKL.
- [Raw samples and provenance](samples.json.gz) include per-call times,
  warmups, hashes, package versions, host snapshots and paired decisions.
  The [driver](measure.py) uses the maintained `measure_case` and replaces
  the case factory only in a private worker copy. The [workloads](cases.py)
  contain the expressions, public entry points and numerical checks.

#### Earlier interrupted run

The [earlier samples](interrupted.json.gz) used the same native module
hashes and separate affinity. That run stopped 131.29 seconds in, during
Compute warmup, with 60-second memory PSI full pressure around 10.4%.
It completed only Chain and Batch. Chain medians were 5.63 and 2.32 ms.
Batch medians were 314.04 and 39.93 ms, with baseline samples ranging from
72.18 to 3,747.32 ms. None of those observations contributes to the tables
or verdicts above.

## Reproduction

The commands below reproduce the original five cases. For the three-case
follow-up, apply the [changes in the measurement plan](recheck-plan.md).
Use a clean checkout of this report on Linux x86-64 with Rust 1.95.0,
uv and Python 3.13. Each run needs its two measured commits available
locally and a fresh target directory. Builds and dependency installation
are outside the measurement budget.

```bash
set -euo pipefail
out="$PWD/target/native-expr-pr"
art=.codex/artifacts/analysis/native-expr-budget-fusion
mkdir -p "$out"
uv venv --python 3.13 "$out/venv"
export PYO3_PYTHON="$out/venv/bin/python"
uv pip sync --python "$PYO3_PYTHON" benchmarks/requirements.lock
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=8
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
for side in main candidate; do
    revision=1d1e6d549a9b35a470e9bdc9c52f8e35a389e894
    if [ "$side" = candidate ]; then
        revision=af023faf381550942a75c4e1c3dbae2ddeefc276
    fi
    export CARGO_TARGET_DIR="$out/cargo/$side"
    src="$out/source/$side"
    site="$out/sites/$side"
    mkdir -p "$src" "$site"
    git archive "$revision" | tar -x -C "$src"
    (cd "$src" && cargo build --locked --release -p calc-flow-python --lib)
    cp -a "$src/python/calc_flow" "$site/"
    cp "$CARGO_TARGET_DIR/release/libcalc_flow_python.so" "$site/calc_flow/_native.so"
done
if cmp -s "$out/sites/main/calc_flow/_native.so" "$out/sites/candidate/calc_flow/_native.so"; then
    echo "Expected different native modules for the two revisions" >&2
    exit 1
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$out/sites/main"
export JAX_PLATFORMS=cpu TOKIO_WORKER_THREADS=4 POLARS_MAX_THREADS=4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout --kill-after=8s 600s "$PYO3_PYTHON" "$art/measure.py"
```

The driver writes to `target/native-expr-pr/results`. To verify the checked-in
paired verdicts without rebuilding or timing anything, run the following
from the same checkout with the benchmark environment available.

```bash
PYTHONPATH="$PWD" "$PYO3_PYTHON" - <<'PY'
import gzip
import json
from scripts.benchmark_suite.report import comparison

root = ".codex/artifacts/analysis/native-expr-budget-fusion"
for name, count in (("samples", 5), ("recheck", 3)):
    with gzip.open(f"{root}/{name}.json.gz", "rt") as file:
        report = json.load(file)
    assert len(report["results"]) == count and report["remaining"] == 0
    for row in report["results"]:
        assert comparison(row) == row["result"]
        print(name, row["id"], row["result"]["verdict"])
PY
```
