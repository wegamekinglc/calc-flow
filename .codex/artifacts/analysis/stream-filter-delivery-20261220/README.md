# Streaming filter delivery on 2026-12-20

The 10M-row stream produced 2.5M rows in **12.594 ms** at the median,
down from **16.940 ms**. Polars took **10.734 ms**. The observed ratio
to Polars fell from 1.58× to 1.17×. Timing intervals are wide enough
that this run cannot establish a reliable speedup. Median per-call peak
RSS fell **134.68 MiB** to **742.22 MiB**, 83.60 MiB below the Polars
process. The largest difference appears when fresh jobs keep all outputs.
A long-running job that releases each result showed little change in
anonymous RSS and a small increase in total RSS.

## Measured costs

A is main at `1bc2be02`. B is `0a0c7632`. Both use the same SQL,
`SELECT sequence, price AS value FROM input WHERE sequence % 4 = 0`,
except for the separately identified price control. The shuffled case
permutes only the sequence column with seed 20261219. The price control
uses the expression API and `price < 112.0`. Throughput is in millions
of input rows per second, calculated from the median.

| Filter      | Side | p50 ms | p95 ms | M rows/s | Rows out  | Chunks |
|-------------|------|--------|--------|----------|-----------|--------|
| 10M stream  | A    | 16.940 | 19.658 | 590.3    | 2,500,000 | 40     |
| 10M stream  | B    | 12.594 | 16.933 | 794.0    | 2,500,000 | 40     |
| 10M Polars  | Ref  | 10.734 | 14.624 | 931.6    | 2,500,000 | 255    |
| 1M ordered  | A    | 1.582  | 3.073  | 632.0    | 250,000   | 4      |
| 1M ordered  | B    | 1.526  | 2.875  | 655.3    | 250,000   | 4      |
| 1M shuffled | A    | 1.725  | 3.093  | 579.6    | 250,000   | 4      |
| 1M shuffled | B    | 1.720  | 4.144  | 581.5    | 250,000   | 4      |
| 1M price    | A    | 2.250  | 3.253  | 444.4    | 250,982   | 4      |
| 1M price    | B    | 2.199  | 3.957  | 454.7    | 250,982   | 4      |

The [Calc Flow timer](../../../../benchmarks/engine_stream.py) starts
after sources are ready and ends after ten ordered sink writes and
Arrow concatenation. Each job receives ten 1M-row messages. Input buffers
were shared with the original table in both revisions. Four worker
blocks per input give 40 output chunks. The operator still delivers
one logical message for each input.

The [Polars 2.2.0 adapter](../../../../benchmarks/engine_comparison.py)
collects a prepared lazy plan with the streaming engine and converts
the result to Arrow. It uses the suite's 64K-row input chunking. It
does not start a managed job or deliver ten callbacks. The external
ratio compares these two service boundaries. It cannot isolate the
relative cost of the filter kernels. Both process 320,000,000 bytes of
logical input and return 40,000,000 bytes of values in the 10M case.

### Startup and delivery

Each 10M stream call creates a job. Start measures entry to source
readiness. First measures entry to the first completed sink write.
Complete includes planning, checkpoint storage setup, processing, EOF
and shutdown. All values are milliseconds and are separate medians
unless marked p95.

| Side | Start  | First  | Ready to first | Complete p50 | Complete p95 |
|------|--------|--------|----------------|--------------|--------------|
| A    | 29.664 | 32.711 | 3.203          | 58.453       | 81.305       |
| B    | 29.511 | 32.411 | 2.923          | 57.135       | 82.219       |

For 1M inputs, each round keeps one managed job open and releases each
table after checking it. Measurements run from a single push through
receipt. The last column includes the preceding Arrow export time.
The sink boundary also includes scheduling and callback overhead.

| Filter      | Side | To sink µs | Export µs | Sink to caller µs |
|-------------|------|------------|-----------|-------------------|
| 1M ordered  | A    | 1429.90    | 75.88     | 138.53            |
| 1M ordered  | B    | 1366.87    | 71.27     | 135.30            |
| 1M shuffled | A    | 1585.57    | 75.62     | 138.98            |
| 1M shuffled | B    | 1584.26    | 71.79     | 136.81            |
| 1M price    | A    | 2110.23    | 78.19     | 144.39            |
| 1M price    | B    | 2044.36    | 70.95     | 134.28            |

The median gap to Polars in the 10M processing interval was 1.86 ms.
The 1M ordered case spent about 135 µs per delivery between entering the
sink and receipt. The two workloads use different sinks, so multiplying
this figure by ten cannot attribute the gap. A next experiment could
separate native processing from per-message Python delivery while
keeping ordering and backpressure fixed. For short jobs, startup and
shutdown also deserve attention.

## Memory

All values below are MiB. Before and Released are median process RSS
immediately before a sample and after checking and dropping its output.
Anon released is the anonymous component of Released. Linux VmHWM resets
before each sample. Peak includes the process, fixture, resident code and
allocations still resident from earlier calls. It excludes earlier peaks
from fixture construction and the current correctness check. For stream
jobs it spans the complete call, including startup and shutdown.

| Filter      | Side | Before | Peak p50 | Peak p95 | Max peak | Released | Anon released |
|-------------|------|--------|----------|----------|----------|----------|---------------|
| 10M stream  | A    | 838.59 | 876.90   | 907.10   | 908.09   | 876.90   | 744.04        |
| 10M stream  | B    | 740.26 | 742.22   | 769.37   | 769.38   | 742.22   | 604.06        |
| 10M Polars  | Ref  | 823.33 | 825.82   | 832.40   | 833.20   | 824.22   | 737.39        |
| 1M ordered  | A    | 243.01 | 243.02   | 243.06   | 243.06   | 243.02   | 112.68        |
| 1M ordered  | B    | 248.48 | 248.51   | 248.60   | 248.61   | 248.51   | 112.81        |
| 1M shuffled | A    | 237.37 | 237.44   | 237.79   | 237.79   | 237.44   | 105.35        |
| 1M shuffled | B    | 243.33 | 243.33   | 243.36   | 243.38   | 243.33   | 105.77        |
| 1M price    | A    | 238.46 | 238.47   | 238.52   | 238.58   | 238.47   | 112.69        |
| 1M price    | B    | 243.91 | 243.91   | 243.98   | 243.98   | 243.91   | 112.88        |

The first measured stream job after warmup actually peaked higher on B
in both rounds, at 726.32 and 718.16 MiB against 704.37 and 704.30 MiB.
By the tenth call A reached 908.09 and 907.05 MiB. B reached 769.38 and
742.27 MiB. The difference reflects accumulation across calls. It is
not a 135 MiB saving on the first call. Fixture construction itself had
already reached about 793 MiB on both Calc Flow versions before the
counter reset. Different reference imports and fixture layouts also
affect process totals.

The 1M controls show a 2.3–2.5% increase in median peak RSS. Median
file-backed RSS at output increased by 5.36, 5.45 and 5.24 MiB for
ordered, shuffled and price respectively. Most of this difference was
already present at source readiness. Anonymous RSS after release rose
by 0.13, 0.42 and 0.19 MiB. These snapshots cannot identify which
mapped files account for the increase. The shuffled and price p95
latencies also rose by 1.05 and 0.70 ms. The data do not resolve
whether these tail changes persist.

## Why change where allocations happen?

The [probe](diagnose.py) started a new managed job in each call on A.
From before the first measured job to after the tenth, glibc reported
an increase in free allocator space from 45.40 to 260.85 MiB.
Anonymous RSS rose from 632.28 to 849.06 MiB. Releasing the tenth
result took in-use space from 51.01 back to 12.78 MiB. No collector
sink remained alive. The mapped allocation total stayed at 268.34 MiB.

A forced Python collection changed anonymous RSS by 0.03 MiB. A subsequent
glibc trim released 39.18 MiB of resident pages. Both operations occurred
only in the diagnostic after sampling. These [observations](memory.jsonl)
point to freed pages remaining resident. They do not identify which
arena owned each page or prove that all other allocations were released.

In A, a worker that cannot recycle a vector allocates a new one. A fresh
job uses fresh worker threads. Keeping all outputs means the job cannot
recycle any of their vectors. B lets the submitting task allocate capacity
before handing off the work. This gives the runtime's longer-lived threads
a chance to reuse allocation space between jobs. No allocation is shared
between jobs by Calc Flow. The native allocator, runtime thread scheduling
and consumer lifetime can all affect RSS.

[Admission](../../../../crates/calc-flow/src/datafusion_template/compiled/parallel.rs)
reads the first 64 masked values without a temporary record or bitmap.
[Selection](../../../../crates/calc-flow/src/datafusion_template/compiled/selection.rs)
samples the end of the record for a compatible pattern. A reservation
requires an empty job cache, one admitted group, and room for that group
plus the existing 4 MiB idle allowance. The [cache](../../../../crates/calc-flow/src/runtime/streaming/morsel_pool/buffers.rs)
accepts up to eight vectors of 128–512 KiB each. Workers always check
all rows. A wrong prediction can leave up to 4 MiB of unused capacity
until reuse, replacement or job close. The capacity limit does not bound
the resident size of the entire process or the memory held by a caller.

## Uncertainty and controls

There were two independent process rounds per case, 660 measured calls
or messages and 18 warmups. The table gives pooled median changes and
the suite's intervals for within-round paired percentage differences.
Negative changes favor B. A confirmed improvement needs both upper
bounds below −5%. A confirmed regression needs both lower bounds
above +5%. The same calculation is shown for RSS. Inconclusive timing
does not establish a gain, equivalence or a regression.

| Filter          | Metric | p50 change | Round 1 %       | Round 2 %      | Verdict                 |
|-----------------|--------|------------|-----------------|----------------|-------------------------|
| 10M stream      | ms     | -25.7%     | [-36.6, +40.2]  | [-36.6, +13.7] | inconclusive            |
| 10M stream      | MiB    | -15.4%     | [-15.0, -2.1]   | [-18.0, -2.7]  | no-confirmed-regression |
| 10M start       | ms     | -0.5%      | [-30.5, +144.2] | [-33.2, +32.6] | inconclusive            |
| 10M first       | ms     | -0.9%      | [-30.3, +118.0] | [-27.1, +21.9] | inconclusive            |
| 10M ready_first | ms     | -8.7%      | [-28.5, +26.5]  | [-46.4, +22.9] | inconclusive            |
| 10M call        | ms     | -2.3%      | [-21.8, +43.7]  | [-22.3, +10.6] | inconclusive            |
| 1M ordered      | ms     | -3.5%      | [-14.1, +8.0]   | [-22.5, +3.6]  | inconclusive            |
| 1M ordered      | MiB    | +2.3%      | [+2.3, +2.3]    | [+2.2, +2.2]   | no-confirmed-regression |
| 1M shuffled     | ms     | -0.3%      | [-11.3, +14.3]  | [-15.8, +9.2]  | inconclusive            |
| 1M shuffled     | MiB    | +2.5%      | [+2.6, +2.6]    | [+2.3, +2.3]   | no-confirmed-regression |
| 1M price        | ms     | -2.3%      | [-8.4, +21.6]   | [-18.0, +10.5] | inconclusive            |
| 1M price        | MiB    | +2.3%      | [+2.2, +2.3]    | [+2.3, +2.3]   | no-confirmed-regression |

The 10M median of paired time differences was −18.7% in each round.
Individual calls varied enough for both intervals to include slowdowns.
Both memory intervals stayed below zero, but neither cleared the full
5% improvement margin. No case met the confirmed regression rule.

The shared host was an Intel Core i9-13900HX running Linux under WSL2
with glibc 2.43, Python 3.13.18, NumPy 2.5.5 and PyArrow 24.0.0.
The run used four pinned logical CPUs and four engine threads. At
least 19.8 GiB was available in the recorded measurement snapshots.
Other work on the host could affect timing. The allocation probe took
24.54 seconds and the paired run took 50.51 seconds including startup
and cleanup. The builds took 8m27s and 8m31s separately.

## Reproduction

Use the [fixed plan](plan.md), the workspace lockfiles and the same Linux
CPU affinity. Build the two revisions in separate checkouts with
`CARGO_PROFILE_RELEASE_LTO=off`, `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`
and a common Python interpreter. Run the following in each checkout.

```bash
cargo build --locked --release -p calc-flow-python -p calc-flow --lib \
  --features calc-flow/benchmark-internals
```

Stage each revision's `python/calc_flow` and its
`target/release/libcalc_flow_python.so` as `calc_flow/_native.so` under
`target/filter-next/results/base` and `target/filter-next/results/candidate`
respectively in the report checkout. Use the locked benchmark dependencies.
The probe additionally needs glibc with `mallinfo2` and `malloc_trim`.
Run from the checkout root with a Python that has no other Calc Flow
installation ahead of the staged package.

```bash
study=.codex/artifacts/analysis/stream-filter-delivery-20261220
previous=.codex/artifacts/analysis/stream-filter-20261219/final
export TOKIO_WORKER_THREADS=4 POLARS_MAX_THREADS=4 RAYON_NUM_THREADS=4
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/target/filter-next/results/base:$PWD:$PWD/$previous"
timeout -k 5s 85s taskset -c 20,22,24,26 python "$study/diagnose.py" \
  > target/filter-next/memory.jsonl
timeout -k 5s 475s taskset -c 20,22,24,26 python "$study/compare.py"
```

[compare.py](compare.py) launches the [existing driver](../stream-filter-20261219/final/measure.py)
with the aligned input layout on both sides. It keeps binary verification,
sampling, validation and the [paired rule](../../../../scripts/benchmark_suite/report.py).
The driver writes [statistics](stats.json) and [raw observations](samples.jsonl.gz)
under `target/filter-next/results`. The first line of the compressed JSONL
contains host and build provenance. Each remaining line records one case
and round. Index zero is warmup. Memory snapshots from procfs use KiB.
