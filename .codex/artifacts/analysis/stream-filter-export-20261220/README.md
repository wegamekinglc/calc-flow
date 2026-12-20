# Stream filter selection and Arrow export on 2026-12-20

The final implementation reduces temporary allocations and the number
of references held during export. **End-to-end timing is inconclusive.**
The shuffled filter's p95 went from 2.630 to 2.355 ms, while its median
went from 1.422 to 1.473 ms. The price filter moved in the opposite
direction. No final case met the paired regression or improvement rule.

A is the main revision `d5c15a53`. The [prototype B](experiment/README.md)
at `4a137cc3` failed the integrated shuffled test. C at `66558d45`
replaces two array maps with explicit loads using the same four indices.
A and C are paired in the following tables. The [prototype results](experiment/stats.json)
and [raw samples](experiment/samples.jsonl.gz) are separate.

## Processing latency

| Filter      | Side | p50 ms | p95 ms | M rows/s | Rows out  | Chunks |
|-------------|------|--------|--------|----------|-----------|--------|
| 10M stream  | A    | 24.303 | 55.709 | 411.5    | 2,500,000 | 40     |
| 10M stream  | C    | 25.651 | 63.064 | 389.8    | 2,500,000 | 40     |
| 10M Polars  | Ref  | 8.638  | 10.431 | 1157.7   | 2,500,000 | 255    |
| 1M shuffled | A    | 1.422  | 2.630  | 703.4    | 250,000   | 4      |
| 1M shuffled | C    | 1.473  | 2.355  | 679.0    | 250,000   | 4      |
| 1M price    | A    | 1.895  | 2.470  | 527.8    | 250,982   | 4      |
| 1M price    | C    | 1.845  | 2.699  | 542.1    | 250,982   | 4      |

Throughput is millions of input rows per second from the median. A and
C use identical input layouts. The [stream benchmark](../../../../benchmarks/engine_stream.py)
times a ready job through ten ordered 1M-row writes and Arrow concatenation.
The query selects `sequence, price AS value` for `sequence % 4 = 0`.
The [Polars adapter](../../../../benchmarks/engine_comparison.py) collects
a prepared lazy plan with the streaming engine and converts to Arrow.
The suite uses 64K-row input chunks for Polars. Both return 40,000,000
bytes of logical output. The Polars adapter has no managed job or
per-message callback.

### Why the 10M number is hard to compare

| Round | A median ms | C median ms | Polars median ms |
|-------|-------------|-------------|------------------|
| 1     | 11.977      | 13.034      | 8.808            |
| 2     | 51.736      | 50.986      | 8.587            |

Both Calc Flow processes took about four times as long in the second
round as in the first. The paired driver reversed case order, so the
second stream run was the last case. The minimum available memory for
the stream case went from over 25 GiB to about 19 GiB. Other compiler
processes were active immediately after the run. This does not prove
the cause. The two Polars rounds ran consecutively between the stream
rounds. The pooled 2.97× C to Polars median ratio is a description of
these observations only. The timing shift and different service
boundaries prevent a reliable estimate of the engine gap. All observations
are retained. This run cannot establish that the gap narrowed.

### First delivery and full job

Each 10M sample starts a new managed job. Start runs from entry to source
readiness. First ends at the first completed sink write. Ready to first
starts at source readiness. Complete includes planning, checkpoint storage
setup, EOF and shutdown. Units are milliseconds. Columns show independent
medians except the final p95.

| Side | Start  | First  | Ready to first | Complete p50 | Complete p95 |
|------|--------|--------|----------------|--------------|--------------|
| A    | 54.396 | 61.437 | 4.928          | 119.421      | 164.313      |
| C    | 48.929 | 54.342 | 5.238          | 109.779      | 169.758      |

### Repeated messages

A running job receives the next input only after the previous output
has been checked and released. Shuffled permutes the sequence values with
seed 20261219. Price uses `price < 112.0` on the same shape. The last
column includes the preceding export time. Each column is a separate
median. Timing begins before push and ends when the caller gets the table.

| Filter      | Side | To sink µs | Export µs | Sink to caller µs |
|-------------|------|------------|-----------|-------------------|
| 1M shuffled | A    | 1308.50    | 63.67     | 116.11            |
| 1M shuffled | C    | 1347.32    | 66.71     | 122.86            |
| 1M price    | A    | 1761.86    | 61.73     | 114.04            |
| 1M price    | C    | 1741.11    | 61.45     | 115.67            |

Arrow export p95 went from 81.52 to 81.41 µs for shuffled inputs and
from 78.90 to 84.42 µs for price. The median paired intervals for
export were [−8.9%, +16.8%] and [−12.1%, +10.5%] on shuffled inputs,
[−15.4%, +15.5%] and [−13.7%, +26.3%] on price. These data cannot
establish a change in export latency.

## Memory

All values are MiB. Before and Released are median process RSS before
the sample and after output verification and release. Anon released
is the anonymous part of Released. The Linux peak counter resets
before each sample and is read before correctness checks. It includes
the process, resident code, fixture and allocations still resident from
earlier calls. It spans the complete call for 10M streams.

| Filter      | Side | Before | Peak p50 | Peak p95 | Max peak | Released | Anon released |
|-------------|------|--------|----------|----------|----------|----------|---------------|
| 10M stream  | A    | 748.75 | 756.56   | 814.25   | 817.82   | 756.56   | 626.00        |
| 10M stream  | C    | 745.98 | 746.17   | 750.97   | 750.98   | 746.17   | 607.95        |
| 10M Polars  | Ref  | 820.71 | 821.71   | 826.54   | 884.03   | 821.00   | 733.36        |
| 1M shuffled | A    | 235.45 | 235.46   | 235.48   | 235.48   | 235.46   | 105.81        |
| 1M shuffled | C    | 243.44 | 243.44   | 243.51   | 243.51   | 243.44   | 105.83        |
| 1M price    | A    | 236.01 | 236.04   | 236.36   | 236.39   | 236.04   | 112.53        |
| 1M price    | C    | 243.75 | 243.75   | 243.83   | 243.84   | 243.75   | 112.84        |

The 10M median peak fell 10.39 MiB relative to A and was 75.54 MiB
below the Polars process. The two A to C rounds moved in opposite
directions. Fixture creation itself had already reached about 793–796 MiB
before the stream counters were reset.

The 1M shuffled and price peak medians increased 7.98 and 7.71 MiB.
At output, median file-backed RSS changed from 129.64 to 137.62 MiB
and from 123.52 to 130.90 MiB respectively. Most of the difference was
present before push. Anonymous RSS after release rose by 0.02 and
0.31 MiB. The process measurements do not identify which mapped files
are responsible. Less allocation work during handoff does not guarantee
lower process RSS.

## Paired changes in C

The table shows pooled median changes and the two within-round paired
intervals. Negative changes favor C. The maintained rule requires both
lower bounds above +5% for a regression and both upper bounds below −5%
for an improvement. Inconclusive comparisons cannot establish equivalence.
Successive RSS observations in a process can be correlated. Treat those
intervals and all p95 changes as descriptive.

| Filter          | Metric | p50 change | Round 1 %      | Round 2 %       | Verdict                 |
|-----------------|--------|------------|----------------|-----------------|-------------------------|
| 10M stream      | ms     | +5.5%      | [-11.8, +48.8] | [-18.3, +10.9]  | inconclusive            |
| 10M stream      | MiB    | -1.4%      | [+1.6, +2.7]   | [-7.9, -6.2]    | no-confirmed-regression |
| 10M start       | ms     | -10.1%     | [-24.8, +18.0] | [-15.7, +15.6]  | inconclusive            |
| 10M first       | ms     | -11.5%     | [-24.1, +21.6] | [-9.7, +21.6]   | inconclusive            |
| 10M ready_first | ms     | +6.3%      | [-36.6, +10.1] | [-40.9, +107.3] | inconclusive            |
| 10M call        | ms     | -8.1%      | [-15.8, +7.7]  | [-9.6, +11.1]   | inconclusive            |
| 1M shuffled     | ms     | +3.6%      | [-6.5, +33.2]  | [-13.5, +9.1]   | inconclusive            |
| 1M shuffled     | MiB    | +3.4%      | [+3.4, +3.4]   | [+3.4, +3.4]    | no-confirmed-regression |
| 1M price        | ms     | -2.6%      | [-9.4, +11.2]  | [-5.4, +20.7]   | inconclusive            |
| 1M price        | MiB    | +3.3%      | [+3.4, +3.4]   | [+3.1, +3.1]    | no-confirmed-regression |

## Why the first version was rejected

The [selection loop](../../../../crates/calc-flow/src/datafusion_template/compiled/selection.rs)
feeds both filtered columns. In B the standalone binary had no calls to
`try_map` inside the masked filter. In the portable Python extension,
`gather_scattered` called `try_map` twice per group. Each helper called
a separate element iterator four times. The 1M shuffled case regressed
20.1% before the results reached the caller. Its time to sink entry
regressed 25.0%. B was rejected despite the isolated improvement.

C reads both columns using the four decoded positions directly.
Disassembly confirmed the two map calls were absent in the release
extension. The shuffled case no longer met the regression criterion.
There was no separate isolated trial of C. The 10.2% worker result
below applies only to the isolated prototype. The case for C rests
on the verified allocation and ownership changes, the simpler grouped
loads and the absence of a confirmed integrated regression.

## Isolated worker block in the prototype

A and B each select 62,512 rows out of 250,048 shuffled identifiers.
Both columns use the same 64-bit selection word. A extracts a bit and
pushes each value individually. B extracts four set-bit positions at
a time and appends four values to each column. It uses the original
loop for the remaining zero to three matches. Contiguous runs and
regularly spaced selections retain their existing paths. The code
keeps original 64-bit values, including floating-point bit patterns,
and uses no extra heap index array.

| Worker metric   | A          | B            |
|-----------------|------------|--------------|
| Median          | 193.54 µs  | 173.73 µs    |
| p95             | 220.05 µs  | 213.51 µs    |
| Maximum         | 311.69 µs  | 2,580.50 µs  |

The median fell 10.2%. Paired intervals were [−12.24%, −9.12%] and
[−9.63%, −8.39%]. Both clear the 5% margin. The maximum on B was
2.58 ms. No observation was removed. The experiment covers one worker
with warm input, output recycling and no dispatch or Python conversion.
It cannot establish an improvement in job tail latency.

## Python delivery

The [binding](../../../../crates/calc-flow-python/src/batch.rs) gives
the Arrow stream its own shared handle to the immutable table. The
reader clones a record only when Arrow asks for it, with no up-front
list of records. It releases the Python wrapper's lock before calling
Arrow. Both versions share the underlying values. A partially consumed
reader can keep the original table alive until the reader is released.

The focused Rust tests observed the following changes.

- Reading the row count and exporting a four-chunk table requested two
  full envelope clones on A and zero on B.
- Reader creation added four references to a shared test column on A.
  On B it added none. Reading the first record added one, even after
  clearing the Python wrapper. Dropping the record released it.
- Checking whether a table needs a new Python owner at handoff and
  tracing its Python root allocated four times on A and zero times on
  B. Both checks now skip array-specific error construction for tables.
  The counter covers these two operations on the Rust calling thread.
  Exporting a PyArrow table still requires allocations.

## Sample counts and resources

Each integrated comparison contains two rounds with 460 measured
outputs and 14 warmups, all checked in order against Arrow references.
The final run had at least 18.69 GiB available in the recorded snapshots.
The isolated trial, B comparison and C comparison took 0.49, 33.06 and
48.18 seconds including startup and validation. The integrated builds
took 4m14s and 4m08s respectively. The baseline was reused.

## Reproduction

Follow the [plan](plan.md) using the locked packages, Python 3.13.18,
NumPy 2.5.5, PyArrow 24.0.0 and Polars 2.2.0. The host was a shared
Core i9-13900HX under WSL2 with glibc 2.43. Use the same 4 logical CPUs
for both sides. Build each checkout with Rust 1.95.0.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --locked --release -p calc-flow-python -p calc-flow \
  --lib --features calc-flow/benchmark-internals
```

In the report checkout stage each revision's `python/calc_flow` package
and its `target/release/libcalc_flow_python.so` as `calc_flow/_native.so`
under `target/filter-export/results/base` and
`target/filter-export/results/candidate` respectively. Use a Python
environment with the locked benchmark dependencies. The following runs
the [paired driver](../stream-filter-delivery-20261220/compare.py) with
the case list and destination adjusted in a temporary copy.

```bash
set -eu
study=.codex/artifacts/analysis/stream-filter-export-20261220
previous=.codex/artifacts/analysis/stream-filter-delivery-20261220
work=$PWD/target/filter-export
mkdir -p "$work/study/export"
ln -s "$PWD/.codex/artifacts/analysis/stream-filter-20261219" \
  "$work/study/stream-filter-20261219"
sed -e 's/filter-next/filter-export/' -e 's/"stream", "sql",/"stream",/' \
  "$previous/compare.py" > "$work/study/export/compare.py"
export TOKIO_WORKER_THREADS=4 POLARS_MAX_THREADS=4 RAYON_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$work/results/base:$PWD"
timeout -k 5s 395s taskset -c 20,22,24,26 python "$work/study/export/compare.py"
```

The [raw observations](samples.jsonl.gz) start with a machine and build
record. Subsequent lines hold one case and round, including warmup at
index zero. Procfs fields use KiB. The [summary](stats.json) contains
the pooled median, candidate p95 and both paired intervals for latency
and peak RSS. Apply the [same comparison function](../../../../scripts/benchmark_suite/report.py)
to the `arrow_us` and `call_ms` series for export and full-call figures.

The standalone [worker driver](block.rs) takes two source snapshots and
the common buffer module. Run from the report checkout, using the Rust
dependencies from the release build. If multiple versions of a library
exist, select the artifact linked by the release build. Apply the same
resource limits in the plan before starting each round.

```bash
mkdir -p "$work/kernel"
src=crates/calc-flow/src
sel=$src/datafusion_template/compiled/selection.rs
git show "d5c15a53:$sel" > "$work/kernel/before.rs"
git show "cd40de48:$sel" > "$work/kernel/after.rs"
git show "cd40de48:$src/runtime/streaming/morsel_pool/buffers.rs" \
  > "$work/kernel/buffers.rs"
cp "$study/block.rs" "$work/kernel/"
deps=target/release/deps
rustc --edition=2024 -O --crate-name filter_block -L "dependency=$deps" \
  --extern datafusion="$(ls "$deps"/libdatafusion-*.rlib)" \
  --extern parking_lot="$(ls "$deps"/libparking_lot-*.rlib | head -1)" \
  --extern tokio_util="$(ls "$deps"/libtokio_util-*.rlib)" \
  "$work/kernel/block.rs" -o "$work/kernel/block"
for round in 0 1; do
  timeout -k 2s 25s taskset -c 20 "$work/kernel/block" "$round"
done
```

[Block samples](block.txt) are space-separated, in order of execution.
Columns are label, zero-based round, index, side (0 for A and 1 for B)
and nanoseconds. Omit index zero and convert to microseconds for the
[block statistics](block.json). The two sides share one process per
round. Its high-water marks were 14,372 and 14,328 KiB.
