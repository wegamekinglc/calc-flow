# Ordinary PostgreSQL append benchmark

The benchmark keeps the single-row default and the opt-in grouped inserts in
the same optimized binary. It uses the process and visibility boundaries from
the finite connector profiles in [PR #837](https://github.com/wegamekinglc/calc-flow/pull/837).

## Reproduce

Start a disposable loopback PostgreSQL server with `synchronous_commit=on`
and `fsync=on`. The benchmark owner needs permission to create and drop a
table in that database. Use Rust 1.95, Python 3.13, GNU time, taskset and a
PostgreSQL client on Linux.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --no-default-features \
  --features postgresql --example postgres_append_benchmark
export CALC_FLOW_PG_BENCH_URL=postgresql://postgres@127.0.0.1:55443/postgres
taskset -c 8 python -m benchmarks.connectors.postgres_append.run \
  --binary target/release/examples/postgres_append_benchmark \
  --psql "$(command -v psql)" --cpus 4 --output target/postgres-append
```

Both profiles append 8,192 rows in eight writes with 1,024 rows each. The
grouped profile asks for 256 rows per statement. Each timed worker is an
independent process. The observer truncates the target before launch and
verifies each ID, text value and nullable quantity over a separate SQL
connection after the worker closes. Verified drain spans worker startup
through that readback. The worker separately reports first commit and
final commit times measured from the first write. CPU and peak RSS cover
the worker process. The shared server and external observer are outside
those resource measurements.

The protocol reserves ten minutes across setup, one warmup per profile,
two rounds of ten alternating AB/BA pairs, checking and cleanup. Builds
are timed separately. Results record fixture and binary hashes, server
version, receipt clocks, per-pair drain times and intervals, and raw logs.
The [scheduled workflow](../../../.github/workflows/benchmark-suite.yml)
runs the profile beside the existing suite with a dedicated PostgreSQL 16
service and retains its JSON, CSV and logs for 30 days.

## Local release result

A loopback PostgreSQL 18.7 server verified all 327,680 timed rows across 20
pairs. The server used SQL_ASCII, logical WAL, synchronous commits and fsync.
The native worker ran on CPU 24, PostgreSQL on CPUs 26–27, and the observer
on CPU 28. The cold release build took 12m46s. Fixture setup, measurements,
verification and cleanup took 169.19s.

| Median                    | Single-row default | 256 rows per statement |
|---------------------------|--------------------|------------------------|
| First commit              | 962.45 ms          | 13.79 ms               |
| Through last commit       | 7.340 s            | 0.106 s                |
| Externally verified drain | 7.410 s            | 0.178 s                |
| Verified rows per second  | 1,106              | 46,021                 |

The two paired drain measurements had median changes of −97.47% and −97.97%.
Their order-statistic intervals were [−98.42%, −89.33%] and
[−98.31%, −97.54%]. The comparison includes both grouping and reuse of a
prepared statement within a write.

The reviewed implementation repeated the same fixed protocol after static
analysis changes. The warm release build took 18.75 s and the full measurement
took 135.59 s. Median verified drain was 6.277 s versus 0.131 s, with 1,305
versus 62,422 verified rows per second. Paired median drain changes were
−98.03% and −97.16%, with intervals [−98.22%, −97.26%] and
[−97.70%, −94.46%]. All 327,680 rows matched the same external oracle.
[Raw reviewed samples](evidence/postgresql-18.7-reviewed.json)

The PostgreSQL integration test counted statement triggers across Arrow
record batches. It verified that a rejected later statement rolls back every
row in its write and that the previous and subsequent writes remain visible.
See the [raw local measurements](evidence/postgresql-18.7.json).
