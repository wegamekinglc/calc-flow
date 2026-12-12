# Finite MySQL connector benchmark

The [benchmark suite](../../../.github/workflows/benchmark-suite.yml) runs
this profile at 06:00 and 18:00 Asia/Shanghai on a Linux runner with an
isolated MySQL 8.4 service. The `benchmark-batch-mysql-*` artifact retains
raw timings, worker resource use, the SQL fixture, the expected rows, and
source and executable identities.

## Measurement plan

The single local case measures a newly registered batch source through the
production `BatchConnectorPlan::collect` API. A disposable InnoDB table
contains 16,384 rows with a nullable quantity and a wide unused string.
The query selects two fields and filters using a third. The observer queries
MySQL through its command-line client to derive the expected 1,024 rows.
It checks their values against the fixture formula, then verifies every
candidate result's exact schema and rows with PyArrow IPC. The comparison
normalizes row order by ID in the observer.

This is an absolute benchmark for the new finite path. One warmup precedes
ten measured processes. The external verified-drain timer starts at process
launch and ends after Arrow IPC readback. The worker also records time through
native collection, before IPC serialization. GNU time measures the worker's
CPU and peak RSS. The 600-second budget includes setup, warmup, verification,
worker startup, and cleanup. Build time is separate. This follows the external
verification boundary used in [PR #837](https://github.com/wegamekinglc/calc-flow/pull/837).

## Reproduce on Linux

Use a disposable MySQL 8.4 database and two distinct allowed CPU IDs. Point
`CALC_FLOW_MYSQL_BENCH_URL` at the database. The fixture uses a fresh
`calc_flow_mysql_finite_benchmark` table and drops it after the measurement.
Install the SQL client and observer packages from `benchmarks/requirements.lock`.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --no-default-features \
  --features mysql --example batch_mysql_benchmark
taskset -c 8 python -m benchmarks.connectors.batch_mysql.run \
  --binary target/release/examples/batch_mysql_benchmark \
  --output target/mysql-benchmark --cpus 4
```

## Optimized Rust result

The ten timed processes independently verified 10,240 rows on MySQL 8.4.13.
The complete local measurement took 1.75 seconds. It used Rust 1.95 in release
mode with LTO disabled and 16 codegen units, PyArrow 24.0.0, engine CPU 22,
and observer CPU 24.

| Median               | Native batch scan |
|----------------------|-------------------|
| Verified drain       | 32.38 ms          |
| Native collection    | 24.16 ms          |
| Verified rows/second | 31,628            |
| Worker CPU           | 0.01 s            |
| Worker peak RSS      | 66.27 MiB         |

The report identifies the measured checkout `4f5821f4` and its executable
hash. The retained MySQL text fixture keeps the original measured bytes and
SHA-256.

[Raw process samples and provenance](evidence/native-release.json) ·
[SQL fixture](evidence/fixture.mysql.txt) · [Independent SQL results](evidence/oracle.tsv)

## Snapshot lock-order measurement

The updated finite snapshot opens a read view after acquiring the table
metadata lock. The same absolute workload ran on checkout `8c051823` with one
warmup and ten fresh measured workers. It verified all 10,240 rows against
the original SQL fixture and oracle hashes. The complete local measurement
took 1.51 seconds on the same MySQL 8.4.13 service and CPU affinity.

| Median               | Updated batch scan |
|----------------------|--------------------|
| Verified drain       | 29.53 ms           |
| Native collection    | 21.81 ms           |
| Verified rows/second | 34,675             |
| Worker peak RSS      | 66.53 MiB          |

[Raw samples and exact executable provenance](evidence/native-release-metadata-lock.json)
