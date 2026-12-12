# Native finite PostgreSQL snapshot benchmark

The benchmark exercises a fresh Rust batch project against a disposable local
PostgreSQL table with 4,096 deterministic ordered input keys, nullable
quantities and a wide unselected text column. The declaration selects IDs and
quantities via the finite PostgreSQL source. An independent `psql` connection
reads the same ordered projection and verifies every cell against the published
worker output, including nulls.

This profile measures the new finite entry point using a single optimized
candidate build. Each of ten fresh worker processes is measured from launch
through independent readback. The worker also reports runtime collection,
batch count, and result rows. GNU time records the worker CPU and peak RSS.
Fixture setup, one warmup, sample acquisition, verification, and cleanup share
a ten-minute budget. The optimized build is timed separately. The result
records binary, fixture and source hashes plus PostgreSQL and Rust versions.

## Reproduce

Start a disposable loopback PostgreSQL service with permission to create and
drop a benchmark table. Pin the worker and observer to separate CPUs.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --no-default-features \
  --features postgresql --example postgres_batch_benchmark
export CALC_FLOW_PG_BENCH_URL=postgresql://postgres@127.0.0.1:55443/postgres
taskset -c 15 python -m benchmarks.connectors.postgres_batch.run \
  --binary target/release/examples/postgres_batch_benchmark \
  --psql "$(command -v psql)" --cpus 14 --output target/postgres-batch
```

The Complete benchmark suite runs the profile at 06:00 and 18:00
Asia/Shanghai on a PostgreSQL 16 service. It retains the report and worker
logs for 30 days.

## Local result

The optimized Rust worker ran on CPU 14, the observer on CPU 15 and
PostgreSQL 18.7 on CPUs 24–25. The build took 20.10 s with warm dependencies.
Ten fresh workers each returned 2,048 independently verified rows, including
null quantities. Median first visibility was **21.33 ms**, median verified
drain was **22.94 ms**, and median time spent compiling and collecting the
batch project was **16.97 ms**. Median worker peak RSS was 64.19 MiB.
These are absolute measurements of the new entry point.

[Raw samples and artifact identities](evidence/postgresql-18.7-release.json)
