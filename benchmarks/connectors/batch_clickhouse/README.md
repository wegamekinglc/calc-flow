# Native finite ClickHouse collection

The observer loads 16,384 ordinary ClickHouse rows with a unique composite
cursor, nullable quantity, and a 128-byte payload. A native batch project
opens a finite ClickHouse source, filters and projects the rows, collects
Arrow batches, and emits one Arrow IPC file. The observer checks the exact
schema and all 1,024 ordered output rows against an independent ClickHouse
query and the deterministic fixture formula.

The Linux profile applies the local measurement boundary from
[PR #837](https://github.com/wegamekinglc/calc-flow/pull/837). Its one
absolute case uses one warmup and ten new worker processes, each pinned
to one engine CPU. The observer uses a separate CPU. Fixture setup,
preflight, warmup, checks, and cleanup share a fixed ten-minute budget.
The optimized binary build is separate. The report records worker CPU,
peak RSS, worker exit, verified drain, and source,
fixture, independent query result, and executable hashes.

The observer starts both elapsed timers just before launching the worker.
`worker_exit_seconds` includes writing the Arrow file, printing the receipt
and exiting. `verified_drain_seconds` also includes reading the receipt and
matching all Arrow rows to the oracle. The archived observations below use
the former key `first_visible_seconds` for the same worker exit measurement.

## Reproduce

Start a disposable ClickHouse server listening on loopback. The benchmark
creates a unique in-memory table and drops it after collection. Use fixed,
disjoint CPUs available to the engine and observer.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --features clickhouse \
  --example batch_clickhouse_benchmark
taskset -c 22 python -m benchmarks.connectors.batch_clickhouse.run \
  --binary target/release/examples/batch_clickhouse_benchmark \
  --service-port 38138 --engine-cpu 16 --output target/clickhouse-batch-results
```

The [scheduled suite](../../../.github/workflows/benchmark-suite.yml)
collects this profile at 06:00 and 18:00 Asia/Shanghai. It retains the raw
observations and per-invocation logs for 30 days.

## Local result

ClickHouse 26.8.61.11 ran on Linux CPUs 12–13, with the optimized Rust
worker on CPU 16 and observer on CPU 22. Each of the ten samples verified
all 1,024 ordered rows from the 16,384-row in-memory table. The initial
build took 3m 29s, and the incremental build took 23.93 seconds outside
the measured budget. The collection completed in 2.08 seconds.

| Native collect | Worker exit | Verified drain | Worker CPU | Peak RSS  |
|----------------|-------------|----------------|------------|-----------|
| 95.65 ms       | 114.39 ms   | 114.78 ms      | 35 ms      | 67.53 MiB |

[Raw observations and provenance](evidence/native-release.json)

### After review

One repeat used the same fixture, fixed CPUs, executable profile, and ten
absolute samples after applying the completeness checks. Every sample
independently verified the 1,024 ordered output rows. The sampled checkout
was `d93658c6`. The incremental build took 36.74 seconds, and collection
finished in 1.55 seconds.

| Native collect | Worker exit | Verified drain | Worker CPU | Peak RSS  |
|----------------|-------------|----------------|------------|-----------|
| 76.81 ms       | 114.28 ms   | 114.63 ms      | 30 ms      | 67.50 MiB |

[Raw post-review observations](evidence/native-release-reviewed.json)
