# Version-pinned S3 Parquet projection benchmark

The [daily benchmark suite](../../../.github/workflows/benchmark-suite.yml)
runs this case on Linux at 06:00 and 18:00 Asia/Shanghai. It starts a pinned
[RustFS 1.0.0](https://github.com/rustfs/rustfs/releases/tag/1.0.0) process on loopback with a fresh directory and generated
credentials. The fixture enables S3 versioning, writes an original object,
overwrites its key, and removes a separate version. The real overwrite and
deleted-version tests run before measurement.

Both arms use the same optimized Rust executable, fixture, declared version,
plan, and Parquet output writer. The full scan requests all columns from the
connector, then applies the same output projection in DataFusion. The
candidate pushes column projection into the Parquet decoder. The fixture has
65,536 rows across eight row groups, each holding a narrow ID and a wide
768-byte string. Each arm publishes only the ordered IDs. The independent
PyArrow observer verifies their schema and contents against the original
file. The loopback HTTP observer checks the version query on every request
and counts successful ranged response bytes.

The observer records first publication, verified drain, and worker CPU
time and peak RSS. Following [PR #837](https://github.com/wegamekinglc/calc-flow/pull/837),
two rounds of ten adjacent AB/BA pairs use the same
production reader and two untimed warmups. The total execution budget is
600 seconds, including setup, warmup, readback and cleanup, with a
20-second worker budget. The release build happens outside measurement.
The pinned fixture, project, worker, service and source hashes are recorded.

To reproduce on Linux, start the checked upstream RustFS executable on
loopback with a fresh directory and use the pinned benchmark Python
requirements. Set `S3_TEST_ENDPOINT`, `S3_TEST_ACCESS_KEY_ID` and
`S3_TEST_SECRET_ACCESS_KEY` for that local service. The Rust integration
tests also accept a fixture prepared with
`python -m benchmarks.connectors.batch_s3.fixture --output target/s3-tests`.
Set `CALC_FLOW_S3_TEST_FIXTURE=target/s3-tests/fixture.json` to test against
the prepared service. Substitute two distinct allowed CPU IDs.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --features s3 \
  --example batch_s3_benchmark
taskset -c 8 python -m benchmarks.connectors.batch_s3.run \
  --binary target/release/examples/batch_s3_benchmark \
  --service /path/to/rustfs --cpu 4 --output target/batch-s3-results
```

## Local optimized result

The loopback run used RustFS 1.0.0, Rust 1.95, CPython 3.13.18, and PyArrow
24.0.0 on Linux x86-64. The worker used CPU 22 and the observer used CPU 24.
PyArrow independently verified 2,621,440 ordered rows across all 40
measured processes. The run took 56.82 seconds, including setup and
verification. The optimized worker was built in 7m 55s outside measurement.

| Median               | Full scan   | Projected scan |
|----------------------|-------------|----------------|
| First visible        | 1,951.09 ms | 651.37 ms      |
| Verified drain       | 1,954.83 ms | 654.06 ms      |
| Verified rows/second | 33,525      | 100,199        |
| S3 response bytes    | 50,926,006  | 279,232        |
| Worker CPU time      | 180 ms      | 20 ms          |
| Worker peak RSS      | 74.78 MiB   | 64.78 MiB      |

Paired verified-drain changes were −65.02% and −67.06%, with intervals
[−73.21%, −62.22%] and [−68.94%, −61.42%]. Projection reduced the measured
S3 response payload by 99.45%. The observer confirmed that every request
used the original version ID after the key was overwritten.

[Raw paired observations and HTTP traces](evidence/local-release.json) ·
[Source hashes](evidence/source-sha256.json) ·
[Project fixture](evidence/project.json) ·
[Host topology](evidence/host-cpu.json)
