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
