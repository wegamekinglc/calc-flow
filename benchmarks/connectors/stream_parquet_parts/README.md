# Streaming Parquet part grouping

The managed stream runner reads 2,048 NDJSON records, one row per batch,
evaluates `quantity * price`, and publishes one exactly-once Parquet epoch.
The baseline creates one file per batch. The candidate targets 256 rows per
part and publishes eight files. Both arms use the same release worker. An
outside PyArrow process verifies the manifest inventory and every ordered
output row. The collected metrics include launch to first visible epoch,
launch through verified drain, worker duration, CPU time, peak RSS, committed
bytes, and part count.

The fixed protocol runs one warmup per arm and two rounds of ten alternating
pairs on separate observer and worker CPUs. Each measured arm includes its
worker startup and file publication. The total elapsed budget is ten minutes
including fixture generation, warmups, readback, and process cleanup. Build the
worker before starting the timed acquisition. The scheduled benchmark suite
runs this protocol twice daily and preserves the raw samples and worker logs.

```bash
cargo build --release --locked -p calc-flow-connectors \
  --example stream_parquet_parts_benchmark
taskset -c 0 uv run --locked --extra benchmark \
  python -m benchmarks.connectors.stream_parquet_parts.run \
  --binary target/release/examples/stream_parquet_parts_benchmark \
  --engine-cpu 1 --output target/stream-parquet-parts
```

## Local release result

The same optimized Rust binary used LTO off and 16 codegen units. The worker
ran on CPU 18 and the PyArrow observer on CPU 19. The build took 8m14s and
the acquisition took 208.58 s. Each of 40 timed runs published and independently
verified exactly 2,048 ordered rows, for 81,920 rows in total.

| Median                  | One file per batch | 256 rows per part |
|-------------------------|--------------------|-------------------|
| First visible epoch     | 9.563 s            | 0.174 s           |
| Verified drain          | 10.064 s           | 0.177 s           |
| Peak worker RSS         | 89.64 MiB          | 78.15 MiB         |
| Parquet part bytes      | 1,607,680          | 43,264            |
| Published Parquet parts | 2,048              | 8                 |

The paired median drain changes were −97.97% and −98.05%. Their order-statistic
intervals were [−98.59%, −96.76%] and [−98.71%, −96.78%]. The file connector
integration suite also verified prepared-epoch recovery after grouping.

[Raw measurements and input, source and binary identities](evidence/local-release.json)
