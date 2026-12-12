# Native batch Arrow IPC connector benchmark

This profile uses the local measurement boundary from
[PR #837](https://github.com/wegamekinglc/calc-flow/pull/837). The fixture
contains 65,536 rows with an unused 896-byte string per row, written in
32 uncompressed IPC batches of 2,048 rows plus an empty batch. Independent
PyArrow input readback verifies the fixture schema and selects the expected
ordered ID and price pairs. Each timed worker applies the same filter and
projection and publishes the same 2,048 rows to Parquet. The observer reads
the published data and checks the complete schema and ordered rows.

One optimized Rust executable runs both arms. The candidate projects columns
during IPC decoding. The control decodes every column and applies the
projection in DataFusion. Both read the complete record bodies. This isolates
column construction and validation during Arrow IPC decoding. A separate
absolute profile runs the public Python `Program.write_async` API on an
installed native wheel. It measures that package without a Python version
comparison.

The Rust profile uses two warmups, two rounds of ten adjacent pairs in
alternating order, and one deliberate post-publication exit and recovery
probe. The Python profile uses one warmup and ten independently verified
samples. Both profiles record time to first file visibility, time to
verified drain, process CPU, peak RSS, input and worker identities, and raw
per-process observations. The focused local budget is ten minutes combined,
excluding the native executable and wheel builds.

## Reproduce and schedule

Run with the [shared file connector harness](../batch_parquet/README.md) and
the locked observer dependencies. Use a fresh output directory for each
profile and select disjoint available engine and observer CPUs.

```bash
taskset -c 8 python -m benchmarks.connectors.batch_parquet.run \
  --input-format ipc --binary target/release/examples/batch_parquet_benchmark \
  --output target/batch-ipc-native --cpus 4
taskset -c 8 python -m benchmarks.connectors.batch_parquet.run \
  --input-format ipc --python /path/to/installed-wheel-environment/bin/python \
  --output target/batch-ipc-python --cpus 4
```

The [scheduled benchmark workflow](../../../.github/workflows/benchmark-suite.yml)
runs both IPC profiles daily at 06:00 and 18:00 Asia/Shanghai on separate
Linux runners. The Python job checks the candidate release wheel revision and
native module hash. The `benchmark-batch-ipc-native-*` and
`benchmark-batch-ipc-python-*` artifacts retain raw JSON, logs, and CPU/RSS
observations for 30 days.

## Local result

The optimized native run used Rust 1.95.0 with LTO disabled and 16 codegen
units. Linux CPUs 16 and 22 hosted the engine and observer, respectively.
The two profiles used the same 60,575,178-byte fixture and independently
verified all 2,048 output rows for every sample.

| Native run       | First visible | Verified drain | Worker CPU | Peak RSS  |
|------------------|---------------|----------------|------------|-----------|
| Decode all       | 33.28 ms      | 35.10 ms       | 10 ms      | 69.79 MiB |
| Projected decode | 32.21 ms      | 34.04 ms       | 10 ms      | 69.89 MiB |

The two paired intervals for the median verified-drain change were
−41.76% to +12.91% and −13.36% to +32.83%. The result is inconclusive.
Both arms requested 60,575,034 bytes according to the Linux process read
counter. The process-exit probe recovered the receipt in a fresh process
while the source was unavailable and verified that the Parquet checksum
matched the published file. The native collection took 5.41 seconds,
excluding the build.

[Native observations and recovery](evidence/native-release.json) ·
[Native source manifest](evidence/native-release-source-sha256.json)

The local CPython 3.14 development wheel had 185.51 ms median first
visibility, 186.53 ms verified drain, 40.80 ms inside the public API,
190 ms worker CPU, and 260.02 MiB peak RSS. The Python profile took 3.22
seconds. The release-wheel profile runs separately in the scheduled suite.
The original optimized binary and development wheel builds took 4m 54s
and 5m 57s, respectively, outside the measured budget.

The native binary was measured on `5556494a`, and the Python wheel was
measured on `843784da`. The raw reports and manifests preserve those
pre-rebase checkouts. The later portability lint fix uses checked integer
conversions for the same admitted IPC row and byte bounds.
The measured wheel archive SHA-256 is
`b5b5eb995dfc12483d0b8a806d365cdd722b0aff827306b4b7ca0883bcbf861a`.

[Python observations](evidence/python-dev.json) ·
[Installed Python source manifest](evidence/python-dev-package-sha256.json)
