# Finite CSV connector benchmarks

The [benchmark suite](../../../.github/workflows/benchmark-suite.yml) runs the
native and Python CSV profiles at 06:00 and 18:00 Asia/Shanghai. Each profile
runs on its own Linux runner with distinct engine and observer CPUs. The
`benchmark-batch-csv-native-*` and `benchmark-batch-csv-python-*` artifacts
retain the raw timings, child-process logs, resource use, verification and
source identities for 30 days.

The harness shares the process boundary introduced in [PR #837](https://github.com/wegamekinglc/calc-flow/pull/837).
Both native arms read the same deterministic 65,536-row CSV, execute the same
predicate and publish with the same atomic Parquet sink. The CSV contains a
wide quoted field with a comma, quote and newline in every row. The control
requests every column from the connector, then projects in DataFusion. The
candidate projects in the Arrow CSV decoder. Both arms read and frame every
CSV record. Python's independent `csv.DictReader` computes the ordered oracle
before timing, and PyArrow checks the exact output schema and all 2,048 rows
after every publication. The independent observer records first visibility and
externally verified drain. GNU time records worker CPU and peak RSS.

The native run uses two rounds of ten adjacent AB/BA pairs on the same
optimized executable. A separate process-exit probe independently verifies a
published file and its receipt with the CSV fixture unavailable. The Python
profile times ten fresh processes using the installed wheel's
`Program.write_async`, including interpreter startup, imports and lowering.
The Python profile reports absolute times for the new public finite CSV path.
Each profile uses the same pinned observer dependencies, an
untimed per-arm warmup and SHA-256 identities for its inputs and executable.

## Reproduce on Linux

Run from the repository root. Use two distinct allowed CPU IDs, a fresh output
directory, and the pinned benchmark observer dependencies. Build either the
optimized native example or an installed wheel outside the measurement budget.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --example batch_parquet_benchmark
taskset -c 8 python -m benchmarks.connectors.batch_parquet.run \
  --input-format csv --binary target/release/examples/batch_parquet_benchmark \
  --output target/batch-csv-native --cpus 4
taskset -c 8 python -m benchmarks.connectors.batch_parquet.run \
  --input-format csv --python /path/to/venv/bin/python \
  --output target/batch-csv-python --cpus 4
```

## Optimized Rust result

The benchmark ran 40 measured processes against the same 60,057,373-byte
fixture and independently verified 81,920 published rows. The process-exit
probe also verified all 2,048 rows and the recovered receipt with the input
unavailable. The native measurement took 10.36 seconds including fixture and
oracle generation and verification. It used Rust 1.95, release mode with LTO
disabled and 16 codegen units, and engine CPU 22 and observer CPU 24.

| Median                | Full materialization | Arrow projection |
|-----------------------|----------------------|------------------|
| First visible         | 170.44 ms            | 156.14 ms        |
| Verified drain        | 172.94 ms            | 158.47 ms        |
| Verified rows/second  | 11,843               | 12,924           |
| Requested read bytes  | 60,057,544           | 60,057,544       |
| Worker peak RSS       | 69.93 MiB            | 67.91 MiB        |

The paired verified-drain changes were −10.86% and −13.27%, with intervals
[−24.66%, +6.54%] and [−35.73%, +17.55%]. The timing comparison was
inconclusive. Both arms requested the same number of bytes because the CSV
reader frames all records before decoding the selected columns.

[Raw native samples and recovery probe](evidence/native-release.json) ·
[Native source manifest](evidence/native-release-source-sha256.json)

## Python public API result

The local CPython 3.14.4 development wheel published and independently verified
2,048 ordered rows in each of ten processes. The same fixture and CPU affinity
were used as for the native profile. The installed release-wheel profile stays
in the twice-daily suite. The local Python measurement took 21.43 seconds
including fixture and oracle generation and verification.

| Median                       | Development wheel |
|------------------------------|-------------------|
| First visible                | 1,511.45 ms       |
| Verified drain               | 1,513.75 ms       |
| Verified rows/second         | 1,356             |
| Declaration through receipt  | 1,105.99 ms       |
| Worker peak RSS              | 242.66 MiB        |

Wheel SHA-256 `ed98dd85c0106376dddd2d2829c8799d1dafd27b1c2f214e79a9438f76868a90`.

[Raw Python samples and native module hash](evidence/python-dev.json) ·
[Python package manifest](evidence/python-dev-package-sha256.json)
