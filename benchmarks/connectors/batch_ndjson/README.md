# Finite NDJSON connector benchmarks

The [benchmark suite](../../../.github/workflows/benchmark-suite.yml) runs the
native and Python NDJSON profiles at 06:00 and 18:00 Asia/Shanghai. They use
separate Linux runners and distinct engine and observer CPUs. The
`benchmark-batch-ndjson-*` artifacts retain raw timings, worker logs,
verification, process resource use, and source identities for 30 days.

The process boundary follows [PR #837](https://github.com/wegamekinglc/calc-flow/pull/837).
Both native arms read the same deterministic 65,536-record NDJSON fixture,
execute the same filter and publish using the same atomic Parquet writer.
The control materializes the entire JSON object before DataFusion selects
the named columns. The candidate validates the same complete object and
converts only selected fields to Arrow. Each record carries an unused
896-byte text field with escaped and multibyte characters. The independent
Python JSON parser computes all 2,048 expected ordered rows, and PyArrow
checks the published schema and rows after every invocation. The observer
records first visibility and verified drain. GNU time records worker CPU
and peak RSS.

## Measurement plan

The native profile measures two rounds of ten adjacent AB/BA pairs in an
optimized Rust binary. A separate process-exit probe checks the published
file and its receipt with the NDJSON fixture unavailable. The Python profile
measures absolute times in ten fresh processes around the installed wheel's
`Program.write_async`, including interpreter startup, imports and lowering.
The two local cases share a 600-second budget including fixtures, warmup,
verification, startup, and cleanup. Builds run outside that budget. The
reports identify the tested inputs and binaries with SHA-256 hashes.

The local timings and manifests identify the original measurement checkout
`e6566822`. After rebasing onto the shared file-benchmark changes, the
Parquet, CSV, and NDJSON fixture hashes and their expected rows matched the
existing evidence. The 28 workflow tests passed, and the rebased Python
adapters passed all 28 focused tests against the measured native module.

## Reproduce on Linux

Use two distinct allowed CPU IDs and fresh output directories. Install the
observer dependencies from `benchmarks/requirements.lock` before measuring.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --example batch_parquet_benchmark
taskset -c 8 python -m benchmarks.connectors.batch_parquet.run \
  --input-format ndjson --binary target/release/examples/batch_parquet_benchmark \
  --output target/batch-ndjson-native --cpus 4
taskset -c 8 python -m benchmarks.connectors.batch_parquet.run \
  --input-format ndjson --python /path/to/venv/bin/python \
  --output target/batch-ndjson-python --cpus 4
```

## Optimized Rust result

The 40 measured processes independently published and verified 81,920 rows
from the shared 62,482,178-byte fixture. The process-exit probe recovered the
original receipt and verified all 2,048 rows with the input unavailable.
Engine CPU 22 and observer CPU 24 were used for both local profiles.

| Median                | Full materialization | Early projection |
|-----------------------|----------------------|------------------|
| First visible         | 113.57 ms            | 88.53 ms         |
| Verified drain        | 114.78 ms            | 89.79 ms         |
| Verified rows/second  | 17,843               | 22,811           |
| Requested read bytes  | 62,482,349           | 62,482,348       |
| Worker peak RSS       | 70.97 MiB            | 66.81 MiB        |

The paired drain changes were −19.09% and −18.25%. Their intervals were
[−26.13%, −13.21%] and [−31.72%, +4.18%]. The maintained rule returned
`no-confirmed-regression`. The native measurement took 6.21 seconds including
fixture setup and verification.

[Raw native samples and recovery probe](evidence/native-release.json) ·
[Native source manifest](evidence/native-release-source-sha256.json)

## Python public API result

The local CPython 3.14.4 development wheel independently published and
verified all 2,048 rows in each of ten measured processes. The scheduled
Python profile uses the candidate release wheel. The local Python measurement
took 16.28 seconds including fixture setup and verification.

| Median                      | Development wheel |
|-----------------------------|-------------------|
| First visible               | 1,195.72 ms       |
| Verified drain              | 1,197.14 ms       |
| Verified rows/second        | 1,711             |
| Declaration through receipt | 1,023.30 ms       |
| Worker peak RSS             | 245.55 MiB        |

Wheel SHA-256 `86b42162132adc87c4d7b553c0e8f39d68638da840cecd4029c7b58871b2f501`.

[Raw Python samples and native module hash](evidence/python-dev.json) ·
[Python package manifest](evidence/python-dev-package-sha256.json)
