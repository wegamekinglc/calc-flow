# Native batch Parquet connector benchmark

This profile uses the local connector measurement boundary from
[PR #837](https://github.com/wegamekinglc/calc-flow/pull/837). It includes
process startup and the time until an independent reader has verified the
published output. Both runs use the production finite batch project API, the
same Rust executable, the same Parquet fixture, and the same atomic writer.
The control requests all columns and row groups from the source provider and
lets DataFusion apply the projection and filters after that scan.

## Scheduled collection

The [complete benchmark workflow](../../../.github/workflows/benchmark-suite.yml)
runs both Batch Parquet profiles at 06:00 and 18:00 Asia/Shanghai. Each uses a
separate Linux runner, the shared hash-locked observer dependencies and
disjoint engine and observer CPU IDs. The native profile compares pushdown
and full scan using the same optimized binary. The Python profile measures
the public API using the installed candidate release wheel. The workflow
verifies the wheel's exact revision and the imported native module hash.

The `benchmark-batch-parquet-native-*` and `benchmark-batch-parquet-python-*`
artifacts retain raw timings, per-process logs, usage, output-verification
evidence and provenance for 30 days. Each job also publishes its medians in
the run summary. The scheduled suite's revision-comparison gate continues to
consume its existing shard artifacts. The same workflow runs the
[finite CSV profiles](../batch_csv/README.md),
[finite NDJSON profiles](../batch_ndjson/README.md), and
[finite Arrow IPC profiles](../batch_ipc/README.md) on separate runners.

## Reproduce on Linux

Run from the repository root with Rust 1.95, Python 3.12 or later, GNU time,
taskset, NumPy 2.5.5, and PyArrow 24.0.0. The Python process generates and
verifies the fixtures.
The native worker handles reading, filtering, projecting and publishing.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --example batch_parquet_benchmark
taskset -c 8 python -m benchmarks.connectors.batch_parquet.run \
  --binary target/release/examples/batch_parquet_benchmark \
  --output target/batch-parquet-results \
  --cpus 4
```

Use disjoint allowed engine and observer CPU masks and a fresh output
directory. Build timing is separate. The benchmark uses one case and a total
ten-minute budget including
fixture setup, warmup, verification and cleanup. It runs two rounds of ten
adjacent baseline/candidate pairs, alternating AB/BA. Each invocation launches
an independent pinned process. Source files, the binary, the fixture, and the
harness have SHA-256 identities.

The input contains eight 8,192-row Snappy row groups. Each row carries an ID,
a nullable quantity, a price and a deterministic 896-byte unused string. The
predicate selects the ID range of one row group and quantities greater than
two. The external PyArrow reader verifies the exact schema and all 2,048
ordered ID/price pairs. The timed runs share warm caches after the two warmup invocations.
The time to first visibility is the time at which the observer first sees the
target path, polled every 2 ms. Full drain ends after external row readback.
The native receipt separately measures project compilation and execution through
publication. GNU time records worker CPU and peak RSS. The worker reports the
change in Linux process-wide read bytes requested (`rchar`), including cached
reads and other worker I/O. That counter corroborates differences in source
reads alongside the known fixture layout.

The output directory includes per-invocation logs, usage, and test outputs,
plus `results.json` with raw measurements, medians, paired intervals, and the
applicable comparison verdict. The comparison isolates source pushdown in the
new native path. The base revision lacks this batch connector entry point.

After the paired measurement, a separate fault probe exits the native worker
with status 73 immediately after publication and before emitting its receipt.
The observer verifies every published row and hides the source fixture from a
fresh native verifier. The recovered receipt must match the existing file and
the file hash must remain unchanged. The probe runs within the total budget
and stays outside the paired timing samples.

Pass `--python /path/to/venv/bin/python` instead of `--binary` to measure ten
fresh processes running the installed wheel's `Program.write_async` with the
same fixture and visibility oracle. This absolute profile includes interpreter
startup, imports, expression declaration and lowering, and publication. The
worker also records time from declaration through the returned receipt. The
report fingerprints the interpreter, worker and actually imported native module.

## Optimized Rust result

Each of the 40 timed workers published 2,048 ordered rows for a total of
81,920 rows independently verified by the observer. The fixture was
59,595,175 bytes. Both profiles used the same `release` binary, with LTO
disabled and 16 codegen units.

| Median               | Full scan control | Pushdown  |
|----------------------|-------------------|-----------|
| First visible        | 35.30 ms          | 13.30 ms  |
| Verified drain       | 36.74 ms          | 14.33 ms  |
| Verified rows/second | 55,738            | 142,933   |
| Requested read bytes | 59,993,942        | 109,661   |
| Worker peak RSS      | 70.21 MiB         | 66.20 MiB |

The paired drain changes were −61.10% and −60.73%. The order-statistic
intervals were [−62.59%, −57.69%] and [−63.31%, −58.58%]. The process-exit
probe also verified all 2,048 rows and the original receipt in a fresh process
while the source was unavailable.

[Raw samples and fault probe](evidence/native-release.json) ·
[Native source manifest](evidence/native-release-source-sha256.json)

## Python public API result

The development CPython 3.14 wheel published and independently verified all
2,048 ordered rows in each of ten measured processes. Median first visibility
was 171.67 ms and median externally verified drain was 172.64 ms. The median
inside the Python API worker, from expression declaration through the returned
receipt, was 32.23 ms. Median process peak RSS was 244.9 MiB and median Linux
requested read volume during the API call was 287,545 bytes. Both observations
include an actual finite project and Parquet publication. The development build
profile applies to these absolute values. The wheel SHA-256 is
`0fee9c513f589be26f2f7c89323419ad47702f8057f3853a9d6feff296149032`.

[Raw samples and native module identity](evidence/python-dev.json) ·
[Installed Python package manifest](evidence/python-dev-package-sha256.json)
