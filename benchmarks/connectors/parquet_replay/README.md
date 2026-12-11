# Streaming Parquet row-group replay benchmark

The [daily benchmark suite](../../../.github/workflows/benchmark-suite.yml)
runs this workload at 06:00 and 18:00 Asia/Shanghai on a separate Linux runner.
It retains the raw report, per-worker logs, GNU time output, source hashes,
fixture and saved cursor hashes, and CPU topology for 30 days.

The observer generates one 65,536-row Parquet file with eight 8,192-row
groups. It saves the source cursor 1,024 rows into the last group, then uses
fresh worker processes to read the 7,168-row suffix. Both arms use the same
optimized Rust binary, source configuration, sorted input, checksum admission
and output writer. The control scans and discards data until it reaches the
saved cursor. The candidate opens the same source directly at the cursor.
PyArrow independently reads the fixture and every produced suffix to check the
Arrow schema and all ordered IDs and 512-byte payloads.

The observer measures process start to the first batch marker and process
start to verified drain. GNU time reports worker CPU and peak RSS, and the
worker records bytes requested through Linux `/proc/self/io`. Each arm has an
unmeasured warmup. Two rounds of ten adjacent AB/BA pairs use the maintained
distribution-free confidence interval for the median paired drain delta.
The total measurement budget is 600 seconds, including preparation, warmup,
external verification and cleanup. Each process has a 15-second limit.
Release compilation is outside the measurement budget.

## Reproduce locally on Linux

Use two distinct allowed CPUs, a fresh output directory and the pinned
benchmark requirements. The example uses observer CPU 8 and worker CPU 4.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors \
  --example stream_parquet_replay_benchmark
taskset -c 8 python -m benchmarks.connectors.parquet_replay.run \
  --binary target/release/examples/stream_parquet_replay_benchmark \
  --output target/parquet-replay-results --cpu 4
```

## Local optimized result

The local Linux x86-64 run used Rust 1.95, CPython 3.13.18, PyArrow 24.0.0,
worker CPU 20, and observer CPU 26. The observer independently verified all
286,720 suffix rows from the forty measured processes. The total measurement
took 1.84 seconds. The optimized build took 3m 44s with cached dependencies,
and the last exact-source rebuild took 4.74 seconds.

| Median                  | Sequential replay | Row-group seek |
|-------------------------|-------------------|----------------|
| First batch             | 34.04 ms          | 21.43 ms       |
| Verified drain          | 40.45 ms          | 27.75 ms       |
| Verified rows/second    | 177,208           | 258,309        |
| Worker requested bytes  | 68,409,594        | 38,303,986     |
| Worker peak RSS         | 24.58 MiB         | 22.18 MiB      |

The two median paired drain changes were −30.62% and −32.22%. Their
confidence intervals were [−32.71%, −27.30%] and [−34.22%, −28.15%].
This comparison includes raw snapshot verification in both arms. It measures
local connector replay through external readback. The managed ASOF integration
test separately verifies checkpoint recovery from archived bytes.

[Raw paired measurements](evidence/local-release.json) ·
[Source hashes](evidence/source-sha256.json) ·
[Host topology](evidence/host-cpu.json) ·
[Saved cursor](evidence/cut.json)

The repeat after the cancellation fix used the same forty observations,
fixture, saved cursor, and CPU affinity. The saved cursor matched byte for
byte. On this shared machine, the verified-drain medians were 109.32 ms
for sequential replay and 48.78 ms for row-group seek. Paired changes were
−43.31% and −51.43%, with intervals [−82.64%, −22.47%] and
[−83.05%, −24.12%]. The shared host was busier in this repeat. The paired
measurements characterize the two arms within each run. All 286,720 suffix
rows independently verified, and worker read requests were identical to
the respective first-run arms. The repeat took 8.00 seconds, with a
25.00-second cached optimized build outside the measurement budget.

[Repeat raw paired measurements](evidence/reviewed-release.json) ·
[Repeat source hashes](evidence/reviewed-source-sha256.json)
