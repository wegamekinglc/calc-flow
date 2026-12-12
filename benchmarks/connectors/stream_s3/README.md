# Version-pinned S3 Parquet row-group recovery benchmark

The [daily benchmark suite](../../../.github/workflows/benchmark-suite.yml)
runs this case at 06:00 and 18:00 Asia/Shanghai on a pinned loopback RustFS
service. It checks live streaming and finite source recovery before
measuring. The scheduled job retains the paired samples, worker CPU time
and RSS, all observed S3 response byte ranges, and the source and binary
hashes.

An independent fixture writes 65,536 rows, consisting of an integer ID and
a 768-byte string, in eight Parquet row groups. An unmeasured worker reads
through row 58,368 and saves the source cursor 1,024 rows into the final
group. The fixture then overwrites the key. Every measured worker opens the
original version with the same project, schema and checkpoint. The linear
control reads through the saved cursor before emitting the suffix. The seek
arm opens at the cursor and skips the first seven groups.

Following [PR #837](https://github.com/wegamekinglc/calc-flow/pull/837), one
untimed warmup per arm precedes two rounds of ten adjacent AB/BA pairs.
Each worker writes all 7,168 suffix rows. The first-batch marker follows the
first write to the Parquet output writer. The verified drain includes a
separate PyArrow readback against the original file. The HTTP observer
checks the selected version and counts the ranged response bytes. The
600-second budget includes fixture setup, checkpoint preparation, warmups,
all pairs and readback. The release build runs separately.

Prepare a versioned local service and the locked benchmark environment as
described in the [S3 projection benchmark](../batch_s3/README.md). Choose
two distinct CPU IDs permitted by the host.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --features s3 \
  --example stream_s3_benchmark
taskset -c 8 python -m benchmarks.connectors.stream_s3.run \
  --binary target/release/examples/stream_s3_benchmark \
  --service /path/to/rustfs --cpu 4 --output target/stream-s3-results
```

## Local optimized result

The measured source was `617f4bad394b55275d6c102244f223a4a6e960d0` on Linux
x86-64, with RustFS 1.0.0, Rust 1.95, CPython 3.13.18, and PyArrow 24.0.0.
The worker ran on CPU 10, the observer on CPU 12, and the loopback S3 service
on CPUs 14 and 15. The run took 7.79 seconds across the complete profile.
The final optimized build command took 1m 48s after dependency precompilation.

| Median                     | Linear replay | Row-group seek |
|----------------------------|---------------|----------------|
| First suffix batch         | 145.71 ms     | 28.77 ms       |
| Verified drain             | 155.05 ms     | 39.22 ms       |
| Verified rows/second       | 46,232        | 182,777        |
| S3 response bytes          | 50,926,006    | 6,380,082      |
| Worker CPU time            | 40 ms         | 10 ms          |
| Worker peak RSS            | 33.81 MiB     | 32.89 MiB      |

Paired verified-drain changes were −74.96% and −75.25%, with intervals
[−76.52%, −72.37%] and [−77.79%, −73.77%]. PyArrow verified 286,720 rows
across 40 measured processes. All 440 HTTP requests named the original
version. An independent check of the Parquet metadata verified that all 60
seek GETs started within the final row group or the footer. The seek arm
transferred 87.47% fewer S3 response bytes.

[Raw observations and ranges](evidence/results.json) ·
[Independent range check](evidence/verified-ranges.json) ·
[Saved checkpoint](evidence/checkpoint.json) ·
[Project fixture](evidence/project.json) ·
[Source hashes](evidence/source-sha256.json) ·
[Host topology](evidence/host-cpu.json)
