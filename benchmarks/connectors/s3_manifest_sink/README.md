# S3 Parquet epoch manifest recovery benchmark

The [daily benchmark suite](../../../.github/workflows/benchmark-suite.yml)
runs this case against versioned RustFS 1.0.0 at 06:00 and 18:00 Asia/Shanghai.
A preflight run drops the successful manifest PUT response at a loopback
proxy. The sink confirms the visible manifest, after which the observer
overwrites the latest version of one part and reads the original version
listed in the manifest. Each readback checks the pinned version, ETag, SHA-256,
row count, order and values with PyArrow.

Every workload setup stages the same 8,192 ordered rows in eight Parquet
parts and saves its pre-commit evidence. The rebuild arm recalculates these
parts from input, reconciles the existing objects and publishes the epoch.
The recover arm validates the staged versioned parts from the saved
evidence and publishes the same epoch. An independent reader follows one
manifest in both arms.

Following [PR #837](https://github.com/wegamekinglc/calc-flow/pull/837), the
profile uses an untimed warmup per arm and two rounds of ten adjacent AB/BA
pairs. The verified drain includes independent readback. The profile also
records first publication, worker CPU and peak RSS, attempted PUT payload
bytes, and S3 GET response bytes during each worker run. The fixed 600-second
budget covers fixture setup, worker launches, retries, readback and cleanup.
The build is outside the measurement.

Use the [S3 projection benchmark](../batch_s3/README.md) setup for a
loopback service and the locked Python dependencies. Choose separate
permitted worker and observer CPUs.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --features s3 \
  --example s3_manifest_sink_benchmark
taskset -c 8 python -m benchmarks.connectors.s3_manifest_sink.run \
  --binary target/release/examples/s3_manifest_sink_benchmark \
  --service /path/to/rustfs --cpu 4 --output target/s3-manifest-results
```

## Local optimized result

The matched run measured `c305b92cb3bbf93cf98897dde12205bc6753bdc1` on Linux
x86-64 with RustFS 1.0.0, Rust 1.95, CPython 3.13.18, and PyArrow 24.0.0.
CPU 10 ran the workers, CPU 12 ran the observer, and CPUs 14 and 15 ran
the loopback service. The complete run took 18.53 seconds. The final
incremental release build took 22.03 seconds outside measurement.

| Median                | Rebuild staged epoch | Recover staged epoch |
|-----------------------|----------------------|----------------------|
| First publication     | 68.77 ms             | 31.32 ms             |
| Verified drain        | 159.93 ms            | 98.98 ms             |
| Attempted PUT payload | 160,607 B            | 2,895 B              |
| S3 GET payload        | 157,712 B            | 157,712 B            |
| Worker peak RSS       | 17.40 MiB            | 15.74 MiB            |

Paired verified-drain changes were −26.14% and −24.07%, with intervals
[−46.10%, −11.40%] and [−32.21%, −9.19%]. Independent PyArrow readers
verified 327,680 ordered rows through 320 exact part versions across the
40 measured workers. The lost-response preflight issued one manifest PUT
and verified the originally published part versions after overwriting a
part's latest version.

[Raw paired observations and HTTP evidence](evidence/results.json) ·
[Lost-reply published manifest](evidence/lost-reply-manifest.json) ·
[Lost-reply checkpoint](evidence/lost-reply-pre_commit.json) ·
[Source hashes](evidence/source-sha256.json) ·
[Host topology](evidence/host-cpu.json)
