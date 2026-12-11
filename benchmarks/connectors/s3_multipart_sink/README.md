# S3 Parquet multipart staging benchmark

The [daily benchmark suite](../../../.github/workflows/benchmark-suite.yml)
runs this profile at 06:00 and 18:00 Asia/Shanghai against versioned RustFS
1.0.0. Both arms encode the same six Arrow binary rows, each 1 MiB, and
publish one epoch manifest. The direct arm uses conditional single PUTs.
The multipart arm uses one 5 MiB upload part and a final short part, then
conditionally completes the upload. An independent PyArrow reader follows
each manifest's exact part version, verifies its ETag, length and SHA-256,
and checks all six values. Each paired observation verifies identical Parquet
payload hashes across the two arms.

Before measurement, the proxy drops the successful multipart completion
response. It checks that the worker resolves the ambiguity with a pinned
read. The fixture then replaces the latest part version and verifies that
the manifest still reads the original bytes. A separate case fails the
second part upload and checks that the sink aborts its own upload ID while
an unrelated upload to that key remains readable.

Following [PR #837](https://github.com/wegamekinglc/calc-flow/pull/837), the
profile uses one untimed warmup per arm and two rounds of ten adjacent AB/BA
pairs. The 600-second budget includes both failure preflights, fixture setup,
warmups, matched runs, independent readback and cleanup. The release build
runs separately. Reported completion times include manifest publication and
the independent verified drain.

Prepare the [locked Python environment and loopback S3 service](../batch_s3/README.md).
Choose distinct permitted CPU IDs for the worker and observer.

```bash
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --locked -p calc-flow-connectors --features s3 \
  --example s3_manifest_sink_benchmark
taskset -c 8 python -m benchmarks.connectors.s3_multipart_sink.run \
  --binary target/release/examples/s3_manifest_sink_benchmark \
  --service /path/to/rustfs --cpu 4 --output target/s3-multipart-results
```

## Local optimized result

The profile measured `d0842117e5f6d93e100ff6b194b4b54a9bfba7d9` with RustFS
1.0.0, Rust 1.95, CPython 3.13.18 and PyArrow 24.0.0 on Linux x86-64.
CPU 10 ran each worker, CPU 12 ran the observer, and CPUs 14 and 15 ran
the loopback service. The complete profile took 13.13 seconds. The final
incremental optimized build took 11.78 seconds outside the profile.

| Median                   | Direct PUT  | Multipart   |
|--------------------------|-------------|-------------|
| First publication        | 82.76 ms    | 255.80 ms   |
| Verified drain           | 115.59 ms   | 291.15 ms   |
| PUT request payload      | 6,293,546 B | 6,293,551 B |
| Worker CPU time          | 20 ms       | 20 ms       |
| Worker peak RSS          | 40.42 MiB   | 40.36 MiB   |

For this 6 MiB fixture, multipart increased paired verified-drain time by
149.73% and 151.32% across the two rounds. The intervals were
[125.14%, 166.73%] and [142.01%, 158.57%]. Independent readback verified 240
Arrow rows containing 251,722,000 encoded Parquet bytes across 40 workers.
Both arms produced identical Parquet hashes in all twenty pairs.

The lost-completion trace records one signed conditional Complete and a
pinned read before manifest publication. The failed-part trace records one
abort for the failed upload's ID. A separately initiated upload of the same
key was still queryable after the abort.

[Raw paired observations and HTTP checks](evidence/results.json) ·
[Lost-completion manifest](evidence/lost-complete-manifest.json) ·
[Separate upload owner](evidence/failed-upload-other-owner.xml) ·
[Source hashes](evidence/source-sha256.json) ·
[Host topology](evidence/host-cpu.json)
